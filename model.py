"""A small prelude / shared core / coda transformer for single-answer tasks."""

from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from mixers import MIXERS, make_mixer
from tasks import TaskConfig


@dataclass
class ModelConfig:
    width: int = 64
    heads: int = 4
    layers: int = 2                  # stored layers in the core
    loops: int = 1                   # applications of that same core
    prelude: int = 1                 # full-attention layers, applied once
    coda: int = 1
    mixers: str = "full"             # repeating pattern within the core
    causal: bool = True
    window: int = 8                  # includes the current token
    expansion: int = 4
    experts: int = 1                 # 1 = dense MLP; >1 = sparse MoE
    top_k: int = 1
    delta_rank: int = 2              # independent edits per DeltaProduct token
    conv_size: int = 3               # 0 disables the causal short convolution
    carry: str = "residual"          # residual / inject / gated

    def __post_init__(self):
        if min(self.width, self.heads, self.layers, self.loops, self.window,
               self.expansion, self.experts, self.delta_rank) < 1:
            raise ValueError("model dimensions, layers, loops and window must be positive")
        if self.width % self.heads:
            raise ValueError("width must be divisible by heads")
        if min(self.prelude, self.coda, self.conv_size) < 0:
            raise ValueError("prelude, coda and conv_size must be nonnegative")
        if not 1 <= self.top_k <= self.experts:
            raise ValueError("top_k must be in [1, experts]")
        pattern = self.mixers.split(",")
        if len(pattern) > self.layers or any(kind not in MIXERS for kind in pattern):
            raise ValueError(f"mixers must be a pattern of at most layers entries from {MIXERS}")
        if not self.causal and any(kind not in ("full", "swa") for kind in pattern):
            raise ValueError("recurrent mixers require the causal protocol; remove --no-causal")
        if self.carry not in ("residual", "inject", "gated"):
            raise ValueError("carry must be residual, inject or gated")


class MLP(nn.Module):
    def __init__(self, width, expansion):
        super().__init__()
        self.up = nn.Linear(width, width * expansion, bias=False)
        self.down = nn.Linear(width * expansion, width, bias=False)

    def forward(self, x):
        return self.down(F.gelu(self.up(x), approximate="tanh"))


class MoE(nn.Module):
    """Token-choice top-k routing, with no capacity limit or dropped tokens."""

    def __init__(self, config):
        super().__init__()
        self.top_k = config.top_k
        self.router = nn.Linear(config.width, config.experts, bias=False)
        self.experts = nn.ModuleList([MLP(config.width, config.expansion)
                                      for _ in range(config.experts)])

    def forward(self, x, valid):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        probabilities = self.router(flat).softmax(dim=-1)
        weights, indices = probabilities.topk(self.top_k, dim=-1)
        # Retain a task-loss gradient to the router for top-1 (Switch style).
        if self.top_k > 1:
            weights = weights / weights.sum(dim=-1, keepdim=True)
        output = torch.zeros_like(flat)
        for i, expert in enumerate(self.experts):
            token, slot = torch.where((indices == i) & valid.reshape(-1, 1))
            if token.numel():
                output.index_add_(0, token, expert(flat[token]) * weights[token, slot, None])
        # Padding must not affect expert balancing.
        active = valid.reshape(-1)
        load = F.one_hot(indices[active], len(self.experts)).float().mean(dim=(0, 1))
        importance = probabilities[active].mean(dim=0)
        auxiliary = len(self.experts) * (load * importance).sum()
        return output.view(shape), auxiliary


class Block(nn.Module):
    def __init__(self, kind, config):
        super().__init__()
        self.kind = kind
        self.norm1, self.norm2 = nn.RMSNorm(config.width), nn.RMSNorm(config.width)
        self.mixer = make_mixer(kind, config)
        self.ffn = MoE(config) if config.experts > 1 else MLP(config.width, config.expansion)

    def forward(self, x, valid):
        x = x + self.mixer(self.norm1(x), valid)
        if isinstance(self.ffn, MoE):
            update, auxiliary = self.ffn(self.norm2(x), valid)
        else:
            update, auxiliary = self.ffn(self.norm2(x)), x.new_zeros(())
        return x + update, auxiliary


class ToyGPT(nn.Module):
    def __init__(self, config: ModelConfig, task: TaskConfig):
        super().__init__()
        self.config, self.task = config, task
        width, symbols = config.width, task.symbols
        if task.task == "links":
            self.src, self.dst = nn.Embedding(symbols, width), nn.Embedding(symbols, width)
            self.query = nn.Embedding(symbols, width)
        else:
            self.subject = nn.Embedding(task.slots * symbols, width)
            self.query = nn.Parameter(torch.zeros(1, 1, width))
        pattern = config.mixers.split(",")
        self.prelude = nn.ModuleList([Block("full", config) for _ in range(config.prelude)])
        self.core = nn.ModuleList([Block(pattern[i % len(pattern)], config) for i in range(config.layers)])
        self.coda = nn.ModuleList([Block("full", config) for _ in range(config.coda)])
        self.norm, self.head = nn.RMSNorm(width), nn.Linear(width, symbols, bias=False)
        if config.carry == "gated":
            self.carry_norm = nn.RMSNorm(width)
            self.carry_gate = nn.Linear(2 * width, width)
            nn.init.constant_(self.carry_gate.bias, -2.0)

    def embed(self, inputs):
        if self.task.task == "links":
            x = self.src(inputs["src"]) + self.dst(inputs["dst"])
            x = torch.cat((x, self.query(inputs["query"])[:, None]), dim=1)
            valid = torch.cat((inputs["valid"], torch.ones_like(inputs["valid"][:, :1])), dim=1)
        else:
            subject = inputs["subject"]
            offsets = torch.arange(self.task.slots, device=subject.device) * self.task.symbols
            x = self.subject(subject + offsets)
            x = torch.cat((x, self.query.expand(x.shape[0], -1, -1)), dim=1)
            valid = torch.ones(x.shape[:2], dtype=torch.bool, device=x.device)
        return x, valid

    def forward(self, inputs, *, loops=None):
        loops = self.config.loops if loops is None else loops
        if loops < 1:
            raise ValueError("loops must be positive")
        x, valid = self.embed(inputs)
        auxiliary = x.new_zeros(())
        applications = 0

        def apply(blocks, hidden):
            nonlocal auxiliary, applications
            for block in blocks:
                hidden, loss = block(hidden, valid)
                auxiliary = auxiliary + loss
                applications += 1
            return hidden

        base = apply(self.prelude, x)
        hidden = base
        for t in range(loops):
            if self.config.carry == "residual":
                hidden = apply(self.core, hidden)
            elif self.config.carry == "inject":
                hidden = apply(self.core, base if t == 0 else base + hidden)
            else:
                update = apply(self.core, base if t == 0 else base + self.carry_norm(hidden))
                gate = torch.sigmoid(self.carry_gate(torch.cat((base, self.carry_norm(hidden)), dim=-1)))
                hidden = hidden + gate * (update - hidden)
        hidden = apply(self.coda, hidden)
        return self.head(self.norm(hidden[:, -1])), auxiliary / applications

    def size(self, loops=None):
        config = self.config
        loops = config.loops if loops is None else loops
        count = lambda module: sum(p.numel() for p in module.parameters())

        def active(module):
            total = count(module)
            for child in module.modules():
                if isinstance(child, MoE):
                    total -= count(child.experts) * (1 - config.top_k / config.experts)
            return round(total)

        total = count(self)
        loop_parameters = active(self.core)
        if config.carry == "gated":
            loop_parameters += count(self.carry_norm) + count(self.carry_gate)
        return {
            "parameters": total,
            "active_parameters_estimate": active(self),
            "weight_mib": sum(p.numel() * p.element_size() for p in self.parameters()) / 2**20,
            "stored_layers": config.prelude + config.layers + config.coda,
            "applied_layers": config.prelude + config.layers * loops + config.coda,
            "active_parameter_uses_estimate": active(self) + (loops - 1) * loop_parameters,
            "core_mixers": [block.kind for block in self.core],
        }
