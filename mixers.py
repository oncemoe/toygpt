"""CPU attention modules. Delta recurrences use state[key, value].

Equations follow FLA's naive references; see README for sources and omissions.
No state survives a forward call (including a repeated call of a looped block).
"""

import torch
from torch import nn
from torch.nn import functional as F


MIXERS = ("full", "swa", "gdn", "kda", "gdn2", "deltaproduct")


class Attention(nn.Module):
    def __init__(self, width, heads, *, causal=True, window=None):
        super().__init__()
        self.heads, self.causal, self.window = heads, causal, window
        self.qkv = nn.Linear(width, 3 * width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, valid):
        batch, length, width = x.shape
        q, k, v = self.qkv(x).view(batch, length, 3, self.heads, width // self.heads).unbind(2)
        # A sliding window counts real tokens, independent of padded edge slots.
        position = valid.long().cumsum(dim=1)
        distance = position[:, :, None] - position[:, None, :]
        allowed = distance >= 0 if self.causal else torch.ones_like(distance, dtype=torch.bool)
        if self.window is not None:
            allowed = allowed & ((distance < self.window) if self.causal else (distance.abs() < self.window))
        mask = allowed[:, None] & valid[:, None, None, :]
        # Give padded queries a dummy self key; older SDPA versions can produce
        # NaNs for an entirely masked row. Real queries never see padded keys.
        mask = mask | ((~valid)[:, None, :, None] & torch.eye(length, device=x.device, dtype=torch.bool))
        y = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2),
                                         v.transpose(1, 2), attn_mask=mask)
        return self.out(y.transpose(1, 2).reshape(batch, length, width))


def delta_scan(q, k, v, decay, erase, write, valid):
    """Generalized delta rule, with one or more writes per input token.

    q: [B,T,H,D]; k,v: [B,T,R,H,D]. decay: [B,T,H,1 or D].
    erase,write: [B,T,R,H,1 or D]. valid: [B,T].
    GDN: scalar decay and erase=write=beta; KDA: channel decay.
    GDN2: independent channel erase/write. DeltaProduct: R sequential edits.
    """
    state = q.new_zeros(q.shape[0], q.shape[2], q.shape[3], v.shape[-1])
    outputs = []
    for t in range(q.shape[1]):
        updated = state * decay[:, t, :, :, None]
        for r in range(k.shape[2]):
            key = k[:, t, r]
            old_value = ((erase[:, t, r] * key)[..., None] * updated).sum(-2)
            residual = write[:, t, r] * v[:, t, r] - old_value
            updated = updated + key[..., None] * residual[..., None, :]
        # Padding is absent data: it neither writes nor decays the memory.
        state = torch.where(valid[:, t, None, None, None], updated, state)
        outputs.append(((q[:, t] * q.shape[-1]**-0.5)[..., None] * state).sum(-2))
    return torch.stack(outputs, dim=1)


class ShortConv(nn.Module):
    def __init__(self, channels, size):
        super().__init__()
        self.size = size
        self.conv = nn.Conv1d(channels, channels, size, groups=channels, bias=False)

    def forward(self, x):
        return self.conv(F.pad(x.transpose(1, 2), (self.size - 1, 0))).transpose(1, 2)


class DeltaMixer(nn.Module):
    def __init__(self, width, heads, kind, *, rank=2, conv_size=3):
        super().__init__()
        self.kind, self.heads, self.dim = kind, heads, width // heads
        self.rank = rank if kind == "deltaproduct" else 1
        self.decay_dim = self.dim if kind in ("kda", "gdn2") else 1
        self.q = nn.Linear(width, width, bias=False)
        self.k = nn.Linear(width, self.rank * width, bias=False)
        self.v = nn.Linear(width, self.rank * width, bias=False)
        self.convs = nn.ModuleList([ShortConv(c, conv_size) if conv_size else nn.Identity()
                                   for c in (width, self.rank * width, self.rank * width)])
        self.decay = nn.Linear(width, heads * self.decay_dim)
        nn.init.constant_(self.decay.bias, -3.0)
        self.log_rate = nn.Parameter(torch.zeros(heads))
        if kind == "gdn2":
            self.erase = nn.Linear(width, width, bias=False)
            self.write = nn.Linear(width, width, bias=False)
        else:
            self.beta = nn.Linear(width, self.rank * heads, bias=False)
        self.norm = nn.RMSNorm(self.dim)
        self.gate = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width, bias=False)

    def forward(self, x, valid):
        batch, length, width = x.shape
        # Compact away masked edges, so neither the recurrence nor the local
        # convolution sees padding. Restore positions after mixing.
        order = (~valid).to(torch.int).argsort(dim=1, stable=True)
        inverse = order.argsort(dim=1)
        x = x.gather(1, order[..., None].expand(-1, -1, width))
        mask = valid.gather(1, order)
        projected = [projection(x) for projection in (self.q, self.k, self.v)]
        q, k, v = [F.silu(conv(tensor)) for conv, tensor in zip(self.convs, projected)]
        q = F.normalize(q.view(batch, length, self.heads, self.dim), dim=-1)
        k = F.normalize(k.view(batch, length, self.rank, self.heads, self.dim), dim=-1)
        v = v.view(batch, length, self.rank, self.heads, self.dim)
        decay = self.decay(x).view(batch, length, self.heads, self.decay_dim)
        decay = torch.exp(-self.log_rate.exp()[None, None, :, None] * F.softplus(decay))
        if self.kind == "gdn2":
            erase = self.erase(x).sigmoid().view(batch, length, 1, self.heads, self.dim)
            write = self.write(x).sigmoid().view_as(erase)
        else:
            beta = self.beta(x).sigmoid().view(batch, length, self.rank, self.heads, 1)
            # Products of Householder-like edits may have negative eigenvalues.
            erase = write = beta * (2 if self.kind == "deltaproduct" else 1)
        y = delta_scan(q, k, v, decay, erase, write, mask)
        y = self.norm(y).reshape(batch, length, width) * F.silu(self.gate(x))
        y = self.out(y)
        return y.gather(1, inverse[..., None].expand(-1, -1, width))


def make_mixer(kind, config):
    if kind in ("full", "swa"):
        return Attention(config.width, config.heads, causal=config.causal,
                         window=config.window if kind == "swa" else None)
    return DeltaMixer(config.width, config.heads, kind,
                      rank=config.delta_rank, conv_size=config.conv_size)
