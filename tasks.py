"""Synthetic tasks: fresh graphs versus a fixed table of random facts."""

from dataclasses import dataclass
import random

import torch


@dataclass
class TaskConfig:
    task: str = "links"
    symbols: int = 16
    max_hops: int = 4
    facts: int = 2048
    slots: int = 4
    heldout: int = 256
    data_seed: int = 1234

    def __post_init__(self):
        if self.task not in ("links", "facts"):
            raise ValueError("task must be links or facts")
        if self.symbols < 2:
            raise ValueError("symbols must be >= 2")
        if self.task == "links" and not 1 <= self.max_hops < self.symbols:
            raise ValueError("max_hops must be in [1, symbols - 1]")
        if self.task == "facts":
            if min(self.facts, self.slots, self.heldout) < 1:
                raise ValueError("facts, slots and heldout must be positive")
            if self.facts + self.heldout > self.symbols**self.slots:
                raise ValueError("not enough distinct subjects for facts + heldout")


class Links:
    """One token per edge, then a query. Find the terminal node of its chain.

    The queried chain has exactly `hops` edges; other chains are distractors.
    Labels and edge order are independently shuffled on every example.
    """

    def __init__(self, config: TaskConfig):
        self.config = config
        self.seq_len = config.symbols

    def batch(self, size, generator, *, max_hops=None, hops=None):
        n = self.config.symbols
        maximum = self.config.max_hops if max_hops is None else max_hops
        if not 1 <= (maximum if hops is None else hops) < n:
            raise ValueError("hops must be in [1, symbols - 1]")
        perm = torch.rand(size, n, generator=generator).argsort(dim=1)
        distance = (torch.randint(1, maximum + 1, (size,), generator=generator)
                    if hops is None else torch.full((size,), hops))
        position = torch.arange(n - 1)[None, :]
        valid = torch.rand(size, n - 1, generator=generator) >= 0.25
        valid = (valid | (position < distance[:, None])) & (position != distance[:, None])
        order = torch.rand(size, n - 1, generator=generator).argsort(dim=1)
        inputs = {
            "src": perm[:, :-1].gather(1, order),
            "dst": perm[:, 1:].gather(1, order),
            "valid": valid.gather(1, order),
            "query": perm[:, 0],
        }
        target = perm.gather(1, distance[:, None]).squeeze(1)
        return inputs, target

    def terminal_guess_accuracy(self, inputs):
        """A query-blind baseline: guess among visible terminal nodes.

        Long chains leave fewer distractor chains, making this baseline stronger.
        """
        shape = (len(inputs["query"]), self.config.symbols)
        outgoing = torch.zeros(shape, dtype=torch.bool).scatter_(1, inputs["src"], inputs["valid"])
        incoming = torch.zeros(shape, dtype=torch.bool).scatter_(1, inputs["dst"], inputs["valid"])
        terminals = (incoming & ~outgoing).sum(dim=1)
        return terminals.float().reciprocal().mean().item()


class Facts:
    """Subjects are unique; answers are independent uniform random symbols.

    Train accuracy measures weight memory. Unseen subjects are a leakage control,
    not the score to optimize: their answers cannot be inferred from training.
    """

    def __init__(self, config: TaskConfig, table=None):
        self.config = config
        self.seq_len = config.slots + 1
        if table is not None:
            self.subjects, self.answers = table
            return
        count = config.facts + config.heldout
        # O(count) sampling: never allocate the entire symbols**slots universe.
        ids = random.Random(config.data_seed).sample(range(config.symbols**config.slots), count)
        ids = torch.tensor(ids)
        self.subjects = torch.stack([(ids // config.symbols**i) % config.symbols
                                     for i in range(config.slots)], dim=1)
        generator = torch.Generator().manual_seed(config.data_seed + 1)
        self.answers = torch.randint(config.symbols, (count,), generator=generator)

    def batch(self, size, generator):
        index = torch.randint(self.config.facts, (size,), generator=generator)
        return {"subject": self.subjects[index]}, self.answers[index]

    def examples(self, split):
        if split not in ("seen", "unseen"):
            raise ValueError("split must be seen or unseen")
        rows = slice(0, self.config.facts) if split == "seen" else slice(self.config.facts, None)
        return {"subject": self.subjects[rows]}, self.answers[rows]


def make_task(config: TaskConfig, table=None):
    return Links(config) if config.task == "links" else Facts(config, table)
