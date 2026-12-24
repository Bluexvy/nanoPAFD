"""Reserve whole-sequence KV capacity, optionally recycling pages after each step."""
from collections import deque
from dataclasses import dataclass

from ..config import PAGE_SIZE


def pages_for(prompt, max_tokens):
    # The very last sampled token never enters attention.
    return (prompt + max_tokens - 1 + PAGE_SIZE - 1) // PAGE_SIZE


class Admission:
    """Engine-side capacity accounting. A owns the actual page numbers."""

    def __init__(self, prompts, runtime, sampling, offset=0):
        if not prompts:
            raise ValueError("empty batch")
        self.pending = deque()
        self.continuous = runtime.continuous
        self.pages = runtime.pages
        self.row_limit = 2 * runtime.microbatch
        peers = runtime.attention_roles
        start = offset % len(peers)
        self.live = {a: {} for a in peers[start:] + peers[:start]}
        self.used = dict.fromkeys(self.live, 0)
        for i, tokens in enumerate(prompts):
            if (not tokens or any(type(x) is not int or not 0 <= x < runtime.model.vocab_size
                                  for x in tokens)):
                raise ValueError(f"invalid prompt {i}")
            if len(tokens) + sampling.max_tokens - 1 > runtime.model.max_position_embeddings:
                raise ValueError(f"prompt {i} exceeds context window")
            need = pages_for(len(tokens), sampling.max_tokens)
            if need > self.pages:
                raise ValueError(f"prompt {i} needs {need} pages but only {self.pages} available")
            self.pending.append((offset + i, need))

    def __bool__(self):
        return bool(self.pending) or any(self.live.values())

    def reserve(self):
        # Keep FIFO order, including when a long request must wait for pages.
        peers = [a for a in self.live if self.continuous or not self.live[a]]
        added = {a: [] for a in peers}
        while self.pending:
            key, need = self.pending[0]
            candidates = [a for a in peers if self.used[a] + need <= self.pages
                          and len(self.live[a]) < self.row_limit]
            if not candidates:
                break
            a = min(candidates, key=lambda name: (self.used[name], len(self.live[name])))
            self.pending.popleft()
            self.live[a][key] = need
            self.used[a] += need
            added[a].append(key)
        return {a: keys for a, keys in added.items() if keys}

    def release(self, peer, keys):
        for key in keys:
            self.used[peer] -= self.live[peer].pop(key)


def schedule(prompts, runtime, sampling):
    """Preview batches assuming workers finish each wave together."""
    plan = Admission(prompts, runtime, sampling)
    batches = []
    while plan:
        for a, keys in plan.reserve().items():
            batches.append(keys)
            plan.release(a, keys)
    return batches


class BlockManager:
    def __init__(self, capacity):
        self.free = deque(range(capacity))
        self.allocations = {}

    def reserve(self, key, pages):
        if key in self.allocations or not 1 <= pages <= len(self.free):
            raise RuntimeError("invalid KV reservation")
        block_ids = [self.free.popleft() for _ in range(pages)]
        self.allocations[key] = block_ids
        return block_ids

    def release(self, key):
        self.free.extend(self.allocations.pop(key))


@dataclass
class Sequence:
    request: int
    length: int  # valid KV positions, excluding the pending input token
    blocks: list[int]
    token: int | None = None
    ready: bool = False
    generated: int = 0

    def seed(self, token):
        if self.generated:
            raise RuntimeError("duplicate seed")
        self.token = token
        self.generated = 1

    def finished(self, params, eos):
        return self.generated >= params.max_tokens or (
            not params.ignore_eos and self.token == eos
        )
