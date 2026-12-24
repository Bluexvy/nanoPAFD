"""Bounded waves keep every sequence's KV pages reserved until its last read."""
from collections import deque
from dataclasses import dataclass

from ..config import PAGE_SIZE


def pages_for(prompt, max_tokens):
    # The very last sampled token never enters attention.
    return (prompt + max_tokens - 1 + PAGE_SIZE - 1) // PAGE_SIZE


def schedule(prompts, runtime, sampling):
    if not prompts:
        raise ValueError("empty batch")
    # Plan up to one local batch per A at a time. Balance reserved pages and
    # request counts. The next planned batch may run on *any* idle A.
    batches = []
    peers = range(len(runtime.attention_roles))
    waves = [[] for _ in peers]
    used = [0 for _ in peers]
    row_limit = 2 * runtime.microbatch
    for index, tokens in enumerate(prompts):
        if not tokens or any(type(x) is not int or not 0 <= x < runtime.model.vocab_size for x in tokens):
            raise ValueError(f"invalid prompt {index}")
        if len(tokens) + sampling.max_tokens - 1 > runtime.model.max_position_embeddings:
            raise ValueError(f"prompt {index} exceeds context window")
        need = pages_for(len(tokens), sampling.max_tokens)
        if need > runtime.pages:
            raise ValueError(f"prompt {index} needs {need} pages but only {runtime.pages} available")
        available = [a for a in peers if used[a] + need <= runtime.pages
                     and len(waves[a]) < row_limit]
        if not available:
            batches.extend(waves)
            waves = [[] for _ in peers]
            used = [0 for _ in peers]
            available = peers
        target = min(available, key=lambda a: (used[a], len(waves[a])))
        waves[target].append(index)
        used[target] += need
    return batches + [w for w in waves if w]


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
