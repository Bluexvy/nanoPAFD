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
    batches, wave, used = [], [], 0
    for index, tokens in enumerate(prompts):
        if not tokens or any(type(x) is not int or not 0 <= x < runtime.model.vocab_size for x in tokens):
            raise ValueError(f"invalid prompt {index}")
        if len(tokens) + sampling.max_tokens - 1 > runtime.model.max_position_embeddings:
            raise ValueError(f"prompt {index} exceeds context window")
        need = pages_for(len(tokens), sampling.max_tokens)
        if need > runtime.pages:
            raise ValueError(f"prompt {index} needs {need} pages but only {runtime.pages} available")
        if used + need > runtime.pages or len(wave) == 2 * runtime.microbatch:
            batches.append(wave)
            wave, used = [], 0
        wave.append(index)
        used += need
    return batches + [wave]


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
