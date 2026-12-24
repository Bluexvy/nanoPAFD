"""Round-robin P scheduling, one packed forward into one A's cache per turn."""
from collections import deque
from dataclasses import dataclass
from queue import Empty

import torch

from .batched_prefill import prefill_batch


@dataclass
class Prompt:
    key: int
    tokens: list[int]  # Uncached suffix only
    blocks: list[int]
    temperature: float
    start: int = 0
    cursor: int = 0
    recompute: bool = False


def take_batch(pending, runtime):
    """Take one slice per prompt, allowing the last slice to fill the budget."""
    budget = runtime.max_num_batched_tokens
    batch = []
    while pending and budget and len(batch) < runtime.max_num_seqs:
        work = pending.popleft()
        count = min(len(work.tokens) - work.cursor, runtime.chunk_size or budget, budget)
        if count <= 0:
            raise ValueError("expected a non-empty prefill suffix")
        batch.append((work, count))
        budget -= count
    return batch


def run_prefill(bus, model, caches, runtime):
    pending = {peer: deque() for peer in caches}
    last = None
    closing = False
    inbox = bus.inbox("P")
    while not closing or any(pending.values()):
        # Collect available admissions before choosing a peer. Only block
        # when there are no prefills in flight on any local queue.
        if not closing:
            try:
                command, *args = inbox.get(block=not any(pending.values()))
            except Empty:
                pass
            else:
                if command == "STOP":
                    closing = True
                elif command == "PREFILL":
                    peer, batch = args
                    pending[peer].extend(batch)
                elif command == "CANCEL":
                    # If the last turn finished this request, its final
                    # PREFILLED already serves as the write fence and reply.
                    peer, key = args
                    queue = pending[peer]
                    work = next((w for w in queue if w.key == key), None)
                    if work is not None:
                        queue.remove(work)
                        if work.cursor and runtime.backend == "nvlink":
                            torch.cuda.current_stream(model.device).synchronize()
                        bus.engine.put(("CANCELLED", peer, key))
                else:
                    raise RuntimeError(f"unexpected P command {command}")
                continue

        available = [a for a in pending if pending[a]]
        peer = next((a for a in available if a != last), available[0])
        last = peer
        queue = pending[peer]
        batch = take_batch(queue, runtime)
        tokens = prefill_batch(model, caches[peer], batch, runtime)
        results = []
        for (work, count), token in zip(batch, tokens, strict=True):
            work.cursor += count
            final = work.cursor == len(work.tokens)
            if not final:
                queue.append(work)
            results.append((work.key, count, final, token))
        bus.engine.put(("PREFILLED", peer, results))
