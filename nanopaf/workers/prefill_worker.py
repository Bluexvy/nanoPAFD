from collections import deque
from queue import Empty

from .forward import prefill


def run_prefill(bus, model, caches, runtime):
    """Interleave complete prompts across A workers with queued reservations."""
    pending = {peer: deque() for peer in caches}
    outstanding = set()
    last = None
    closing = False
    inbox = bus.inbox("P")
    while not closing or outstanding or any(pending.values()):
        # While there is work, pick up new batches and ACKs between prompts.
        # Otherwise block, including while draining late ACKs at shutdown.
        try:
            command, *args = inbox.get(block=not any(pending.values()))
        except Empty:
            available = [a for a in pending if pending[a]]
            peer = next((a for a in available if a != last), available[0])
            key, tokens, blocks, temperature = pending[peer].popleft()
            token = prefill(model, caches[peer], tokens, blocks, runtime, temperature)
            outstanding.add((peer, key))
            bus.engine.put(("FIRST", peer, key, token))
            bus.inbox(peer).put(("KV_READY", key))
            last = peer
            continue

        if command == "STOP":
            closing = True
        elif command == "KV_ACK":
            peer, key = args
            outstanding.remove((peer, key))
        elif command == "PREFILL" and not closing:
            peer, batch = args
            pending[peer].extend(batch)
        else:
            raise RuntimeError(f"unexpected P command {command}")
