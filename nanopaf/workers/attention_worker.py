from ..communication.af import STATS, STOP
from .forward import DecodeState, decode


def decode_candidates(seqs, runtime, *, flush=False):
    ready = [s for s in seqs.values() if s.ready and s.generated]
    if len(ready) == len(seqs):
        return ready  # Always flush a short final group.
    if not runtime.continuous:
        return []
    if flush or runtime.min_decode_rows == 1:
        return ready
    # While local prefill work remains, group new arrivals. Never hold up
    # active decodes or prevent the immediate release of a terminal seed.
    # A steady sequence of one-token requests must not starve a lone starter.
    if any(s.finished(runtime.model.eos_token_id) for s in ready):
        return ready
    running = [s for s in ready if s.generated > 1]
    if len(ready) - len(running) < runtime.min_decode_rows:
        return running
    return ready


def run_attention(role, bus, model, cache, runtime, client):
    """One outstanding decode step per A. Parent owns the tables and history."""
    inbox = bus.inbox(role)
    state = DecodeState()
    while True:
        command, *args = inbox.get()
        if command == "STOP":
            client.control(STOP)
            return
        if command == "STATS":
            bus.engine.put(("STATS", role, client.control(STATS)))
        elif command == "DECODE":
            active, = args
            if not 1 <= len(active) <= runtime.decode_limit:
                raise RuntimeError("invalid decode batch size")
            temperatures = [s.params.temperature for s in active]
            before = state.graph_replays
            tokens = decode(model, cache, active, runtime, client, temperatures, state)
            # Materializing the sampled IDs fences all reads and writes before
            # the engine can release, grow or preempt any row in this step.
            bus.engine.put(("STEP", role, tokens, state.graph_replays - before))
        else:
            raise RuntimeError(f"unexpected {role} command {command}")
