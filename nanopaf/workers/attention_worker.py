from queue import Empty

from ..communication.af import STATS, STOP
from ..engine.scheduler import BlockManager, Sequence, pages_for
from .forward import DecodeState, decode


def decode_candidates(seqs, params, runtime):
    ready = [s for s in seqs.values() if s.ready and s.generated]
    if len(ready) == len(seqs):
        return ready  # Always flush a short final group.
    if not runtime.continuous:
        return []
    if runtime.min_decode_rows == 1:
        return ready
    # While local prefill work remains, group new arrivals. Never hold up
    # active decodes or prevent the immediate release of a terminal seed.
    running = [s for s in ready if s.generated > 1 or s.finished(params, runtime.model.eos_token_id)]
    if len(ready) - len(running) < runtime.min_decode_rows:
        return running
    return ready


def run_attention(role, bus, model, cache, runtime, client):
    pool = BlockManager(runtime.pages)
    seqs = {}
    inbox = bus.inbox(role)
    params = None
    state = DecodeState()
    while True:
        # Only block when no local work is runnable. Consume queued admissions
        # between decode steps so a new request never mutates an in-flight batch.
        runnable = decode_candidates(seqs, params, runtime)
        try:
            command, *args = inbox.get(block=not runnable)
        except Empty:
            command = "STEP"

        if command == "STOP" and not seqs:
            client.control(STOP)
            return
        if command == "STATS" and not seqs:
            bus.engine.put(("STATS", role, client.control(STATS)))
        elif command == "RESERVE" and (not seqs or runtime.continuous):
            requests, new_params = args
            if seqs and params != new_params:
                raise RuntimeError("sampling parameters changed within a call")
            params = new_params
            reserved = {}
            for key, length in requests:
                pages = pages_for(length, params.max_tokens)
                reserved[key] = pool.reserve(key, pages)
                seqs[key] = Sequence(key, length, reserved[key])
            bus.engine.put(("RESERVED", role, reserved))
        elif command == "SEED":
            seqs[args[0]].seed(args[1])
        elif command == "KV_READY" and not seqs[args[0]].ready:
            key = args[0]
            seqs[key].ready = True
            bus.inbox("P").put(("KV_ACK", role, key))
        elif command == "STEP":
            eos = model.config.eos_token_id
            active = [s for s in runnable if not s.finished(params, eos)]
            outputs = []
            if active:
                tokens = decode(model, cache, active, runtime, client, params.temperature, state)
                for seq, token in zip(active, tokens, strict=True):
                    seq.length += 1
                    seq.generated += 1
                    seq.token = token
                    outputs.append((seq.request, token))
            # A finished seed is also eligible, but only after KV_READY.
            finished = [s.request for s in runnable if s.finished(params, eos)]
            if not runtime.continuous and len(finished) != len(seqs):
                finished = []
            for key in finished:
                pool.release(key)
                del seqs[key]
            bus.engine.put(("STEP", role, outputs, finished))
        else:
            raise RuntimeError(f"unexpected {role} command {command}")
