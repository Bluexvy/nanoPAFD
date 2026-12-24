from ..communication.af import STOP
from ..engine.scheduler import BlockManager, Sequence, pages_for
from .forward import decode


def run_attention(role, bus, model, cache, runtime, client):
    pool = BlockManager(runtime.pages)
    seqs = {}
    inbox = bus.inbox(role)
    while True:
        command, *args = inbox.get()
        if command == "STOP" and not seqs:
            client.control(STOP)
            return
        if command == "RESERVE" and not seqs:
            requests, params = args
            for key, length in requests:
                pages = pages_for(length, params.max_tokens)
                seqs[key] = Sequence(key, length, pool.reserve(key, pages))
            bus.engine.put(("RESERVED", role, {k: s.blocks for k, s in seqs.items()}))
            continue
        key = args[0]
        if command == "SEED":
            seqs[key].seed(args[1])
        elif command == "KV_READY" and not seqs[key].ready:
            seqs[key].ready = True
            bus.inbox("P").put(("KV_ACK", role, key))
        else:
            raise RuntimeError(f"unexpected A command {command}")
        # P and Engine can publish to our inbox in either order. Wait only for
        # this decoder's local batch, independent of other A workers.
        if not all(s.ready and s.token is not None for s in seqs.values()):
            continue
        active = list(seqs.values())
        while True:
            active = [s for s in active if not s.finished(params, model.config.eos_token_id)]
            if not active:
                break
            tokens = decode(model, cache, active, runtime, client, params.temperature)
            for seq, token in zip(active, tokens, strict=True):
                seq.length += 1
                seq.generated += 1
                seq.token = token
            bus.engine.put(("TOKENS", role, [(s.request, s.token) for s in active]))
        for key in seqs:
            pool.release(key)
        seqs.clear()
        bus.engine.put(("DRAINED", role))
