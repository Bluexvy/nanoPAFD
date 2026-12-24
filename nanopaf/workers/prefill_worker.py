from .forward import prefill


def run_prefill(bus, model, cache, runtime):
    outstanding = set()
    closing = False
    while not closing or outstanding:
        command, *args = bus.p.get()
        if command == "STOP":
            closing = True
        elif command == "KV_ACK":
            outstanding.remove(args[0])
        elif command == "PREFILL" and not closing:
            key, tokens, blocks, temperature = args
            token = prefill(model, cache, tokens, blocks, runtime, temperature)
            outstanding.add(key)
            bus.engine.put(("FIRST", key, token))
            bus.a.put(("KV_READY", key))
        else:
            raise RuntimeError(f"unexpected P command {command}")
