from ..communication.reference import serve


def run_ffn(bus, model, shared, service):
    if service is not None:
        service.launch()
    bus.engine.put(("READY", "F"))
    if service is None:
        serve(shared, model)
    # Only shutdown reaches this queue during generation. The persistent
    # grid acknowledges each A separately and exits after the last STOP.
    if bus.inbox("F").get() != ("STOP",):
        raise RuntimeError("unexpected F command")
    if service is not None:
        service.join()
