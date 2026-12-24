from ..communication.reference import serve


def run_ffn(bus, model, shared, service):
    if service is not None:
        service.launch()
    bus.engine.put(("READY", "F"))
    if service is None:
        serve(shared, model)
    # Only shutdown reaches this queue during generation. The persistent
    # grid observes STOP directly from A and acknowledges it before exiting.
    if bus.f.get() != ("STOP",):
        raise RuntimeError("unexpected F command")
    if service is not None:
        service.join()
