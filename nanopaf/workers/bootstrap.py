"""Allocate -> exchange handles -> map -> start -> detach imports -> free exports."""
from dataclasses import dataclass
import math
import traceback

import torch

from ..communication.af import AClient, FService, PROBE
from ..communication.native import IPCBuffer, INPUT_BYTES, OUTPUT_BYTES
from ..communication.reference import ReferenceClient
from ..models import QwenMoE
from .attention_worker import run_attention
from .ffn_worker import run_ffn
from .prefill_worker import run_prefill


@dataclass
class Bus:
    engine: object
    p: object
    a: object
    f: object

    def inbox(self, role):
        return getattr(self, role.lower())


@torch.inference_mode()
def _run(role, bus, runtime, shared):
    torch.set_num_threads(1)
    native = runtime.backend == "nvlink"
    device = torch.device("cpu")
    if native:
        device = torch.device("cuda", runtime.devices["PAF".index(role)])
        torch.cuda.set_device(device)
    torch.manual_seed(runtime.seed)
    model = QwenMoE(runtime.model, role, device, torch.bfloat16 if native else torch.float32)
    if runtime.path:
        model.load_weights(runtime.path)
    else:
        model.init_random(runtime.seed)

    shape = runtime.model.cache_shape(runtime.pages)
    sizes = {"kv": 2 * math.prod(shape), "in": INPUT_BYTES, "out": OUTPUT_BYTES}
    owns = {"P": (), "A": ("kv", "out"), "F": ("in",)}
    imports = {"P": ("kv",), "A": ("in",), "F": ("out",)}
    regions = {}
    if native:
        regions = {name: IPCBuffer(sizes[name]) for name in owns[role]}
    inbox = bus.inbox(role)
    bus.engine.put(("OFFER", role, {k: v.handle for k, v in regions.items()}))
    command, handles = inbox.get()
    if command != "CONNECT":
        raise RuntimeError("expected CONNECT")
    if native:
        for name in imports[role]:
            regions[name] = IPCBuffer(sizes[name], handles[name])
    cache = client = service = None
    if role in ("P", "A"):
        cache = regions["kv"].kv_view(shape) if native else shared.cache
    if role == "A":
        client = AClient(regions["in"], regions["out"]) if native else ReferenceClient(shared)
    if role == "F" and native:
        service = FService(model, regions["in"], regions["out"])
    bus.engine.put(("MAPPED", role))
    if inbox.get() != ("START",):
        raise RuntimeError("expected START")

    if role == "F":
        run_ffn(bus, model, shared, service)
    elif role == "A":
        client.control(PROBE)
        bus.engine.put(("READY", role))
        run_attention(bus, model, cache, runtime, client)
    else:
        bus.engine.put(("READY", role))
        run_prefill(bus, model, cache, runtime)

    if native:
        torch.cuda.synchronize(device)
        del cache, client, service
        for name in imports[role]:
            regions[name].close()
    bus.engine.put(("DETACHED", role))
    if inbox.get() != ("FREE",):
        raise RuntimeError("expected FREE")
    if native:
        for name in owns[role]:
            regions[name].close()


def run_worker(role, bus, runtime, shared):
    try:
        _run(role, bus, runtime, shared)
    except BaseException:
        bus.engine.put(("ERROR", role, traceback.format_exc()))
        raise
