"""Allocate -> exchange handles -> map -> start -> detach imports -> free exports."""
from dataclasses import dataclass
from contextlib import nullcontext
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
    queues: dict

    def inbox(self, role):
        return self.queues[role]


def ipc_plan(role, peers):
    """Region identity includes the A that uses it, even for F-owned input."""
    if role == "P":
        return [], [(a, "kv") for a in peers]
    if role == "F":
        return [(a, "in") for a in peers], [(a, "out") for a in peers]
    if role in peers:
        return [(role, "kv"), (role, "out")], [(role, "in")]
    raise ValueError(f"unknown worker {role}")


@torch.inference_mode()
def _run(role, bus, runtime, shared):
    torch.set_num_threads(1)
    native = runtime.backend == "nvlink"
    peers = runtime.attention_roles
    device = torch.device("cpu")
    if native:
        device = torch.device("cuda", runtime.devices[runtime.roles.index(role)])
        torch.cuda.set_device(device)
    # The first token on P and the first decode on A0 must not draw from
    # identical streams. Weight init remains separately seeded across roles.
    torch.manual_seed((runtime.seed + runtime.roles.index(role)) % (1 << 64))
    model = QwenMoE(runtime.model, role[0], device, torch.bfloat16 if native else torch.float32)
    if runtime.path:
        model.load_weights(runtime.path)
    else:
        model.init_random(runtime.seed)

    shape = runtime.model.cache_shape(runtime.pages)
    sizes = {"kv": 2 * math.prod(shape), "in": INPUT_BYTES, "out": OUTPUT_BYTES}
    owns, imports = ipc_plan(role, peers)
    regions = {}
    if native:
        regions = {key: IPCBuffer(sizes[key[1]]) for key in owns}
    inbox = bus.inbox(role)
    bus.engine.put(("OFFER", role, {k: v.handle for k, v in regions.items()}))
    command, handles = inbox.get()
    if command != "CONNECT":
        raise RuntimeError("expected CONNECT")
    if native:
        for key in imports:
            regions[key] = IPCBuffer(sizes[key[1]], handles[key])

    def cache_for(peer):
        return regions[peer, "kv"].kv_view(shape) if native else shared[peer].cache

    caches = cache = client = service = None
    if role == "P":
        caches = {peer: cache_for(peer) for peer in peers}
    elif role in peers:
        cache = cache_for(role)
    elif native:
        service = FService(model, [regions[a, "in"] for a in peers],
                           [regions[a, "out"] for a in peers], merge=runtime.merge)
    bus.engine.put(("MAPPED", role))
    if inbox.get() != ("START",):
        raise RuntimeError("expected START")

    if role == "F":
        run_ffn(bus, model, shared, service, merge=runtime.merge)
    elif role in peers:
        # Graph capture cannot use the default stream. Keep every native
        # submit, wait and control packet on the same stream as its captures.
        if runtime.cuda_graph:
            stream = torch.cuda.Stream(device=device)
            stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream) if runtime.cuda_graph else nullcontext():
            client = (AClient(regions[role, "in"], regions[role, "out"])
                      if native else ReferenceClient(shared[role]))
            client.control(PROBE)
            bus.engine.put(("READY", role))
            run_attention(role, bus, model, cache, runtime, client)
    else:
        bus.engine.put(("READY", role))
        run_prefill(bus, model, caches, runtime)

    if native:
        torch.cuda.synchronize(device)
        del caches, cache, client, service
        for key in imports:
            regions[key].close()
    bus.engine.put(("DETACHED", role))
    if inbox.get() != ("FREE",):
        raise RuntimeError("expected FREE")
    if native:
        for key in owns:
            regions[key].close()


def run_worker(role, bus, runtime, shared):
    try:
        _run(role, bus, runtime, shared)
    except BaseException:
        bus.engine.put(("ERROR", role, traceback.format_exc()))
        raise
