"""Three-process IPC smoke without checkpoint files. Opt in on three NVLink GPUs."""
from dataclasses import replace
from math import prod
import os
import time

import pytest
import torch
import torch.multiprocessing as mp

from nanopaf import ModelConfig
from nanopaf.communication.af import AClient, FService, PROBE, STOP
from nanopaf.communication.native import INPUT_BYTES, OUTPUT_BYTES, IPCBuffer
from nanopaf.communication.topology import check_nvlink
from nanopaf.models import QwenMoE


def _one_layer(device):
    # A also builds this reference solely to validate F's peer result.
    f = QwenMoE(replace(ModelConfig(), num_hidden_layers=1), "F", device, torch.bfloat16)
    f.init_random(125)
    f.expert_layers *= 24
    f.config = ModelConfig()
    return f


@torch.inference_mode()
def _worker(rank, barrier, p, a, f):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    device = torch.device("cuda", rank)
    shape = (2, 1, 2, 256, 16, 128)
    size = 2 * prod(shape)
    if rank == 0:
        kv = IPCBuffer(size, p.get())
    elif rank == 1:
        kv, output = IPCBuffer(size), IPCBuffer(OUTPUT_BYTES)
        p.put(kv.handle)
        f.put(output.handle)
        inputs = IPCBuffer(INPUT_BYTES, a.get())
        client = AClient(inputs, output)
        ref = _one_layer(device)
    else:
        inputs = IPCBuffer(INPUT_BYTES)
        a.put(inputs.handle)
        output = IPCBuffer(OUTPUT_BYTES, f.get())
        service = FService(_one_layer(device), inputs, output)

    if rank != 2:
        cache = kv.kv_view(shape)
        slots = (torch.arange(261, device=device) + 256) % 512
        keys = ((torch.arange(261 * 2048, device=device) % 211) - 100).reshape(261, 16, 128)
        keys = keys.to(torch.bfloat16)
    barrier.wait()
    if rank == 0:
        from nanopaf.layers.store_kvcache import store_kvcache
        store_kvcache(keys, -keys, cache[0, 0], cache[1, 0], slots)
        torch.cuda.synchronize()
    barrier.wait()
    if rank == 1:
        assert torch.equal(cache[0, 0].flatten(0, 1)[slots], keys)
        assert torch.equal(cache[1, 0].flatten(0, 1)[slots], -keys)
        assert not cache[:, 0, 0, 5:].count_nonzero().item()
        client.control(PROBE)
        for counts in ((48, 1), (128, 17)):
            calls = []
            for n in counts:
                x = torch.randn(n, 2048, device=device, dtype=torch.bfloat16)
                residual = x * 0.1
                probs, ids = torch.randn(n, 60, device=device).softmax(-1).topk(4)
                ids, probs = ids.int(), probs.bfloat16()
                t = client.submit(23, x, ids, probs)
                calls.append((t, residual, x, ids, probs))
            for t, residual, x, ids, probs in calls:
                actual = client.finish_add(t, residual)
                expected = residual + ref.experts(23, x, ids, probs)
                torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.02)
        client.control(STOP)
    elif rank == 2:
        service.launch()
        service.join()

    torch.cuda.synchronize()
    if rank != 2:
        del cache
    if rank == 0:
        kv.close()
    elif rank == 1:
        inputs.close()
    else:
        output.close()
    barrier.wait()
    if rank == 1:
        kv.close()
        output.close()
    elif rank == 2:
        inputs.close()


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_NVLINK_TEST") != "1", reason="opt-in NVLink test")
def test_three_gpu_remote_kv_and_moe():
    check_nvlink((0, 1, 2))
    ctx = mp.get_context("spawn")
    args = (ctx.Barrier(3, timeout=150), ctx.Queue(), ctx.Queue(), ctx.Queue())
    children = [ctx.Process(target=_worker, args=(rank, *args)) for rank in range(3)]
    try:
        for child in children:
            child.start()
        deadline = time.monotonic() + 180
        while any(p.is_alive() for p in children):
            if any(p.exitcode not in (None, 0) for p in children):
                pytest.fail("NVLink worker failed")
            if time.monotonic() > deadline:
                pytest.fail("timed out waiting for NVLink workers")
            time.sleep(0.2)
        assert all(p.exitcode == 0 for p in children)
    finally:
        for child in children:
            if child.is_alive():
                child.kill()
            if child.pid is not None:
                child.join(5)
