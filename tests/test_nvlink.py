"""Checkpoint-free IPC smoke. NANOPAF_NVLINK_TEST=1 uses 1P2A1F, 3 uses 1P1A1F."""
from dataclasses import replace
from math import prod
import os
import time

import pytest
import torch
import torch.multiprocessing as mp

from nanopaf import ModelConfig
from nanopaf.communication.af import AClient, FService, PROBE, STATS, STOP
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


def _kv_data(peer, device):
    # Different payloads, page order and partially filled final pages per A.
    rows = 261 + 12 * peer
    slots = (torch.arange(rows, device=device) + 256 * (1 - peer)) % 512
    keys = (torch.arange(rows * 2048, device=device) % 211) - 100 + peer * 17
    return slots, keys.reshape(rows, 16, 128).bfloat16()


def _check_pair(client, ref, device, counts, layer):
    calls = []
    for n in counts:
        x = torch.randn(n, 2048, device=device, dtype=torch.bfloat16)
        residual = x * 0.1
        probs, ids = torch.randn(n, 60, device=device).softmax(-1).topk(4)
        ids, probs = ids.int(), probs.bfloat16()
        t = client.submit(layer, x, ids, probs)
        calls.append((t, residual, x, ids, probs))
    for t, residual, x, ids, probs in calls:
        actual = client.finish_add(t, residual)
        expected = residual + ref.experts(layer, x, ids, probs)
        torch.testing.assert_close(actual.float(), expected.float(), rtol=0.03, atol=0.02)


def _check_remote_chunk(cache):
    """P reads the prior chunk back through the A-owned IPC mapping."""
    from nanopaf.layers import PagedAttention

    device = cache.device
    table = torch.tensor([[1, 0]], device=device, dtype=torch.int32)
    q, k, v = torch.randn(3, 269, 16, 128, device=device, dtype=torch.bfloat16)
    for start, end in ((0, 251), (251, 269)):
        lengths = torch.tensor([end], device=device, dtype=torch.int32)
        attn = PagedAttention(cache, table, lengths, prefill=True, backend="flash", start=start)
        actual = attn(0, q[start:end], k[start:end], v[start:end])
    reference = torch.nn.functional.scaled_dot_product_attention(
        q.float().transpose(0, 1), k.float().transpose(0, 1), v.float().transpose(0, 1),
        is_causal=True,
    ).transpose(0, 1)
    torch.testing.assert_close(actual.float(), reference[251:], rtol=0.02, atol=0.02)


@torch.inference_mode()
def _worker(rank, barrier, channels, stopped):
    torch.cuda.set_device(rank)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    device = torch.device("cuda", rank)
    shape = (2, 1, 2, 256, 16, 128)
    size = 2 * prod(shape)
    f_rank = len(channels) + 1
    if rank == 0:
        pools = [IPCBuffer(size, kv_q.get()) for kv_q, _, _ in channels]
    elif rank == f_rank:
        inputs = [IPCBuffer(INPUT_BYTES) for _ in channels]
        for buf, (_, in_q, _) in zip(inputs, channels):
            in_q.put(buf.handle)
        outputs = [IPCBuffer(OUTPUT_BYTES, out_q.get()) for _, _, out_q in channels]
        service = FService(_one_layer(device), inputs, outputs, merge=True)
    else:
        peer = rank - 1
        kv_q, in_q, out_q = channels[peer]
        kv, output = IPCBuffer(size), IPCBuffer(OUTPUT_BYTES)
        kv_q.put(kv.handle)
        out_q.put(output.handle)
        remote = IPCBuffer(INPUT_BYTES, in_q.get())
        client = AClient(remote, output)
        ref = _one_layer(device)

    barrier.wait()
    if rank == 0:
        from nanopaf.layers.store_kvcache import store_kvcache
        for a, pool in enumerate(pools):
            cache = pool.kv_view(shape)
            _check_remote_chunk(cache)
            # Clear with the same remote store used by P, before the existing
            # sparse-write test checks that unused slots stay untouched.
            zeros = torch.zeros(512, 16, 128, device=device, dtype=torch.bfloat16)
            store_kvcache(zeros, zeros, cache[0, 0], cache[1, 0], torch.arange(512, device=device))
            slots, keys = _kv_data(a, device)
            store_kvcache(keys, -keys, cache[0, 0], cache[1, 0], slots)
            del cache
        torch.cuda.synchronize()
    barrier.wait()
    if rank == 0:
        for pool in pools:
            pool.close()
    elif rank == f_rank:
        service.launch()
        service.join()
        for buf in outputs:
            buf.close()
    else:
        cache = kv.kv_view(shape)
        slots, keys = _kv_data(peer, device)
        assert torch.equal(cache[0, 0].flatten(0, 1)[slots], keys)
        assert torch.equal(cache[1, 0].flatten(0, 1)[slots], -keys)
        assert not cache[:, 0, peer, len(slots) - 256:].count_nonzero().item()
        del cache
        torch.cuda.manual_seed(2026 + peer)
        client.control(PROBE)
        if peer:
            client.control(PROBE)  # offset the two clients' slot/generation counters
        _check_pair(client, ref, device, (17, 48) if peer else (48, 1), 23)
        if peer:
            assert stopped.wait(timeout=120), "A0 did not receive its STOP acknowledgement"
        _check_pair(client, ref, device, (1, 128) if peer else (128, 17), peer)
        if rank == f_rank - 1:
            calls, pairs, rows, batches = client.control(STATS)
            assert calls == 4 * len(channels) and rows == 194 * len(channels)
            assert calls == pairs + batches
        client.control(STOP)
        if not peer:
            stopped.set()
        remote.close()

    torch.cuda.synchronize()
    barrier.wait()
    if rank == f_rank:
        for buf in inputs:
            buf.close()
    elif rank != 0:
        kv.close()
        output.close()


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_NVLINK_TEST") not in ("1", "3", "4"), reason="opt-in NVLink test")
def test_remote_kv_and_moe():
    world = 3 if os.getenv("NANOPAF_NVLINK_TEST") == "3" else 4
    check_nvlink(tuple(range(world)))
    ctx = mp.get_context("spawn")
    channels = [(ctx.Queue(), ctx.Queue(), ctx.Queue()) for _ in range(world - 2)]
    args = (ctx.Barrier(world, timeout=150), channels, ctx.Event())
    children = [ctx.Process(target=_worker, args=(rank, *args)) for rank in range(world)]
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
