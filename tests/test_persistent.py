"""Opt in with NANOPAF_GPU_TEST=1. Needs one SM80+ GPU and the native library.

Run A and F on independent streams using local device pointers. This isolates
the protocol, scheduler and arithmetic from IPC and NVLink topology.
"""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

import pytest
import torch

from nanopaf.config import ModelConfig
from nanopaf.models import QwenMoE


def _routes():
    yield [[3, 17, 29, 51]]
    # 48 tokens. All experts active, E3 gets 12 rows and E51 gets 18.
    counts = {3: 12, 7: 5, 17: 8, 29: 2, 51: 18}
    others = [e for e in range(60) if e not in counts]
    counts.update({e: 3 if i < 37 else 2 for i, e in enumerate(others)})
    flat = [e for e in range(60) for _ in range(counts[e])]
    yield [flat[i::48] for i in range(48)]
    # Hit the 96-group limit. 28 experts each need two M tiles, 32 need
    # one tile, and the shared expert needs eight tiles.
    flat = list(range(60)) + list(range(28)) * 16 + list(range(4))
    yield [flat[i:i + 4] for i in range(0, 512, 4)]
    # Hot experts only. Reuse a previously full slot with many empty groups.
    yield [[59, 31, 7, 0]] * 17


@torch.inference_mode()
def _run(num_clients):
    from nanopaf.communication.native import INPUT_BYTES, OUTPUT_BYTES, WORKSPACE_BYTES, library

    lib = library()
    torch.cuda.set_device(0)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = torch.bfloat16
    model = QwenMoE(replace(ModelConfig(), num_hidden_layers=1), "F", "cuda", dtype)
    model.init_random(271)
    ptrs = [t.data_ptr() for t in model.expert_weights(0)]
    table = torch.tensor([ptrs] * 24, device="cuda", dtype=torch.int64)
    clients = range(num_clients)
    packets = [torch.zeros(INPUT_BYTES, device="cuda", dtype=torch.uint8) for _ in clients]
    outputs = [torch.zeros(OUTPUT_BYTES, device="cuda", dtype=torch.uint8) for _ in clients]
    workspace = torch.zeros(WORKSPACE_BYTES, device="cuda", dtype=torch.uint8)
    counters = torch.zeros(4, device="cuda", dtype=torch.int64)
    service = torch.cuda.Stream()
    streams = [torch.cuda.Stream() for _ in clients]
    cases = {}
    # Warm up Torch/cuBLAS before launching a persistent service. The clients
    # have different payloads and row counts even for the same slot/generation.
    for a in clients:
        for i, rows in enumerate(_routes()):
            ids = torch.tensor(rows, device="cuda", dtype=torch.int32)
            x = torch.randn((len(rows), 2048), device="cuda", dtype=dtype)
            residual = torch.randn_like(x) * 0.05
            probs = torch.tensor([0.25, 0.16, 0.09, 0.05], device="cuda", dtype=dtype)
            probs = probs.repeat(len(rows), 1)  # deliberately not renormalized
            expected = residual + model.experts(0, x, ids, probs)
            cases[a, (i + 2 * a) % 4] = x, ids, probs, residual, torch.empty_like(x), expected
    torch.cuda.synchronize()

    def control(a, op, generation, slot=0):
        stream = streams[a].cuda_stream
        echo = 2**40 + 100 * a + 10 * slot + op
        lib.paf_submit(packets[a].data_ptr(), slot, generation, echo, op, 0, 0,
                       None, None, None, stream)
        lib.paf_finish(outputs[a].data_ptr(), slot, generation, echo, 0, None, None, stream)

    # PROBE advances slot 0 on both clients and slot 1 on A1 only.
    first_generation = ((3, 1), (3, 2))

    def submit_pair(a, batch):
        for slot in (0, 1):
            i = 2 * batch + slot
            x, ids, probs, *_ = cases[a, i]
            generation = first_generation[a][slot] + batch
            lib.paf_submit(packets[a].data_ptr(), slot, generation, 100 * (a + 1) + i,
                           2, (0, 23, 12, 7)[i], x.size(0), x.data_ptr(),
                           ids.data_ptr(), probs.data_ptr(), streams[a].cuda_stream)

    def finish_pair(a, batch):
        for slot in (1, 0):
            _, _, _, residual, dst, _ = cases[a, 2 * batch + slot]
            generation = first_generation[a][slot] + batch
            lib.paf_finish(outputs[a].data_ptr(), slot, generation, 0,
                           dst.size(0), residual.data_ptr(), dst.data_ptr(), streams[a].cuda_stream)

    # Force a 48 + 48 merge by publishing before launching the grid. Later
    # pairs may race naturally. Both destinations must receive their own rows.
    merged = []
    for a in clients:
        x, ids, probs, residual, _, expected = cases[a, (1 + 2 * a) % 4]
        dst = torch.empty_like(x)
        merged.append((dst, expected))
        lib.paf_submit(packets[a].data_ptr(), 0, 1, a + 1, 2, 7, 48, x.data_ptr(),
                       ids.data_ptr(), probs.data_ptr(), streams[a].cuda_stream)
    torch.cuda.synchronize()
    lib.paf_launch(table.data_ptr(), packets[0].data_ptr(), outputs[0].data_ptr(),
                   packets[1].data_ptr() if num_clients == 2 else None,
                   outputs[1].data_ptr() if num_clients == 2 else None,
                   workspace.data_ptr(), service.cuda_stream, int(num_clients == 2), counters.data_ptr())
    for a in clients:
        residual = cases[a, (1 + 2 * a) % 4][3]
        lib.paf_finish(outputs[a].data_ptr(), 0, 1, 0, 48, residual.data_ptr(),
                       merged[a][0].data_ptr(), streams[a].cuda_stream)
        control(a, 1, 2)
        if a:
            control(a, 1, 1, slot=1)
    # Queue all four calls before consuming either client's results.
    for a in clients:
        submit_pair(a, 0)
    for a in clients:
        finish_pair(a, 0)
    for a in clients:
        submit_pair(a, 1)
        finish_pair(a, 1)
        control(a, 3, 5)
        streams[a].synchronize()
        if a + 1 < num_clients:
            assert not service.query(), "A0 STOP terminated the service while A1 was active"
    torch.cuda.synchronize()
    calls, pairs, rows, batches = counters.tolist()
    assert calls == 5 * num_clients and rows == (48 + 1 + 48 + 128 + 17) * num_clients
    assert pairs >= num_clients - 1 and calls == batches + pairs
    for actual, ref in merged:
        torch.testing.assert_close(actual.float(), ref.float(), rtol=0.03, atol=0.02)
    for *_, dst, expected in cases.values():
        actual, ref = dst.float(), expected.float()
        torch.testing.assert_close(actual, ref, rtol=0.03, atol=0.02)
        row_error = (actual - ref).norm(dim=1) / ref.norm(dim=1)
        assert row_error.max().item() < 0.015


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_GPU_TEST") != "1", reason="opt-in single-GPU MoE check")
@pytest.mark.parametrize("num_clients", [1, 2])
def test_persistent_single_gpu(num_clients):
    # A stuck poll or grid barrier must not hang the test runner.
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_MODULE_LOADING="EAGER", CUDA_LAUNCH_BLOCKING="0",
               NANOPAF_LOOPBACK="1")
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(num_clients)],
                   env=env, cwd=root, timeout=120, check=True)


if __name__ == "__main__":
    _run(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
