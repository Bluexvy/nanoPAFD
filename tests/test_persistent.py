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
def _run():
    from nanopaf.communication.native import library

    lib = library()
    torch.cuda.set_device(0)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = torch.bfloat16
    model = QwenMoE(replace(ModelConfig(), num_hidden_layers=1), "F", "cuda", dtype)
    model.init_random(271)
    ptrs = [t.data_ptr() for t in model.expert_weights(0)]
    table = torch.tensor([ptrs] * 24, device="cuda", dtype=torch.int64)
    # Sizes from protocol.cuh. Keep all allocations alive until STOP.
    packet = torch.zeros(1_055_104, device="cuda", dtype=torch.uint8)
    output = torch.zeros(1_048_704, device="cuda", dtype=torch.uint8)
    workspace = torch.zeros(5384 * 1024, device="cuda", dtype=torch.uint8)
    service, client = torch.cuda.Stream(), torch.cuda.Stream()
    stream = client.cuda_stream
    cases = []
    # Warm up Torch/cuBLAS and compute every reference *before* launching a
    # service that could block synchronizing allocations or lazy kernel loads.
    for rows in _routes():
        ids = torch.tensor(rows, device="cuda", dtype=torch.int32)
        x = torch.randn((len(rows), 2048), device="cuda", dtype=dtype)
        residual = torch.randn_like(x) * 0.05
        probs = torch.tensor([0.25, 0.16, 0.09, 0.05], device="cuda", dtype=dtype)
        probs = probs.repeat(len(rows), 1)  # deliberately not renormalized
        expected = residual + model.experts(0, x, ids, probs)
        cases.append((x, ids, probs, residual, torch.empty_like(x), expected))
    torch.cuda.synchronize()

    def control(op, generation):
        echo = 2**40 + op
        lib.paf_submit(packet.data_ptr(), 0, generation, echo, op, 0, 0,
                       None, None, None, stream)
        lib.paf_finish(output.data_ptr(), 0, generation, echo, 0, None, None, stream)

    lib.paf_launch(table.data_ptr(), packet.data_ptr(), output.data_ptr(),
                   workspace.data_ptr(), service.cuda_stream)
    control(1, 1)  # PROBE
    for batch in range(2):
        # Submit both slots before waiting for either result. PROBE advanced
        # only slot zero, so each slot follows an independent generation.
        for slot in (0, 1):
            i = 2 * batch + slot
            x, ids, probs, *_ = cases[i]
            lib.paf_submit(packet.data_ptr(), slot, batch + 2 - slot, 100 + i,
                           2, (0, 23, 12, 7)[i], x.size(0), x.data_ptr(),
                           ids.data_ptr(), probs.data_ptr(), stream)
        for slot in (1, 0):
            _, _, _, residual, dst, _ = cases[2 * batch + slot]
            lib.paf_finish(output.data_ptr(), slot, batch + 2 - slot, 0,
                           dst.size(0), residual.data_ptr(), dst.data_ptr(), stream)
    control(3, 4)  # STOP must acknowledge and return uniformly from the grid.
    torch.cuda.synchronize()
    for *_, dst, expected in cases:
        actual, ref = dst.float(), expected.float()
        torch.testing.assert_close(actual, ref, rtol=0.03, atol=0.02)
        row_error = (actual - ref).norm(dim=1) / ref.norm(dim=1)
        assert row_error.max().item() < 0.015


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_GPU_TEST") != "1", reason="opt-in single-GPU MoE check")
def test_persistent_single_gpu():
    # A stuck poll or grid barrier must not hang the test runner.
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_MODULE_LOADING="EAGER", CUDA_LAUNCH_BLOCKING="0",
               NANOPAF_LOOPBACK="1")
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())],
                   env=env, cwd=root, timeout=120, check=True)


if __name__ == "__main__":
    _run()
