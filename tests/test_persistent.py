"""Opt in with NANOPAF_GPU_TEST=1. Needs one SM80+ GPU and the native library.

Run A and F on independent streams using local device pointers. This isolates
the protocol, scheduler and arithmetic from IPC and NVLink topology.
On SM90, auto tests both forced backends against the same Torch reference.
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
    # Hit the WMMA 96-group limit. 28 experts need two groups each, 32
    # need one group each. The shared expert takes 8 WMMA or 3 Hopper groups.
    flat = list(range(60)) + list(range(28)) * 16 + list(range(4))
    yield [flat[i:i + 4] for i in range(0, 512, 4)]
    # Hot experts only. Reuse a previously full slot with many empty groups.
    yield [[59, 31, 7, 0]] * 17
    # Exercise exact n8/16/32, spills into the next WGMMA width and a
    # one-row tail after a full 48-row shared group. Hot routes split at 16.
    for n in (8, 9, 16, 31, 32, 33, 47, 49):
        yield [[0, 5, 13, 59]] * n


def _requests(client):
    routes = list(_routes())
    # Prequeue both slots. The 17 + 31 merge forces one shared 48-row
    # group on Hopper to gather across two disjoint input allocations.
    yield 7, routes[1]
    yield 0, [[11, 8, 44, 58]] * (17 if client == 0 else 31)
    if client:
        routes[:4] = routes[2:4] + routes[:2]
    for i, rows in enumerate(routes):
        yield (0, 23, 12, 7)[i % 4], rows


@torch.inference_mode()
def _run(num_clients):
    from nanopaf.communication.native import INPUT_BYTES, OUTPUT_BYTES, WORKSPACE_BYTES, f_kernel, library

    lib = library()
    torch.cuda.set_device(0)
    kernel = f_kernel(torch.cuda.get_device_capability(0))
    assert os.getenv("NANOPAF_F_KERNEL", "auto") in ("auto", kernel)
    torch.manual_seed(2026)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    dtype = torch.bfloat16
    # Distinct even/odd weights catch stale layer descriptors without
    # allocating a full checkpoint. Exercise the last table entry too.
    model = QwenMoE(replace(ModelConfig(), num_hidden_layers=2), "F", "cuda", dtype)
    model.init_random(271)
    ptrs = [[t.data_ptr() for t in model.expert_weights(i)] for i in range(2)]
    table = torch.tensor(ptrs * 12, device="cuda", dtype=torch.int64)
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
        for i, (layer, rows) in enumerate(_requests(a)):
            ids = torch.tensor(rows, device="cuda", dtype=torch.int32)
            x = torch.randn((len(rows), 2048), device="cuda", dtype=dtype)
            residual = torch.randn_like(x) * 0.05
            probs = torch.tensor([0.25, 0.16, 0.09, 0.05], device="cuda", dtype=dtype)
            probs = probs.repeat(len(rows), 1)  # deliberately not renormalized
            expected = residual + model.experts(layer % 2, x, ids, probs)
            cases[a, i] = layer, x, ids, probs, residual, torch.full_like(x, torch.nan), expected
    num_pairs = len(cases) // (2 * num_clients)
    assert len(cases) == 2 * num_pairs * num_clients
    torch.cuda.synchronize()

    generations = [[1, 1] for _ in clients]

    def control(a, op, slot=0):
        stream = streams[a].cuda_stream
        generation = generations[a][slot]
        echo = 2**40 + 100 * a + 10 * slot + op
        lib.paf_submit(packets[a].data_ptr(), slot, generation, echo, op, 0, 0,
                       None, None, None, stream)
        lib.paf_finish(outputs[a].data_ptr(), slot, generation, echo, 0, None, None, stream)
        generations[a][slot] += 1

    def submit_pair(a, batch):
        for slot in (0, 1):
            i = 2 * batch + slot
            layer, x, ids, probs, *_ = cases[a, i]
            generation = generations[a][slot]
            lib.paf_submit(packets[a].data_ptr(), slot, generation, 100 * (a + 1) + i,
                           2, layer, x.size(0), x.data_ptr(),
                           ids.data_ptr(), probs.data_ptr(), streams[a].cuda_stream)

    def finish_pair(a, batch):
        for slot in (1, 0):
            *_, residual, dst, _ = cases[a, 2 * batch + slot]
            generation = generations[a][slot]
            lib.paf_finish(outputs[a].data_ptr(), slot, generation, 0,
                           dst.size(0), residual.data_ptr(), dst.data_ptr(), streams[a].cuda_stream)
            generations[a][slot] += 1

    # Force the initial two merges. Later pairs may race naturally.
    for a in clients:
        submit_pair(a, 0)
    torch.cuda.synchronize()
    lib.paf_launch(table.data_ptr(), packets[0].data_ptr(), outputs[0].data_ptr(),
                   packets[1].data_ptr() if num_clients == 2 else None,
                   outputs[1].data_ptr() if num_clients == 2 else None,
                   workspace.data_ptr(), service.cuda_stream, int(num_clients == 2), counters.data_ptr())
    for a in clients:
        finish_pair(a, 0)
        control(a, 1)
        if a:
            control(a, 1, slot=1)
    # Queue all four calls before consuming either client's results.
    for batch in range(1, num_pairs):
        for a in clients:
            submit_pair(a, batch)
        for a in clients:
            finish_pair(a, batch)
    for a in clients:
        control(a, 3)
        streams[a].synchronize()
        if a + 1 < num_clients:
            assert not service.query(), "A0 STOP terminated the service while A1 was active"
    torch.cuda.synchronize()
    calls, pairs, rows, batches = counters.tolist()
    assert calls == len(cases) and rows == sum(case[1].size(0) for case in cases.values())
    assert pairs >= 2 * (num_clients - 1) and calls == batches + pairs
    for (a, i), (layer, *_, dst, expected) in cases.items():
        actual, ref = dst.float(), expected.float()
        case = f"A{a} call {i}, layer {layer}, {dst.size(0)} rows"
        torch.testing.assert_close(actual, ref, rtol=0.03, atol=0.02, msg=lambda s: f"{case}\n{s}")
        row_error = (actual - ref).norm(dim=1) / ref.norm(dim=1)
        assert row_error.max().item() < 0.015, case


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_GPU_TEST") != "1", reason="opt-in single-GPU MoE check")
@pytest.mark.parametrize("num_clients", [1, 2])
def test_persistent_single_gpu(num_clients):
    # A stuck poll or grid barrier must not hang the test runner.
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_MODULE_LOADING="EAGER", CUDA_LAUNCH_BLOCKING="0",
               NANOPAF_LOOPBACK="1")
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    selected = env.get("NANOPAF_F_KERNEL", "auto")
    kernels = (selected,)
    if selected == "auto" and torch.cuda.get_device_capability(0) == (9, 0):
        kernels = ("wmma", "hopper")
    for kernel in kernels:
        env["NANOPAF_F_KERNEL"] = kernel
        print(f"persistent loopback, kernel={kernel}, clients={num_clients}", flush=True)
        subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()), str(num_clients)],
                       env=env, cwd=root, timeout=120, check=True)


if __name__ == "__main__":
    _run(int(sys.argv[1]) if len(sys.argv) > 1 else 2)
