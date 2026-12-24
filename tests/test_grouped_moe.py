"""Run with TRITON_INTERPRET=1 on CPU or NANOPAF_GPU_TEST=1 on one CUDA GPU."""

from dataclasses import replace
import os

import pytest
import torch

from nanopaf import ModelConfig
from nanopaf.models import QwenMoE


def _routes(rows, experts, device, dtype):
    probs, ids = torch.randn(rows, experts, device=device).softmax(-1).topk(4)
    # Empty experts and hot experts crossing several M tiles. Leave a tail
    # with a different route and keep the original non-normalized weights.
    ids[:rows // 2] = ids[0].clone()
    return ids.int(), probs.to(dtype)


def _compare(actual, expected, tolerance):
    error = (actual.float() - expected.float()).norm(dim=1)
    scale = expected.float().norm(dim=1)
    assert (error / scale.clamp_min(1e-8)).max().item() < tolerance


@pytest.mark.skipif(os.getenv("TRITON_INTERPRET") != "1", reason="opt-in Triton interpreter")
def test_grouped_interpreter():
    # Triton 3.8's NumPy interpreter uses uint16 storage for BF16 dot inputs.
    # Test FP16 here and exercise actual BF16 tensor cores on CUDA below.
    torch.manual_seed(111)
    tiny = ModelConfig.tiny()
    wide = replace(tiny, hidden_size=64, moe_intermediate_size=64, num_experts=60)
    for config, rows in ((tiny, 1), (tiny, 17), (wide, 48), (wide, 128)):
        model = QwenMoE(config, "P", "cpu", torch.float16)
        model.init_random(127)
        x = torch.randn(rows, config.hidden_size, dtype=torch.float16)
        ids, probs = _routes(rows, config.num_experts, x.device, x.dtype)
        args = 0, x, ids, probs
        _compare(model.grouped_experts(*args), model.experts(*args), 0.002)


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_GPU_TEST") != "1" or os.getenv("TRITON_INTERPRET") == "1",
                    reason="opt-in CUDA prefill MoE check")
@torch.inference_mode()
def test_grouped_cuda_graph():
    # Capture fails on any host synchronization inside the grouped path.
    config = replace(ModelConfig(), num_hidden_layers=1)
    model = QwenMoE(config, "P", "cuda", torch.bfloat16)
    model.init_random(127)
    x = torch.randn(128, config.hidden_size, device=model.device, dtype=model.dtype)
    ids, probs = _routes(len(x), config.num_experts, x.device, x.dtype)
    args = 0, x, ids, probs
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = model.grouped_experts(*args)
        _compare(actual, model.experts(*args), 0.02)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = model.grouped_experts(*args)
    # Replay with fewer occupied experts. A stale or host-built route plan
    # would either miss these assignments or execute the old ones.
    ids[:] = (ids[0].clone() + 1) % config.num_experts
    graph.replay()
    _compare(captured, model.experts(*args), 0.02)
