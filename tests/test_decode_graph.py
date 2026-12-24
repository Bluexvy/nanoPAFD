"""Decode shape reuse, metadata replacement and CUDA graph ticket sequencing."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from nanopaf.communication.af import AClient, FService, GraphClient, PROBE, STOP
from nanopaf.communication.native import INPUT_BYTES, OUTPUT_BYTES, library, require_graph_support
from nanopaf.config import ModelConfig
from nanopaf.engine.scheduler import Sequence
from nanopaf.models import QwenMoE
from nanopaf.workers import forward


def test_graph_rebases_tickets_after_intervening_controls():
    start = 2**34 + 1
    owner = SimpleNamespace(call=start, generation=[(start + 1) // 2, start // 2],
                            _check_stream=lambda: None, pending=[None, None])
    capture = GraphClient.__new__(GraphClient)
    capture.owner = owner
    capture.pending = [None, None]
    capture.call = 48
    capture.base = torch.empty((), dtype=torch.int64)
    seen = []
    graph = SimpleNamespace(replay=lambda: seen.append(capture.base.item()))
    capture.replay(graph)
    # STATS flips slot parity without changing the shape.
    owner.call += 1
    owner.generation[1] += 1
    capture.replay(graph)
    capture.call = 24
    capture.replay(graph)
    assert seen == [start, start + 49, start + 97]
    assert owner.call == start + 121
    assert owner.generation == [(start + 121) // 2] * 2
    for pending in (capture.pending, owner.pending):
        pending[0] = object()
        with pytest.raises(RuntimeError, match="slot"):
            capture.replay(graph)
        pending[0] = None
    with pytest.raises(RuntimeError, match="control"):
        capture.control(STOP)


def test_graph_metadata_replaced_on_membership_and_page_change():
    g = forward.DecodeGraph.__new__(forward.DecodeGraph)
    g.width = 3
    g.inputs = torch.empty((2, 5), dtype=torch.int32)
    g.staging = torch.empty_like(g.inputs)
    g.logits = object()
    g.graph = object()
    launches = []
    g.client = SimpleNamespace(replay=lambda graph: launches.append(g.inputs.tolist()))
    assert g.replay([Sequence(0, 255, [7], token=4), Sequence(1, 40, [1], token=2)]) is g.logits
    g.replay([Sequence(0, 256, [7, 3], token=8), Sequence(2, 12, [6], token=9)])
    assert launches == [[[4, 256, 7, 0, 0], [2, 41, 1, 0, 0]],
                        [[8, 257, 7, 3, 0], [9, 13, 6, 0, 0]]]


def test_dynamic_pages_and_recompute_invalidate_eager_state():
    model = QwenMoE(ModelConfig.tiny(), "A", "cpu", torch.float32)
    model.init_random()
    runtime = SimpleNamespace(microbatch=2, attention="torch")
    cache = torch.empty(model.config.cache_shape(4))
    state = forward.DecodeState()
    seq = Sequence(0, 255, [2], token=3)
    initial = state.prepare(model, cache, [seq], runtime)[0]
    seq.length += 1
    seq.blocks.append(1)
    grown = state.prepare(model, cache, [seq], runtime)[0]
    assert grown is not initial and grown.attention.table.tolist() == [[2, 1]]
    seq.blocks[1] = 0
    seq.length += 1
    moved = state.prepare(model, cache, [seq], runtime)[0]
    assert moved is not grown and moved.attention.table.tolist() == [[2, 0]]
    seq.length = 256
    resumed = state.prepare(model, cache, [seq], runtime)[0]
    assert resumed is not moved and resumed.positions.tolist() == [256]


def test_warmup_counts_once_and_graph_cache_is_bounded(monkeypatch):
    cfg = ModelConfig.tiny()
    runtime = SimpleNamespace(microbatch=3, attention="torch", cuda_graph=True)
    model = QwenMoE(cfg, "A", "cpu", torch.float32)
    model.init_random()
    cache = torch.empty(cfg.cache_shape(6))
    state = forward.DecodeState()
    seqs = [Sequence(i, 1, [i], token=i) for i in range(6)]
    eager, captures, replays = [], [], []

    def eager_logits(model, batches, runtime, client):
        rows = sum(b.hidden.size(0) for b in batches)
        eager.append(rows)
        return torch.ones(rows, 5)

    class Recorded:
        def __init__(self, model, cache, rows, runtime, client):
            captures.append(rows)

        def replay(self, seqs):
            replays.append(len(seqs))
            return torch.ones(len(seqs), 5)

    monkeypatch.setattr(forward, "_decode_logits", eager_logits)
    monkeypatch.setattr(forward, "DecodeGraph", Recorded)
    for n in (1, 1, 2, 2, 3, 3, 4, 4, 1, 5, 5, 2):
        assert forward.decode(model, cache, seqs[:n], runtime, None, [0.] * n, state) == [0] * n
    assert eager == [1, 2, 3, 4, 5]
    assert captures == [1, 2, 3, 4, 5, 2]
    assert replays == [1, 2, 3, 4, 1, 5, 2]
    assert state.graph_replays == len(replays)
    assert list(state.graphs) == [4, 1, 5, 2]


def test_graph_api_rejects_missing_base_if_built():
    if os.name != "posix" or not (Path(__file__).resolve().parents[1] / "build/libnanopaf.so").exists():
        pytest.skip("optional Linux library is not built")
    require_graph_support()
    lib = library()
    with pytest.raises(RuntimeError, match="graph_submit"):
        lib.paf_graph_submit(None, None, 1, 0, 1, None, None, None, None)
    with pytest.raises(RuntimeError, match="graph_finish"):
        lib.paf_graph_finish(None, None, 1, 1, None, None, None)


@torch.inference_mode()
def _loopback():
    torch.cuda.set_device(0)
    device, dtype = torch.device("cuda:0"), torch.bfloat16
    small = replace(ModelConfig(), num_hidden_layers=1, vocab_size=128,
                    max_position_embeddings=512, eos_token_id=None)
    # Repeat one layer's weights, preserving the full 24 layer ticket pattern.
    a = QwenMoE(small, "A", device, dtype)
    a.init_random(13)
    a.attention_layers *= 24
    f = QwenMoE(small, "F", device, dtype)
    for tensor in f.expert_weights(0):
        tensor.zero_()
    f.expert_layers *= 24
    f.config = a.config = replace(small, num_hidden_layers=24)
    cache = torch.zeros(a.config.cache_shape(4), dtype=dtype, device=device)
    reference = cache.clone()
    runtime = SimpleNamespace(microbatch=1, attention="flash", nvtx=False)
    packets = torch.zeros(INPUT_BYTES, dtype=torch.uint8, device=device)
    outputs = torch.zeros(OUTPUT_BYTES, dtype=torch.uint8, device=device)
    inbound = SimpleNamespace(ptr=packets.data_ptr(), device=device)
    outbound = SimpleNamespace(ptr=outputs.data_ptr(), device=device)
    service = FService(f, [inbound], [outbound])
    steps = [
        [Sequence(0, 255, [3], token=5), Sequence(1, 15, [0], token=17)],
        [Sequence(0, 256, [3, 1], token=7), Sequence(2, 0, [2], token=3)],
        [Sequence(0, 257, [3, 1], token=8), Sequence(2, 1, [2], token=11)],
    ]
    # Zero expert weights make each FFN an exact residual passthrough.
    passthrough = SimpleNamespace(submit=lambda *args: None, finish_add=lambda t, r: r)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        client = AClient(inbound, outbound)
        expected = []
        for seqs in steps:
            batches = [forward.make_batch(a, reference, [s], runtime.attention) for s in seqs]
            expected.append(forward._decode_logits(a, batches, runtime, passthrough))
        actual = [torch.empty_like(t) for t in expected]
        stream.synchronize()
        capture = forward.DecodeGraph(a, cache, 2, runtime, client)
        assert client.call == 0 and capture.client.call == 48
        # Launch only after capture and allocations, since a device-wide sync
        # would wait indefinitely for the local persistent grid.
        service.launch()
        for seqs, output in zip(steps, actual, strict=True):
            client.control(PROBE)  # Flip parity before reusing the exact graph.
            output.copy_(capture.replay(seqs))
            stream.synchronize()
        client.control(STOP)
        service.join()
    assert service.stats.tolist() == [144, 0, 144, 144]
    for observed, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(observed, ref, atol=0.02, rtol=0.02)
    torch.testing.assert_close(cache, reference, atol=0.02, rtol=0.02)


@pytest.mark.gpu
@pytest.mark.skipif(os.getenv("NANOPAF_GPU_TEST") != "1", reason="opt-in CUDA graph loopback")
def test_decode_graph_with_persistent_service():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, CUDA_MODULE_LOADING="EAGER", CUDA_LAUNCH_BLOCKING="0",
               NANOPAF_LOOPBACK="1")
    env["PYTHONPATH"] = os.pathsep.join((str(root), env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-B", str(Path(__file__).resolve())],
                   env=env, cwd=root, timeout=180, check=True)


if __name__ == "__main__":
    _loopback()
