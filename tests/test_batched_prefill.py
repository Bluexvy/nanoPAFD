"""Packed P scheduling, model equivalence and finalization rules."""
from dataclasses import replace
import importlib.util
from queue import Queue
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from nanopaf import ModelConfig
from nanopaf.config import Runtime
from nanopaf.models import QwenMoE
from nanopaf.workers import prefill_worker
from nanopaf.workers.batched_prefill import PackedAttention, prefill_batch
from nanopaf.workers.bootstrap import Bus
from nanopaf.workers.forward import prefill
from nanopaf.workers.prefill_worker import Prompt


def _runtime(**kwargs):
    return replace(Runtime(ModelConfig.tiny(), None, "cpu", (0, 1, 2), 7, 1, 4, "torch"), **kwargs)


def _bus():
    return Bus(Queue(), {"P": Queue()})


@pytest.mark.parametrize("chunk,cap", [(0, 5), (1, 2), (3, 5), (10, 4)])
def test_turn_budget_rotation_and_exhaustion(monkeypatch, chunk, cap):
    runtime = _runtime(chunk_size=chunk, max_num_batched_tokens=cap, max_num_seqs=2)
    bus = _bus()
    prompts = [Prompt(i, [i] * n, [i], 0) for i, n in enumerate((9, 2, 7, 1))]
    bus.inbox("P").put(("PREFILL", "A0", prompts))
    bus.inbox("P").put(("STOP",))

    def echo(model, cache, batch, runtime):
        return [w.key if w.cursor + n == len(w.tokens) else None for w, n in batch]

    monkeypatch.setattr(prefill_worker, "prefill_batch", echo)
    prefill_worker.run_prefill(bus, None, {"A0": None}, runtime)
    totals = [0] * len(prompts)
    finished = []
    for cmd, peer, rows in bus.engine.queue:
        assert (cmd, peer) == ("PREFILLED", "A0")
        assert 1 <= len(rows) <= 2 and len({key for key, *_ in rows}) == len(rows)
        assert sum(n for _, n, *_ in rows) <= cap
        for key, count, final, token in rows:
            assert 0 < count <= (chunk or cap) and key not in finished
            totals[key] += count
            assert final == (totals[key] == len(prompts[key].tokens))
            assert token == (key if final else None)
            if final:
                finished.append(key)
    assert totals == [9, 2, 7, 1] and sorted(finished) == list(range(4))
    assert finished.index(3) < finished.index(0)  # queued short row passes the longest
    if chunk == 3:
        assert list(bus.engine.queue)[0][-1] == [(0, 3, False, None), (1, 2, True, 1)]


def test_cancellation_fences_only_started_rows_and_handles_late_commands(monkeypatch):
    runtime = SimpleNamespace(backend="nvlink", chunk_size=3, max_num_batched_tokens=7, max_num_seqs=3)
    bus = _bus()
    inbox = bus.inbox("P")
    prompts = [Prompt(i, [i] * n, [i], 0) for i, n in enumerate((4, 5, 2, 4))]
    inbox.put(("PREFILL", "A0", prompts))
    inbox.put(("CANCEL", "A0", 0))  # not started
    fences = []

    def echo(model, cache, batch, runtime):
        if not fences:
            assert [w.key for w, _ in batch] == [1, 2, 3]
            inbox.put(("CANCEL", "A0", 1))  # partial
            inbox.put(("CANCEL", "A0", 2))  # last chunk already submitted
            inbox.put(("STOP",))
        return [w.key if w.cursor + n == len(w.tokens) else None for w, n in batch]

    def fence():
        assert list(bus.engine.queue)[-1][0] == "PREFILLED"
        fences.append(True)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(synchronize=fence))
    monkeypatch.setattr(prefill_worker, "prefill_batch", echo)
    prefill_worker.run_prefill(bus, SimpleNamespace(device=0), {"A0": None}, runtime)
    assert fences == [True]
    assert list(bus.engine.queue) == [
        ("CANCELLED", "A0", 0),
        ("PREFILLED", "A0", [(1, 3, False, None), (2, 2, True, 2), (3, 2, False, None)]),
        ("CANCELLED", "A0", 1),
        ("PREFILLED", "A0", [(3, 2, True, 3)]),
    ]


@torch.inference_mode()
def test_mixed_packed_prefill_matches_independent_forwards(monkeypatch):
    rt = _runtime()
    model = QwenMoE(rt.model, "P", "cpu", torch.float32)
    model.init_random(127)
    gen = torch.Generator().manual_seed(129)
    a, b, c, d = [torch.randint(128, (n,), generator=gen).tolist() for n in (270, 257, 26, 513)]
    b[:256] = a[:256]
    blocks = [[3, 6], [3, 4], [2], [5, 0, 1]]
    reference = torch.full(rt.model.cache_shape(7), 37.)
    expected = [prefill(model, reference, seq, ids, rt, 0) for seq, ids in zip((a, b, c, d), blocks)]

    cache = torch.full_like(reference, 37.)
    cache[:, :, 3] = reference[:, :, 3]  # A and B share a full page
    cache[:, :, 5, :245] = reference[:, :, 5, :245]
    work = [Prompt(0, a[256:], blocks[0], 0, start=256),
            Prompt(1, b[256:], blocks[1], 0.8, start=256, recompute=True),
            Prompt(2, c, blocks[2], 0),
            Prompt(3, d, blocks[3], 1., cursor=245, recompute=True)]
    layers, heads = [], []
    experts, logits = model.experts, model.logits

    def record_experts(layer, hidden, *args):
        layers.append((layer, len(hidden)))
        return experts(layer, hidden, *args)

    def record_head(hidden):
        heads.append(len(hidden))
        return logits(hidden)

    monkeypatch.setattr(model, "experts", record_experts)
    monkeypatch.setattr(model, "logits", record_head)
    rng = torch.random.get_rng_state()
    batch = list(zip(work, (14, 1, 26, 20)))
    assert prefill_batch(model, cache, batch, rt) == [expected[0], None, expected[2], None]
    assert layers == [(0, 61), (1, 61)] and heads == [2]
    assert (cache[:, :, 0, 9:] == 37).all()
    work[3].cursor += 20
    assert prefill_batch(model, cache, [(work[3], 248)], rt) == [None]
    assert layers[-1] == (0, 248) and heads == [2]
    assert torch.equal(rng, torch.random.get_rng_state())
    torch.testing.assert_close(cache, reference)


@pytest.mark.parametrize("tables", [[[0], [0]], [[0], [8]], [[0], []]])
def test_invalid_or_overlapping_pages(tables):
    cache = torch.empty(ModelConfig.tiny().cache_shape(2))
    with pytest.raises(ValueError):
        PackedAttention(cache, [1, 1], [0, 0], tables, "torch")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available() or not torch.cuda.is_bf16_supported()
                    or not importlib.util.find_spec("flash_attn") or not importlib.util.find_spec("triton"),
                    reason="needs BF16 CUDA, FlashAttention-2 and Triton")
def test_flash_packed_prefill():
    # The first forward has no prefix. The second mixes page crossings, a
    # one-token continuation, and a new cold request in one varlen call.
    device = torch.device("cuda")
    gen = torch.Generator().manual_seed(29)
    tables = [[4, 2], [1], [0, 3]]
    inputs = [torch.randn(n, 8, 64, generator=gen).bfloat16() for n in (275, 91, 262)]
    cache = torch.full((2, 1, 5, 256, 2, 64), 37., device=device, dtype=torch.bfloat16)
    for starts, lengths in (([0, 0], [247, 90]), ([247, 90, 0], [28, 1, 262])):
        attn = PackedAttention(cache, lengths, starts, tables[:len(starts)], "flash")
        x = torch.cat([inputs[i][s:s + n] for i, (s, n) in enumerate(zip(starts, lengths))])
        output = attn(0, *x.to(device).split((4, 2, 2), dim=1))
        for i, (row, start) in enumerate(zip(output.split(lengths), starts)):
            end = start + len(row)
            q, k, v = inputs[i][:end].float().split((4, 2, 2), dim=1)
            expected = F.scaled_dot_product_attention(
                q.transpose(0, 1),
                k.repeat_interleave(2, dim=1).transpose(0, 1),
                v.repeat_interleave(2, dim=1).transpose(0, 1),
                is_causal=True,
            ).transpose(0, 1)
            torch.testing.assert_close(row.float().cpu(), expected[start:], rtol=0.02, atol=0.02)
            logical = cache[:, 0, tables[i]].flatten(1, 2)[:, :end]
            assert torch.equal(logical.cpu(), torch.stack((k, v)).bfloat16())
