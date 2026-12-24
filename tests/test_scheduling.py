"""Ordering, pool pressure and scheduling invariants without timing assumptions."""
from dataclasses import replace
from queue import Queue

import pytest

from nanopaf import ModelConfig, SamplingParams
from nanopaf.config import Runtime
from nanopaf.engine.scheduler import Admission, Sequence
from nanopaf.workers import prefill_worker
from nanopaf.workers.attention_worker import decode_candidates
from nanopaf.workers.bootstrap import Bus


def runtime(**options):
    rt = Runtime(ModelConfig.tiny(), None, "cpu", (0, 1, 2), 4, 42, 2, "torch")
    return replace(rt, **options)


@pytest.mark.parametrize("kwargs", [{"chunk_size": -1}, {"chunk_size": True}, {"chunk_size": 1.5},
                                    {"continuous": "false"}, {"prefix_cache": 1}])
def test_invalid_runtime_options(kwargs):
    with pytest.raises(ValueError):
        runtime(**kwargs)


@pytest.mark.parametrize("ack_first", [True, False])
def test_publish_and_reservation_ack_gate_consumers_once(ack_first):
    prefix = [1] * 512
    params = SamplingParams(max_tokens=3)
    plan = Admission([prefix + [2]], runtime(), params)
    assert plan.reserve() == {"A0": [0]}
    assert plan.reserved("A0", [0]) == [0]
    plan.add(1, prefix + [3], params)
    plan.add(2, prefix + [4], params)
    assert plan.reserve() == {"A0": [1]}  # 6 logical pages in just 4 physical pages
    assert plan.used == {"A0": 4}
    pool = plan.pools["A0"]
    assert pool.allocations[0][:2] == pool.allocations[1][:2]
    assert pool.allocations[0][2] != pool.allocations[1][2]
    assert pool.cached_tokens[1] == 512
    if ack_first:
        assert plan.reserved("A0", [1]) == []
        assert plan.publish("A0", 0) == [1]
    else:
        assert plan.publish("A0", 0) == []
        assert plan.reserved("A0", [1]) == [1]
    with pytest.raises(RuntimeError, match="duplicate"):
        plan.reserved("A0", [1])
    plan.release("A0", [0])
    assert plan.used == {"A0": 3}
    assert plan.reserve() == {"A0": [2]}
    assert plan.reserved("A0", [2]) == [2]
    assert pool.cached_tokens[2] == 512
    for key in [2, 1]:
        assert plan.publish("A0", key) == []
        plan.release("A0", [key])
    assert not plan and not plan.waiters and pool.used == 0


def test_cold_chain_waits_for_both_prefix_producers():
    a = [5] * 256
    b = a + [6] * 256
    plan = Admission([a + [1], b + [2], b + [3]], runtime(pages=5), SamplingParams())
    assert plan.reserve() == {"A0": [0, 1, 2]}
    assert plan.reserved("A0", [0, 1, 2]) == [0]
    assert plan.publish("A0", 0) == [1]
    assert plan.publish("A0", 1) == [2]
    assert plan.publish("A0", 2) == []
    plan.release("A0", [2, 0, 1])
    assert not plan and plan.used == {"A0": 0}


def test_prefill_yields_to_short_prompt_and_samples_only_at_end(monkeypatch):
    cfg = runtime(chunk_size=3)
    bus = Bus(Queue(), {name: Queue() for name in cfg.roles})
    inbox = bus.inbox("P")
    long = prefill_worker.Prompt(0, list(range(7)), [1, 2], 0, start=256)
    short = prefill_worker.Prompt(1, [9], [3], 0)
    inbox.put(("PREFILL", "A0", [long, short]))
    calls = []

    def trace(model, cache, batch, runtime):
        calls.append([(w.tokens[w.cursor:w.cursor + n], w.start + w.cursor) for w, n in batch])
        return [10 + w.key if w.cursor + n == len(w.tokens) else None for w, n in batch]

    inbox.put(("STOP",))
    monkeypatch.setattr(prefill_worker, "prefill_batch", trace)
    prefill_worker.run_prefill(bus, None, {"A0": None}, cfg)
    assert calls == [[([0, 1, 2], 256), ([9], 0)], [([3, 4, 5], 259)], [([6], 262)]]
    assert list(bus.engine.queue) == [
        ("PREFILLED", "A0", [(0, 3, False, None), (1, 1, True, 11)]),
        ("PREFILLED", "A0", [(0, 3, False, None)]),
        ("PREFILLED", "A0", [(0, 1, True, 10)]),
    ]
    assert bus.inbox("A0").empty()


def test_terminal_seeds_flush_waiting_starters():
    cfg = runtime(min_decode_rows=2)
    seqs = {0: Sequence(0, 1, [0], token=8, ready=True, generated=1),
            1: Sequence(1, 1, [1], token=9, ready=True, generated=1, params=SamplingParams(1)),
            2: Sequence(2, 1, [2])}
    assert decode_candidates(seqs, cfg) == [seqs[0], seqs[1]]
