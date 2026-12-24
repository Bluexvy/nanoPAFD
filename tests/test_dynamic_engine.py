"""KV pressure, recovery and cancellation at real scheduler boundaries."""
from dataclasses import replace
from itertools import permutations

import pytest

from nanopaf import LLMEngine, ModelConfig, SamplingParams
from nanopaf.config import Runtime
from nanopaf.engine.scheduler import Admission, Cancellation


def runtime(**options):
    return replace(Runtime(ModelConfig.tiny(), None, "cpu", (0, 1, 2), 4, 42, 2, "torch"),
                   **options)


@pytest.mark.parametrize("options", [{"max_num_seqs": 0}, {"max_num_batched_tokens": -1},
                                     {"max_num_batched_tokens": True}, {"dynamic_kv": 1},
                                     {"cuda_graph": True}, {"cuda_graph": 0},
                                     {"max_num_seqs": 1, "min_decode_rows": 2}])
def test_invalid_scheduler_settings(options):
    with pytest.raises(ValueError):
        runtime(**options)


def test_reserve_prompt_only_and_limit_decode_rows():
    for dynamic in (True, False):
        plan = Admission([[1] * 128] * 5, runtime(pages=20, dynamic_kv=dynamic, max_num_seqs=3),
                         SamplingParams(max_tokens=700))
        assert plan.reserve() == {"A0": [0, 1, 2]}
        assert plan.used["A0"] == (3 if dynamic else 12)
    plan = Admission([[1]] * 5, runtime(max_num_batched_tokens=2), SamplingParams())
    assert plan.reserve() == {"A0": [0, 1]}


def test_withdraw_waiting_writer_keeps_unpublished_ancestor_pinned():
    prefix = [10] * 256
    longer = prefix + [20] * 256
    plan = Admission([prefix + [11], longer + [21]], runtime(), SamplingParams())
    assert plan.reserve() == {"A0": [0, 1]}
    assert plan.reserved("A0", [0, 1]) == [0]
    assert plan.cancel(1, {"A0": ()}) == Cancellation(retired=[1])
    pool = plan.pools["A0"]
    assert pool.used == 2 and pool.match(longer + [22]) == (1, 0)
    assert not plan.waiters and plan.cancel(0, {"A0": ()}) == Cancellation(stop_prefill=[("A0", 0)])
    # The new lookup misses immediately, but the old writer is still pinned.
    assert pool.used == 2 and pool.match(prefix + [12]) == (0, 0)
    plan.release("A0", [0])
    assert pool.used == 0


def test_cancel_prefix_chain_in_any_order_fences_only_the_running_writer():
    prefix = [1] * 256
    middle = prefix + [2] * 256
    deepest = middle + [3] * 256
    prompts = [prefix + [4], middle + [5], deepest + [6], deepest + [7]]
    for order in permutations(range(4)):
        plan = Admission(prompts, runtime(pages=7), SamplingParams())
        assert plan.reserve() == {"A0": [0, 1, 2, 3]}
        assert plan.reserved("A0", [0, 1, 2, 3]) == [0]
        retired, stops = [], []
        for key in order:
            effects = plan.cancel(key, {"A0": ()})
            assert effects is not None and plan.cancel(key, {"A0": ()}) is None
            retired.extend(effects.retired)
            stops.extend(effects.stop_prefill)
        assert sorted(retired) == [1, 2, 3] and stops == [("A0", 0)]
        assert not plan.waiters and plan.live["A0"][0].stage == "cancelling"
        pool = plan.pools["A0"]
        assert pool.used == 2 and pool.match(deepest + [8]) == (0, 0)
        # The same prefix may be admitted again before P acknowledges the stop.
        plan.add(4, prompts[0], SamplingParams())
        assert plan.reserve() == {"A0": [4]}
        assert set(pool.allocations[4]).isdisjoint(pool.allocations[0])
        plan.release("A0", [0])
        assert pool.used == 2 and pool.match(prompts[0]) == (1, 0)
        assert plan.cancel(4, {"A0": ()}) == Cancellation(retired=[4])
        assert not plan and pool.used == 0


def test_preempt_replay_and_abort_parked_request():
    params = SamplingParams(5)
    prompts = [[v] * 255 for v in (1, 2, 3)]
    with LLMEngine(backend="cpu", devices=(0, 1, 2), pages=3, prefix_cache=False,
                   max_num_batched_tokens=512, max_num_seqs=3, timeout=30) as engine:
        reference = [engine.generate([p], params)[0] for p in prompts]
        assert engine.last_stats["page_growths"] == 1
        assert engine.generate(prompts, params) == reference
        stats = engine.last_stats
        assert stats["preemptions"] == 1 and stats["recompute_tokens"] == 256
        assert stats["peak_pages"] == 3 and stats["max_prefill_batch_tokens"] == 512
        assert stats["total_rows"] == 3 * 4 * 2
        assert stats["prefill_tokens"] == 765

        keys = [engine.add_request(p, params) for p in prompts]
        result = {key: [] for key in keys}
        cancelled = None
        while not engine.is_finished():
            for key, token in engine.step():
                assert key != cancelled
                result[key].append(token)
            if not engine.is_finished() and engine._plan.parked["A0"]:
                cancelled = engine._plan.parked["A0"][0][0]
                assert engine.cancel_request(cancelled)
                assert not engine.cancel_request(cancelled)
        assert cancelled == keys[-1]
        assert [result[key] for key in keys] == [*reference[:2], reference[2][:2]]
        assert engine.last_stats["cancelled"] == 1
        assert engine.last_stats["recompute_tokens"] == 0


def test_online_cancel_pending_inflight_shared_and_partial():
    with LLMEngine(backend="cpu", devices=(0, 1, 2), pages=6, chunk_size=64,
                   max_num_batched_tokens=128, timeout=30) as engine:
        queued = engine.add_request([1])
        assert engine.cancel_request(queued)
        assert not engine.cancel_request(queued) and engine.is_finished()
        assert engine.last_stats["cancelled"] == 1 and engine.last_stats["prefill_batches"] == 0

        prefix = [7] * 256
        long = engine.add_request(prefix + [9] * 65, SamplingParams(4))
        short = engine.add_request([6], SamplingParams(4))
        reader = engine.add_request(prefix + [10], SamplingParams(3))
        first = engine.step()
        assert [k for k, t in first] == [short]
        assert engine.cancel_request(short)  # A has a decode step in flight
        assert engine.cancel_request(long)   # still needed to populate reader's KV
        assert not engine.cancel_request(long)
        assert not engine.cancel_request(999999)
        tokens = []
        while not engine.is_finished():
            for key, token in engine.step():
                assert key == reader
                tokens.append(token)
        assert engine.last_stats["cancelled"] == 2
        assert engine.last_stats["cached_tokens"] == 256
        assert tokens == engine.generate([prefix + [10]], SamplingParams(3))[0]

        # No prefix readers. A cancellation may race with P's final batch.
        writer = engine.add_request([2] * 513, SamplingParams(4))
        keeper = engine.add_request([3], SamplingParams(3))
        outputs = engine.step()
        assert [k for k, t in outputs] == [keeper]
        assert engine.cancel_request(writer)
        while not engine.is_finished():
            outputs.extend(engine.step())
        assert [k for k, t in outputs] == [keeper] * 3
        assert engine.last_stats["cancelled"] == 1 and engine._pools["A0"].used == 0
        assert engine._pools["A0"].match([2] * 513) == (0, 0)
        assert len(engine.generate([[2] * 513])[0]) == 2


@pytest.mark.parametrize("writer_first,keep_reader", [(True, False), (False, False), (True, True)])
def test_cancel_waiting_prefix_chain(writer_first, keep_reader):
    # The root produces page one. The waiting writer produces page two
    # for one or two readers. A short prompt returns before either page
    # is published, giving the controller a deterministic cancellation point.
    params = SamplingParams(1)
    prefix = [1] * 256
    branch = prefix + [2] * 256
    with LLMEngine(backend="cpu", devices=(0, 1, 2), pages=6 + int(keep_reader),
                   chunk_size=64, timeout=30) as engine:
        root = engine.add_request(prefix + [8], params)
        writer = engine.add_request(branch + [9], params)
        reader = engine.add_request(branch + [10], params)
        survivors = {root: prefix + [8]}
        if keep_reader:
            survivors[engine.add_request(branch + [11], params)] = branch + [11]
        short = engine.add_request([23], params)
        survivors[short] = [23]

        events = engine.step()
        assert [key for key, _ in events] == [short]
        order = (writer, reader) if writer_first else (reader, writer)
        for key in order:
            assert engine.cancel_request(key)
        while not engine.is_finished():
            events.extend(engine.step())

        assert engine.last_stats["cancelled"] == 2
        assert engine.last_stats["prefill_tokens"] == (516 if keep_reader else 258)
        pool = engine._pools["A0"]
        assert pool.used == 0
        assert pool.match(branch + [12]) == ((2, 2) if keep_reader else (1, 1))
        reference = engine.generate(survivors.values(), params)
        expected = [(key, tokens[0]) for key, tokens in zip(survivors, reference, strict=True)]
        assert sorted(events) == sorted(expected)


def test_terminal_seed_cannot_starve_starter():
    with LLMEngine(backend="cpu", devices=(0, 1, 2), pages=3, max_num_batched_tokens=3,
                   max_num_seqs=3, min_decode_rows=2, timeout=30) as engine:
        first = engine.add_request([1] * 3, SamplingParams(4))
        for _ in range(2):
            engine.add_request([2] * 3, SamplingParams(1))
        assert engine.step()[0][0] == first
        assert engine.step()[0][0] != first
        assert first in engine._in_flight["A0"]
        while not engine.is_finished():
            engine.step()
