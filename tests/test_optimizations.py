from dataclasses import replace
from threading import Thread

import pytest
import torch
import torch.multiprocessing as mp

from nanopaf import ModelConfig, SamplingParams
from nanopaf.communication.af import STATS, STOP
from nanopaf.communication.reference import ReferenceClient, Shared, serve
from nanopaf.config import Runtime
from nanopaf.engine.scheduler import Admission, Sequence
from nanopaf.models import QwenMoE
from nanopaf.workers.attention_worker import decode_candidates
from nanopaf.workers.forward import DecodeState, decode


def runtime(**options):
    return replace(Runtime(ModelConfig.tiny(), None, "cpu", (0, 1, 2, 3), 3, 42, 2, "torch"),
                   **options)


def test_continuous_reuses_only_released_pages():
    prompts = [[7] * n for n in (256, 256, 1, 1, 256)]
    for continuous in (True, False):
        plan = Admission(prompts, runtime(continuous=continuous, dynamic_kv=False),
                         SamplingParams(), offset=10)
        assert plan.reserve() == {"A0": [10, 12], "A1": [11, 13]}
        assert plan.reserved("A0", [10, 12]) == [10, 12]
        plan.publish("A0", 10)
        plan.release("A0", [10])
        assert plan.reserve() == ({"A0": [14]} if continuous else {})
        assert plan.used["A0"] == (3 if continuous else 1)
        assert plan.used["A1"] == 3


def test_decode_threshold_admits_groups_without_stalling_running_requests():
    cfg = runtime(continuous=True, min_decode_rows=2)
    params = SamplingParams(max_tokens=4)
    seqs = {i: Sequence(i, 5, [i], token=i, ready=i < 2, generated=1, params=params)
            for i in range(4)}
    seqs[0].generated = 2
    assert decode_candidates(seqs, cfg) == [seqs[0]]
    seqs[2].ready = True
    assert decode_candidates(seqs, cfg) == list(seqs.values())[:3]
    seqs[1].generated = 2
    seqs[2].generated = 2
    seqs[3].ready = True
    assert decode_candidates(seqs, cfg) == list(seqs.values())
    seqs[3].ready = False
    seqs[0].params = SamplingParams(max_tokens=1)
    seqs[0].generated = 1
    assert decode_candidates(seqs, cfg) == list(seqs.values())[:3]
    with pytest.raises(ValueError, match="continuous"):
        runtime(continuous=False, min_decode_rows=2)


@pytest.mark.parametrize("n,m,layer,merge", [(48, 48, 0, True), (79, 49, 0, True),
                                              (80, 49, 0, False), (48, 48, 1, False)])
def test_two_ready_calls(n, m, layer, merge):
    config = runtime(merge=True)
    ctx = mp.get_context("spawn")
    peers = {a: Shared.create(ctx, config) for a in config.attention_roles}
    clients = [ReferenceClient(p) for p in peers.values()]
    model = QwenMoE(config.model, "F", "cpu", torch.float32)
    model.init_random(82)
    calls = []
    for client, count, index in zip(clients, (n, m), (0, layer)):
        x = torch.randn(count, 32)
        probs, ids = torch.randn(count, 6).softmax(-1).topk(4)
        r = torch.randn_like(x)
        expected = r + model.experts(index, x, ids.int(), probs)
        calls.append((client, client.submit(index, x, ids.int(), probs), r, expected))

    # Both queues are populated before the server starts. No timing assumptions.
    worker = Thread(target=serve, args=(peers, model), kwargs={"merge": True}, daemon=True)
    worker.start()
    try:
        for client, t, r, expected in calls:
            assert client.shared.client.poll(5)
            torch.testing.assert_close(client.finish_add(t, r), expected)
        assert clients[0].control(STATS) == (2, int(merge), n + m, 2 - int(merge))
        for client in clients:
            client.control(STOP)
        worker.join(5)
        assert not worker.is_alive()
    finally:
        for peer in peers.values():
            peer.client.close()
            peer.server.close()


def test_pipeline_finishes_at_next_use_and_refreshes_slots():
    cfg = runtime(microbatch=1)
    model = QwenMoE(cfg.model, "P", "cpu", torch.float32)
    model.init_random(1)
    cache = torch.zeros(cfg.model.cache_shape(3))
    seqs = [Sequence(0, 255, [1, 2], token=1), Sequence(1, 0, [0], token=2)]
    state = DecodeState()
    events = []

    class Trace:
        def submit(self, layer, x, ids, p):
            events.append("submit")
            return model.experts(layer, x, ids, p)

        def finish_add(self, y, residual):
            events.append("finish")
            return y + residual

    def step():
        next_ids = decode(model, cache, seqs, cfg, Trace(), 0, state)
        for s, t in zip(seqs, next_ids):
            s.length += 1
            s.token = t

    step()
    assert events == ["submit", "submit", "finish", "submit",
                      "finish", "submit", "finish", "finish"]
    first = state.batches[0].attention
    assert first.slots.item() == 511
    step()
    assert state.batches[0].attention is first and first.slots.item() == 512
    seqs.pop(0)
    step()
    assert state.batches[0].attention is not first
    assert state.batches[0].attention.slots.item() == 2
