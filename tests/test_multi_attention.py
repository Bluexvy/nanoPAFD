"""Multi-client isolation, fairness and draining without CUDA hardware."""
from collections import Counter
from dataclasses import replace
from queue import Queue
from threading import Thread

import pytest
import torch
import torch.multiprocessing as mp

from nanopaf import ModelConfig, SamplingParams
from nanopaf.communication.af import STOP, Ticket
from nanopaf.communication.reference import ReferenceClient, Shared, serve
from nanopaf.config import Runtime
from nanopaf.engine.scheduler import pages_for, schedule
from nanopaf.workers import prefill_worker
from nanopaf.workers.bootstrap import Bus, ipc_plan


def _runtime():
    return Runtime(ModelConfig.tiny(), None, "cpu", (5, 7, 0, 3), 128, 0, 48, "torch")


def test_ipc_handles_have_one_owner_and_one_importer():
    runtime = _runtime()
    assert runtime.roles == ("P", "A0", "A1", "F")
    plans = {role: ipc_plan(role, runtime.attention_roles) for role in runtime.roles}
    exported = Counter(k for owns, _ in plans.values() for k in owns)
    imported = Counter(k for _, imports in plans.values() for k in imports)
    assert exported == imported
    assert len(exported) == 6 and set(exported.values()) == {1}
    assert plans["P"] == ([], [("A0", "kv"), ("A1", "kv")])
    assert plans["F"][1] == [("A0", "out"), ("A1", "out")]


@pytest.mark.parametrize("devices", [(1, 2), (1, 2, 3, 4, 5), (0, 1, 2, 1), (-1, 0, 1)])
def test_invalid_worker_order(devices):
    with pytest.raises(ValueError, match="distinct devices"):
        replace(_runtime(), devices=devices)


def test_balance_and_capacity_per_decoder():
    params = SamplingParams(max_tokens=3)
    assert schedule([[1]] * 96, _runtime(), params) == [
        list(range(0, 96, 2)), list(range(1, 96, 2))
    ]
    # Without reuse the sum of logical pages equals physical occupancy.
    runtime = replace(_runtime(), pages=5, microbatch=2, prefix_cache=False, dynamic_kv=False)
    prompts = [[1] * n for n in (256, 1, 2, 512, 123, 6, 3, 1, 7, 4, 511, 5, 8, 2, 3)]
    batches = schedule(prompts, runtime, params)
    assert sorted(i for batch in batches for i in batch) == list(range(len(prompts)))
    for batch in batches:
        assert 1 <= len(batch) <= 2 * runtime.microbatch
        assert sum(pages_for(len(prompts[i]), params.max_tokens) for i in batch) <= runtime.pages


def test_prefill_interleaves_queues_and_routes_to_correct_pool(monkeypatch):
    runtime = replace(_runtime(), max_num_seqs=2)
    bus = Bus(Queue(), {name: Queue() for name in runtime.roles})
    inbox = bus.inbox("P")
    caches = {name: object() for name in runtime.attention_roles}
    targets = ["A0", "A1", "A0", "A1", "A0"]
    for peer in runtime.attention_roles:
        batch = [prefill_worker.Prompt(i, [i], [i // 2], 0.0)
                 for i, a in enumerate(targets) if a == peer]
        inbox.put(("PREFILL", peer, batch))

    def echo(model, cache, batch, runtime):
        for work, size in batch:
            assert work.start == 0 and work.tokens == [work.key] and size == 1
            assert cache is caches[targets[work.key]] and work.blocks == [work.key // 2]
        return [100 + work.key for work, _ in batch]

    inbox.put(("STOP",))
    monkeypatch.setattr(prefill_worker, "prefill_batch", echo)
    prefill_worker.run_prefill(bus, None, caches, runtime)
    for peer, keys in (("A0", [0, 2]), ("A1", [1, 3]), ("A0", [4])):
        assert bus.engine.get_nowait() == ("PREFILLED", peer, [(k, 1, True, 100 + k) for k in keys])
        assert bus.inbox(peer).empty()
    assert bus.engine.empty()


def test_round_robin_independent_generations_and_staggered_stop():
    runtime = replace(_runtime(), pages=1)
    ctx = mp.get_context("spawn")
    peers = {a: Shared.create(ctx, runtime) for a in runtime.attention_roles}
    a0, a1 = [ReferenceClient(buf) for buf in peers.values()]
    seen = []

    class Echo:
        def experts(self, layer, x, ids, probs):
            seen.append(layer)
            return x + layer

    def submit(client, layer):
        return client.submit(layer, torch.full((2, 32), float(layer)), torch.zeros(2, 4).int(),
                             torch.zeros(2, 4))

    def finish(client, t, layer):
        assert client.shared.client.poll(5)
        y = client.finish_add(t, torch.ones(2, 32))
        torch.testing.assert_close(y, torch.full_like(y, layer * 2 + 1))

    # Fill both slots on both clients before F starts. Identical ticket values
    # intentionally refer to different input and output buffers.
    calls0 = [submit(a0, i) for i in (0, 2)]
    calls1 = [submit(a1, i) for i in (1, 3)]
    assert calls0 == calls1
    with pytest.raises(RuntimeError, match="busy"):
        submit(a0, 4)
    worker = Thread(target=serve, args=(peers, Echo()), daemon=True)
    worker.start()
    try:
        for i in (0, 1):
            finish(a0, calls0[i], 2 * i)
            finish(a1, calls1[i], 2 * i + 1)
        assert seen == [0, 1, 2, 3]
        stop = Ticket(0, 2, 3, 0)
        peers["A0"].client.send((STOP, None, stop))
        assert peers["A0"].client.poll(5) and peers["A0"].client.recv() == stop
        assert worker.is_alive()
        t = submit(a1, 4)
        assert (t.slot, t.generation) == (0, 2)
        finish(a1, t, 4)
        peers["A1"].client.send((STOP, None, Ticket(1, 2, 4, 0)))
        assert peers["A1"].client.poll(5) and peers["A1"].client.recv() == Ticket(1, 2, 4, 0)
        worker.join(5)
        assert not worker.is_alive()
    finally:
        for peer in peers.values():
            peer.client.close()
            peer.server.close()
