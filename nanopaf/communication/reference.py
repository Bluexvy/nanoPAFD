"""CPU-only functional transport. The CUDA path never sends layer messages."""
from dataclasses import dataclass
from collections import deque
from multiprocessing.connection import wait

import torch

from ..config import MAX_ROWS
from .af import MOE, PROBE, STOP, Ticket


@dataclass
class Shared:
    cache: torch.Tensor
    x: torch.Tensor
    ids: torch.Tensor
    probs: torch.Tensor
    y: torch.Tensor
    client: object
    server: object

    @classmethod
    def create(cls, ctx, runtime):
        c = runtime.model
        def buf(*shape, dtype=torch.float32):
            return torch.empty(*shape, dtype=dtype).share_memory_()
        rows = (2, MAX_ROWS)
        return cls(buf(*c.cache_shape(runtime.pages)),
                   buf(*rows, c.hidden_size), buf(*rows, c.num_experts_per_tok, dtype=torch.int32),
                   buf(*rows, c.num_experts_per_tok), buf(*rows, c.hidden_size), *ctx.Pipe())


class ReferenceClient:
    def __init__(self, shared):
        self.shared = shared
        self.pending = [None, None]
        self.calls = 0

    def control(self, op):
        if op not in (PROBE, STOP) or any(self.pending):
            raise RuntimeError("control requires drained slots")
        t = Ticket(self.calls % 2, self.calls // 2 + 1, self.calls + 1, 0)
        self.calls += 1
        self.shared.client.send((op, None, t))
        if self.shared.client.recv() != t:
            raise RuntimeError("bad control echo")

    def submit(self, layer, x, ids, probs):
        s = self.calls % 2
        if self.pending[s]:
            raise RuntimeError("slot still busy")
        t = Ticket(s, self.calls // 2 + 1, self.calls + 1, x.size(0))
        for buf, data in ((self.shared.x, x), (self.shared.ids, ids), (self.shared.probs, probs)):
            buf[s, :t.rows].copy_(data)
        self.calls += 1
        self.pending[s] = t
        self.shared.client.send((MOE, layer, t))
        return t

    def finish_add(self, t, residual):
        if self.pending[t.slot] != t or self.shared.client.recv() != t:
            raise RuntimeError("stale or out-of-order CPU ticket")
        self.pending[t.slot] = None
        return residual + self.shared.y[t.slot, :t.rows]


def serve(peers, model):
    """Rotate among ready pipes. Each pipe already preserves its own FIFO order."""
    active = deque(peers)
    expected = {name: [1, 1] for name in peers}
    while active:
        ready = wait([peers[name].server for name in active])
        while peers[active[0]].server not in ready:
            active.rotate(-1)
        name = active.popleft()
        shared = peers[name]
        op, layer, t = shared.server.recv()
        s = t.slot
        if op not in (MOE, PROBE, STOP) or expected[name][s] != t.generation:
            raise RuntimeError("unexpected CPU request")
        expected[name][s] += 1
        if op != STOP:
            active.append(name)
        if op in (PROBE, STOP):
            shared.server.send(t)
            continue
        result = model.experts(layer, shared.x[s, :t.rows], shared.ids[s, :t.rows],
                               shared.probs[s, :t.rows])
        shared.y[s, :t.rows].copy_(result)
        shared.server.send(t)
