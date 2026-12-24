"""CPU-only functional transport. The CUDA path never sends layer messages."""
from dataclasses import dataclass
from collections import deque
from multiprocessing.connection import wait

import torch

from ..config import MAX_ROWS
from .af import MOE, PROBE, STOP, STATS, Ticket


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
        if op not in (PROBE, STOP, STATS) or any(self.pending):
            raise RuntimeError("control requires drained slots")
        t = Ticket(self.calls % 2, self.calls // 2 + 1, self.calls + 1, 0)
        self.calls += 1
        self.shared.client.send((op, None, t))
        reply = self.shared.client.recv()
        if op == STATS:
            echo, counts = reply
            if echo != t:
                raise RuntimeError("bad stats echo")
            return counts
        if reply != t:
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


def serve(peers, model, *, merge=False):
    """Keep one FIFO head per worker and only combine already-ready requests."""
    active = deque(peers)
    expected = {name: [1, 1] for name in peers}
    head = {}
    calls = pairs = rows = batches = 0
    while active:
        missing = {peers[a].server: a for a in active if a not in head}
        if missing:
            for conn in wait(list(missing), timeout=0 if head else None):
                name = missing[conn]
                op, layer, t = conn.recv()
                if (op not in (MOE, PROBE, STOP, STATS) or t.slot not in (0, 1)
                        or expected[name][t.slot] != t.generation):
                    raise RuntimeError("unexpected CPU request")
                expected[name][t.slot] += 1
                head[name] = op, layer, t

        while active[0] not in head:
            active.rotate(-1)
        name = active.popleft()
        op, layer, t = head.pop(name)
        if op != STOP:
            active.append(name)
        if op != MOE:
            reply = (t, (calls, pairs, rows, batches)) if op == STATS else t
            peers[name].server.send(reply)
            continue

        group = [(peers[name], t)]
        if merge and head:
            other = active[0]
            op2, layer2, t2 = head[other]
            if op2 == MOE and layer2 == layer and t.rows + t2.rows <= MAX_ROWS:
                group.append((peers[other], t2))
                del head[other]
                # The second peer has first choice on the next poll, just
                # as it does on the GPU, including after a successful merge.
                pairs += 1

        def gather(field):
            parts = [getattr(buf, field)[ticket.slot, :ticket.rows] for buf, ticket in group]
            return parts[0] if len(parts) == 1 else torch.cat(parts)

        result = model.experts(layer, gather("x"), gather("ids"), gather("probs"))
        calls += len(group)
        rows += result.size(0)
        batches += 1
        offset = 0
        for buf, ticket in group:
            buf.y[ticket.slot, :ticket.rows].copy_(result[offset:offset + ticket.rows])
            buf.server.send(ticket)
            offset += ticket.rows
