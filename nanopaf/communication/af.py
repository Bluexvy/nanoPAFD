"""Each A owns a stream and two slots. All clients share a single persistent F grid."""
import ctypes as ct
from dataclasses import dataclass

import torch

from ..config import MAX_ROWS
from .native import WORKSPACE_BYTES, library, require_graph_support

PROBE, MOE, STOP, STATS = 1, 2, 3, 4
COUNTERS = ("moe_calls", "merged_pairs", "total_rows", "batches")


@dataclass(frozen=True)
class Ticket:
    slot: int
    generation: int
    call: int
    rows: int


class AClient:
    """Submit and finish on the same stream, including before reusing a slot."""
    def __init__(self, inputs, outputs):
        self.inputs, self.outputs = inputs, outputs
        self.device = outputs.device
        self.stream = torch.cuda.current_stream(self.device).cuda_stream
        self.lib = library()
        self.pending = [None, None]
        self.generation = [0, 0]
        self.call = 0
        self.closed = False

    def _check_stream(self):
        if self.closed or torch.cuda.current_stream(self.device).cuda_stream != self.stream:
            raise RuntimeError("AClient is closed or current stream changed")

    def _send(self, op, layer=0, rows=0, tensors=()):
        self._check_stream()
        s = self.call % 2
        if self.pending[s] is not None:
            raise RuntimeError("consume ping/pong calls in issue order before reusing a slot")
        self.call += 1
        self.generation[s] += 1
        t = Ticket(s, self.generation[s], self.call, rows)
        ptrs = [v.data_ptr() for v in tensors] or [None] * 3
        self._issue(t, op, layer, ptrs)
        self.pending[s] = t
        return t

    def _issue(self, t, op, layer, ptrs):
        self.lib.paf_submit(self.inputs.ptr, t.slot, t.generation, t.call, op, layer,
                            t.rows, *ptrs, self.stream)

    def control(self, op):
        if op not in (PROBE, STOP, STATS) or any(self.pending):
            raise RuntimeError("control requires drained slots")
        t = self._send(op)
        self.lib.paf_finish(self.outputs.ptr, t.slot, t.generation, t.call,
                            0, None, None, self.stream)
        torch.cuda.current_stream(self.device).synchronize()
        self.pending[t.slot] = None
        self.closed = op == STOP
        if op == STATS:
            counts = (ct.c_uint64 * len(COUNTERS))()
            self.lib.paf_snapshot(self.outputs.ptr, t.slot, counts)
            return tuple(counts)

    def _check(self, v, shape, dtype):
        if (v.shape != shape or v.dtype != dtype or v.device != self.device
                or not v.is_contiguous()):
            raise ValueError(f"expected contiguous {dtype} {shape} on {self.device}")

    def submit(self, layer, x, ids, probs):
        n = x.size(0)
        if not 0 <= layer < 24 or not 1 <= n <= MAX_ROWS:
            raise ValueError("invalid layer or row count")
        self._check(x, (n, 2048), torch.bfloat16)
        self._check(ids, (n, 4), torch.int32)
        self._check(probs, (n, 4), torch.bfloat16)
        return self._send(MOE, layer, n, (x, ids, probs))

    def finish_add(self, t, residual):
        self._check_stream()
        if self.pending[t.slot] != t:
            raise RuntimeError("stale or already consumed ticket")
        self._check(residual, (t.rows, 2048), torch.bfloat16)
        dst = torch.empty_like(residual)
        self._finish(t, residual, dst)
        self.pending[t.slot] = None
        return dst

    def _finish(self, t, residual, dst):
        self.lib.paf_finish(self.outputs.ptr, t.slot, t.generation, 0, t.rows,
                            residual.data_ptr(), dst.data_ptr(), self.stream)


class GraphClient(AClient):
    """Record relative calls without changing the live client's F tickets."""

    def __init__(self, owner):
        require_graph_support()
        owner._check_stream()
        super().__init__(owner.inputs, owner.outputs)
        self.owner = owner
        self.base = torch.empty((), dtype=torch.int64, device=owner.device)

    def control(self, op):
        raise RuntimeError("control packets cannot be captured")

    def _issue(self, t, op, layer, ptrs):
        self.lib.paf_graph_submit(self.inputs.ptr, self.base.data_ptr(), t.call,
                                  layer, t.rows, *ptrs, self.stream)

    def _finish(self, t, residual, dst):
        self.lib.paf_graph_finish(self.outputs.ptr, self.base.data_ptr(), t.call,
                                  t.rows, residual.data_ptr(), dst.data_ptr(), self.stream)

    def replay(self, graph):
        owner = self.owner
        owner._check_stream()
        if any(owner.pending) or any(self.pending) or not self.call:
            raise RuntimeError("graph replay requires completed slot pairs")
        # All eager and captured packets alternate slots, including STATS.
        # The device derives (slot,generation) from this base and each ordinal.
        self.base.fill_(owner.call)
        graph.replay()
        owner.call += self.call
        owner.generation[:] = [(owner.call + 1) // 2, owner.call // 2]


class FService:
    def __init__(self, model, inputs, outputs, *, merge=False):
        if len(inputs) not in (1, 2) or len(inputs) != len(outputs):
            raise ValueError("expected one input/output region pair for each A")
        self.model, self.inputs, self.outputs = model, inputs, outputs
        self.merge = merge
        self.stats = torch.zeros(len(COUNTERS), device=model.device, dtype=torch.int64)
        layers = [model.expert_weights(i) for i in range(model.config.num_hidden_layers)]
        if len(layers) != 24 or any(
            w.dtype != torch.bfloat16 or not w.is_contiguous() or w.device != model.device
            for layer in layers for w in layer
        ):
            raise ValueError("invalid persistent layer table")
        self.table = torch.tensor([[w.data_ptr() for w in layer] for layer in layers],
                                  dtype=torch.int64, device=model.device)
        self.workspace = torch.zeros(WORKSPACE_BYTES, device=model.device, dtype=torch.uint8)
        self.stream = torch.cuda.Stream(device=model.device)

    def launch(self):
        self.stream.wait_stream(torch.cuda.current_stream())
        second = (self.inputs[1].ptr, self.outputs[1].ptr) if len(self.inputs) == 2 else (None, None)
        library().paf_launch(self.table.data_ptr(), self.inputs[0].ptr, self.outputs[0].ptr, *second,
                             self.workspace.data_ptr(), self.stream.cuda_stream,
                             int(self.merge), self.stats.data_ptr())

    def join(self):
        self.stream.synchronize()
