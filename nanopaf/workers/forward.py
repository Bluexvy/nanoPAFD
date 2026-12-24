"""Tensor work on P and A. No per-layer messages through LLMEngine."""
from collections import OrderedDict
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from ..communication.af import GraphClient
from ..layers import PagedAttention


def sample(logits, temperature):
    """Accept a shared temperature or one per row in decode order."""
    if isinstance(temperature, list):
        if not temperature or len(temperature) != logits.size(0):
            raise ValueError("expected one temperature per row")
        if any(t != temperature[0] for t in temperature):
            scales = logits.new_tensor(temperature, dtype=torch.float32)
            greedy = scales == 0
            scores = logits.float() / scales.masked_fill(greedy, 1)[:, None]
            draws = torch.multinomial(scores.softmax(-1), 1).squeeze(-1)
            return torch.where(greedy, logits.argmax(dim=-1), draws)
        temperature = temperature[0]
    if temperature == 0:
        return logits.argmax(dim=-1)
    return torch.multinomial((logits.float() / temperature).softmax(-1), 1).squeeze(-1)


def prefill(model, cache, tokens, blocks, runtime, temperature, *, start=0, final=True):
    """Append only this chunk to the reserved KV pages. Sample once at the end."""
    end = start + len(tokens)
    device = model.device
    table = torch.tensor([blocks], dtype=torch.int32, device=device)
    lengths = torch.tensor([end], dtype=torch.int32, device=device)
    attention = PagedAttention(cache, table, lengths, prefill=True, backend=runtime.attention,
                               start=start)
    h = model.embed(torch.tensor(tokens, device=device))
    pos = torch.arange(start, end, device=device)
    experts = model.grouped_experts if runtime.prefill_moe == "triton" else model.experts
    for i in range(model.config.num_hidden_layers):
        with torch.cuda.nvtx.range(f"P/attention/{i}") if runtime.nvtx else nullcontext():
            r, x, ids, weights = model.attend(i, h, pos, attention)
        # Later chunks only consume K/V. The last layer's FFN output
        # contributes to the logits of this chunk alone.
        if not final and i == model.config.num_hidden_layers - 1:
            return None
        with torch.cuda.nvtx.range(f"P/moe/{i}") if runtime.nvtx else nullcontext():
            h = r + experts(i, x, ids, weights)
    # This host read completes the stream including all earlier chunk stores.
    return sample(model.logits(h[-1:]), temperature).item()


@dataclass
class Microbatch:
    hidden: torch.Tensor
    positions: torch.Tensor
    attention: PagedAttention


def make_batch(model, cache, seqs, backend):
    device = model.device
    width = max(len(s.blocks) for s in seqs)
    table = [s.blocks + [0] * (width - len(s.blocks)) for s in seqs]
    lengths = torch.tensor([s.length + 1 for s in seqs], dtype=torch.int32, device=device)
    tokens = torch.tensor([s.token for s in seqs], device=device)
    attn = PagedAttention(cache, torch.tensor(table, dtype=torch.int32, device=device),
                          lengths, prefill=False, backend=backend)
    return Microbatch(model.embed(tokens), lengths.long() - 1, attn)


class DecodeState:
    """One A, one cache mapping and one client for the worker lifetime."""

    graph_limit = 4

    def __init__(self):
        self.keys = ()
        self.batches = []
        self.next_ids = None
        self.next_lengths = ()
        self.graph_replays = 0
        self.warmed = set()
        self.graphs = OrderedDict()

    def prepare(self, model, cache, seqs, runtime):
        size = runtime.microbatch
        keys = tuple((s.request, tuple(s.blocks)) for s in seqs)
        if not 1 <= len(keys) <= 2 * size:
            raise ValueError("one decode step requires one or two microbatches")
        lengths = tuple(s.length for s in seqs)
        if keys != self.keys or lengths != self.next_lengths:
            # Page growth and preemption can change KV even for identical IDs.
            self.keys = keys
            self.batches = [make_batch(model, cache, seqs[i:i + size], runtime.attention)
                            for i in range(0, len(seqs), size)]
        else:
            # Stable membership: the previous sample and all metadata already
            # live on device. Only token positions and lengths need advancing.
            for batch, ids in zip(self.batches, self.next_ids.split(size), strict=True):
                batch.positions.add_(1)
                batch.attention.advance()
                batch.hidden = model.embed(ids)
        self.next_lengths = tuple(n + 1 for n in lengths)
        return self.batches

    def replay(self, model, cache, seqs, runtime, client):
        rows = len(seqs)
        if rows not in self.warmed:
            # Use the first real step of each shape as warmup. No extra F
            # packets, samples, or KV appends are issued just to build a graph.
            self.warmed.add(rows)
            return None
        self.keys, self.batches, self.next_ids = (), [], None
        graph = self.graphs.pop(rows, None)
        if graph is None:
            if len(self.graphs) >= self.graph_limit:
                self.graphs.popitem(last=False)
            graph = DecodeGraph(model, cache, rows, runtime, client)
        self.graphs[rows] = graph
        logits = graph.replay(seqs)
        self.graph_replays += 1
        return logits


def _decode_logits(model, batches, runtime, client):
    # Wait for a result only at its next use. After finishing one slot we
    # can run its next attention while F is still computing the other.
    pending = [None] * len(batches)
    for layer in range(model.config.num_hidden_layers):
        for i, batch in enumerate(batches):
            if pending[i] is not None:
                with torch.cuda.nvtx.range(f"A/finish/{layer - 1}/{i}") if runtime.nvtx else nullcontext():
                    batch.hidden = client.finish_add(*pending[i])
            with torch.cuda.nvtx.range(f"A/attention/{layer}/{i}") if runtime.nvtx else nullcontext():
                r, x, ids, p = model.attend(layer, batch.hidden, batch.positions, batch.attention)
            with torch.cuda.nvtx.range(f"A/submit/{layer}/{i}") if runtime.nvtx else nullcontext():
                pending[i] = (client.submit(layer, x, ids, p), r)
    with torch.cuda.nvtx.range("A/drain") if runtime.nvtx else nullcontext():
        outputs = [client.finish_add(*call) for call in pending]
    h = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return model.logits(h)


class DecodeGraph:
    """Capture embedding through logits for one exact row count, without padding F."""

    def __init__(self, model, cache, rows, runtime, client):
        self.client = GraphClient(client)
        page_size = cache.size(3)
        self.width = min(cache.size(2), (model.config.max_position_embeddings + page_size - 1) // page_size)
        self.inputs = torch.empty((rows, self.width + 2), dtype=torch.int32, device=model.device)
        self.staging = torch.empty_like(self.inputs, device="cpu", pin_memory=True)
        self.graph = torch.cuda.CUDAGraph()
        # Capture records nodes only. Neither A nor F consumes a real ticket
        # until replay. Use the worker's existing non-default stream.
        self.graph.capture_begin()
        try:
            batches = []
            for inputs in self.inputs.split(runtime.microbatch):
                lengths = inputs[:, 1].contiguous()
                attn = PagedAttention(cache, inputs[:, 2:], lengths, prefill=False,
                                      backend=runtime.attention)
                batches.append(Microbatch(model.embed(inputs[:, 0].long()), lengths.long() - 1, attn))
            self.logits = _decode_logits(model, batches, runtime, self.client)
        finally:
            self.graph.capture_end()

    def replay(self, seqs):
        # Refresh both logical and physical metadata even on an exact shape hit.
        # Copies, ticket rebasing and graph replay are ordered on one A stream.
        rows = [[s.token, s.length + 1, *s.blocks, *([0] * (self.width - len(s.blocks)))]
                for s in seqs]
        # decode() consumes the sampled IDs on the host before the next step,
        # so the previous transfer has finished before staging is reused.
        self.staging.copy_(torch.tensor(rows, dtype=torch.int32, device="cpu"))
        self.inputs.copy_(self.staging, non_blocking=True)
        self.client.replay(self.graph)
        return self.logits


def decode(model, cache, seqs, runtime, client, temperature, state):
    if runtime.cuda_graph:
        logits = state.replay(model, cache, seqs, runtime, client)
        if logits is not None:
            # Temperatures, greedy rows and RNG consumption may vary by step.
            return sample(logits, temperature).tolist()
    batches = state.prepare(model, cache, seqs, runtime)
    state.next_ids = sample(_decode_logits(model, batches, runtime, client), temperature)
    return state.next_ids.tolist()
