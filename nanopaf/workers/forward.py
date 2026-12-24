"""Tensor work on P and A. No per-layer messages through LLMEngine."""
from contextlib import nullcontext
from dataclasses import dataclass

import torch

from ..layers import PagedAttention


def sample(logits, temperature):
    if temperature == 0:
        return logits.argmax(dim=-1)
    return torch.multinomial((logits.float() / temperature).softmax(-1), 1).squeeze(-1)


def prefill(model, cache, tokens, blocks, runtime, temperature):
    n = len(tokens)
    device = model.device
    table = torch.tensor([blocks], dtype=torch.int32, device=device)
    lengths = torch.tensor([n], dtype=torch.int32, device=device)
    attention = PagedAttention(cache, table, lengths, prefill=True, backend=runtime.attention)
    h = model.embed(torch.tensor(tokens, device=device))
    pos = torch.arange(n, device=device)
    experts = model.grouped_experts if runtime.prefill_moe == "triton" else model.experts
    for i in range(model.config.num_hidden_layers):
        with torch.cuda.nvtx.range(f"P/attention/{i}") if runtime.nvtx else nullcontext():
            r, x, ids, weights = model.attend(i, h, pos, attention)
        with torch.cuda.nvtx.range(f"P/moe/{i}") if runtime.nvtx else nullcontext():
            h = r + experts(i, x, ids, weights)
    # This host read completes the stream including the remote KV stores.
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
    """One instance per A. Requests own immutable page tables until retirement."""

    def __init__(self):
        self.keys = ()
        self.batches = []
        self.next_ids = None

    def prepare(self, model, cache, seqs, runtime):
        size = runtime.microbatch
        keys = tuple(s.request for s in seqs)
        if not 1 <= len(keys) <= 2 * size:
            raise ValueError("one decode step requires one or two microbatches")
        if keys != self.keys:
            # New arrival, EOS, or new request: never reuse another row's KV.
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
        return self.batches


def decode(model, cache, seqs, runtime, client, temperature, state):
    batches = state.prepare(model, cache, seqs, runtime)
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
    state.next_ids = sample(model.logits(h), temperature)
    return state.next_ids.tolist()
