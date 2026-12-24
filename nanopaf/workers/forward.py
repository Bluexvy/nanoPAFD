"""Tensor work on P and A. No per-layer messages through LLMEngine."""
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
    for i in range(model.config.num_hidden_layers):
        r, x, ids, weights = model.attend(i, h, pos, attention)
        h = r + model.experts(i, x, ids, weights)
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


def decode(model, cache, seqs, runtime, client, temperature):
    size = runtime.microbatch
    batches = [make_batch(model, cache, seqs[i:i + size], runtime.attention)
               for i in range(0, len(seqs), size)]
    if not 1 <= len(batches) <= 2:
        raise ValueError("one decode step requires one or two microbatches")

    for layer in range(model.config.num_hidden_layers):
        pending = []
        for batch in batches:
            r, x, ids, p = model.attend(layer, batch.hidden, batch.positions, batch.attention)
            # A can work on the next independent attention batch while F
            # computes this one. CUDA submission and waits use one A stream.
            pending.append((batch, client.submit(layer, x, ids, p), r))
        for batch, ticket, r in pending:
            batch.hidden = client.finish_add(ticket, r)
    h = torch.cat([b.hidden for b in batches])
    return sample(model.logits(h), temperature).tolist()
