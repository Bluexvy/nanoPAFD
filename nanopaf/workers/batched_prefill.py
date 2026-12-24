"""P packs one chunk per request into a single Qwen forward on one KV pool."""
from contextlib import nullcontext
from itertools import accumulate

import torch

from ..layers import PagedAttention
from .forward import sample


class PackedAttention:
    """Flat queries with independent, possibly much longer, causal histories."""

    def __init__(self, cache, lengths, starts, tables, backend):
        self.cache = cache
        self.lengths = lengths
        self.offsets = list(accumulate(lengths, initial=0))
        ends = [s + n for s, n in zip(starts, lengths, strict=True)]
        device = cache.device
        page_size = cache.size(3)
        positions = []
        slots = []
        # Validate host metadata before handing page numbers to a GPU kernel.
        # Each shared page must be read-only for the entire packed turn.
        seen, written = set(), set()
        for start, end, table in zip(starts, ends, tables, strict=True):
            pages = (end + page_size - 1) // page_size
            ids = table[:pages]
            if (start < 0 or start >= end or len(ids) != pages or
                    min(ids) < 0 or max(ids) >= cache.size(2)):
                raise ValueError("invalid packed prefill range or page")
            writes = ids[start // page_size:]
            if len(set(ids)) != len(ids) or seen.intersection(writes) or written.intersection(ids):
                raise ValueError("overlapping writes to a packed prefill page")
            seen.update(ids)
            written.update(writes)
            positions.extend(range(start, end))
            if backend == "flash":
                slots.extend(ids[p // page_size] * page_size + p % page_size
                             for p in range(start, end))

        self.positions = torch.tensor(positions, device=device, dtype=torch.long)
        self.reference = None
        if backend == "torch":
            # Reuse the single-sequence reference masks. The projections,
            # expert routing and MoE still run once on all packed tokens.
            self.reference = [
                PagedAttention(cache, torch.tensor([table], dtype=torch.int32, device=device),
                               torch.tensor([end], dtype=torch.int32, device=device),
                               prefill=True, backend="torch", start=start)
                for start, end, table in zip(starts, ends, tables, strict=True)
            ]
            return
        if (backend != "flash" or not cache.is_cuda or cache.dtype not in (torch.bfloat16, torch.float16)
                or page_size % 256):
            raise ValueError("packed flash attention requires CUDA FP16/BF16 and 256-aligned pages")
        from flash_attn import flash_attn_varlen_func
        from ..layers.store_kvcache import store_kvcache

        self.flash = flash_attn_varlen_func
        self.store = store_kvcache
        self.slots = torch.tensor(slots, device=device, dtype=torch.long)
        self.cu_q = torch.tensor(self.offsets, device=device, dtype=torch.int32)
        self.max_q, self.max_k = max(lengths), max(ends)
        self.cu_k, self.table = self.cu_q, None
        if any(starts):
            width = max(map(len, tables))
            padded = [row + [0] * (width - len(row)) for row in tables]
            self.table = torch.tensor(padded, device=device, dtype=torch.int32)
            self.cu_k = torch.tensor(list(accumulate(ends, initial=0)), device=device, dtype=torch.int32)

    def __call__(self, layer, q, k, v):
        if self.reference is not None:
            rows = zip(self.reference, *(t.split(self.lengths) for t in (q, k, v)), strict=True)
            return torch.cat([attn(layer, qi, ki, vi) for attn, qi, ki, vi in rows])
        kc, vc = self.cache[0, layer], self.cache[1, layer]
        self.store(k, v, kc, vc, self.slots)
        # A cold batch can attend to local K/V. A mixed batch reads the
        # freshly updated paged histories using separate Q and K offsets.
        if self.table is not None:
            k, v = kc, vc
        return self.flash(q, k, v, self.cu_q, self.cu_k, self.max_q, self.max_k,
                          causal=True, block_table=self.table)


def prefill_batch(model, cache, batch, runtime):
    """Return one token or None per chunk. Only new final rows draw a sample."""
    chunks = [work.tokens[work.cursor:work.cursor + n] for work, n in batch]
    starts = [work.start + work.cursor for work, _ in batch]
    tables = [work.blocks for work, _ in batch]
    attention = PackedAttention(cache, list(map(len, chunks)), starts, tables, runtime.attention)
    ids = torch.tensor([t for chunk in chunks for t in chunk], device=model.device, dtype=torch.long)
    h = model.embed(ids)
    finals = [i for i, (work, n) in enumerate(batch)
              if work.cursor + n == len(work.tokens)]
    sampled = [i for i in finals if not batch[i][0].recompute]
    experts = model.grouped_experts if runtime.prefill_moe == "triton" else model.experts
    for layer in range(model.config.num_hidden_layers):
        with torch.cuda.nvtx.range(f"P/attention/{layer}") if runtime.nvtx else nullcontext():
            r, x, routes, weights = model.attend(layer, h, attention.positions, attention)
        if not sampled and layer == model.config.num_hidden_layers - 1:
            break  # All required KV has been written.
        with torch.cuda.nvtx.range(f"P/moe/{layer}") if runtime.nvtx else nullcontext():
            h = r + experts(layer, x, routes, weights)

    results = [None] * len(batch)
    if sampled:
        last = torch.tensor([attention.offsets[i + 1] - 1 for i in sampled], device=model.device)
        temperatures = [batch[i][0].temperature for i in sampled]
        tokens = sample(model.logits(h.index_select(0, last)), temperatures).tolist()
        for i, token in zip(sampled, tokens, strict=True):
            results[i] = token
    elif finals and cache.is_cuda:
        # Recompute restores KV without sampling. Its final notification
        # still transfers ownership of these pages to the consumer.
        torch.cuda.current_stream(model.device).synchronize()
    return results
