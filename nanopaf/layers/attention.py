"""One attention batch. P writes through the IPC mapping, A owns the KV pool."""

import torch
import torch.nn.functional as F


def _sdpa(q, k, v, *, causal=False, mask=None):
    # q, k, v are [tokens, heads, head_dim]. Keep the reference GQA-capable.
    groups = q.shape[1] // k.shape[1]
    if groups > 1:
        k = k.repeat_interleave(groups, dim=1)
        v = v.repeat_interleave(groups, dim=1)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1),
        is_causal=causal, attn_mask=mask,
    )
    return out.transpose(0, 1).contiguous()


class PagedAttention:
    """Reuse physical write slots across all layers in one forward pass.

    lengths includes the current decode token or the current prefill chunk.
    start counts valid prefix tokens in the same page table before that chunk.
    The scheduler must own and validate the active pages before moving metadata
    to CUDA. A page remains reserved until all accesses to it are complete.
    """

    def __init__(self, cache, block_table, lengths, *, prefill: bool, backend: str, start=0):
        if backend not in ("torch", "flash"):
            raise ValueError(f"unknown attention backend {backend!r}")
        if type(start) is not int or start < 0 or (start and not prefill):
            raise ValueError("start must be a nonnegative prefill offset")
        if cache.ndim != 6 or cache.size(0) != 2 or not cache.is_contiguous():
            raise ValueError("expected contiguous [2, layers, pages, page_size, kv_heads, dim]")
        if lengths.ndim != 1 or lengths.numel() == 0 or (prefill and lengths.numel() != 1):
            raise ValueError("expected one prompt or a nonempty batch of decode lengths")
        if block_table.ndim != 2 or block_table.size(0) != lengths.numel():
            raise ValueError("expected one block table row per sequence")
        if any(t.dtype != torch.int32 or t.device != cache.device for t in (lengths, block_table)):
            raise ValueError("block table and lengths must be int32 on the cache device")

        self.cache = cache
        self.table = block_table.contiguous()
        self.lengths = lengths.contiguous()
        self.page_size = cache.size(3)
        self.prefill = prefill
        self.start = start
        self.backend = backend
        self.slots = None

        if not cache.is_cuda:
            for row, length in zip(self.table, self.lengths.tolist()):
                pages = (length + self.page_size - 1) // self.page_size
                if length <= start or pages > row.numel():
                    raise ValueError("sequence length outside block table")
                if row[:pages].min() < 0 or row[:pages].max() >= cache.size(2):
                    raise ValueError("invalid physical page in active block table")
        if backend == "flash":
            if not cache.is_cuda or cache.dtype not in (torch.float16, torch.bfloat16):
                raise ValueError("flash attention needs a CUDA FP16 or BF16 cache")
            if self.page_size % 256:
                raise ValueError("FlashAttention-2 paged KV requires page_size divisible by 256")
            from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
            from .store_kvcache import store_kvcache

            self.store = store_kvcache
            self.flash_prefill = flash_attn_varlen_func
            self.flash_decode = flash_attn_with_kvcache

    def advance(self):
        """Reuse a fixed decode batch. Recompute slots even at page boundaries."""
        if self.prefill:
            raise RuntimeError("only decode batches can advance")
        self.lengths.add_(1)
        self.slots = None

    def _bind_slots(self, tokens):
        if self.prefill:
            end = self.start + tokens
            if not tokens or end > self.table.size(1) * self.page_size or (
                not self.cache.is_cuda and end != self.lengths.item()
            ):
                raise ValueError("prefill chunk does not match context length or block table")
            pos = torch.arange(self.start, end, device=self.cache.device)
            page = self.table[0, pos // self.page_size]
            if self.start and self.backend == "torch":
                # SDPA's built-in causal mask is upper left. Queries in a
                # continuation align to the last tokens of the key history.
                history = torch.arange(end, device=self.cache.device)
                self.mask = history[None, :] <= pos[:, None]
                prefix = history[:self.start]
                pages = self.table[0, prefix // self.page_size]
                self.prefix_slots = pages.long() * self.page_size + prefix % self.page_size
            elif not self.start and self.backend == "flash":
                self.cu_seqlens = F.pad(self.lengths, (1, 0))
        else:
            pos = self.lengths.long() - 1
            page = self.table.gather(1, (pos // self.page_size).unsqueeze(1)).squeeze(1)
        self.slots = page.long() * self.page_size + pos % self.page_size

    def __call__(self, layer_idx, q, k, v):
        tokens = q.size(0)
        if not self.prefill and tokens != self.lengths.numel():
            raise ValueError("decode requires one token per sequence")
        if k.shape != (tokens, *self.cache.shape[-2:]) or v.shape != k.shape:
            raise ValueError("KV shape does not match the cache")
        if q.ndim != 3 or q.size(1) % k.size(1) or q.size(-1) != k.size(-1):
            raise ValueError("invalid Q heads or head dimension")
        if any(t.device != self.cache.device or t.dtype != self.cache.dtype for t in (q, k, v)):
            raise ValueError("QKV and cache must share device and dtype")
        if self.slots is None:
            self._bind_slots(tokens)
        if tokens != self.slots.numel():
            raise ValueError("batch shape changed between layers")

        kc, vc = self.cache[0, layer_idx], self.cache[1, layer_idx]
        if self.backend == "torch":
            kc.flatten(0, 1).index_copy_(0, self.slots, k)
            vc.flatten(0, 1).index_copy_(0, self.slots, v)
            if self.prefill:
                if self.start:
                    old_k = kc.flatten(0, 1).index_select(0, self.prefix_slots)
                    old_v = vc.flatten(0, 1).index_select(0, self.prefix_slots)
                    return _sdpa(q, torch.cat((old_k, k)), torch.cat((old_v, v)), mask=self.mask)
                return _sdpa(q, k, v, causal=True)
            return self._decode_reference(q, kc, vc)

        # Only the first chunk can attend entirely to local K/V. Continuations
        # and decode read updated pages on the store stream without appending.
        self.store(k, v, kc, vc, self.slots)
        if self.prefill and not self.start:
            return self.flash_prefill(
                q, k, v, self.cu_seqlens, self.cu_seqlens, tokens, tokens, causal=True
            )
        # P has one sequence with T queries. A has T sequences with one each.
        batch_dim = 0 if self.prefill else 1
        return self.flash_decode(
            q.unsqueeze(batch_dim), kc, vc, cache_seqlens=self.lengths,
            block_table=self.table, causal=True,
        ).squeeze(batch_dim)

    def _decode_reference(self, q, kc, vc):
        rows = []
        for i, length in enumerate(self.lengths.tolist()):
            pages = (length + self.page_size - 1) // self.page_size
            ids = self.table[i, :pages].long()
            k = kc.index_select(0, ids).flatten(0, 1)[:length]
            v = vc.index_select(0, ids).flatten(0, 1)[:length]
            # This query is the last token. All of its gathered history is visible.
            rows.append(_sdpa(q[i:i + 1], k, v, causal=False))
        return torch.cat(rows, dim=0)
