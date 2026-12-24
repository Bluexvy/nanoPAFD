"""Prefill routed experts. All variable-length routing decisions stay on device."""

import torch
import triton
import triton.language as tl


@triton.jit
def _project(X, W, Y, Routes, Starts, TileEnds, E: tl.constexpr, PAD: tl.constexpr,
             K: tl.constexpr, N: tl.constexpr, TOPK: tl.constexpr, GATE_UP: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # TileEnds is an inclusive prefix sum of tile counts. Empty experts occupy
    # no grid rows. Skip excess CTAs without reading the actual total on CPU.
    tile = tl.program_id(0)
    experts = tl.arange(0, PAD)
    ends = tl.load(TileEnds + experts, experts < E, other=2147483647)
    e = tl.sum((ends <= tile).to(tl.int32), 0)
    if e >= E:
        return
    first = tl.load(TileEnds + e - 1, e > 0, other=0)
    row = tl.load(Starts + e) + (tile - first) * BM + tl.arange(0, BM)
    valid = row < tl.load(Starts + e + 1)
    route = tl.load(Routes + row, valid, other=0).to(tl.int32)
    # Z stays in compact expert order. Gather the original token for gate/up,
    # scatter the down result back to its (token, top-k rank) destination.
    src = route // TOPK if GATE_UP else row
    dst = row if GATE_UP else route
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    base = W + e * (2 if GATE_UP else 1) * N * K
    acc = tl.zeros((BM, BN), tl.float32)
    if GATE_UP:
        up = tl.zeros((BM, BN), tl.float32)
    for start in range(0, K, BK):
        k = start + tl.arange(0, BK)
        x = tl.load(X + src[:, None] * K + k[None, :], valid[:, None], other=0.)
        w = base + col[:, None] * K + k[None, :]
        acc = tl.dot(x, tl.trans(tl.load(w)), acc)
        if GATE_UP:
            up = tl.dot(x, tl.trans(tl.load(w + N * K)), up)
    if GATE_UP:
        # Round the linear projections and SiLU just as in the Torch path.
        gate = acc.to(X.dtype.element_ty).to(tl.float32)
        y = (gate * tl.sigmoid(gate)).to(X.dtype.element_ty) * up.to(X.dtype.element_ty)
    else:
        y = acc
    tl.store(Y + dst[:, None] * N + col[None, :], y, valid[:, None])


@triton.jit
def _reduce(Down, Probs, Out, H: tl.constexpr, TOPK: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for j in tl.static_range(TOPK):
        q = token * TOPK + j
        weight = tl.load(Probs + q).to(tl.float32)
        value = tl.load(Down + q * H + col, col < H, other=0.)
        acc += value.to(tl.float32) * weight
    tl.store(Out + token * H + col, acc, col < H)


def grouped_routed(x, ids, probs, gate_up, down):
    """Gather -> fused gate/up + SwiGLU -> down + scatter -> FP32 weighted sum."""
    tokens, h = x.shape
    e, _, width = down.shape
    topk = ids.size(1)
    if (not tokens or not topk or h % 16 or width % 16 or ids.shape != (tokens, topk)
            or probs.shape != ids.shape or gate_up.shape != (e, 2 * width, h)
            or down.shape != (e, h, width) or ids.dtype != torch.int32
            or x.dtype not in (torch.float16, torch.bfloat16)
            or any(t.dtype != x.dtype for t in (gate_up, down, probs))
            or any(not t.is_contiguous() or t.device != x.device
                   for t in (x, ids, probs, gate_up, down))):
        raise ValueError("expected contiguous FP16/BF16 MoE tensors, 16-aligned widths and int32 ids")

    # Sort route indices, never weights. All metadata has shape determined by
    # the input sizes alone, including for skewed routing and inactive experts.
    bm = 16
    flat, routes = ids.view(-1).sort()
    edges = torch.arange(e + 1, device=x.device, dtype=ids.dtype)
    starts = torch.searchsorted(flat, edges, out_int32=True)
    tile_ends = ((starts.diff() + bm - 1) // bm).cumsum(0, dtype=torch.int32)
    # Each occupied expert costs one initial row tile, then one per BM routes.
    count = ids.numel()
    groups = min(count, e + (count - e) // bm)

    def project(src, weights, n, gate):
        k = src.size(1)
        bn = 64 if n % 64 == 0 else 16
        bk = 32 if k % 32 == 0 else 16
        dst = x.new_empty((count, n))
        _project[(groups, n // bn)](
            src, weights, dst, routes, starts, tile_ends, e, triton.next_power_of_2(e),
            k, n, topk, gate, bm, bn, bk,
        )
        return dst

    z = project(x, gate_up, width, True)
    values = project(z, down, h, False)
    result = torch.empty((tokens, h), device=x.device, dtype=torch.float32)
    _reduce[(tokens, triton.cdiv(h, 256))](values, probs, result, h, topk, 256)
    return result
