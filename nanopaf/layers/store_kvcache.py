"""Direct paged store into A's memory from either P or A."""

import triton
import triton.language as tl


@triton.jit
def _store_kv(K, V, KC, VC, Slots, stride_k, stride_v, width: tl.constexpr,
              capacity, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    slot = tl.load(Slots + row)  # int64 offsets into potentially large pools
    if (slot < 0) | (slot >= capacity):
        return
    cols = tl.arange(0, BLOCK)
    valid = cols < width
    key = tl.load(K + row * stride_k + cols, mask=valid, other=0.)
    value = tl.load(V + row * stride_v + cols, mask=valid, other=0.)
    offsets = slot * width + cols
    tl.store(KC + offsets, key, mask=valid)
    tl.store(VC + offsets, value, mask=valid)


def store_kvcache(k, v, kc, vc, slots):
    # Keep the original row strides for views into a fused QKV projection.
    k, v = k.flatten(1), v.flatten(1)
    if k.stride(1) != 1:
        k = k.contiguous()
    if v.stride(1) != 1:
        v = v.contiguous()
    width = k.shape[1]
    _store_kv[(k.shape[0],)](
        k, v, kc, vc, slots, k.stride(0), v.stride(0), width,
        kc.shape[0] * kc.shape[1], BLOCK=triton.next_power_of_2(width),
    )
