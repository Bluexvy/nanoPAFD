#pragma once
#include "../scheduler/tile_scheduler.cuh"
#include <cuda_bf16.h>
#include <mma.h>

namespace paf::moe {

using Bf = __nv_bfloat16;
constexpr int threads = 256;
static_assert(threads / 32 * 16 == bn2 && bn1 * 2 == bn2);

struct Workspace {
    Metadata meta;
    Bf zr[cap * topk * routed_width];
    Bf zs[cap * shared_width];
    Bf dr[cap * topk * hidden];
    Bf ds[cap * hidden];
};
static_assert(offsetof(Workspace, zr) == 8 * 1024 && offsetof(Workspace, zs) == 1416 * 1024);
static_assert(offsetof(Workspace, dr) == 2824 * 1024 && offsetof(Workspace, ds) == 4872 * 1024);
static_assert(sizeof(Workspace) == local_bytes);

struct Scratch {
    alignas(32) Bf a[bm * bk];
    alignas(32) float c[bm * bn2];
    Tile tile;
};

__device__ inline U32 source_row(const Metadata& m, const Group& g, U32 i) {
    return g.expert == experts ? g.base + i : m.route[g.base + i] / topk;
}

__device__ inline float sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ inline float round_bf(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

// One warp per input row. This gate belongs to the shared expert alone.
__device__ inline void shared_gate(Metadata& m, const Bf* x, const LayerView& w) {
    const Bf* gate = static_cast<const Bf*>(w.shared_gate);
    const U32 lane = threadIdx.x & 31;
    for (U32 row = (blockIdx.x * threads + threadIdx.x) / 32;
         row < m.req.rows; row += gridDim.x * (threads / 32)) {
        float dot = 0;
        for (U32 k = lane; k < hidden; k += 32)
            dot = fmaf(__bfloat162float(x[row * hidden + k]), __bfloat162float(gate[k]), dot);
        for (int i = 16; i; i /= 2)
            dot += __shfl_down_sync(0xffffffffu, dot, i);
        if (lane == 0) m.gate[row] = sigmoid(dot);
    }
}

namespace wmma = nvcuda::wmma;

// Both phases use eight warps, 16 rows by 128 columns per CTA. The weights
// are contiguous [N,K] in memory, interpreted as column-major [K,N] by MMA.
// Stage only A in shared memory, gathering X directly for the first phase.
template<bool down>
__device__ inline void project(Scratch& s, Workspace& ws, const LayerView& w, const Bf* x) {
    const Tile tile = s.tile;
    const Group& g = ws.meta.group[tile.group];
    const bool shared = g.expert == experts;
    const U32 d = g.width;
    const U32 warp = threadIdx.x / 32;
    Bf* z = shared ? ws.zs : ws.zr;
    const U32 kdim = down ? d : hidden;
    const Bf* weight;
    if constexpr (down) {
        weight = shared ? static_cast<const Bf*>(w.shared_down)
                        : static_cast<const Bf*>(w.routed_down) + g.expert * hidden * d;
        weight += (tile.column * bn2 + warp * 16) * d;
    } else {
        weight = shared ? static_cast<const Bf*>(w.shared_gate_up)
                        : static_cast<const Bf*>(w.routed_gate_up) + g.expert * 2 * d * hidden;
        // Warps 0..3 compute gate and warps 4..7 compute up.
        weight += (tile.column * bn1 + (warp & 3) * 16 + (warp >= 4 ? d : 0)) * hidden;
    }

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    // One uint4 = eight BF16 elements. Pad the M tail in shared memory only.
    const U32 row = threadIdx.x / (bk / 8);
    const U32 k0 = threadIdx.x * 8 % bk;
    const Bf* src = nullptr;
    if (row < g.rows)
        src = down ? z + (g.base + row) * d : x + source_row(ws.meta, g, row) * hidden;

    #pragma unroll 1
    for (U32 base = 0; base < kdim; base += bk) {
        if (row < bm) {
            const uint4 v = src ? *reinterpret_cast<const uint4*>(src + base + k0)
                                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s.a)[threadIdx.x] = v;
        }
        __syncthreads();
        #pragma unroll
        for (U32 k = 0; k < bk; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, Bf, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, Bf, wmma::col_major> b;
            wmma::load_matrix_sync(a, s.a + k, bk);
            wmma::load_matrix_sync(b, weight + base + k, kdim);
            wmma::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }
    wmma::store_matrix_sync(s.c + warp * 16, acc, bn2, wmma::mem_row_major);
    __syncthreads();

    if constexpr (down) {
        Bf* dst = shared ? ws.ds : ws.dr;
        for (U32 j = threadIdx.x; j < g.rows * bn2; j += threads) {
            const U32 index = g.base + j / bn2;
            const U32 q = shared ? index : ws.meta.route[index];
            dst[q * hidden + tile.column * bn2 + j % bn2] = __float2bfloat16_rn(s.c[j]);
        }
    } else {
        for (U32 j = threadIdx.x; j < g.rows * bn1; j += threads) {
            const U32 i = j / bn1, col = j % bn1;
            const float gate = round_bf(s.c[i * bn2 + col]);
            const float up = round_bf(s.c[i * bn2 + col + bn1]);
            const float activated = round_bf(gate * sigmoid(gate));
            z[(g.base + i) * d + tile.column * bn1 + col] = __float2bfloat16_rn(activated * up);
        }
    }
}

__device__ inline void run_tiles(Scratch& s, Workspace& ws, const LayerView& w, const Bf* x) {
    while (true) {
        if (threadIdx.x == 0) s.tile = claim(ws.meta);
        __syncthreads();
        const Tile tile = s.tile;
        if (tile.phase == Phase::idle) return;
        if (tile.phase == Phase::gate_up)
            project<false>(s, ws, w, x);
        else
            project<true>(s, ws, w, x);
        __syncthreads();
        if (threadIdx.x == 0 && tile.phase == Phase::gate_up)
            publish(ws.meta, tile.group);
    }
}

// D_r is already scattered by q = token * topk + rank. A single remote
// store per output component, with residual addition left to the A worker.
__device__ inline void combine(const Workspace& ws, const Bf* p, Bf* remote) {
    for (U32 i = blockIdx.x * threads + threadIdx.x; i < ws.meta.req.rows * hidden;
         i += gridDim.x * threads) {
        const U32 t = i / hidden, col = i % hidden;
        float y = 0;
        #pragma unroll
        for (U32 j = 0; j < topk; ++j) {
            const U32 q = t * topk + j;
            y = fmaf(__bfloat162float(ws.dr[q * hidden + col]), __bfloat162float(p[q]), y);
        }
        y = fmaf(__bfloat162float(ws.ds[i]), ws.meta.gate[t], y);
        remote[i] = __float2bfloat16_rn(y);
    }
}

}  // namespace paf::moe
