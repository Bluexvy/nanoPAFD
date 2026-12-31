#pragma once
#include "pipeline.cuh"
#include "wgmma.cuh"

namespace paf::moe::hopper {

template<int N>
__device__ __forceinline__ void consume(Storage& s, Workspace& ws, const Group& g,
                                       bool down, U32 steps, Cycle cycle) {
    Accumulator<N> acc{};
    #pragma unroll
    for (int i = 0; i < N/2; ++i)
        asm volatile("" : "+f"(acc.lo[i]), "+f"(acc.hi[i]));

    #pragma unroll 1
    for (U32 i = 0; i < steps; ++i) {
        const U32 idx = i & 1;
        wait_phase(&s.full[idx], cycle.full(i));
        acc.step(smem(s.stage[idx].w), smem(s.stage[idx].x));
        // step has waited for both halves. No producer may overwrite an
        // operand until every consumer thread has released this stage.
        arrive(&s.empty[idx]);
    }

    const bool shared = g.expert == experts;
    const U32 col = s.tile.column;
    // G1: gate and up have identical register coordinates. G2: the same
    // two registers represent consecutive 64-channel output stripes.
    #pragma unroll
    for (int j = 0; j < N/2; ++j) {
        const U32 row = token(threadIdx.x, j);
        if (row < g.rows) {
            const U32 c = channel(threadIdx.x, j);
            if (down) {
                const U32 q = shared ? g.base + row : ws.meta.route[g.base + row];
                Bf* dst = (shared ? ws.ds : ws.dr) + q * hidden + col * bn2;
                dst[c] = __float2bfloat16_rn(acc.lo[j]);
                dst[c + bn1] = __float2bfloat16_rn(acc.hi[j]);
            } else {
                const float gate = round_bf(acc.lo[j]);
                const float up = round_bf(acc.hi[j]);
                const float activated = round_bf(gate * sigmoid(gate));
                Bf* z = shared ? ws.zs : ws.zr;
                z[(g.base + row) * g.width + col * bn1 + c] = __float2bfloat16_rn(activated * up);
            }
        }
    }
}

struct Engine {
    using Params = Maps;
    using Storage = hopper::Storage;
    static constexpr U32 shared_rows = hopper_shared_bm;
    Cycle cycle;  // persists across tiles and requests in each CTA

    __device__ void init(Storage& s) {
        cycle = {0, true};
        if (threadIdx.x == 0) {
            #pragma unroll
            for (int i = 0; i < stage_count; ++i) {
                init_barrier(&s.full[i], group_threads + 1);
                init_barrier(&s.empty[i], group_threads);
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        }
        __syncthreads();
    }

    __device__ void run(Storage& s, Workspace& ws, const LayerView&, const Maps& maps) {
        while (true) {
            if (threadIdx.x == 0) s.tile = claim(ws.meta);
            __syncthreads();
            const Tile tile = s.tile;
            if (tile.phase == Phase::idle) return;
            const Group& g = ws.meta.group[tile.group];
            const bool down = tile.phase == Phase::down;
            const U32 steps = (down ? g.width : hidden) / bk;
            const U32 n = token_width(g.rows);
            if (threadIdx.x >= group_threads) {
                produce(s, ws, maps, g, down, n, steps, cycle);
            } else {
                // Uniform branch across the entire aligned warpgroup.
                switch (n) {
                    case 8:  consume<8>(s, ws, g, down, steps, cycle); break;
                    case 16: consume<16>(s, ws, g, down, steps, cycle); break;
                    case 32: consume<32>(s, ws, g, down, steps, cycle); break;
                    default: consume<48>(s, ws, g, down, steps, cycle);
                }
            }
            cycle = cycle.next(steps);
            __syncthreads();
            if (threadIdx.x == 0 && !down) publish(ws.meta, tile.group);
        }
    }
};

}  // namespace paf::moe::hopper
