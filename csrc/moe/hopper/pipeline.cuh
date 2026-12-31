#pragma once
#include <cuda.h>
#include "layout.cuh"
#include "../tiles.cuh"

namespace paf::moe::hopper {

struct Maps {
    CUtensorMap weight[num_layers][map_count];
};
static_assert(sizeof(Maps) + sizeof(ServiceArgs) + 128 <= 32764);

struct alignas(swizzle_alignment) Stage {
    Bf w[2 * bn1 * bk];  // two 64x64 BF16 TMA tiles
    uint4 x[hopper_shared_bm * (bk/8)];
};
static_assert(offsetof(Stage, x) == tile_bytes && sizeof(Stage) == 22 * 1024);
struct Storage {
    Stage stage[stage_count];
    U64 full[stage_count], empty[stage_count];
    Tile tile;
};
static_assert(sizeof(Storage) <= 48 * 1024);
static_assert(threads == 2 * group_threads);

__device__ __forceinline__ U32 smem(const void* ptr) {
    return static_cast<U32>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void init_barrier(U64* bar, U32 count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(smem(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void arrive(U64* bar) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
                 :: "r"(smem(bar)) : "memory");
}

__device__ __forceinline__ void wait_phase(U64* bar, U32 phase) {
    U32 done;
    do {
        asm volatile("{ .reg .pred p;\n"
                     "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n"
                     "selp.u32 %0, 1, 0, p; }"
                     : "=r"(done) : "r"(smem(bar)), "r"(phase) : "memory");
    } while (!done);
}

__device__ __forceinline__ void load_weight(Bf* dst, const CUtensorMap* map,
                                             U32 k, U32 row, U64* bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes "
                 "[%0], [%1, {%2, %3}], [%4];"
                 :: "r"(smem(dst)), "l"(map), "r"(k), "r"(row), "r"(smem(bar)) : "memory");
}

__device__ __forceinline__ void produce(Storage& s, Workspace& ws, const Maps& maps,
                                       const Group& g, bool down, U32 n, U32 steps,
                                       Cycle cycle) {
    const U32 tid = threadIdx.x - group_threads;
    const Window win = window(g, s.tile.column, down);
    const CUtensorMap* map = &maps.weight[ws.meta.req.layer][win.map];
    const Bf* z = g.expert == experts ? ws.zs : ws.zr;
    const U32 vec = tid % 8;
    // One warpgroup gathers up to 16 rows per round. Routed X rows can
    // belong to different peer allocations. Resolve each row just once.
    const Bf* rows[hopper_shared_bm / bm];
    #pragma unroll
    for (U32 j = 0; j < hopper_shared_bm / bm; ++j) {
        const U32 row = tid / 8 + bm * j;
        rows[j] = nullptr;
        if (row < g.rows)
            rows[j] = down ? z + (g.base + row) * g.width
                           : ws.meta.req.row<Bf>(source_row(ws.meta, g, row)).x;
    }

    #pragma unroll 1
    for (U32 i = 0; i < steps; ++i) {
        const U32 idx = i & 1;
        Stage& stage = s.stage[idx];
        U64* full = &s.full[idx];
        if (cycle.reused(i)) wait_phase(&s.empty[idx], cycle.empty(i));
        if (tid == 0) {
            // One transaction arrival (both weight halves), in addition
            // to the 128 release arrivals from the activation gather.
            asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                         :: "r"(smem(full)), "r"(tile_bytes) : "memory");
            load_weight(stage.w, map, i * bk, win.first, full);
            load_weight(stage.w + bn1 * bk, map, i * bk, win.second, full);
        }
        #pragma unroll
        for (U32 j = 0; j < hopper_shared_bm / bm; ++j) {
            const U32 row = tid / 8 + bm * j;
            if (row < n) {
                // Do not read past a short group into an unpublished Z.
                const uint4 data = rows[j] ? *reinterpret_cast<const uint4*>(
                    rows[j] + i * bk + vec * 8) : make_uint4(0, 0, 0, 0);
                stage.x[swizzled_vector(row, vec)] = data;
            }
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        arrive(full);
    }
}

}  // namespace paf::moe::hopper
