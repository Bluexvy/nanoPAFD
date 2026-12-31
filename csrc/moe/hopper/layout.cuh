#pragma once
#include "../../scheduler/request_scheduler.cuh"

#if defined(__CUDACC__)
#define PAF_LAYOUT __host__ __device__
#else
#define PAF_LAYOUT
#endif

namespace paf::moe::hopper {

// WGMMA computes W[64,K] @ X[tokens,K]^T. The fixed M axis is features,
// not tokens. Both inputs use physical row-major, K-contiguous BF16.
static_assert(bk == 64 && bn1 == 64 && bn2 == 128 && bm == 16 && hopper_shared_bm == 48);
constexpr U32 group_threads = 128;
constexpr U32 half_bytes = bn1 * bk * 2;
constexpr U32 tile_bytes = 2 * half_bytes;
constexpr U32 stage_count = 2;
constexpr U32 swizzle_alignment = 1024;
static_assert(stage_count == 2 && hidden % (stage_count * bk) == 0 && routed_width % (stage_count * bk) == 0 &&
              shared_width % (stage_count * bk) == 0);

// Every tile makes an integer number of trips around the ring. A routed
// G2 has 22 K steps, so it flips both stages' phases (11 uses per stage).
struct Cycle {
    U32 start;
    bool fresh;

    PAF_LAYOUT constexpr U32 full(U32 step) const { return start ^ ((step / stage_count) & 1); }
    PAF_LAYOUT constexpr U32 empty(U32 step) const { return full(step) ^ 1; }
    PAF_LAYOUT constexpr bool reused(U32 step) const { return !fresh || step >= stage_count; }
    PAF_LAYOUT constexpr Cycle next(U32 steps) const { return {full(steps), false}; }
};

PAF_LAYOUT constexpr U32 token_width(U32 rows) {
    return rows <= 8 ? 8 : rows <= 16 ? 16 : rows <= 32 ? 32 : 48;
}

// The hardware TMA swizzle XORs the 16-byte vector index within a 128-byte
// row with the low three bits of that row. X must match the same GMMA layout.
PAF_LAYOUT constexpr U32 swizzled_vector(U32 row, U32 vec) {
    return row * 8 + (vec ^ (row & 7));
}

// K-major SW128. Each base starts at a full 1024-byte swizzle period.
// The LBO and SBO fields are 16-byte units. Add k/8 for a K16 sub-fragment.
PAF_LAYOUT constexpr U64 descriptor(U32 base) {
    return (U64{1} << 62) | (U64{64} << 32) | (U64{1} << 16) | ((base >> 4) & 0x3fff);
}

// FP32 SS accumulator layout for m64nNk16. Map directly back to token-major
// output without materializing a transposed global tensor.
PAF_LAYOUT constexpr U32 channel(U32 tid, U32 reg) {
    return (tid / 32) * 16 + ((tid / 4) & 7) + ((reg & 2) * 4);
}
PAF_LAYOUT constexpr U32 token(U32 tid, U32 reg) {
    return (reg / 4) * 8 + (tid & 3) * 2 + (reg & 1);
}

enum MapId : U32 { routed_gu, routed_down, shared_gu, shared_down, map_count };
struct Window {
    MapId map;
    U32 first, second;
};

// Flatten expert and channel axes, not K. G1 gate/up halves are d rows
// apart. G2 computes two consecutive sets of 64 output channels.
PAF_LAYOUT constexpr Window window(const Group& g, U32 column, bool down) {
    const bool shared = g.expert == experts;
    const U32 expert = shared ? 0 : g.expert;
    if (down) {
        const U32 start = expert * hidden + column * bn2;
        return {shared ? shared_down : routed_down, start, start + bn1};
    }
    const U32 start = expert * 2 * g.width + column * bn1;
    return {shared ? shared_gu : routed_gu, start, start + g.width};
}

}  // namespace paf::moe::hopper
#undef PAF_LAYOUT
