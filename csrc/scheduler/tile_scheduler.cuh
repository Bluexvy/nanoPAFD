#pragma once
#include "request_scheduler.cuh"

#if defined(__CUDACC__)
# define PAF_TILE __device__
#else
# include <atomic>
# include <bit>
# define PAF_TILE
#endif

namespace paf::moe {

enum class Phase : U32 { idle, gate_up, down };
struct Tile {
    Phase phase;
    U32 group, column;
};

#if defined(__CUDACC__)
namespace orders = cuda;
using Counter = cuda::atomic_ref<U32, cuda::thread_scope_device>;
__device__ inline U32 low_bit(U32 x) { return U32(__ffs(x) - 1); }
#else
namespace orders = std;
using Counter = std::atomic_ref<U32>;
inline U32 low_bit(U32 x) { return std::countr_zero(x); }
#endif

// Called after the whole CTA has stored its slice of Z. The RMW chain
// collects all producers before the last one advertises the group.
PAF_TILE inline void publish(Metadata& m, U32 group) {
    auto& s = m.state[group];
    const U32 filled = Counter(s.filled).fetch_add(1, orders::memory_order_acq_rel) + 1;
    if (filled == m.group[group].width / bn1) {
        Counter(s.ready_mask).store((1u << n2) - 1, orders::memory_order_release);
        Counter(m.req.ready_groups[group / 32]).fetch_or(1u << (group % 32),
                                                        orders::memory_order_release);
    }
}

PAF_TILE inline Tile claim(Metadata& m, U32 worker) {
    const Request& r = m.req;
    // Rotate the starting word and bit across CTAs. The common no-G2 path
    // now reads three index words regardless of how many groups are active.
    U32 w = worker % group_words;
    const U32 preferred = ~0u << (worker % 32);
    for (U32 i = 0; i < group_words; ++i) {
        Counter word(m.req.ready_groups[w]);
        U32 candidates = word.load(orders::memory_order_acquire);
        while (candidates) {
            U32 tail = candidates & preferred;
            const U32 bit = low_bit(tail ? tail : candidates);
            const U32 flag = 1u << bit;
            candidates &= ~flag;
            const U32 g = 32 * w + bit;
            // A bitmap snapshot may be stale. Only a successful per-group
            // mask CAS owns a G2 tile, and only its final winner clears the
            // index bit. Each group publishes exactly once per batch.
            Counter mask(m.state[g].ready_mask);
            U32 bits = mask.load(orders::memory_order_relaxed);
            while (bits) {
                const U32 left = bits & (bits - 1);
                if (mask.compare_exchange_weak(bits, left, orders::memory_order_acq_rel,
                                               orders::memory_order_relaxed)) {
                    if (!left) word.fetch_and(~flag, orders::memory_order_relaxed);
                    return {Phase::down, g, low_bit(bits)};
                }
            }
        }
        if (++w == group_words) w = 0;
    }

    const U32 t = Counter(m.req.next_g1).fetch_add(1, orders::memory_order_relaxed);
    const U32 first_routed = r.shared_groups * n1s;
    if (t < first_routed) return {Phase::gate_up, t / n1s, t % n1s};
    const U32 j = t - first_routed;
    const U32 g = r.shared_groups + j / n1r;
    if (g < r.groups) return {Phase::gate_up, g, j % n1r};

    // All G1 tiles are already issued. A still-running G1 publisher always
    // calls claim again, so even the last group is drained before grid.sync().
    return {Phase::idle, 0, 0};
}

#if defined(__CUDACC__)
__device__ inline Tile claim(Metadata& m) { return claim(m, blockIdx.x); }
#endif

}  // namespace paf::moe
#undef PAF_TILE
