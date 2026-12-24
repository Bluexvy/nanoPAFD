#pragma once
#include "../protocol.cuh"
#include <cuda/atomic>

namespace paf::moe {

constexpr U32 bm = 16, bn1 = 64, bn2 = 128, bk = 64;
constexpr U32 routed_width = 1408, shared_width = 5632;
constexpr U32 n1r = routed_width / bn1, n1s = shared_width / bn1, n2 = hidden / bn2;
static_assert(n1r == 22 && n1s == 88 && n2 == 16);
static_assert(experts + (cap * topk - experts) / bm + cap / bm <= max_blocks);

// A row group refers to *compact* rows in Z, even for a partial final tile.
// Expert 60 is internal to this kernel and never appears in the packet.
struct alignas(32) Group {
    U32 expert, base, rows, width;
};

struct alignas(16) GroupState {
    U32 filled, ready_mask;
};

struct Request {
    U64 expected[max_peers][slots], call_id;
    U32 live_mask, next_peer, next_slot[max_peers];
    U32 peer, slot, layer, rows;
    Op op;
    bool failed;
    U32 shared_groups, groups, next_g1;
};

struct alignas(128) Metadata {
    Request req;
    unsigned char reserved[256 - sizeof(Request)];
    alignas(128) U32 count[experts];
    alignas(128) U32 start[experts + 1];
    alignas(128) U32 cursor[experts];
    alignas(128) U32 route[cap * topk];
    Group group[max_blocks];
    GroupState state[max_blocks];
    float gate[cap];
};
static_assert(offsetof(Metadata, route) == 1024 && offsetof(Metadata, group) == 3072);
static_assert(offsetof(Metadata, state) == 6144 && offsetof(Metadata, gate) == 7680);
static_assert(sizeof(Metadata) == 8192);

// Run once per batch by the polling lane. At most 512 routes, no storage
// padded to per-expert capacity and no expansion of X.
__device__ inline bool plan(Metadata& m, const U32* ids) {
    Request& r = m.req;
    for (U32 e = 0; e < experts; ++e) m.count[e] = 0;
    for (U32 q = 0; q < r.rows * topk; ++q) {
        if (ids[q] >= experts) return false;
        ++m.count[ids[q]];
    }
    m.start[0] = 0;
    for (U32 e = 0; e < experts; ++e) {
        m.start[e + 1] = m.start[e] + m.count[e];
        m.cursor[e] = m.start[e];
    }
    for (U32 q = 0; q < r.rows * topk; ++q)
        m.route[m.cursor[ids[q]]++] = q;

    // Issue shared first so its longer down projections can overlap routed work.
    r.shared_groups = (r.rows + bm - 1) / bm;
    r.groups = 0;
    r.next_g1 = 0;
    for (U32 i = 0; i <= experts; ++i) {
        const U32 e = i == 0 ? experts : i - 1;
        const U32 count = i == 0 ? r.rows : m.count[e];
        const U32 base = i == 0 ? 0 : m.start[e];
        for (U32 j = 0; j < count; j += bm) {
            const U32 rows = count - j < bm ? count - j : bm;
            m.group[r.groups] = {e, base + j, rows, i == 0 ? shared_width : routed_width};
            m.state[r.groups++] = {0, 0};
        }
    }
    return true;
}

enum class Phase : U32 { idle, gate_up, down };
struct Tile {
    Phase phase;
    U32 group, column;
};

using Counter = cuda::atomic_ref<U32, cuda::thread_scope_device>;

// Called by a CTA's leader after the entire CTA has stored its slice of Z.
// The RMW chain collects all producers before the last one publishes G2.
__device__ inline void publish(Metadata& m, U32 group) {
    auto& s = m.state[group];
    const U32 filled = Counter(s.filled).fetch_add(1, cuda::memory_order_acq_rel) + 1;
    if (filled == m.group[group].width / bn1)
        Counter(s.ready_mask).store((1u << n2) - 1, cuda::memory_order_release);
}

__device__ inline Tile claim(Metadata& m) {
    const Request& r = m.req;
    // Never park a CTA waiting for an unfinished group. The G2 mask grants
    // ownership of each 128-column down tile to exactly one CTA.
    U32 g = blockIdx.x % r.groups;
    for (U32 i = 0; i < r.groups; ++i) {
        Counter mask(m.state[g].ready_mask);
        U32 bits = mask.load(cuda::memory_order_relaxed);
        while (bits != 0) {
            if (mask.compare_exchange_weak(bits, bits & (bits - 1),
                                           cuda::memory_order_acq_rel,
                                           cuda::memory_order_relaxed))
                return {Phase::down, g, U32(__ffs(bits) - 1)};
        }
        if (++g == r.groups) g = 0;
    }

    const U32 t = Counter(m.req.next_g1).fetch_add(1, cuda::memory_order_relaxed);
    const U32 first_routed = r.shared_groups * n1s;
    if (t < first_routed) return {Phase::gate_up, t / n1s, t % n1s};
    const U32 j = t - first_routed;
    g = r.shared_groups + j / n1r;
    if (g < r.groups) return {Phase::gate_up, g, j % n1r};

    // All G1 tiles are already issued. A still-running G1 publisher always
    // calls claim again, so even the last group is drained before grid.sync().
    return {Phase::idle, 0, 0};
}

}  // namespace paf::moe
