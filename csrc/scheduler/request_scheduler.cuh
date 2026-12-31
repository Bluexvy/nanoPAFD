#pragma once
#include "../protocol.cuh"

// The host regression passes ordinary loads/stores for the signal operations.
// The persistent grid passes system-scope acquire/release on the same paths.
#if defined(__CUDACC__)
# define PAF_SCHED __device__
#else
# define PAF_SCHED
#endif

namespace paf::moe {

constexpr U32 bm = 16, bn1 = 64, bn2 = 128, bk = 64;
constexpr U32 hopper_shared_bm = 48;
static_assert(hopper_shared_bm >= bm);  // the WMMA group bound covers both plans
constexpr U32 routed_width = 1408, shared_width = 5632;
constexpr U32 n1r = routed_width / bn1, n1s = shared_width / bn1, n2 = hidden / bn2;
constexpr U32 group_words = (max_blocks + 31) / 32;
static_assert(group_words == 3);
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

// One part per claimed peer. A second part is only admitted at the same
// layer, so all groups in the combined plan use a single weight table entry.
struct Part {
    const unsigned char* packet;
    unsigned char* output;
    U32 peer, slot, rows;

    PAF_SCHED const Header& header() const { return *reinterpret_cast<const Header*>(packet); }
    PAF_SCHED const U32* ids() const {
        return reinterpret_cast<const U32*>(packet + ids_off(rows));
    }
};

template<class T>
struct Row {
    const T *x, *probs;
    T* y;
};

struct Request {
    U64 expected[max_peers][slots], call_id;
    U32 live_mask, next_peer, next_slot[max_peers];
    Part parts[max_peers];
    U32 size, layer, rows;
    Op op;
    bool failed;
    U32 shared_groups, groups, next_g1, total_g1;
    U32 pending_groups;  // includes unpublished groups until their last G2 claim
    U32 ready_groups[group_words];

    // X and coefficients remain in their original packets. Only the packed
    // Z, down projections and route map use the logical concatenated index.
    template<class T>
    PAF_SCHED Row<T> row(U32 t) const {
        static_assert(sizeof(T) == 2 && max_peers == 2);
        const bool second = t >= parts[0].rows;
        const Part& part = parts[second];
        if (second) t -= parts[0].rows;
        return {reinterpret_cast<const T*>(part.packet + x_off) + t * hidden,
                reinterpret_cast<const T*>(part.packet + prob_off(part.rows)) + t * topk,
                reinterpret_cast<T*>(part.output) + t * hidden};
    }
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

PAF_SCHED inline U32 source_row(const Metadata& m, const Group& g, U32 i) {
    return g.expert == experts ? g.base + i : m.route[g.base + i] / topk;
}

PAF_SCHED inline void initialize(Request& r, const ServiceArgs& args) {
    r.next_peer = 0;
    r.live_mask = 0;
    for (U32 p = 0; p < max_peers; ++p) {
        if (args.peers[p].input) r.live_mask |= 1u << p;
        r.next_slot[p] = 0;
        for (U32 s = 0; s < slots; ++s) r.expected[p][s] = 1;
    }
}

// Read only the next eligible slot of this peer. Do not bypass its head
// to get a match from the other slot. Peeking never advances the cursors.
template<class Load>
PAF_SCHED inline bool peek(const Request& r, const ServiceArgs& args, U32 p, Part& part, Load load) {
    if (!(r.live_mask & (1u << p))) return false;
    const Peer& peer = args.peers[p];
    for (U32 j = 0; j < slots; ++j) {
        const U32 s = (r.next_slot[p] + j) % slots;
        if (load(ready(peer.input, s)) != r.expected[p][s]) continue;
        part = {peer.input + in_off(s), peer.output + out_off(s), p, s, 0};
        return true;
    }
    return false;
}

// A bad candidate must leave the first peer's histogram intact. The bad
// packet stays pending and will receive its own error on the next poll.
PAF_SCHED inline bool count_routes(Metadata& m, const Part& part) {
    const U32* ids = part.ids();
    for (U32 q = 0; q < part.rows * topk; ++q) {
        if (ids[q] >= experts) {
            while (q > 0) --m.count[ids[--q]];
            return false;
        }
        ++m.count[ids[q]];
    }
    return true;
}

PAF_SCHED inline void plan(Metadata& m, U32 shared_bm = bm) {
    Request& r = m.req;
    m.start[0] = 0;
    for (U32 e = 0; e < experts; ++e) {
        m.start[e + 1] = m.start[e] + m.count[e];
        m.cursor[e] = m.start[e];
    }
    U32 base_q = 0;
    for (U32 i = 0; i < r.size; ++i) {
        const Part& part = r.parts[i];
        const U32* ids = part.ids();
        for (U32 q = 0; q < part.rows * topk; ++q)
            m.route[m.cursor[ids[q]]++] = base_q + q;
        base_q += part.rows * topk;
    }

    // Issue shared first so its longer down projections can overlap routed work.
    r.groups = 0;
    r.next_g1 = 0;
    for (U32 w = 0; w < group_words; ++w) r.ready_groups[w] = 0;
    for (U32 i = 0; i <= experts; ++i) {
        const U32 e = i == 0 ? experts : i - 1;
        const U32 count = i == 0 ? r.rows : m.count[e];
        const U32 base = i == 0 ? 0 : m.start[e];
        const U32 step = i == 0 ? shared_bm : bm;
        for (U32 j = 0; j < count; j += step) {
            const U32 rows = count - j < step ? count - j : step;
            m.group[r.groups] = {e, base + j, rows, i == 0 ? shared_width : routed_width};
            m.state[r.groups++] = {0, 0};
        }
        if (i == 0) r.shared_groups = r.groups;
    }
    r.total_g1 = r.shared_groups * n1s + (r.groups - r.shared_groups) * n1r;
    r.pending_groups = r.groups;
}

template<class Load>
PAF_SCHED inline bool poll(Metadata& m, const ServiceArgs& args, Load load, U32 shared_bm = bm) {
    Request& r = m.req;
    Part& a = r.parts[0];
    for (U32 i = 0; i < max_peers; ++i) {
        const U32 p = (r.next_peer + i) % max_peers;
        if (!peek(r, args, p, a, load)) continue;
        r.next_peer = (p + 1) % max_peers;
        r.next_slot[p] = (a.slot + 1) % slots;
        r.size = 1;
        const Header& h = a.header();
        r.failed = !valid(h, a.slot, r.expected[p][a.slot]);
        r.op = r.failed ? Op::probe : h.op;
        r.call_id = h.call_id;
        if (r.op == Op::stop) r.live_mask &= ~(1u << p);
        if (r.op != Op::moe) return true;

        r.rows = a.rows = U32(h.rows);
        r.layer = U32(h.layer);
        for (U32 e = 0; e < experts; ++e) m.count[e] = 0;
        if (!count_routes(m, a)) {
            r.failed = true;
            return true;
        }

        // One non-blocking look at the other peer. Alternate which peer
        // gets first choice even after a pair has been serviced together.
        Part& b = r.parts[1];
        const U32 other = r.next_peer;
        if (args.merge == 1 && r.rows < cap && peek(r, args, other, b, load)) {
            const Header& candidate = b.header();
            if (valid(candidate, b.slot, r.expected[other][b.slot]) &&
                candidate.op == Op::moe && candidate.layer == r.layer &&
                candidate.rows <= cap - r.rows) {
                b.rows = U32(candidate.rows);
                if (count_routes(m, b)) {
                    r.next_slot[other] = (b.slot + 1) % slots;
                    r.size = 2;
                    r.rows += b.rows;
                }
            }
        }
        plan(m, shared_bm);
        return true;
    }
    return false;
}

// CTA 0 lane 0 is the sole counter owner and reader until the grid exits.
// A reads a snapshot in its own output slot after acquiring the done flag.
PAF_SCHED inline void control_reply(const Request& r, const ServiceArgs& args) {
    auto* out = reinterpret_cast<U64*>(r.parts[0].output);
    out[0] = r.call_id;
    if (r.op == Op::stats)
        for (U32 i = 0; i < 4; ++i) out[i + 1] = args.stats ? args.stats[i] : 0;
}

// Called only after the whole grid has finished writing both destinations.
template<class Store>
PAF_SCHED inline void complete(Request& r, const ServiceArgs& args, Store store) {
    if (r.op == Op::moe && !r.failed && args.stats) {
        args.stats[0] += r.size;
        args.stats[1] += r.size == 2;
        args.stats[2] += r.rows;
        ++args.stats[3];
    }
    for (U32 i = 0; i < r.size; ++i) {
        const Part& part = r.parts[i];
        const U64 generation = r.expected[part.peer][part.slot]++;
        store(done(args.peers[part.peer].output, part.slot), r.failed ? ~generation : generation);
    }
}

}  // namespace paf::moe
#undef PAF_SCHED
