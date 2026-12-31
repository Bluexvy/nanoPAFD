// c++ -std=c++17 -O2 tests/host/scheduler.cpp -o /tmp/paf_scheduler && /tmp/paf_scheduler
// Exercise the production F planner. Signal operations here are sequential,
// so this does not test CUDA coherence, grid synchronization or WMMA.
#include "../../csrc/scheduler/request_scheduler.cuh"
#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace paf;
using namespace paf::moe;
using Word = std::uint16_t;
alignas(128) unsigned char inputs[2][input_pool], outputs[2][output_pool];
Metadata meta{};
Request& r = meta.req;
ServiceArgs args{};
U64 stats[4];

void reset(bool dual = true) {
    args = {};
    args.merge = 1;
    args.stats = stats;
    for (auto& v : stats) v = 0;
    for (U32 p = 0; p < (dual ? 2u : 1u); ++p) {
        args.peers[p] = {inputs[p], outputs[p]};
        for (U32 s = 0; s < 2; ++s)
            *ready(inputs[p], s) = *done(outputs[p], s) = 0;
    }
    initialize(r, args);
}

U32* post(U32 p, U32 s, U32 n, U32 layer = 7, Op op = Op::moe) {
    unsigned char* packet = inputs[p] + in_off(s);
    U64 gen = *ready(inputs[p], s) + 1;
    *reinterpret_cast<Header*>(packet) = {gen, layer, n, 100 * gen + p * 2 + s,
                                         version, op, s, input_bytes(n), {}};
    auto* ids = reinterpret_cast<U32*>(packet + ids_off(n));
    for (U32 q = 0; q < n * topk; ++q) ids[q] = (q + 11 * p + s) % experts;
    *ready(inputs[p], s) = gen;
    return ids;
}

void verify_plan(U32 shared_bm) {
    U32 total = 0;
    for (U32 i = 0; i < r.size; ++i) {
        const Part& part = r.parts[i];
        const auto* packet = inputs[part.peer] + in_off(part.slot);
        const auto* out = outputs[part.peer] + out_off(part.slot);
        for (U32 t = 0; t < part.rows; ++t) {
            auto row = r.row<Word>(total++);
            assert(row.x == reinterpret_cast<const Word*>(packet + x_off) + t * hidden);
            assert(row.probs == reinterpret_cast<const Word*>(packet + prob_off(part.rows)) + t * topk);
            assert(row.y == reinterpret_cast<const Word*>(out) + t * hidden);
        }
    }
    assert(total == r.rows && r.groups <= max_blocks && meta.start[experts] == total * topk);
    assert(r.shared_groups == (total + shared_bm - 1) / shared_bm);
    bool seen[cap * topk]{}, shared[cap]{};
    U32 g1 = 0;
    for (U32 i = 0; i < r.groups; ++i) {
        auto& g = meta.group[i];
        assert((g.expert == experts) == (i < r.shared_groups));
        assert(g.rows && g.rows <= (g.expert == experts ? shared_bm : bm));
        assert(g.width == (g.expert == experts ? shared_width : routed_width));
        if (g.expert == experts) assert(g.base == i * shared_bm);
        g1 += g.width / bn1;
        for (U32 j = 0; j < g.rows; ++j) {
            U32 t = source_row(meta, g, j);
            assert(t < total);
            if (g.expert == experts) {
                assert(!shared[t]);
                shared[t] = true;
            } else {
                U32 q = meta.route[g.base + j];
                assert(q / topk == t && !seen[q]);
                seen[q] = true;
                const bool second = t >= r.parts[0].rows;
                if (second) q -= r.parts[0].rows * topk;
                assert(r.parts[second].ids()[q] == g.expert);
            }
        }
    }
    assert(r.total_g1 == g1 && !r.next_g1 && r.pending_groups == r.groups);
    for (U32 t = 0; t < total; ++t) assert(shared[t]);
    for (U32 q = 0; q < total * topk; ++q) assert(seen[q]);
}

bool poll_once(U32 shared_bm = bm) {
    return poll(meta, args, [](U64* flag) { return *flag; }, shared_bm);
}

void take(U32 p, U32 s, U32 size = 1, bool failed = false, U32 shared_bm = bm) {
    assert(poll_once(shared_bm) && r.parts[0].peer == p && r.parts[0].slot == s);
    assert(r.size == size && r.failed == failed);
    if (size == 2) assert(r.parts[1].peer == 1 - p);
    if (!failed && r.op == Op::moe) verify_plan(shared_bm);
    if (!failed && r.op != Op::moe) {
        control_reply(r, args);
        const auto* echo = reinterpret_cast<const U64*>(outputs[p] + out_off(s));
        assert(echo[0] == 100 * *ready(inputs[p], s) + p * 2 + s);
        if (r.op == Op::stats)
            for (U32 i = 0; i < 4; ++i) assert(echo[i + 1] == (args.stats ? stats[i] : 0));
    }
    complete(r, args, [](U64* flag, U64 value) { *flag = value; });
    for (U32 i = 0; i < size; ++i) {
        const Part& part = r.parts[i];
        U64 gen = *ready(inputs[part.peer], part.slot);
        assert(*done(outputs[part.peer], part.slot) == (failed ? ~gen : gen));
    }
}

int main() {
    reset();
    assert(!poll_once());
    post(1, 0, 0, 0, Op::probe);
    take(1, 0);
    // Different slot indices, generations and row counts. Both peers have
    // both slots ready. The first call reaches the maximum 96 row groups.
    auto* a = post(0, 0, 47);
    auto* b = post(1, 1, 81);
    for (U32 q = 0; q < 512; ++q)
        (q < 188 ? a[q] : b[q - 188]) = q < 60 ? q : (q - 60) % 28;
    post(0, 1, 1);
    post(1, 0, 1);
    take(0, 0, 2);
    assert(r.groups == 96 && r.parts[1].slot == 1);
    take(1, 0, 2);
    for (U32 i = 0; i < 2; ++i) {
        post(0, i, 0, 0, Op::stats);
        take(0, i);
        assert(stats[0] == 4 && stats[1] == 2 && stats[2] == 130 && stats[3] == 2);
    }

    // The shared group can straddle the packet boundary at any row. Exercise
    // every split at capacity, then every possible merged tail with hot routes.
    for (U32 shared_bm : {bm, hopper_shared_bm}) {
        reset();
        for (U32 n = 1; n < cap; ++n) {
            const U32 s = (n - 1) % 2;
            post(0, s, n);
            post(1, s, cap - n);
            take(s, s, 2, false, shared_bm);
            assert(r.rows == cap);
        }
        assert(!poll_once(shared_bm));
        reset();
        for (U32 n = 2; n <= cap; ++n) {
            const U32 s = n % 2;
            U32* left = post(0, s, n - 1);
            U32* right = post(1, s, 1);
            for (U32 q = 0; q < (n - 1) * topk; ++q) left[q] = q % topk;
            for (U32 q = 0; q < topk; ++q) right[q] = q;
            take(s, s, 2, false, shared_bm);
            assert(r.rows == n);
            assert(r.groups == r.shared_groups + topk * ((n + bm - 1) / bm));
        }
        assert(!poll_once(shared_bm));
    }

    reset();
    post(0, 0, 21, 8);
    post(1, 0, 30, 9);  // must not bypass this slot to match peer 1's pong
    post(1, 1, 40, 8);
    take(0, 0);
    take(1, 0);
    take(1, 1);
    post(0, 1, 64);
    post(1, 0, 65);     // capacity exceeded
    take(0, 1);
    take(1, 0);
    post(0, 0, 5);
    post(1, 1, 12)[43] = experts;  // candidate histogram rollback
    take(0, 0);
    take(1, 1, 1, true);
    assert(stats[0] == 6 && stats[1] == 0 && stats[3] == 6);
    post(0, 1, 5);
    post(1, 0, 0, 0, Op::stop);
    reinterpret_cast<Header*>(inputs[1])->abi = version - 1;
    take(0, 1);
    take(1, 0, 1, true);
    assert(r.live_mask == 3 && stats[0] == 7);
    args.merge = 0;
    post(0, 1, 64);
    post(1, 0, 64);
    take(0, 1);
    take(1, 0);

    args.merge = 1;
    post(0, 0, 3);
    post(1, 1, 0, 0, Op::stop);
    take(0, 0);
    take(1, 1);
    assert(r.live_mask == 1);
    post(1, 0, 4);  // stopped peer cannot be merged or polled
    post(0, 1, 4);
    take(0, 1);
    assert(!poll_once());
    post(0, 0, 0, 0, Op::stop);
    take(0, 0);
    assert(r.live_mask == 0);

    reset(false);
    args.stats = nullptr;
    post(0, 0, 128);
    take(0, 0);
    post(0, 1, 0, 0, Op::stats);
    take(0, 1);
    assert(!poll_once());
    std::puts("PASS F request scheduler, merged routes, slot mapping and statistics");
}
