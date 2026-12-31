// c++ -std=c++20 -O2 -pthread tests/host/tiles.cpp -o /tmp/paf_tiles && /tmp/paf_tiles
// Each CPU thread stands in for one CTA leader. Relaxed data markers test
// publication through the real counter chain, without extra data barriers.
#include "../../csrc/scheduler/tile_scheduler.cuh"
#include <cassert>
#include <cstdio>
#include <thread>
#include <vector>

using namespace paf;
using namespace paf::moe;

alignas(128) unsigned char packet[in_stride];
Metadata m{};

void prepare(U32 rows, bool hot, U32 shared_bm = bm) {
    m.req.rows = rows;
    m.req.size = 1;
    m.req.parts[0] = {packet, nullptr, 0, 0, rows};
    for (auto& count : m.count) count = 0;
    auto* ids = reinterpret_cast<U32*>(packet + ids_off(rows));
    for (U32 q = 0; q < rows * topk; ++q)
        ids[q] = hot ? q % topk : q < experts ? q : (q - experts) % 28;
    assert(count_routes(m, m.req.parts[0]));
    for (auto& word : m.req.ready_groups) word = ~0u;  // previous batch
    plan(m, shared_bm);
    for (auto word : m.req.ready_groups) assert(!word);
    assert(m.req.next_g1 == 0 && m.req.pending_groups == m.req.groups);
    const U32 shared = (rows + shared_bm - 1) / shared_bm;
    U32 routed = 0;
    for (U32 count : m.count) routed += (count + bm - 1) / bm;
    assert(m.req.shared_groups == shared && m.req.groups == shared + routed);
    assert(m.req.total_g1 == shared * n1s + routed * n1r);
    if (!hot && rows == cap) assert(m.req.groups == max_blocks - cap / bm + shared);
}

void all_sizes() {
    for (U32 rows = 1; rows <= cap; ++rows) {
        for (bool hot : {false, true}) {
            for (U32 shared_bm : {bm, hopper_shared_bm}) {
                prepare(rows, hot, shared_bm);
                U32 g1[max_blocks]{}, g2[max_blocks]{};
                for (;;) {
                    const Tile t = try_claim(m, 0);
                    if (t.phase == Phase::idle) break;
                    const U32 g = t.group;
                    assert(g < m.req.groups);
                    if (t.phase == Phase::gate_up) {
                        assert(t.column == g1[g]);
                        ++g1[g];
                        publish(m, g);
                    } else {
                        assert(t.phase == Phase::down && t.column == g2[g]);
                        ++g2[g];
                        assert(g1[g] == (g < m.req.shared_groups ? n1s : n1r));
                    }
                }
                assert(!m.req.pending_groups && m.req.next_g1 == m.req.total_g1);
                for (U32 g = 0; g < m.req.groups; ++g) assert(g2[g] == n2);
            }
        }
    }
}

void all_ready() {
    prepare(cap, false);
    // Complete all G1 groups before issuing G2. Exercise bits 31, 63, 95
    // and verify that different CTA rotations select different groups.
    for (U32 g = 0; g < max_blocks; ++g) {
        for (U32 i = 0; i < m.group[g].width / bn1; ++i) publish(m, g);
        assert(m.state[g].ready_mask == 0xffffu);
    }
    for (auto word : m.req.ready_groups) assert(word == ~0u);
    for (U32 n = 0; n < n2; ++n) {
        for (U32 worker = 0; worker < max_blocks; ++worker) {
            const Tile t = claim(m, worker);
            assert(t.phase == Phase::down && t.column == n);
            assert(t.group == worker % group_words * 32 + worker % 32);
        }
    }
    for (auto word : m.req.ready_groups) assert(!word);
    assert(m.req.pending_groups == 0);
}

// One claim per CTA per round. Hold back one G1 publisher until its peers
// have exhausted all other work, without depending on host thread timing.
void delayed_publish(U32 rows, U32 late, U32 shared_bm = bm) {
    prepare(rows, false, shared_bm);
    constexpr U32 workers = 264;
    U32 held = workers;
    U32 seen[max_blocks]{};
    auto record = [&](Tile t) {
        assert(t.phase == Phase::down && t.group < m.req.groups && t.column < n2);
        assert(!(seen[t.group] & (1u << t.column)));
        seen[t.group] |= 1u << t.column;
    };
    for (;;) {
        std::vector<U32> finished;
        bool progress = false;
        for (U32 w = 0; w < workers; ++w) {
            if (w == held) continue;
            const Tile t = try_claim(m, w);
            if (t.phase == Phase::waiting) continue;
            progress = true;
            if (t.phase == Phase::gate_up) {
                if (t.group == late && t.column == 0) held = w;
                else finished.push_back(t.group);
            } else {
                assert(t.group != late);
                record(t);
            }
        }
        if (!progress) break;
        for (U32 g : finished) publish(m, g);
    }
    assert(held < workers && m.req.pending_groups == 1);
    for (U32 w = 0; w < workers; ++w)
        if (w != held) assert(try_claim(m, w).phase == Phase::waiting);
    assert(m.req.next_g1 == m.req.total_g1);

    // Sixteen distinct waiting CTAs can take the last group's down tiles
    // before the publisher has a chance to claim even one of them.
    publish(m, late);
    for (U32 i = 1; i <= n2; ++i) {
        assert(m.req.pending_groups == 1);
        const Tile t = try_claim(m, (held + i) % workers);
        assert(t.group == late);
        record(t);
    }
    assert(m.req.pending_groups == 0);
    for (U32 w = 0; w < workers; ++w) assert(try_claim(m, w).phase == Phase::idle);
    assert(m.req.next_g1 == m.req.total_g1);
    for (U32 g = 0; g < m.req.groups; ++g) assert(seen[g] == (1u << n2) - 1);
}

void stress(U32 workers, U32 round) {
    std::atomic<U32> z[max_blocks][n1s]{}, down[max_blocks][n2]{};
    std::atomic<bool> start{false};
    auto run = [&](U32 worker) {
        while (!start.load(std::memory_order_acquire)) std::this_thread::yield();
        U32 seed = 2026 + 97 * round + worker;
        while (true) {
            const Tile t = claim(m, worker + 31 * round);
            if (t.phase == Phase::idle) break;
            seed = seed * 1664525u + 1013904223u;
            if (seed % 7 == 0) std::this_thread::yield();
            const U32 g = t.group, n = t.column;
            assert(g < m.req.groups);
            U32 required = m.group[g].width / bn1;
            if (t.phase == Phase::gate_up) {
                assert(n < required);
                assert(z[g][n].fetch_add(1, std::memory_order_relaxed) == 0);
                if (seed % 17 == 0) std::this_thread::yield();
                publish(m, g);
            } else {
                assert(n < n2);
                for (U32 k = 0; k < required; ++k)
                    assert(z[g][k].load(std::memory_order_relaxed) == 1);
                assert(down[g][n].fetch_add(1, std::memory_order_relaxed) == 0);
            }
        }
    };
    std::vector<std::thread> threads;
    for (U32 w = 0; w < workers; ++w) threads.emplace_back(run, w);
    start.store(true, std::memory_order_release);
    for (auto& t : threads) t.join();
    assert(m.req.pending_groups == 0);
    assert(m.req.next_g1 >= m.req.total_g1 && m.req.next_g1 <= m.req.total_g1 + workers);
    for (auto word : m.req.ready_groups) assert(!word);
    for (U32 g = 0; g < m.req.groups; ++g) {
        assert(m.state[g].filled == m.group[g].width / bn1);
        assert(m.state[g].ready_mask == 0);
        for (const auto& tile : down[g]) assert(tile.load() == 1);
    }
}

int main() {
    all_sizes();
    all_ready();
    delayed_publish(1, 0);  // shared
    delayed_publish(1, 4);  // routed
    for (U32 late : {31, 32, 63, 64, 95}) delayed_publish(cap, late);
    delayed_publish(48, 0, hopper_shared_bm);
    delayed_publish(49, 1, hopper_shared_bm);  // single-row shared tail
    delayed_publish(cap, 90, hopper_shared_bm);  // last routed block
    for (U32 workers : {1, 2, 4, 8, 16, 32}) {
        for (U32 round = 0; round < 16; ++round) {
            U32 rows[] = {1, 48, 128, 128};
            prepare(rows[round % 4], round % 4 == 3, round % 8 < 4 ? bm : hopper_shared_bm);
            stress(workers, round);
        }
    }
    std::puts("PASS 512 row plans, 96 ready groups, 10 delayed publishers, 96 threaded tile schedules");
}
