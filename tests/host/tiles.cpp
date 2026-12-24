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

void prepare(U32 rows, bool hot) {
    m.req.rows = rows;
    m.req.size = 1;
    m.req.parts[0] = {packet, nullptr, 0, 0, rows};
    for (auto& count : m.count) count = 0;
    auto* ids = reinterpret_cast<U32*>(packet + ids_off(rows));
    for (U32 q = 0; q < rows * topk; ++q)
        ids[q] = hot ? q % topk : q < experts ? q : (q - experts) % 28;
    assert(count_routes(m, m.req.parts[0]));
    for (auto& word : m.req.ready_groups) word = ~0u;  // previous batch
    plan(m);
    for (auto word : m.req.ready_groups) assert(!word);
    if (!hot && rows == cap) assert(m.req.groups == max_blocks);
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
    for (auto word : m.req.ready_groups) assert(!word);
    for (U32 g = 0; g < m.req.groups; ++g) {
        assert(m.state[g].filled == m.group[g].width / bn1);
        assert(m.state[g].ready_mask == 0);
        for (const auto& tile : down[g]) assert(tile.load() == 1);
    }
}

int main() {
    all_ready();
    for (U32 workers : {1, 2, 4, 8, 16, 32}) {
        for (U32 round = 0; round < 16; ++round) {
            U32 rows[] = {1, 48, 128, 128};
            prepare(rows[round % 4], round % 4 == 3);
            stress(workers, round);
        }
    }
    std::puts("PASS 96 ready groups, 96 threaded tile schedules");
}
