// Host checks of the SM90a layout arithmetic only. GPU tests exercise the
// instructions, asynchronous handoffs and numerical results.
#include "../../csrc/moe/hopper/layout.cuh"
#include <cassert>
#include <cstdio>
#include <initializer_list>

using namespace paf;
using namespace paf::moe;
using namespace paf::moe::hopper;

void fragments() {
    // Invert the PTX m64nNk16 FP32 fragment layout. Each warp covers 16
    // channels, and groups of four lanes cover eight adjacent token columns.
    for (U32 rows = 1; rows <= 48; ++rows) {
        const U32 n = token_width(rows);
        assert((n == 8 || n == 16 || n == 32 || n == 48) && n >= rows);
        assert(n == 8 || rows > (n == 48 ? 32 : n / 2));  // smallest fitting width
        U32 written[48][128]{};
        for (U32 tid = 0; tid < group_threads; ++tid) {
            for (U32 reg = 0; reg < n / 2; ++reg) {
                const U32 c = channel(tid, reg), t = token(tid, reg);
                assert(c < 64 && t < n);
                if (t >= rows) continue;
                // Tag both accumulator halves before scattering token-major.
                written[t][c] = 1 + tid + reg * 128;
                written[t][64 + c] = 1 + tid + (reg + n / 2) * 128;
            }
        }
        for (U32 t = 0; t < 48; ++t) {
            for (U32 c = 0; c < 128; ++c) {
                const U32 warp = (c % 64) / 16, lane = (c % 8) * 4 + (t % 8) / 2;
                const U32 reg = (t / 8) * 4 + ((c / 8) % 2) * 2 + t % 2 + (c / 64) * (n / 2);
                assert(written[t][c] == (t < rows ? 1 + warp * 32 + lane + reg * 128 : 0));
            }
        }
    }
}

void shared_layout() {
    static_assert(swizzle_alignment == 1024 && half_bytes == 8192 && tile_bytes == 16384);
    // SW128 maps address bits 9:7 into 6:4. Verify across all 128 weight rows.
    for (U32 bytes = 0; bytes < tile_bytes; bytes += 16) {
        const U32 actual = 16 * swizzled_vector(bytes / 128, bytes % 128 / 16);
        assert(actual == (bytes ^ ((bytes >> 3) & 0x70)));
    }
    for (U32 base : {0u, 1024u, 65536u, 196608u}) {
        for (U32 half : {0u, half_bytes}) {
            for (U32 k = 0; k < bk; k += 16) {
                const U64 desc = descriptor(base) + half / 16 + k / 8;
                assert((desc & 0x3fff) * 16 == base + half + k * 2);
                assert(((desc >> 16) & 0x3fff) * 16 == 16);    // K-major leading offset
                assert(((desc >> 32) & 0x3fff) * 16 == 1024);  // eight-row stride
                assert((desc >> 46) == (1u << 16));          // SW128, zero base offset
            }
        }
    }
}

void windows() {
    // Virtual concatenation of each layer's four weight tensors in map order.
    constexpr U64 routed = U64{experts} * routed_width * hidden;
    constexpr U64 shared = U64{shared_width} * hidden;
    static_assert(map_count == 4);
    for (U32 layer : {0u, num_layers - 1}) {
        const U64 base = layer * 3 * (routed + shared);
        const U64 map[] = {base, base + 2 * routed, base + 3 * routed, base + 3 * routed + 2 * shared};
        for (U32 e = 0; e <= experts; ++e) {
            const bool s = e == experts;
            const U32 d = s ? shared_width : routed_width;
            const Group group{e, 0, s ? 48u : 3u, d};
            const U64 matrix = U64{d} * hidden;
            const U64 gu = s ? base + 3 * routed : base + 2 * e * matrix;
            const U64 down = s ? gu + 2 * matrix : base + 2 * routed + e * matrix;
            for (U32 c = 0; c < d; c += 64) {
                const auto w = window(group, c / 64, false);
                assert(w.map == (s ? shared_gu : routed_gu));
                assert(map[w.map] + w.first * hidden == gu + c * hidden);
                assert(map[w.map] + w.second * hidden == gu + matrix + c * hidden);
            }
            for (U32 c = 0; c < hidden; c += 128) {
                const auto w = window(group, c / 128, true);
                assert(w.map == (s ? shared_down : routed_down));
                assert(map[w.map] + w.first * d == down + c * d);
                assert(map[w.map] + w.second * d == down + (c + 64) * d);
            }
        }
    }
}

void phase_wrap() {
    Cycle cycle{0, true};
    U32 used[2]{};
    for (U32 k : {hidden, routed_width, shared_width, routed_width, routed_width, hidden}) {
        for (U32 step = 0; step < k / bk; ++step) {
            U32& count = used[step % 2];
            assert(cycle.full(step) == count % 2);
            assert(cycle.reused(step) == (count != 0));
            if (count) assert(cycle.empty(step) == (count - 1) % 2);
            ++count;
        }
        cycle = cycle.next(k / bk);
    }
}

int main() {
    phase_wrap();
    fragments();
    shared_layout();
    windows();
    std::puts("PASS Hopper phases, FP32 fragments, SW128 descriptors and expert weight windows");
}
