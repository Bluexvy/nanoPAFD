#include "tiles.cuh"
#include <cooperative_groups.h>
#include <cstdlib>

namespace paf::moe {

// Only lane 0 of CTA 0 polls. Acquire on F pairs with A's system release.
// Choose a peer first, then one of that peer's two slots. Advance each
// cursor only on a hit so a busy peer cannot starve a quieter one.
__device__ inline void receive(Metadata& m, const ServiceArgs& args) {
    Request& r = m.req;
    while (true) {
        for (U32 i = 0; i < max_peers; ++i) {
            const U32 p = (r.next_peer + i) % max_peers;
            if (!(r.live_mask & (1u << p))) continue;
            unsigned char* input = args.peers[p].input;
            for (U32 j = 0; j < slots; ++j) {
                const U32 s = (r.next_slot[p] + j) % slots;
                const U64 generation = r.expected[p][s];
                if (acquire(ready(input, s)) != generation) continue;
                r.peer = p;
                r.slot = s;
                r.next_peer = (p + 1) % max_peers;
                r.next_slot[p] = (s + 1) % slots;

                const unsigned char* packet = input + in_off(s);
                const Header& h = *reinterpret_cast<const Header*>(packet);
                r.failed = !valid(h, s, generation);
                r.op = r.failed ? Op::probe : h.op;
                r.call_id = h.call_id;
                if (r.op == Op::moe) {
                    r.rows = U32(h.rows);
                    r.layer = U32(h.layer);
                    r.failed = !plan(m, reinterpret_cast<const U32*>(packet + ids_off(r.rows)));
                } else if (r.op == Op::stop) {
                    // Each A drains its own calls before STOP. Never poll it
                    // again, but return its echo even if another A is live.
                    r.live_mask &= ~(1u << p);
                }
                return;
            }
        }
        __nanosleep(128);
    }
}

__global__ void persistent(const __grid_constant__ ServiceArgs args) {
    auto grid = cooperative_groups::this_grid();
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    __shared__ Scratch scratch;
    Workspace& ws = *reinterpret_cast<Workspace*>(args.workspace);
    Request& r = ws.meta.req;
    if (leader) {
        r.next_peer = 0;
        r.live_mask = 0;
        for (U32 p = 0; p < max_peers; ++p) {
            if (args.peers[p].input) r.live_mask |= 1u << p;
            r.next_slot[p] = 0;
            for (U32 s = 0; s < slots; ++s) r.expected[p][s] = 1;
        }
    }
    while (true) {
        if (leader) receive(ws.meta, args);
        grid.sync();  // broadcast selected peer, slot, live mask and expert plan

        const bool stop = r.live_mask == 0;
        const Peer peer = args.peers[r.peer];
        unsigned char* out = peer.output + out_off(r.slot);
        if (!r.failed && r.op == Op::moe) {
            const unsigned char* packet = peer.input + in_off(r.slot);
            const Bf* x = reinterpret_cast<const Bf*>(packet + x_off);
            const Bf* p = reinterpret_cast<const Bf*>(packet + prob_off(r.rows));
            const LayerView& w = args.layers[r.layer];
            shared_gate(ws.meta, x, w);
            run_tiles(scratch, ws, w, x);
            grid.sync();  // all down tiles and shared gates are complete
            combine(ws, p, reinterpret_cast<Bf*>(out));
        } else if (leader && !r.failed) {
            *reinterpret_cast<U64*>(out) = r.call_id;  // PROBE and STOP
        }

        grid.sync();  // collect every remote store before publishing done
        if (leader) {
            const U64 generation = r.expected[r.peer][r.slot]++;
            release(done(peer.output, r.slot), r.failed ? ~generation : generation);
        }
        if (stop) return;
    }
}

}  // namespace paf::moe

namespace paf {

cudaError_t launch_service(ServiceArgs args, cudaStream_t stream) {
    int device, blocks;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    cudaDeviceProp prop{};
    status = cudaGetDeviceProperties(&prop, device);
    if (status != cudaSuccess) return status;
    if (!prop.cooperativeLaunch || prop.major < 8) return cudaErrorNotSupported;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, moe::persistent, moe::threads, 0);
    if (status != cudaSuccess) return status;
    if (blocks == 0) return cudaErrorLaunchOutOfResources;
    // All CTAs must be resident together. Cap at two to limit grid overhead.
    // In single-GPU tests only, leave room for an independent sender kernel.
    const char* test = std::getenv("NANOPAF_LOOPBACK");
    const int grid = test && test[0] == '1' ? (prop.multiProcessorCount + 1) / 2
                                            : prop.multiProcessorCount * (blocks < 2 ? blocks : 2);
    void* params[] = {&args};
    return cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(moe::persistent), grid, moe::threads, params, 0, stream);
}

}  // namespace paf
