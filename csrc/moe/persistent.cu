#include "tiles.cuh"
#include <cooperative_groups.h>
#include <cstdlib>

namespace paf::moe {

// Only lane 0 of CTA 0 polls. Acquire on F pairs with A's system release.
// A ping and a pong can be outstanding, each with its own generation.
__device__ inline void receive(Metadata& m, unsigned char* input) {
    Request& r = m.req;
    while (true) {
        for (U32 j = 1; j <= slots; ++j) {
            const U32 s = (r.slot + j) % slots;
            if (acquire(ready(input, s)) != r.expected[s]) continue;
            const unsigned char* packet = input + in_off(s);
            const Header& h = *reinterpret_cast<const Header*>(packet);
            r.slot = s;
            r.failed = !valid(h, s, r.expected[s]);
            r.op = r.failed ? Op::probe : h.op;
            r.call_id = h.call_id;
            if (r.op == Op::moe) {
                r.rows = U32(h.rows);
                r.layer = U32(h.layer);
                r.failed = !plan(m, reinterpret_cast<const U32*>(packet + ids_off(r.rows)));
            }
            return;
        }
        __nanosleep(128);
    }
}

__global__ void persistent(ServiceArgs args) {
    auto grid = cooperative_groups::this_grid();
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    __shared__ Scratch scratch;
    Workspace& ws = *reinterpret_cast<Workspace*>(args.workspace);
    Request& r = ws.meta.req;
    if (leader) {
        r.slot = slots - 1;
        for (U32 s = 0; s < slots; ++s) r.expected[s] = 1;
    }
    while (true) {
        if (leader) receive(ws.meta, args.input);
        grid.sync();  // broadcast the selected slot and compact expert plan

        const bool stop = r.op == Op::stop;
        unsigned char* out = args.output + out_off(r.slot);
        if (!r.failed && r.op == Op::moe) {
            const unsigned char* packet = args.input + in_off(r.slot);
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
            const U64 generation = r.expected[r.slot]++;
            release(done(args.output, r.slot), r.failed ? ~generation : generation);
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
