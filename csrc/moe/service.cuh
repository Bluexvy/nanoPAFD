#pragma once
#include "tiles.cuh"
#include <cooperative_groups.h>
#include <cstdlib>

namespace paf::moe {

// The grid protocol is identical for both backends. Only the shared row
// grouping, CTA scratch and the inner tile engine are architecture specific.
template<class Engine>
__global__ void persistent(const __grid_constant__ ServiceArgs args,
                           const __grid_constant__ typename Engine::Params params) {
    auto grid = cooperative_groups::this_grid();
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    __shared__ typename Engine::Storage scratch;
    Engine engine;
    engine.init(scratch);
    Workspace& ws = *reinterpret_cast<Workspace*>(args.workspace);
    Request& r = ws.meta.req;
    if (leader) initialize(r, args);
    while (true) {
        if (leader) {
            while (!poll(ws.meta, args, [](U64* flag) { return acquire(flag); },
                         Engine::shared_rows))
                __nanosleep(128);
        }
        grid.sync();  // broadcast one or two input descriptors and one plan

        const bool stop = r.live_mask == 0;
        if (!r.failed && r.op == Op::moe) {
            const LayerView& w = args.layers[r.layer];
            shared_gate(ws.meta, w);
            engine.run(scratch, ws, w, params);
            grid.sync();  // all down tiles and shared gates are complete
            combine(ws);
        } else if (leader && !r.failed) {
            control_reply(r, args);
        }

        grid.sync();  // collect all remote stores before either done signal
        if (leader)
            complete(r, args, [](U64* flag, U64 value) { release(flag, value); });
        if (stop) return;
    }
}

template<class Engine>
cudaError_t launch_grid(ServiceArgs args, cudaStream_t stream, int sms,
                        typename Engine::Params& params) {
    // All buffers here are statically sized so occupancy includes the
    // backend's real shared memory and register usage, with zero dynamic SMEM.
    int blocks;
    cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks, persistent<Engine>, threads, 0);
    if (status != cudaSuccess) return status;
    if (blocks == 0) return cudaErrorLaunchOutOfResources;
    const char* test = std::getenv("NANOPAF_LOOPBACK");
    // A cooperative grid must be fully resident. Reserve SMs for the sender
    // on single-GPU loopback, and otherwise cap each SM at two CTAs.
    const int grid = test && test[0] == '1' ? (sms + 1) / 2 : sms * (blocks < 2 ? blocks : 2);
    void* argv[] = {&args, &params};
    return cudaLaunchCooperativeKernel(
        reinterpret_cast<const void*>(persistent<Engine>), grid, threads, argv, 0, stream);
}

}  // namespace paf::moe
