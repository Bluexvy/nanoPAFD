#include "tiles.cuh"
#include <cooperative_groups.h>
#include <cstdlib>

namespace paf::moe {

__global__ void persistent(const __grid_constant__ ServiceArgs args) {
    auto grid = cooperative_groups::this_grid();
    const bool leader = blockIdx.x == 0 && threadIdx.x == 0;
    __shared__ Scratch scratch;
    Workspace& ws = *reinterpret_cast<Workspace*>(args.workspace);
    Request& r = ws.meta.req;
    if (leader) initialize(r, args);
    while (true) {
        if (leader) {
            while (!poll(ws.meta, args, [](U64* flag) { return acquire(flag); }))
                __nanosleep(128);
        }
        grid.sync();  // broadcast one or two input descriptors and one plan

        const bool stop = r.live_mask == 0;
        if (!r.failed && r.op == Op::moe) {
            const LayerView& w = args.layers[r.layer];
            shared_gate(ws.meta, w);
            run_tiles(scratch, ws, w);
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
