#include "service.cuh"
#include <cstring>

namespace paf::moe {

struct Wmma {
    struct Params {};
    using Storage = Scratch;
    static constexpr U32 shared_rows = bm;
    __device__ void init(Storage&) {}
    __device__ void run(Storage& scratch, Workspace& ws, const LayerView& w, const Params&) {
        run_tiles(scratch, ws, w);
    }
};

#if PAF_HAS_HOPPER
cudaError_t launch_hopper(ServiceArgs, cudaStream_t, int);
#endif

}  // namespace paf::moe

// Resolve without touching a CUDA context so that preflight and benchmarks
// can report the same backend the F process will use.
extern "C" int paf_f_kernel(int major, int minor) {
    const char* name = std::getenv("NANOPAF_F_KERNEL");
    const bool supported = PAF_HAS_HOPPER && major == 9 && minor == 0;
    if (!name || std::strcmp(name, "auto") == 0) return supported ? 1 : 0;
    if (std::strcmp(name, "wmma") == 0) return 0;
    if (std::strcmp(name, "hopper") == 0) return supported ? 1 : -2;
    return -1;
}

namespace paf {

cudaError_t launch_service(ServiceArgs args, cudaStream_t stream) {
    int device;
    cudaError_t status = cudaGetDevice(&device);
    if (status != cudaSuccess) return status;
    cudaDeviceProp prop{};
    status = cudaGetDeviceProperties(&prop, device);
    if (status != cudaSuccess) return status;
    if (!prop.cooperativeLaunch || prop.major < 8) return cudaErrorNotSupported;

    const int kernel = paf_f_kernel(prop.major, prop.minor);
    if (kernel == -1) return cudaErrorInvalidValue;
    if (kernel == -2) return cudaErrorNotSupported;
#if PAF_HAS_HOPPER
    // sm_90a has no forward-compatible ISA guarantee. Fail closed on a
    // forced backend; never hide a tensor-map/launch error with a retry.
    if (kernel == 1)
        return moe::launch_hopper(args, stream, prop.multiProcessorCount);
#endif
    moe::Wmma::Params params{};
    return moe::launch_grid<moe::Wmma>(args, stream, prop.multiProcessorCount, params);
}

}  // namespace paf
