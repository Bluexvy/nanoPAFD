#include "../service.cuh"
#include "tiles_sm90a.cuh"
#include <cudaTypedefs.h>

namespace paf::moe {

// Encode F-local, read-only weights once at startup. Passing the maps by
// grid-constant value (~12 KiB, CUDA 12.1+) avoids separate device storage,
// per-call descriptor updates and an additional allocation to free at STOP.
cudaError_t launch_hopper(ServiceArgs args, cudaStream_t stream, int sms) {
    void* symbol = nullptr;
#if CUDART_VERSION >= 12060
    cudaError_t status = cudaGetDriverEntryPointByVersion(
        "cuTensorMapEncodeTiled", &symbol, 12000, cudaEnableDefault);
#else
    cudaError_t status = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &symbol,
                                                 cudaEnableDefault);
#endif
    if (status != cudaSuccess) return status;
    if (!symbol) return cudaErrorNotSupported;
    const auto encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(symbol);

    LayerView layers[num_layers];
    status = cudaMemcpyAsync(layers, args.layers, sizeof(layers), cudaMemcpyDeviceToHost, stream);
    if (status != cudaSuccess) return status;
    status = cudaStreamSynchronize(stream);
    if (status != cudaSuccess) return status;

    hopper::Maps maps{};
    for (U32 i = 0; i < num_layers; ++i) {
        const LayerView& w = layers[i];
        const void* base[] = {w.routed_gate_up, w.routed_down, w.shared_gate_up, w.shared_down};
        constexpr U32 width[] = {hidden, routed_width, hidden, shared_width};
        constexpr U32 rows[] = {experts * 2 * routed_width, experts * hidden, 2 * shared_width, hidden};
        for (U32 m = 0; m < hopper::map_count; ++m) {
            const cuuint64_t dims[] = {width[m], rows[m]};
            const cuuint64_t stride[] = {width[m] * sizeof(Bf)};
            constexpr cuuint32_t box[] = {bk, bn1}, steps[] = {1, 1};
            const CUresult result = encode(&maps.weight[i][m], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
                2, const_cast<void*>(base[m]), dims, stride, box, steps,
                CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                CU_TENSOR_MAP_L2_PROMOTION_NONE, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
            if (result != CUDA_SUCCESS) return cudaErrorInvalidValue;
        }
    }
    return launch_grid<hopper::Engine>(args, stream, sms, maps);
}

}  // namespace paf::moe
