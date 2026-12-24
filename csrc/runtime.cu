// Thin CUDA ABI. All pointers refer to allocations in the calling CUDA context.
// The Python owner synchronizes startup/shutdown, never individual FFN calls.
#include "protocol.cuh"
#include <cuda_bf16.h>

namespace paf {
using Byte = unsigned char;
using BF = __nv_bfloat16;
static_assert(sizeof(cudaIpcMemHandle_t) == 64);
static_assert(sizeof(LayerView) == 5 * sizeof(void*));

__global__ void send(Byte* input, Header header, const uint4* x, const int* ids,
                     const BF* weights) {
    Byte* slot = input + in_off(header.slot);
    U32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0) *reinterpret_cast<Header*>(slot) = header;
    U32 rows = static_cast<U32>(header.rows);
    if (i < rows * topk) {
        reinterpret_cast<int*>(slot + ids_off(rows))[i] = ids[i];
        reinterpret_cast<BF*>(slot + prob_off(rows))[i] = weights[i];
    }
    if (i < result_bytes(rows) / sizeof(uint4))
        reinterpret_cast<uint4*>(slot + x_off)[i] = x[i];
}

// Separate launch on the same stream joins *all* sender CTAs before release.
__global__ void publish(Byte* input, U32 slot, U64 generation) {
    release(ready(input, slot), generation);
}

__global__ void wait_done(Byte* output, U32 slot, U64 generation, U64 echo) {
    for (;;) {
        U64 observed = acquire(done(output, slot));
        if (observed == generation) break;
        if (observed == ~generation) asm volatile("trap;");
        __nanosleep(64);
    }
    if (echo && *reinterpret_cast<U64*>(output + out_off(slot)) != echo)
        asm volatile("trap;");
}

__global__ void finish(const BF* y, const BF* residual, BF* dst, U32 count) {
    U32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __hadd(residual[i], y[i]);
}

extern "C" {
const char* paf_error(int rc) { return cudaGetErrorString(static_cast<cudaError_t>(rc)); }

int paf_layout(U32 abi, U32 inputs, U32 outputs, U32 workspace) {
    return abi == version && inputs == input_pool && outputs == output_pool &&
           workspace == local_bytes ? cudaSuccess : cudaErrorInvalidValue;
}

int paf_check_pair(int src, int dst, int atomics) {
    int supported = 0;
    auto rc = cudaDeviceCanAccessPeer(&supported, src, dst);
    if (rc != cudaSuccess) return rc;
    if (!supported) return cudaErrorPeerAccessUnsupported;
    if (!atomics) return cudaSuccess;
    rc = cudaDeviceGetP2PAttribute(&supported, cudaDevP2PAttrNativeAtomicSupported, src, dst);
    if (rc != cudaSuccess) return rc;
    return supported ? cudaSuccess : cudaErrorNotSupported;
}

int paf_pci(int device, char* buf) { return cudaDeviceGetPCIBusId(buf, 32, device); }

// Use dedicated allocations. Exporting a suballocation from the torch
// caching allocator would expose unrelated tensors and need a base offset.
int paf_alloc(void** p, size_t size, cudaIpcMemHandle_t* handle) {
    auto rc = cudaMalloc(p, size);
    if (rc != cudaSuccess) return rc;
    rc = cudaMemset(*p, 0, size);
    if (rc == cudaSuccess) rc = cudaDeviceSynchronize();
    if (rc == cudaSuccess) rc = cudaIpcGetMemHandle(handle, *p);
    if (rc != cudaSuccess) cudaFree(*p);
    return rc;
}

int paf_open(void** p, const cudaIpcMemHandle_t* handle) {
    return cudaIpcOpenMemHandle(p, *handle, cudaIpcMemLazyEnablePeerAccess);
}
int paf_close(void* p) { return cudaIpcCloseMemHandle(p); }
int paf_free(void* p) { return cudaFree(p); }

int paf_launch(const LayerView* layers, Byte* in0, Byte* out0, Byte* in1, Byte* out1,
               Byte* workspace, cudaStream_t stream, U32 merge, U64* stats) {
    if (!layers || !workspace || !in0 || !out0 || (in1 == nullptr) != (out1 == nullptr) ||
        in0 == in1 || out0 == out1 || merge > 1) return cudaErrorInvalidValue;
    return launch_service({layers, {{in0, out0}, {in1, out1}}, workspace, merge, stats}, stream);
}

// Called only after A has consumed the STATS echo on its own stream.
int paf_snapshot(Byte* output, U32 slot, U64* host) {
    if (!output || slot >= slots || !host) return cudaErrorInvalidValue;
    return cudaMemcpy(host, output + out_off(slot) + sizeof(U64), 4 * sizeof(U64),
                      cudaMemcpyDeviceToHost);
}

int paf_submit(Byte* input, U32 slot, U64 gen, U64 call, U32 op, U32 layer, U32 rows,
               const uint4* x, const int* ids, const BF* probs, cudaStream_t stream) {
    Header h{gen, layer, rows, call, version, static_cast<Op>(op), slot, input_bytes(rows), {}};
    if (!valid(h, slot, gen) || !call || (rows && (!x || !ids || !probs ||
            reinterpret_cast<std::uintptr_t>(x) % alignof(uint4)))) return cudaErrorInvalidValue;
    U32 blocks = rows ? (result_bytes(rows) / sizeof(uint4) + 255) / 256 : 1;
    send<<<blocks, 256, 0, stream>>>(input, h, x, ids, probs);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    publish<<<1, 1, 0, stream>>>(input, slot, gen);
    return cudaGetLastError();
}

int paf_finish(Byte* output, U32 slot, U64 gen, U64 echo, U32 rows,
               const BF* residual, BF* dst, cudaStream_t stream) {
    if (slot >= slots || !gen || rows > cap || (rows && (!residual || !dst)))
        return cudaErrorInvalidValue;
    wait_done<<<1, 1, 0, stream>>>(output, slot, gen, echo);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess || !rows) return rc;
    auto* y = reinterpret_cast<BF*>(output + out_off(slot));
    finish<<<(rows * hidden) / 256, 256, 0, stream>>>(y, residual, dst, rows * hidden);
    return cudaGetLastError();
}
} // extern C
} // namespace paf
