// Thin CUDA ABI. All pointers refer to allocations in the calling CUDA context.
// The Python owner synchronizes startup/shutdown, never individual FFN calls.
#include "protocol.cuh"
#include <cuda_bf16.h>

namespace paf {
using Byte = unsigned char;
using BF = __nv_bfloat16;
static_assert(sizeof(cudaIpcMemHandle_t) == 64);
static_assert(sizeof(LayerView) == 5 * sizeof(void*));

// Normal launches carry an absolute ticket. A graph launch snapshots the
// current call count on A and each captured node resolves its own ordinal.
// Control packets can change ping/pong parity between two replays.
struct Ticket {
    U32 slot;
    U64 generation, call;
    __device__ Ticket get() const { return *this; }
};

struct GraphTicket {
    const U64* base;
    U32 ordinal;  // 1-based within this decode graph
    __device__ Ticket get() const {
        const U64 index = *base + ordinal - 1;
        return {U32(index % slots), index / slots + 1, index + 1};
    }
};

template<class Source>
__global__ void send(Byte* input, Source source, Op op, U32 layer, U32 rows,
                     const uint4* x, const int* ids, const BF* weights) {
    const auto t = source.get();
    Byte* slot = input + in_off(t.slot);
    U32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i == 0)
        *reinterpret_cast<Header*>(slot) =
            Header{t.generation, layer, rows, t.call, version, op, t.slot, input_bytes(rows), {}};
    if (i < rows * topk) {
        reinterpret_cast<int*>(slot + ids_off(rows))[i] = ids[i];
        reinterpret_cast<BF*>(slot + prob_off(rows))[i] = weights[i];
    }
    if (i < result_bytes(rows) / sizeof(uint4))
        reinterpret_cast<uint4*>(slot + x_off)[i] = x[i];
}

// Separate launch on the same stream joins *all* sender CTAs before release.
template<class Source>
__global__ void publish(Byte* input, Source source) {
    const auto t = source.get();
    release(ready(input, t.slot), t.generation);
}

template<class Source>
__global__ void wait_done(Byte* output, Source source, U64 echo) {
    const auto t = source.get();
    for (;;) {
        U64 observed = acquire(done(output, t.slot));
        if (observed == t.generation) break;
        if (observed == ~t.generation) asm volatile("trap;");
        __nanosleep(64);
    }
    if (echo && *reinterpret_cast<U64*>(output + out_off(t.slot)) != echo)
        asm volatile("trap;");
}

template<class Source>
__global__ void finish(const Byte* output, Source source, const BF* residual, BF* dst, U32 count) {
    const BF* y = reinterpret_cast<const BF*>(output + out_off(source.get().slot));
    U32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] = __hadd(residual[i], y[i]);
}

template<class Source>
int submit_ticket(Byte* input, Source source, Op op, U32 layer, U32 rows,
                  const uint4* x, const int* ids, const BF* probs, cudaStream_t stream) {
    if (!input || (rows && (!x || !ids || !probs ||
            reinterpret_cast<std::uintptr_t>(x) % alignof(uint4)))) return cudaErrorInvalidValue;
    U32 blocks = rows ? (result_bytes(rows) / sizeof(uint4) + 255) / 256 : 1;
    send<<<blocks, 256, 0, stream>>>(input, source, op, layer, rows, x, ids, probs);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess) return rc;
    publish<<<1, 1, 0, stream>>>(input, source);
    return cudaGetLastError();
}

template<class Source>
int finish_ticket(Byte* output, Source source, U64 echo, U32 rows,
                  const BF* residual, BF* dst, cudaStream_t stream) {
    if (!output || rows > cap || (rows && (!residual || !dst))) return cudaErrorInvalidValue;
    wait_done<<<1, 1, 0, stream>>>(output, source, echo);
    auto rc = cudaGetLastError();
    if (rc != cudaSuccess || !rows) return rc;
    finish<<<(rows * hidden) / 256, 256, 0, stream>>>(output, source, residual, dst, rows * hidden);
    return cudaGetLastError();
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
    if (!valid(h, slot, gen) || !call) return cudaErrorInvalidValue;
    return submit_ticket(input, Ticket{slot, gen, call}, h.op, layer, rows, x, ids, probs, stream);
}

int paf_finish(Byte* output, U32 slot, U64 gen, U64 echo, U32 rows,
               const BF* residual, BF* dst, cudaStream_t stream) {
    if (slot >= slots || !gen) return cudaErrorInvalidValue;
    return finish_ticket(output, Ticket{slot, gen, 0}, echo, rows, residual, dst, stream);
}

int paf_graph_submit(Byte* input, const U64* base, U32 ordinal, U32 layer, U32 rows,
                     const uint4* x, const int* ids, const BF* probs, cudaStream_t stream) {
    if (!base || !ordinal || layer >= num_layers || !rows || rows > cap)
        return cudaErrorInvalidValue;
    return submit_ticket(input, GraphTicket{base, ordinal}, Op::moe, layer, rows,
                         x, ids, probs, stream);
}

int paf_graph_finish(Byte* output, const U64* base, U32 ordinal, U32 rows,
                     const BF* residual, BF* dst, cudaStream_t stream) {
    if (!base || !ordinal || !rows) return cudaErrorInvalidValue;
    return finish_ticket(output, GraphTicket{base, ordinal}, 0, rows, residual, dst, stream);
}
} // extern C
} // namespace paf
