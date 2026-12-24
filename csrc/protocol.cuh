#pragma once
// nanoPAF v3. Shared C++ / CUDA wire layout. Little-endian, no pointers on the wire.
#include <cstddef>
#include <cstdint>
#include <type_traits>
#if defined(__CUDACC__)
# include <cuda_runtime.h>
# include <cuda/atomic>
# define PAF_HD __host__ __device__
#else
# define PAF_HD
#endif

namespace paf {
using U32 = std::uint32_t;
using U64 = std::uint64_t;
constexpr U32 version = 3, cap = 128, hidden = 2048, topk = 4, experts = 60;
constexpr U32 num_layers = 24, max_peers = 2, slots = 2, max_blocks = 96;
enum class Op : U32 { probe = 1, moe = 2, stop = 3, stats = 4 };

struct alignas(128) Header {
    // All offsets are relative to this slot in the issuing A's input pool.
    U64 generation, layer, rows, call_id;
    U32 abi;
    Op op;
    U32 slot, packet_bytes;
    std::uint8_t reserved[80];
};
static_assert(sizeof(Header) == 128 && alignof(Header) == 128);
static_assert(offsetof(Header, call_id) == 24 && offsetof(Header, abi) == 32);
static_assert(offsetof(Header, packet_bytes) == 44);
static_assert(std::is_trivially_copyable_v<Header> && std::is_standard_layout_v<Header>);

constexpr U32 x_off = sizeof(Header);
PAF_HD constexpr U32 result_bytes(U32 rows) { return rows * hidden * 2; }
PAF_HD constexpr U32 ids_off(U32 rows) { return x_off + result_bytes(rows); }
PAF_HD constexpr U32 prob_off(U32 rows) { return ids_off(rows) + rows * topk * 4; }
PAF_HD constexpr U32 input_bytes(U32 rows) { return prob_off(rows) + rows * topk * 2; }
constexpr U32 in_stride = input_bytes(cap), out_stride = result_bytes(cap);
constexpr U32 ready_off = slots * in_stride, done_off = slots * out_stride;
constexpr U32 input_pool = ready_off + 128, output_pool = done_off + 128;
constexpr U32 local_bytes = 5384 * 1024;
PAF_HD constexpr U32 in_off(U32 s) { return s * in_stride; }
PAF_HD constexpr U32 out_off(U32 s) { return s * out_stride; }
static_assert(ids_off(48) == 196736 && prob_off(48) == 197504);
static_assert(input_bytes(48) == 197888 && result_bytes(48) == 196608);
static_assert(in_stride == 527488 && input_pool == 1055104 && output_pool == 1048704);
static_assert(out_off(1) + out_stride == done_off && local_bytes == 5513216);

PAF_HD constexpr bool valid(const Header& h, U32 s, U64 expected) {
    if (s >= slots || h.abi != version || h.slot != s ||
        expected == 0 || h.generation != expected) return false;
    if (h.op == Op::moe)
        return h.layer < num_layers && h.rows > 0 && h.rows <= cap &&
               h.packet_bytes == input_bytes(static_cast<U32>(h.rows));
    return (h.op == Op::probe || h.op == Op::stop || h.op == Op::stats) &&
           h.rows == 0 && h.layer == 0 && h.packet_bytes == x_off;
}

// Device-local descriptors, NOT part of the wire format.
// The BF16 weights reside on F. Only the output addresses point to A.
struct LayerView {
    const void *routed_gate_up, *routed_down, *shared_gate_up, *shared_down, *shared_gate;
};
struct Peer {
    unsigned char *input, *output;  // separate input_pool and output_pool for each A
};
struct ServiceArgs {
    const LayerView* layers;   // device table of 24 entries
    Peer peers[max_peers];
    unsigned char* workspace;
    U32 merge;
    U64* stats;  // optional device counters: calls, merged pairs, rows, batches
};
static_assert(std::is_trivially_copyable_v<ServiceArgs>);

PAF_HD inline U64* ready(unsigned char* input, U32 s) {
    return reinterpret_cast<U64*>(input + ready_off) + s;
}
PAF_HD inline U64* done(unsigned char* output, U32 s) {
    return reinterpret_cast<U64*>(output + done_off) + s;
}
#if defined(__CUDACC__)
using Signal = cuda::atomic_ref<U64, cuda::thread_scope_system>;
__device__ inline U64 acquire(U64* ptr) {
    return Signal(*ptr).load(cuda::memory_order_acquire);
}
__device__ inline void release(U64* ptr, U64 value) {
    Signal(*ptr).store(value, cuda::memory_order_release);
}
cudaError_t launch_service(ServiceArgs args, cudaStream_t stream);
#endif
}  // namespace paf
#undef PAF_HD
