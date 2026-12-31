#pragma once
#include "layout.cuh"

namespace paf::moe::hopper {

// K-major / K-major SS. The two inputs are SMEM descriptors. Four adjacent
// warps must execute every instruction in the same order. The predicate
// enables FP32 accumulation into the previous K slice's registers.
template<int N>
__device__ __forceinline__ void mma(float (&d)[N/2], U64 a, U64 b) {
    static_assert(N == 8 || N == 16 || N == 32 || N == 48);
    if constexpr (N == 8) {
        asm volatile(
            "{ .reg .pred p; setp.eq.u32 p, 0, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3}, %4, %5, p, 1, 1, 0, 0; }"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
            : "l"(a), "l"(b) : "memory");
    }
    else if constexpr (N == 16) {
        asm volatile(
            "{ .reg .pred p; setp.eq.u32 p, 0, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7}, %8, %9, p, 1, 1, 0, 0; }"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
              "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
            : "l"(a), "l"(b) : "memory");
    }
    else if constexpr (N == 32) {
        asm volatile(
            "{ .reg .pred p; setp.eq.u32 p, 0, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, %16, %17, p, 1, 1, 0, 0; }"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
              "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
              "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
              "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
            : "l"(a), "l"(b) : "memory");
    }
    else if constexpr (N == 48) {
        asm volatile(
            "{ .reg .pred p; setp.eq.u32 p, 0, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 "
            "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, %24, %25, p, 1, 1, 0, 0; }"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
              "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
              "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
              "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
              "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
              "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
            : "l"(a), "l"(b) : "memory");
    }
}

template<int N>
struct Accumulator {
    float lo[N/2], hi[N/2];

    __device__ __forceinline__ void step(U32 w_base, U32 x_base) {
        const U64 w = descriptor(w_base);
        const U64 x = descriptor(x_base);
        asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
        #pragma unroll
        for (int k = 0; k < bk; k += 16) {
            mma<N>(lo, w + k/8, x + k/8);
            mma<N>(hi, w + half_bytes/16 + k/8, x + k/8);
        }
        asm volatile("wgmma.commit_group.sync.aligned;\n"
                     "wgmma.wait_group.sync.aligned 0;" ::: "memory");
        // Keep LLVM/NVVM from reading or reusing accumulator registers
        // before the asynchronous group completes.
        #pragma unroll
        for (int i = 0; i < N/2; ++i)
            asm volatile("" : "+f"(lo[i]), "+f"(hi[i]));
    }
};

}  // namespace paf::moe::hopper
