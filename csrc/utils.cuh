// Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
#pragma once

#include "barrier_state.cuh"

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cute/arch/copy_sm90_tma.hpp>
#include <megamok/common/exception.cuh>
#include <megamok/ptx/tma.cuh>

namespace utils {

namespace all_gather_top_experts {

struct globals
{
    int* local_ptr;
    int* multicast_ptr;
    int  rank;
    int  numel;
    int  chunk_bytes;

    __host__ inline dim3 grid() const
    {
        return dim3(numel * sizeof(int) / chunk_bytes);
    }

    __host__ inline int dynamic_shared_memory() const
    {
        return chunk_bytes + 1024;
    }
};

static __global__ __launch_bounds__(1, 1) void all_gather_top_experts_kernel(const __grid_constant__ globals G)
{
    extern __shared__ __align__(128) unsigned char shared[];
    __shared__ uint64_t                            arrived_storage;
    auto*                                          arrived = reinterpret_cast<cutlass::arch::ClusterTransactionBarrier*>(&arrived_storage);
    const int                                      offset  = blockIdx.x * G.chunk_bytes / sizeof(int);

    arrived->init(1);
    cutlass::arch::fence_barrier_init();
    megamok::ptx::mbarrier_arrive_and_set_tx(arrived, G.chunk_bytes);
    megamok::ptx::tma_load_1d(shared, G.local_ptr + offset, arrived, G.chunk_bytes, cute::TMA::CacheHintSm90::EVICT_NORMAL);
    uint32_t phase = 0;
    megamok::ptx::mbarrier_wait_and_flip_phase(arrived, phase);
    megamok::ptx::tma_store_1d(G.multicast_ptr + G.rank * G.numel + offset, shared, G.chunk_bytes);
    cute::tma_store_arrive();
    megamok::ptx::tma_store_wait<0>();
}

static __host__ void all_gather_top_experts_entrypoint(
    const at::Tensor& top_experts,
    const at::Tensor& all_gather_top_experts_buffer,
    int64_t           all_gather_top_experts_buffer_multicast_ptr,
    int               rank,
    int               chunk_bytes)
{
    (void)all_gather_top_experts_buffer;
    const int numel = top_experts.numel();

    globals G{
        .local_ptr     = top_experts.data_ptr<int>(),
        .multicast_ptr = reinterpret_cast<int*>(all_gather_top_experts_buffer_multicast_ptr),
        .rank          = rank,
        .numel         = numel,
        .chunk_bytes   = chunk_bytes,
    };
    C10_CUDA_CHECK(cudaFuncSetAttribute(all_gather_top_experts_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, G.dynamic_shared_memory()));
    all_gather_top_experts_kernel<<<G.grid(), 1, G.dynamic_shared_memory(), at::cuda::getCurrentCUDAStream()>>>(G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}   // namespace all_gather_top_experts

namespace barrier_all {

struct globals
{
    uint32_t* multicast_ptr;
    uint32_t* local_ptr;
    uint32_t* target_ptr;
    uint32_t  ep_size;
};

static __global__ __launch_bounds__(1, 1) void barrier_all_kernel(const __grid_constant__ globals G)
{
    const uint32_t target = atomicAdd(G.target_ptr, G.ep_size) + G.ep_size;

    asm volatile("{multimem.red.release.sys.global.add.u32 [%0], 1;}" ::"l"(G.multicast_ptr) : "memory");
    // The counter is updated through its multicast alias and polled through its unicast alias
    asm volatile("{fence.proxy.alias;}" ::: "memory");

    // Same timeout budget as the warp-specialized grid / NVLink barriers.
    constexpr int64_t kNumTimeoutCycles = 60ll * 2000000000ll;
    const auto        start_clock       = clock64();
    uint32_t          value;
    do
    {
        asm volatile("{ld.relaxed.sys.global.u32 %0, [%1];}" : "=r"(value) : "l"(G.local_ptr) : "memory");
        if (target_reached(value, target))
            break;
        if (clock64() - start_clock >= kNumTimeoutCycles)
        {
            printf("MegaMoK schedule barrier timeout: value=%u, target=%u, ep_size=%u\n", value, target, G.ep_size);
            asm volatile("trap;");
        }
    } while (true);
    asm volatile("{fence.acquire.sys;}" ::: "memory");
}

static __host__ void barrier_all_entrypoint(
    const at::Tensor&           barrier_buffer,
    const std::vector<int64_t>& barrier_buffer_ptrs,
    int64_t                     barrier_buffer_multicast_ptr,
    const at::Tensor&           target)
{
    const int64_t barrier_buffer_local_ptr = reinterpret_cast<int64_t>(barrier_buffer.data_ptr<int>());
    const int64_t target_ptr               = reinterpret_cast<int64_t>(target.data_ptr<int>());

    globals G{
        .multicast_ptr = reinterpret_cast<uint32_t*>(barrier_buffer_multicast_ptr),
        .local_ptr     = reinterpret_cast<uint32_t*>(barrier_buffer_local_ptr),
        .target_ptr    = reinterpret_cast<uint32_t*>(target_ptr),
        .ep_size       = static_cast<uint32_t>(barrier_buffer_ptrs.size()),
    };
    barrier_all_kernel<<<1, 1, 0, at::cuda::getCurrentCUDAStream()>>>(G);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}   // namespace barrier_all

}   // namespace utils
