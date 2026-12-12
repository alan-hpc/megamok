// Cluster Launch Control for a one-dimensional grid of two-CTA compute clusters.
#pragma once

#include <cutlass/arch/barrier.h>
#include <megamok/ptx/utils.cuh>

namespace megamok::sched {

struct alignas(16) ForwardClcScratch
{
    uint32_t response[4];
    cutlass::arch::ClusterTransactionBarrier complete;
    cutlass::arch::ClusterBarrier armed;
    static constexpr uint32_t kNoWork = ~uint32_t{0};

    // One lane per CTA, followed by fence_barrier_init and cluster entry sync.
    CUTLASS_DEVICE void init()
    {
        complete.init(1);
        armed.init(2);
    }

    // Only the two scheduler warps participate. The leader may replace the
    // multicast response after both CTAs have consumed it and armed their
    // local completion barriers for the next 16-byte transaction.
    CUTLASS_DEVICE uint32_t claim(uint32_t parity)
    {
#if defined(CUTLASS_ARCH_CLC_ENABLED)
        uint32_t block = kNoWork;
        if (ptx::get_lane_idx() == 0)
        {
            complete.arrive_and_expect_tx(sizeof(response));
            armed.arrive(0, true);
            const uint32_t address = cute::cast_smem_ptr_to_uint(response);
            if (cute::block_rank_in_cluster() == 0)
            {
                armed.wait(parity);
                const uint32_t barrier = cute::cast_smem_ptr_to_uint(&complete);
                asm volatile("clusterlaunchcontrol.try_cancel.async.shared::cta.mbarrier::complete_tx::bytes"
                             ".multicast::cluster::all.b128 [%0], [%1];"
                             :: "r"(address), "r"(barrier) : "memory");
            }
            complete.wait(parity);
            asm volatile("{\n\t"
                         ".reg .b128 result;\n\t"
                         ".reg .pred valid;\n\t"
                         "ld.shared.b128 result, [%1];\n\t"
                         "clusterlaunchcontrol.query_cancel.is_canceled.pred.b128 valid, result;\n\t"
                         "mov.u32 %0, 0xffffffff;\n\t"
                         "@valid clusterlaunchcontrol.query_cancel.get_first_ctaid.v4.b32.b128 "
                         "{%0, _, _, _}, result;\n\t"
                         "}"
                         : "=r"(block) : "r"(address) : "memory");
            cutlass::arch::fence_view_async_shared();
        }
        return __shfl_sync(0xffffffff, block, 0);
#else
        CUTLASS_NOT_IMPLEMENTED();
        return kNoWork;
#endif
    }
};

static_assert(sizeof(ForwardClcScratch) == 32 && alignof(ForwardClcScratch) == 16);

}   // namespace megamok::sched
