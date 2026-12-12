#pragma once

#include <cstdint>

#include <cute/arch/cluster_sm90.hpp>
#include <cute/arch/copy_sm90_tma.hpp>

#include <megamok/common/exception.cuh>
#include <megamok/common/math.cuh>
#include <megamok/ptx/ld_st.cuh>
#include <megamok/ptx/tma.cuh>
#include <megamok/ptx/utils.cuh>

namespace megamok::moe {

// Dispatch warps push completed forward y / backward dX rows to their source ranks.
// done_counts orders the epilogue's local HBM stores before this two-slot pipeline,
// keeping NVLink back-pressure off the epilogue and MMAs.
//
// Work units are 32 rows of one M block, dealt round-robin to the warps: 8 warps share a block's counter
// (waited with a backoff), and the lanes load the unit's schedule entries at once. The elected lane runs a
// two-slot pipeline: row i's NVLink store from one slot while row i + 1 loads into the other.
template<uint32_t BLOCK_M, uint32_t kNumGlobalWarps, uint32_t kTokenBytes, uint32_t kNumTilesPerBlock, typename SlotBuffer, typename SlotBarrier, typename DstPtr>
CUTLASS_DEVICE void deferred_row_combine(const uint32_t global_warp_idx, const uint32_t lane_idx, const uint32_t num_rows, const int* schedule_peer_rank, const int* schedule_peer_token_idx, uint32_t* done_counts, void* rows, const SlotBuffer& slot_buffer, const SlotBarrier& slot_mbarrier, uint32_t* phase, const DstPtr& dst_ptr)
{
    constexpr uint32_t kRowsPerUnit = 32;
    MEGAMOK_STATIC_ASSERT(BLOCK_M % kRowsPerUnit == 0, "A unit must not straddle M blocks");
    const bool     leader     = cute::elect_one_sync();
    const uint32_t num_units  = num_rows / kRowsPerUnit;
    const auto     issue_load = [&](const uint32_t& row, const uint32_t& s) {
        ptx::tma_load_1d(slot_buffer(s).get_base_ptr(), math::advance_ptr(rows, static_cast<uint64_t>(row) * kTokenBytes), slot_mbarrier(s), kTokenBytes);
        ptx::mbarrier_arrive_and_set_tx(slot_mbarrier(s), kTokenBytes);
    };
    uint32_t slot = 0;
    for (uint32_t unit = global_warp_idx; unit < num_units; unit += kNumGlobalWarps)
    {
        const uint32_t row0          = unit * kRowsPerUnit;
        const int      my_peer       = __ldg(schedule_peer_rank + row0 + lane_idx);
        const uint32_t my_token_topk = static_cast<uint32_t>(__ldg(schedule_peer_token_idx + row0 + lane_idx));
        uint32_t       valid         = __ballot_sync(0xffffffff, my_peer >= 0);   // padding rows have no destination
        if (valid == 0)
            continue;
        uint32_t j = __ffs(valid) - 1;
        valid &= valid - 1;
        if (leader)
        {
            while (ptx::ld_acq(done_counts + row0 / BLOCK_M) != kNumTilesPerBlock)
                __nanosleep(64);
            // The slot's last store (the one before the newest) has read its shared memory
            cute::tma_store_wait<1>();
            issue_load(row0 + j, slot);
        }
        while (true)
        {
            const uint32_t peer       = static_cast<uint32_t>(__shfl_sync(0xffffffff, my_peer, j));
            const uint32_t token_topk = __shfl_sync(0xffffffff, my_token_topk, j);
            const bool     has_next   = valid != 0;
            const uint32_t next_j     = has_next ? __ffs(valid) - 1 : 0;
            if (leader)
            {
                ptx::mbarrier_wait_and_flip_phase(slot_mbarrier(slot), phase[slot]);
                ptx::tma_store_1d(dst_ptr(peer, token_topk), slot_buffer(slot).get_base_ptr(), kTokenBytes);
                cute::tma_store_arrive();
                if (has_next)
                {
                    cute::tma_store_wait<1>();   // the other slot's store has read its shared memory
                    issue_load(row0 + next_j, slot ^ 1);
                }
            }
            __syncwarp();
            slot ^= 1;
            if (not has_next)
                break;
            j = next_j;
            valid &= valid - 1;
        }
    }
    // Every push has landed before the NVLink barrier that precedes the source ranks' final reduction
    if (leader)
    {
        ptx::tma_store_wait<0>();
        asm volatile("fence.proxy.async.global;" ::: "memory");
    }
    __syncwarp();
    __threadfence_system();
}

}   // namespace megamok::moe
