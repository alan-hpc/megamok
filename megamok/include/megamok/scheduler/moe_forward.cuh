#pragma once

#include <megamok/common/cute_tie.cuh>
#include <megamok/common/math.cuh>
#include <megamok/common/types.cuh>
#include <megamok/layout/moe.cuh>
#include <megamok/scheduler/forward_launch_phase.cuh>
#include <megamok/ptx/ld_st.cuh>
#include <megamok/ptx/utils.cuh>

namespace megamok::sched {

// Computation phase for the current block
enum class BlockPhase
{
    None    = 0,
    Linear1 = 1,
    Linear2 = 2
};

// Warp-specialized block scheduler: DeepGEMM's L1 -> L2 wave order, but the per-expert row
// counts come from the row table (``tokens_per_expert``, each padded to a multiple of 256 rows) instead
// of the dispatch-time arrival counters, so the pool layout is the row-table layout and is known at launch.
// Padding rows are zero-filled by the dispatch warps, so every block is full (valid M == BLOCK_M).
//
// Passes: when the routed rows R exceed the pool (kNumMaxRows), the experts are packed greedily, whole, into
// passes of at most kNumMaxRows rows each (one expert always fits: it has at most num_ranks * T rows). The
// passes run one after the other through the same pool; pool row = schedule row - the pass's first row, and
// the arrival counters of pass p sit at p * kNumCounterBlocks. R <= kNumMaxRows is one pass, as before.
template<uint32_t kNumMaxRows, uint32_t kNumExpertsPerRank>
CUTLASS_DEVICE uint32_t moe_pass_end(const int* tokens_per_expert, const uint32_t& first_expert)
{
    // One past the last expert of the pass that starts at `first_expert`
    uint32_t rows = 0, e = first_expert;
    while (e < kNumExpertsPerRank)
    {
        const uint32_t n = static_cast<uint32_t>(__ldg(tokens_per_expert + e));
        if (e > first_expert and rows + n > kNumMaxRows)
            break;
        rows += n, ++e;
    }
    return e;
}

template<uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K, uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K, uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K, uint32_t kNumExpertsPerRank, uint32_t kNumExpertsPerWave, uint32_t kNumSMs, uint32_t kNumRanks, uint32_t kNumMaxRows, uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u), uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N, uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N, uint32_t kNumL1BlockKs = L1_SHAPE_K / BLOCK_K, uint32_t kNumL2BlockKs = L2_SHAPE_K / BLOCK_K>
struct MoEForwardScheduler
{
    MEGAMOK_STATIC_ASSERT(L1_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    MEGAMOK_STATIC_ASSERT(L2_SHAPE_N % BLOCK_N == 0, "Invalid shape");
    MEGAMOK_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    MEGAMOK_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    MEGAMOK_STATIC_ASSERT(kNumExpertsPerRank % kNumExpertsPerWave == 0, "Invalid wave config");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    MEGAMOK_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    MEGAMOK_STATIC_ASSERT(kNumL1BlockNs % 2 == 0, "L1 N block count must be even for 2-CTA cluster");
    MEGAMOK_STATIC_ASSERT(kNumL2BlockNs % 2 == 0, "L2 N block count must be even for 2-CTA cluster");

    // Padded per-local-expert row counts (row table)
    const int* tokens_per_expert;
    // Shared expert (local expert index kNumExpertsPerRank): its rows are this rank's tokens, pool blocks after
    // the routed pool (kSharedPoolBlockOffset); 0 rows = no shared expert in the kernel
    uint32_t num_shared_rows = 0, shared_pool_block_offset = 0;

    // Scheduler state
    BlockPhase next_phase = BlockPhase::Linear1;

    // Current expert and block indices
    uint32_t current_local_expert_idx  = 0;
    uint32_t current_num_tokens        = 0;
    uint32_t current_pool_block_offset = 0;
    // Current pass and the schedule row of its pool row 0
    uint32_t current_pass           = 0;
    uint32_t current_pass_row_begin = 0;
    uint32_t block_idx              = 0;
    uint32_t m_block_idx            = 0;
    uint32_t n_block_idx            = 0;

#if MEGAMOK_STAGED_FORWARD
    ForwardLaunchPhase launch_phase;
    uint32_t launch_pass;

    CUTLASS_DEVICE void set_launch_phase(ForwardLaunchPhase phase, uint32_t pass)
    {
        launch_phase = phase;
        launch_pass = pass;
    }
#endif

    // Pre-cached per-expert token counts (filled during `for_each_block` init)
    // Layout: `stored_num_tokens_per_expert[i]` holds expert (i * 32 + lane_idx)'s count
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};

    CUTLASS_DEVICE explicit MoEForwardScheduler(const int* tokens_per_expert, const uint32_t& num_shared_rows = 0, const uint32_t& shared_pool_block_offset = 0)
        : tokens_per_expert(tokens_per_expert)
        , num_shared_rows(num_shared_rows)
        , shared_pool_block_offset(shared_pool_block_offset)
    {
        block_idx = blockIdx.x;
    }

    CUTLASS_DEVICE bool is_shared_expert(const uint32_t& expert_idx) const
    {
        return expert_idx == kNumExpertsPerRank;
    }

    CUTLASS_DEVICE uint32_t get_wave_expert_end_idx() const
    {
        return math::align(current_local_expert_idx + 1, kNumExpertsPerWave);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const
    {
        uint32_t valid_value;
#pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++i)
        {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ? stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx)
    {
        uint32_t num_blocks = 0;
#pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++i)
        {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE void advance_expert_idx()
    {
        current_pool_block_offset += get_current_num_m_blocks();
        current_local_expert_idx += 1;
        current_num_tokens = get_num_tokens(current_local_expert_idx);
    }

    CUTLASS_DEVICE void set_expert_idx(const uint32_t& expert_idx)
    {
        current_local_expert_idx  = expert_idx;
        current_num_tokens        = get_num_tokens(expert_idx);
        current_pool_block_offset = get_pool_block_offset(expert_idx);
    }

    CUTLASS_DEVICE uint32_t get_current_pool_block_offset() const
    {
        return current_pool_block_offset;
    }

    CUTLASS_DEVICE uint32_t get_current_num_m_blocks() const
    {
        return math::ceil_div(current_num_tokens, BLOCK_M);
    }

    template<bool kDoUMMAAligned = false>
    CUTLASS_DEVICE uint32_t get_valid_m() const
    {
        const auto m = cute::min(current_num_tokens - m_block_idx * BLOCK_M, BLOCK_M);
        return kDoUMMAAligned ? math::align(m, 16u) : m;
    }

    CUTLASS_DEVICE bool fetch_next_l1_block()
    {
        const auto wave_end_expert_idx = get_wave_expert_end_idx();
        while (current_local_expert_idx < wave_end_expert_idx)
        {
            const auto num_m_blocks = get_current_num_m_blocks();
            m_block_idx             = block_idx / kNumL1BlockNs;
            if (m_block_idx < num_m_blocks)
                return true;

            // Current expert is fully assigned, move to the next
            block_idx -= num_m_blocks * kNumL1BlockNs;
            advance_expert_idx();
        }
        return false;
    }

    CUTLASS_DEVICE bool fetch_next_l2_block()
    {
        const auto wave_end_expert_idx = get_wave_expert_end_idx();
        while (current_local_expert_idx < wave_end_expert_idx)
        {
            const auto num_m_blocks = get_current_num_m_blocks();
            if (block_idx < num_m_blocks * kNumL2BlockNs)
            {
                m_block_idx = block_idx / kNumL2BlockNs;
                return true;
            }

            // Current expert is fully assigned, move to the next
            block_idx -= num_m_blocks * kNumL2BlockNs;
            advance_expert_idx();
        }
        return false;
    }

    // Core state machine: assigns the next block
    CUTLASS_DEVICE cute::tuple<BlockPhase, uint32_t, uint32_t, uint32_t> get_next_block()
    {
        while (true)
        {
            if (current_local_expert_idx >= kNumExpertsPerRank)
                break;

            if (next_phase == BlockPhase::Linear1)
            {
                if (fetch_next_l1_block())
                {
                    // Found a new L1 block
                    n_block_idx = block_idx - m_block_idx * kNumL1BlockNs;
                    // Jump to next block
                    block_idx += kNumSMs;
                    return {BlockPhase::Linear1, current_local_expert_idx, m_block_idx, n_block_idx};
                }
                else
                {
                    // L1 for the current wave is complete, transition to L2
                    next_phase = BlockPhase::Linear2;
                    set_expert_idx(math::align<uint32_t, false>(current_local_expert_idx - 1, kNumExpertsPerWave));
                }
            }
            else
            {
                if (fetch_next_l2_block())
                {
                    // Found a new L2 block
                    n_block_idx = block_idx - m_block_idx * kNumL2BlockNs;
                    // Jump to next block
                    block_idx += kNumSMs;
                    return {BlockPhase::Linear2, current_local_expert_idx, m_block_idx, n_block_idx};
                }
                else
                {
                    // Move to L1 of the next wave
                    next_phase = BlockPhase::Linear1;
                }
            }
        }

        // All waves and experts are fully processed
        return {BlockPhase::None, 0, 0, 0};
    }

    CUTLASS_DEVICE void fetch_expert_recv_count()
    {
// NOTES: each lane caches experts at indices (i * 32 + lane_idx); the schedule is complete before launch
#pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++i)
        {
            const auto expert_idx           = i * 32 + ptx::get_lane_idx();
            stored_num_tokens_per_expert[i] = expert_idx < kNumExpertsPerRank ? static_cast<uint32_t>(__ldg(tokens_per_expert + expert_idx)) : 0;
        }
        __syncwarp();
    }

    // Static round-robin of blocks over CTAs, waves software-pipelined by one: L1(0), then for every wave w
    // L1(w + 1) followed by L2(w), so the MMAs have ready L1 work while wave w's L1 epilogues finish (L2 waits
    // for them). The two CTAs of a cluster take consecutive blocks: same M block, N blocks 2j and 2j + 1.
    // Passes run in order (no lookahead across them); `pass_end(p)` is called after the last block of pass p.
    template<typename Func>
    CUTLASS_DEVICE void for_each_block(Func&& func)
    {
        for_each_block(func, [](const uint32_t&) {});
    }

    template<typename Func, typename PassEnd>
    CUTLASS_DEVICE void for_each_block(Func&& func, PassEnd&& pass_end)
    {
        fetch_expert_recv_count();
        uint32_t next = block_idx;   // this CTA's next global block index
        uint32_t base = 0;           // global index of the first block of the list being visited
        // (by value: the static constexpr block counts must not be ODR-used in device code)
        const auto visit = [&](const BlockPhase phase, const uint32_t expert, const uint32_t pool_block_offset, const uint32_t num_n_blocks, const uint32_t num_k_blocks) {
            const uint32_t num_tokens = is_shared_expert(expert) ? num_shared_rows : get_num_tokens(expert);
            const uint32_t count      = math::ceil_div(num_tokens, BLOCK_M) * num_n_blocks;
            while (next < base + count)
            {
                const uint32_t local      = next - base;
                current_local_expert_idx  = expert;
                current_num_tokens        = num_tokens;
                current_pool_block_offset = pool_block_offset;
                m_block_idx               = local / num_n_blocks;
                n_block_idx               = local % num_n_blocks;
#if MEGAMOK_STAGED_FORWARD
                // A stream boundary separates the two GEMMs when static CTAs can
                // execute in batches. A waiting FC2 cannot prevent its FC1 from launching.
                if (current_pass == launch_pass &&
                    ((phase == BlockPhase::Linear1 && launch_phase == ForwardLaunchPhase::ComputeL1) ||
                     (phase == BlockPhase::Linear2 && launch_phase == ForwardLaunchPhase::ComputeL2)))
#endif
                    func(phase, expert, num_k_blocks, m_block_idx, n_block_idx);
                next += kNumSMs;
            }
            base += count;
        };
        // The experts [wave, min(wave + kNumExpertsPerWave, end)) of the current pass
        const auto visit_wave = [&](const BlockPhase phase, const uint32_t wave, const uint32_t end, uint32_t pool_block_offset) {
#pragma unroll 1
            for (uint32_t e = wave; e < wave + kNumExpertsPerWave and e < end; ++e)
            {
                if (phase == BlockPhase::Linear1)
                    visit(phase, e, pool_block_offset, kNumL1BlockNs, kNumL1BlockKs);
                else
                    visit(phase, e, pool_block_offset, kNumL2BlockNs, kNumL2BlockKs);
                pool_block_offset += math::ceil_div(get_num_tokens(e), BLOCK_M);
            }
            return pool_block_offset;
        };
        // The shared expert needs no dispatch: its L1 goes first (the MMAs start while the pulls are in
        // flight), its L2 with wave 0's (both in pass 0)
        current_pass = 0, current_pass_row_begin = 0;
        if (num_shared_rows > 0)
            visit(BlockPhase::Linear1, kNumExpertsPerRank, shared_pool_block_offset, kNumL1BlockNs, kNumL1BlockKs);
        bool       shared_l2_pending = num_shared_rows > 0;
        const auto visit_shared_l2   = [&]() {
            if (shared_l2_pending)
                visit(BlockPhase::Linear2, kNumExpertsPerRank, shared_pool_block_offset, kNumL2BlockNs, kNumL2BlockKs);
            shared_l2_pending = false;
        };
        uint32_t pass = 0, pass_row_begin = 0;
#pragma unroll 1
        for (uint32_t first = 0; first < kNumExpertsPerRank; ++pass)
        {
            const uint32_t end = moe_pass_end<kNumMaxRows, kNumExpertsPerRank>(tokens_per_expert, first);
            current_pass = pass, current_pass_row_begin = pass_row_begin;
#if defined(MEGAMOK_NO_LOOKAHEAD)
            // A/B: each wave's L1 then its L2
            uint32_t wave_offset = 0;
#    pragma unroll 1
            for (uint32_t wave = first; wave < end; wave += kNumExpertsPerWave)
            {
                const uint32_t this_end = visit_wave(BlockPhase::Linear1, wave, end, wave_offset);
                visit_shared_l2();
                visit_wave(BlockPhase::Linear2, wave, end, wave_offset);
                wave_offset = this_end;
            }
#else
            uint32_t wave_offset = 0;
            uint32_t next_offset = visit_wave(BlockPhase::Linear1, first, end, 0);
#    pragma unroll 1
            for (uint32_t wave = first; wave < end; wave += kNumExpertsPerWave)
            {
                const uint32_t this_end = next_offset;
                if (wave + kNumExpertsPerWave < end)
                    next_offset = visit_wave(BlockPhase::Linear1, wave + kNumExpertsPerWave, end, this_end);
                visit_shared_l2();
                visit_wave(BlockPhase::Linear2, wave, end, wave_offset);
                wave_offset = this_end;
            }
#endif
#if MEGAMOK_STAGED_FORWARD
            if (pass == launch_pass)
            {
                pass_end(pass);
                return;
            }
#else
            pass_end(pass);
#endif
            pass_row_begin += wave_offset * BLOCK_M;
            first = end;
        }
    }
};

}   // namespace megamok::sched
