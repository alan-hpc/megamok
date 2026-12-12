#pragma once

#include <megamok/common/math.cuh>
#include <megamok/common/types.cuh>
#include <megamok/ptx/utils.cuh>
#include <megamok/scheduler/moe_forward.cuh>   // moe_pass_end

namespace megamok::sched {

// Warp-specialized backward tile phases. Per local expert e (rows = row-table rows of e):
//   DgradDown  dh  [rows, I]  = dy [rows, H] . W2_e [H, I]          M: I (W2^T, MN-major), N: rows, K: H
//   DgradUp    dx  [rows, H]  = [dg | du] [rows, 2I] . W1_e [2I, H] M: H (W1^T, MN-major), N: rows, K: 2I
//   WgradDown  dW2 [H, I]     = dy^T . h'                            M: H, N: I, K: rows (both MN-major)
//   WgradUp    dW1 [2I, H]    = [dg | du]^T . x                      M: 2I, N: H, K: rows (both MN-major)
// and, for the passes whose forward context the pool no longer holds (more routed rows than the pool):
//   L1Replay   [g | u] [rows, 2I] = x [rows, H] . W1_e^T            M: 2I (W1, K-major), N: rows, K: H
enum class BwdPhase
{
    None      = 0,
    DgradDown = 1,
    DgradUp   = 2,
    WgradDown = 3,
    WgradUp   = 4,
    L1Replay  = 5
};

struct BwdTile
{
    BwdPhase phase;
    uint32_t expert;      // local expert
    uint32_t row_begin;   // first pool row of the expert (schedule row - the pass's first row)
    uint32_t num_rows;    // padded rows of the expert (multiple of 256)
    uint32_t n_block;     // N side: dgrad row block (BLOCK_M rows) / wgrad column tile (BLOCK_M columns)
    uint32_t m_pair;      // M side 256-row pair; the CTA of cluster rank c takes rows m_pair * 256 + c * 128
};

// Static round-robin of tiles over clusters. Waves of kNumExpertsPerWave local experts, software-pipelined
// by one wave: DgradDown(w + 1), then DgradUp(w) and the wgrads of w. Every cluster walks the same list, so a
// tile's inputs come from tiles earlier in the list (the TMA producers still wait on the counters).
//
// Passes (more routed rows than the pool, kNumMaxRows): the forward ran the experts in passes of whole
// experts (scheduler/moe_forward.cuh) and left the last pass's context in the pool. The backward processes
// the last pass first, then the others in reverse, each replaying its forward context first (the dispatch warps
// pull x again, L1Replay tiles recompute gate / up). `current_pass` is the processing index (counters at
// current_pass * kNumCounterBlocks), `current_pass_row_begin` the schedule row of pool row 0.
template<uint32_t BLOCK_M, uint32_t kHidden, uint32_t kIntermediate, uint32_t kNumExpertsPerRank, uint32_t kNumExpertsPerWave, uint32_t kNumSMs, uint32_t kNumMaxRows>
struct MoEBackwardScheduler
{
    MEGAMOK_STATIC_ASSERT(kNumExpertsPerRank % kNumExpertsPerWave == 0, "Invalid wave config");
    MEGAMOK_STATIC_ASSERT(kNumSMs % 2 == 0, "2-CTA clusters");
    MEGAMOK_STATIC_ASSERT(kIntermediate % 256 == 0 and kHidden % 256 == 0, "M-side pairs are 256 rows");
    MEGAMOK_STATIC_ASSERT(kHidden % BLOCK_M == 0 and kIntermediate % BLOCK_M == 0, "wgrad N tiles");

    static constexpr uint32_t kNumClusters    = kNumSMs / 2;
    static constexpr uint32_t kDgradDownPairs = kIntermediate / 256;
    static constexpr uint32_t kDgradUpPairs   = kHidden / 256;
    static constexpr uint32_t kWgradDownPairs = kHidden / 256, kWgradDownTiles = kIntermediate / BLOCK_M;
    static constexpr uint32_t kWgradUpPairs = 2 * kIntermediate / 256, kWgradUpTiles = kHidden / BLOCK_M;
    static constexpr uint32_t kL1ReplayPairs = 2 * kIntermediate / 256;

    const int* tokens_per_expert;
    // Current pass (processing index) and the schedule row of its pool row 0
    mutable uint32_t current_pass = 0, current_pass_row_begin = 0;
    // Shared expert (local expert index kNumExpertsPerRank): its rows are this rank's tokens, at pool rows
    // shared_row_begin (after the routed pool); 0 rows = no shared expert in the kernel
    uint32_t num_shared_rows, shared_row_begin;

    CUTLASS_DEVICE explicit MoEBackwardScheduler(const int* tokens_per_expert, const uint32_t& num_shared_rows = 0, const uint32_t& shared_row_begin = 0)
        : tokens_per_expert(tokens_per_expert)
        , num_shared_rows(num_shared_rows)
        , shared_row_begin(shared_row_begin)
    {}

    CUTLASS_DEVICE bool is_shared_expert(const uint32_t& expert_idx) const
    {
        return expert_idx == kNumExpertsPerRank;
    }

    CUTLASS_DEVICE uint32_t rows_of(const uint32_t& e) const
    {
        return static_cast<uint32_t>(__ldg(tokens_per_expert + e));
    }

    // The passes as the forward packed them: pass i is the experts [first[i], first[i + 1]); returns the count
    CUTLASS_DEVICE uint32_t plan_passes(uint32_t* first) const
    {
        uint32_t n = 0;
        first[0]   = 0;
#pragma unroll 1
        for (uint32_t e = 0; e < kNumExpertsPerRank;)
        {
            e          = moe_pass_end<kNumMaxRows, kNumExpertsPerRank>(tokens_per_expert, e);
            first[++n] = e;
        }
        return n;
    }

    // Calls func(tile) for every tile of this cluster, in order, and pass_end(q) after the q-th processed pass
    template<typename Func>
    CUTLASS_DEVICE void for_each_tile(Func&& func) const
    {
        for_each_tile(func, [](const uint32_t&) {});
    }

    template<typename Func, typename PassEnd>
    CUTLASS_DEVICE void for_each_tile(Func&& func, PassEnd&& pass_end) const
    {
        uint32_t       first[kNumExpertsPerRank + 1];
        const uint32_t num_passes = plan_passes(first);
        uint32_t       next       = blockIdx.x / 2;   // global index of this cluster's next tile
        uint32_t       base       = 0;                // global index of the first tile of the list being visited
#pragma unroll 1
        for (uint32_t q = 0; q < num_passes; ++q)
        {
            const uint32_t p         = num_passes - 1 - q;
            uint32_t       row_begin = 0;
#pragma unroll 1
            for (uint32_t e = 0; e < first[p]; ++e)
                row_begin += rows_of(e);
            current_pass = q, current_pass_row_begin = row_begin;
            visit_pass(func, first[p], first[p + 1], q == 0, next, base);
            pass_end(q);
        }
    }

    // The tiles of the experts [pass_first, pass_end) (pool rows from 0); `last` = the pass whose forward
    // context the pool holds (the shared expert goes with it), else its L1Replay tiles go first
    template<typename Func>
    CUTLASS_DEVICE void visit_pass(Func&& func, const uint32_t pass_first, const uint32_t pass_end, const bool last, uint32_t& next, uint32_t& base) const
    {
        // (by value: the static constexpr tile counts must not be ODR-used in device code)
        const auto visit = [&](const BwdPhase phase, const uint32_t expert, const uint32_t row_begin, const uint32_t num_rows, const uint32_t count, const uint32_t pairs) {
            // `count` tiles laid out as (n_block, m_pair), m_pair fastest
            while (next < base + count)
            {
                const uint32_t local = next - base;
                func(BwdTile{phase, expert, row_begin, num_rows, local / pairs, local % pairs});
                next += kNumClusters;
            }
            base += count;
        };
        // A replayed pass recomputes its gate / up first
        if (not last)
        {
            uint32_t begin = 0;
#pragma unroll 1
            for (uint32_t e = pass_first; e < pass_end; ++e)
            {
                const uint32_t rows = rows_of(e);
                visit(BwdPhase::L1Replay, e, begin, rows, rows / BLOCK_M * kL1ReplayPairs, kL1ReplayPairs);
                begin += rows;
            }
        }
        // One wave ahead: the DgradDown tiles of wave w + 1 come before the DgradUp / wgrad tiles of wave w,
        // so the MMAs have ready work while DgradDown epilogues (SwiGLU backward) are still running
        const auto visit_dgrad_down = [&](const uint32_t wave, uint32_t begin) {
#pragma unroll 1
            for (uint32_t e = wave; e < wave + kNumExpertsPerWave and e < pass_end; ++e)
            {
                const uint32_t rows = rows_of(e);
                visit(BwdPhase::DgradDown, e, begin, rows, rows / BLOCK_M * kDgradDownPairs, kDgradDownPairs);
                begin += rows;
            }
            return begin;
        };
        // The shared expert's DgradDown first (its dO and x are local: no dispatch to wait for); its DgradUp
        // and wgrads after wave 0's DgradDown, like a wave of its own
        const uint32_t se = kNumExpertsPerRank, s_rows = last ? num_shared_rows : 0u, s_begin = shared_row_begin;
        if (s_rows > 0)
            visit(BwdPhase::DgradDown, se, s_begin, s_rows, s_rows / BLOCK_M * kDgradDownPairs, kDgradDownPairs);
        const auto visit_shared_rest = [&]() {
            if (s_rows == 0)
                return;
            visit(BwdPhase::DgradUp, se, s_begin, s_rows, s_rows / BLOCK_M * kDgradUpPairs, kDgradUpPairs);
            visit(BwdPhase::WgradDown, se, s_begin, s_rows, kWgradDownTiles * kWgradDownPairs, kWgradDownPairs);
            visit(BwdPhase::WgradUp, se, s_begin, s_rows, kWgradUpTiles * kWgradUpPairs, kWgradUpPairs);
        };
        uint32_t wave_begin = 0;
#if defined(MEGAMOK_NO_LOOKAHEAD)
        visit_shared_rest();
#else
        uint32_t next_begin = visit_dgrad_down(pass_first, 0);
        visit_shared_rest();
#endif
#pragma unroll 1
        for (uint32_t wave = pass_first; wave < pass_end; wave += kNumExpertsPerWave)
        {
#if defined(MEGAMOK_NO_LOOKAHEAD)
            const uint32_t this_end = visit_dgrad_down(wave, wave_begin);   // A/B: no lookahead
#else
            const uint32_t this_end = next_begin;
            if (wave + kNumExpertsPerWave < pass_end)
                next_begin = visit_dgrad_down(wave + kNumExpertsPerWave, this_end);
#endif
            uint32_t begin = wave_begin;
#pragma unroll 1
            for (uint32_t e = wave; e < wave + kNumExpertsPerWave and e < pass_end; ++e)
            {
                const uint32_t rows = rows_of(e);
                visit(BwdPhase::DgradUp, e, begin, rows, rows / BLOCK_M * kDgradUpPairs, kDgradUpPairs);
                begin += rows;
            }
            begin = wave_begin;
#pragma unroll 1
            for (uint32_t e = wave; e < wave + kNumExpertsPerWave and e < pass_end; ++e)
            {
                const uint32_t rows = rows_of(e);
                if (rows > 0)
                {
                    visit(BwdPhase::WgradDown, e, begin, rows, kWgradDownTiles * kWgradDownPairs, kWgradDownPairs);
                    visit(BwdPhase::WgradUp, e, begin, rows, kWgradUpTiles * kWgradUpPairs, kWgradUpPairs);
                }
                begin += rows;
            }
            wave_begin = this_end;
        }
    }
};

}   // namespace megamok::sched
