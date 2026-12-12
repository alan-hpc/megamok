// Warp-specialized BF16 backward with fixed row-table slots.
// DgradDown rebuilds SwiGLU and router gradients; DgradUp pushes input gradients.
// Wgrad tiles accumulate into FP32 buffers; earlier passes replay their context.
#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include <megamok/profiler.cuh>

#include <megamok/comm/barrier.cuh>
#include <megamok/common/math.cuh>
#include <megamok/common/tma_copy.cuh>
#include <megamok/common/utils.cuh>
#include <megamok/impls/moe_deferred_combine.cuh>
#include <megamok/layout/moe.cuh>
#include <megamok/layout/sym_buffer.cuh>
#include <megamok/mma/sm100.cuh>
#include <megamok/ptx/tcgen05.cuh>
#include <megamok/ptx/tma.cuh>
#include <megamok/ptx/utils.cuh>
#include <megamok/scheduler/moe_backward.cuh>

namespace megamok {

// Per-local-expert descriptors for experts in separate allocations: W2_e^T / W1_e^T (MN-major M side)
template<uint32_t kNumExperts>
struct ExpertTmaDescriptorsBwd
{
    cute::TmaDescriptor w2_mn[kNumExperts];
    cute::TmaDescriptor w1_mn[kNumExperts];
    cute::TmaDescriptor w1_k[kNumExperts];   // L1Replay: W1 [2I, H] K-major
};

template<
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden,
    uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t kNumTopk,
    uint32_t kNumExpertsPerWave,
    uint32_t BLOCK_M,   // N side: rows per dgrad tile / columns per wgrad tile (UMMA_N)
    uint32_t kNumMaxRows,
    uint32_t kNumStages,
    uint32_t kNumDispatchThreads,
    uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs,
    uint32_t kNumRanks,
    float    kActivationClamp,
    uint32_t kNumDispatchWarps       = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps       = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups  = kNumEpilogueWarps / 4,
    uint32_t kNumThreads             = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumExpertsPerRank      = kNumExperts / kNumRanks>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void sm100_bf16_moe_backward_impl(
    void*              d_x,   // [num_tokens, kHidden] out: routed part of the input gradient
    const uint32_t     num_tokens,
    void*              profiler_buffer,
    const int*         schedule_peer_rank,
    const int*         schedule_peer_token_idx,
    const int*         tokens_per_expert,
    const int*         num_rows_ptr,
    const int*         uniq_peer_rank,
    const int*         uniq_peer_token,
    const int*         uniq_rows,
    const int*         comb_meta,
    const int*         pad_rows,
    const int*         dedup_meta,
    float*             row_weights,   // [kNumMaxRows] from the forward (a replayed pass rewrites it)
    const nv_bfloat16* gate_routed,   // [kNumMaxRows, I] from the forward
    const nv_bfloat16* up_routed,     // [kNumMaxRows, I] from the forward
    void*              dy_rows,       // [kNumMaxRows, H] scratch: dO per row
    nv_bfloat16*       dg_rows,
    nv_bfloat16*       du_rows,
    nv_bfloat16*       hp_rows,    // [kNumMaxRows, I] scratch
    float*             ds_parts,   // [kNumMaxRows, I / 128] scratch
    void*              dx_rows,    // [kNumMaxRows, H] scratch
    void*              x_routed,   // [kNumMaxRows, H] from the forward (a replayed pass rewrites it)
    float*             d_w1,
    float*             d_w2,   // [E_local, 2I, H], [E_local, H, I] FP32, accumulated
    // Counters, [kNumExpertsPerRank passes][kNumCounterBlocks] each (x_arrival / r_done: replayed passes), zeroed
    uint32_t* dy_arrival,
    uint32_t* b1_done,
    uint32_t* b2_done,
    uint32_t* x_arrival,
    uint32_t* r_done,
    // Passes (more routed rows than the pool; scheduler/moe_forward_bwd.cuh); pass_done[q]: the CTAs done with
    // the q-th processed pass, zeroed
    const uint32_t allow_multi_pass,
    uint32_t*      pass_done,
    // 1: the forward did not keep x_routed (x_routed is scratch): every row's token is pulled again too
    const uint32_t pull_x,
    // 1: the DgradUp epilogue keeps the routed rows' dx in dx_rows and the dispatch warps push them to the
    // source ranks as their blocks complete (deferred per-row combine); 0: the epilogue writes them remotely
    const uint32_t deferred_combine,
    // Shared expert in the kernel (0 rows = none): pool rows kNumMaxRows + token; its forward gate / up [T, I];
    // FP32 weight gradients accumulated into d_shared_w1 [2I, H] and d_shared_w2 [H, I]
    const uint32_t     num_shared_rows,
    const nv_bfloat16* gate_shared,
    const nv_bfloat16* up_shared,
    float*             d_shared_w1,
    float*             d_shared_w2,
    // Experts in separate allocations: weights through expert_maps; their FP32 gradients through
    // d_w1_ptrs / d_w2_ptrs (device arrays of per-expert [2I, H] / [H, I] buffers), else d_w1 / d_w2
    const uint32_t          split_weights,
    const __grid_constant__ ExpertTmaDescriptorsBwd<kNumExperts / kNumRanks> expert_maps,
    float* const*                                                            d_w1_ptrs,
    float* const*                                                            d_w2_ptrs,
    const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
    const __grid_constant__ cute::TmaDescriptor tm_w2_mn,        // W2 [E*H, I]: inner I
    const __grid_constant__ cute::TmaDescriptor tm_w1_mn,        // W1 [E*2I, H]: inner H
    const __grid_constant__ cute::TmaDescriptor tm_dy_k,         // dy [rows, H] K-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_dg_k,         // dg [rows, I] K-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_du_k,         // du [rows, I] K-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_dy_mn,        // dy [rows, H] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_hp_mn,        // h' [rows, I] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_dg_mn,        // dg [rows, I] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_du_mn,        // du [rows, I] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_x_mn,         // x_routed [rows, H] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_dx_store,     // dx [rows, H] store boxes
    const __grid_constant__ cute::TmaDescriptor tm_do_k,         // dO [T, H] (sym buffer) K-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_do_mn,        // dO [T, H] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_x_local_mn,   // x [T, H] MN-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_sw1_mn,       // shared W1 [2I, H]: inner H
    const __grid_constant__ cute::TmaDescriptor tm_sw2_mn,       // shared W2 [H, I]: inner I
    const __grid_constant__ cute::TmaDescriptor tm_x_k,          // L1Replay: x_routed [rows, H] K-major boxes
    const __grid_constant__ cute::TmaDescriptor tm_w1_k,         // L1Replay: W1 [E*2I, H] K-major
    const __grid_constant__ cute::TmaDescriptor tm_gate_store,   // L1Replay: gate [rows, I] store boxes
    const __grid_constant__ cute::TmaDescriptor tm_up_store,     // L1Replay: up [rows, I] store boxes
    // DgradDown: the forward's gate / up, [16 rows, 128 i] boxes (routed pool rows, then the shared expert's tokens)
    const __grid_constant__ cute::TmaDescriptor tm_gate_load,
    const __grid_constant__ cute::TmaDescriptor tm_up_load,
    const __grid_constant__ cute::TmaDescriptor tm_gate_shared_load,
    const __grid_constant__ cute::TmaDescriptor tm_up_shared_load)
{
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier   = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    using bf16_t    = cutlass::bfloat16_t;

    MEGAMOK_STATIC_ASSERT(kNumDispatchThreads == 128 and kNumNonEpilogueThreads == 128, "Invalid thread split");
    MEGAMOK_STATIC_ASSERT(kNumEpilogueThreads == 128 or kNumEpilogueThreads == 256, "1 or 2 epilogue warpgroups");
    MEGAMOK_STATIC_ASSERT(kNumTopk <= 32, "Invalid top-k");
    MEGAMOK_STATIC_ASSERT(BLOCK_M % 32 == 0 and BLOCK_M <= 256 and 256 % BLOCK_M == 0, "Invalid BLOCK_M");

    const bool     is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t cta_rank      = cute::block_rank_in_cluster();
    const uint32_t sm_idx        = blockIdx.x;
    const uint32_t thread_idx    = threadIdx.x;
    const uint32_t warp_idx      = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx      = ptx::get_lane_idx();

    constexpr uint32_t kProfNumGroups = 5;
    MEGAMOK_PROFILER_INIT(profiler_buffer, kProfNumGroups);

    if (warp_idx == 0)
    {
        cute::prefetch_tma_descriptor(&tm_w2_mn);
        cute::prefetch_tma_descriptor(&tm_w1_mn);
        cute::prefetch_tma_descriptor(&tm_dy_k);
        cute::prefetch_tma_descriptor(&tm_dg_k);
        cute::prefetch_tma_descriptor(&tm_du_k);
        cute::prefetch_tma_descriptor(&tm_dy_mn);
        cute::prefetch_tma_descriptor(&tm_hp_mn);
        cute::prefetch_tma_descriptor(&tm_dg_mn);
        cute::prefetch_tma_descriptor(&tm_du_mn);
        cute::prefetch_tma_descriptor(&tm_x_mn);
        cute::prefetch_tma_descriptor(&tm_dx_store);
        cute::prefetch_tma_descriptor(&tm_gate_load);
        cute::prefetch_tma_descriptor(&tm_up_load);
        if (num_shared_rows > 0)
        {
            cute::prefetch_tma_descriptor(&tm_gate_shared_load);
            cute::prefetch_tma_descriptor(&tm_up_shared_load);
            cute::prefetch_tma_descriptor(&tm_do_k);
            cute::prefetch_tma_descriptor(&tm_do_mn);
            cute::prefetch_tma_descriptor(&tm_x_local_mn);
            cute::prefetch_tma_descriptor(&tm_sw1_mn);
            cute::prefetch_tma_descriptor(&tm_sw2_mn);
        }
    }

    // Symmetric buffer: barrier header, dO, top-k ids, d_router_weights (written by the expert ranks),
    // combine slots
    const auto workspace = layout::Workspace(
        sym_buffer.get_base_ptr(),
        kNumRanks,
        kNumExperts,
        kNumMaxTokensPerRank,
        kNumTopk);
    constexpr uint32_t kSymHeaderBytes   = 1024;
    constexpr auto     bf16_token_layout = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto     topk_idx_layout   = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto     topk_float_layout = layout::Data(kNumTopk * sizeof(float), false);
    const auto         grad_out_buffer   = layout::Buffer(
        bf16_token_layout,
        1,
        kNumMaxTokensPerRank,
        math::advance_ptr(sym_buffer.get_base_ptr(), kSymHeaderBytes));
    const auto topk_idx_buffer      = layout::Buffer(topk_idx_layout, 1, kNumMaxTokensPerRank, grad_out_buffer.get_end_ptr());
    const auto d_router_buffer      = layout::Buffer(topk_float_layout, 1, kNumMaxTokensPerRank, topk_idx_buffer.get_end_ptr());
    const auto combine_token_buffer = layout::Buffer(bf16_token_layout, kNumTopk + 1, kNumMaxTokensPerRank,
                                                     d_router_buffer.get_end_ptr());   // + the shared expert's slot
    // The forward's tokens and router weights, pulled again by the replayed passes
    const auto x_buffer      = layout::Buffer(bf16_token_layout, 1, kNumMaxTokensPerRank, combine_token_buffer.get_end_ptr());
    const auto topk_w_buffer = layout::Buffer(topk_float_layout, 1, kNumMaxTokensPerRank, x_buffer.get_end_ptr());

    // Passes: more routed rows than the pool (single-pass options off: dedup pulls, deferred / pre-reduced combine)
    constexpr uint32_t kNumCounterBlocks = (kNumMaxRows + kNumMaxTokensPerRank) / BLOCK_M;
    const bool         multi_pass        = static_cast<uint32_t>(__ldg(num_rows_ptr)) > kNumMaxRows;
#    if defined(MEGAMOK_BWD_PRE_REDUCE)
    // The dispatch-side reduction only reads a single pass's dx_rows. Replay must
    // push each routed row directly before the next pass reuses that storage.
    const bool         pre_reduce         = not multi_pass;
    constexpr uint32_t kCombineModeOffset = kSymHeaderBytes - sizeof(uint32_t);
    MEGAMOK_STATIC_ASSERT(kCombineModeOffset >= layout::Workspace::kNumBarrierSignalBytes, "Invalid header");
    auto* const combine_mode = math::advance_ptr<uint32_t>(sym_buffer.get_base_ptr(), kCombineModeOffset);
    if (sm_idx == 0 and thread_idx == 0)
    {
        *combine_mode = pre_reduce;
        __threadfence_system();
    }
#    else
    constexpr bool pre_reduce = false;
#    endif

    // GEMM configs: swap AB, 2-CTA MMA; the M side is always MN-major in the backward
    constexpr uint32_t BLOCK_K = 64;
    constexpr uint32_t UMMA_M = 256, UMMA_N = BLOCK_M, UMMA_K = 16;
    constexpr uint32_t LOAD_M                = 128;           // M-side rows per CTA
    constexpr uint32_t LOAD_N                = BLOCK_M / 2;   // N-side rows / columns per CTA
    constexpr uint32_t kSwizzle              = 128;
    constexpr uint32_t kNumEpilogueStages    = 2;
    constexpr uint32_t SMEM_M_SIZE_PER_STAGE = LOAD_M * BLOCK_K * sizeof(bf16_t);
    constexpr uint32_t SMEM_N_SIZE_PER_STAGE = LOAD_N * BLOCK_K * sizeof(bf16_t);
    MEGAMOK_STATIC_ASSERT(LOAD_N % 64 == 0, "MN-major N-side tiles are whole 64-element swizzle atoms");

    // Shared memory: dispatch pull slots, dx store tile, DgradDown gate / up chunks, GEMM stages, barriers
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    constexpr uint32_t kNumPullSlots          = 2;
    constexpr uint32_t kNumDispatchBarriers   = kNumDispatchWarps * kNumPullSlots;
    constexpr uint32_t kTokenBytes            = kHidden * sizeof(nv_bfloat16);
    constexpr uint32_t STORE_BLOCK_M          = 32;
    constexpr uint32_t WG_BLOCK_M             = BLOCK_M / kNumEpilogueWarpgroups;
    MEGAMOK_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid epilogue split");
    constexpr uint32_t SMEM_SEND_SIZE = math::constexpr_align(kTokenBytes * kNumDispatchBarriers, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_CD_SIZE   = math::constexpr_align<uint32_t>(
        kNumEpilogueWarpgroups * STORE_BLOCK_M * LOAD_M * sizeof(nv_bfloat16),
        kSharedMemoryAlignment);
    // DgradDown gate / up: kNumGuSlots chunks of [kGuChunkRows rows, LOAD_M i] each per warpgroup in flight, the
    // first slot being the warpgroup's dx store tile (not in use during a DgradDown tile)
    constexpr uint32_t kGuChunkRows      = 16;
    constexpr uint32_t kNumGuSlots       = 2;
    constexpr uint32_t SMEM_GU_SLOT_SIZE = 2 * kGuChunkRows * LOAD_M * sizeof(nv_bfloat16);
    MEGAMOK_STATIC_ASSERT(SMEM_GU_SLOT_SIZE == STORE_BLOCK_M * LOAD_M * sizeof(nv_bfloat16), "A dx tile per slot 0");
    constexpr uint32_t SMEM_GU_SIZE = kNumEpilogueWarpgroups * (kNumGuSlots - 1) * SMEM_GU_SLOT_SIZE;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];
    const auto                                                  smem_send_buffers   = layout::Buffer(bf16_token_layout, kNumDispatchBarriers, 1, smem_buffer);
    auto                                                        smem_cd             = math::advance_ptr<uint8_t>(smem_buffer, SMEM_SEND_SIZE);
    auto                                                        smem_gu             = math::advance_ptr<uint8_t>(smem_buffer, SMEM_SEND_SIZE + SMEM_CD_SIZE);
    auto                                                        smem_gemm           = math::advance_ptr<uint8_t>(smem_gu, SMEM_GU_SIZE);
    auto                                                        smem_m              = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<bf16_t>(smem_gemm, i * SMEM_M_SIZE_PER_STAGE);
    });
    auto                                                        smem_n              = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<bf16_t>(smem_gemm, kNumStages * SMEM_M_SIZE_PER_STAGE + i * SMEM_N_SIZE_PER_STAGE);
    });
    auto                                                        barrier_start_ptr   = reinterpret_cast<Barrier*>(math::advance_ptr<uint8_t>(
        smem_gemm,
        kNumStages * (SMEM_M_SIZE_PER_STAGE + SMEM_N_SIZE_PER_STAGE)));
    auto                                                        dispatch_barriers   = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + i; });
    auto                                                        full_barriers       = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + i); });
    auto                                                        empty_barriers      = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages + i); });
    auto                                                        tmem_full_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + i); });
    auto                                                        tmem_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages + i); });
    auto                                                        combine_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages * 2 + i); });
    auto                                                        gu_full_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages * 2 + kNumEpilogueWarps * 2 + i); });
    constexpr uint32_t                                          kNumBarriers        = kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages * 2 + kNumEpilogueWarps * 2 +
                                      kNumEpilogueWarpgroups * kNumGuSlots;
    auto tmem_ptr_in_smem = reinterpret_cast<uint32_t*>(barrier_start_ptr + kNumBarriers);

    // The host's dynamic shared-memory size must cover this layout (it mirrors it in BwdInstance::smem_bytes)
    if (thread_idx == 0)
    {
        uint32_t dynamic_smem_bytes;
        asm volatile("mov.u32 %0, %%dynamic_smem_size;" : "=r"(dynamic_smem_bytes));
        const auto used = static_cast<uint32_t>(reinterpret_cast<uint8_t*>(barrier_start_ptr) - smem_buffer) +
                          kNumBarriers * 8 + 4;
        MEGAMOK_TRAP_ONLY_DEVICE_ASSERT(used <= dynamic_smem_bytes);
    }

    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumTmemCols      = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
    MEGAMOK_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    comm::cluster_sync_with_relaxed_arrive();
    if (warp_idx == 1)
    {
#    pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchBarriers; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    }
    else if (warp_idx == 2)
    {
        if (cute::elect_one_sync())
        {
#    pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++i)
            {
                full_barriers[i]->init(2 * 2);
                empty_barriers[i]->init(1);
            }
#    pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++i)
            {
                tmem_full_barriers[i]->init(1);
                tmem_empty_barriers[i]->init(2 * kNumEpilogueThreads);
            }
#    pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++i)
                combine_barriers[i]->init(1);
#    pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarpgroups * kNumGuSlots; ++i)
                gu_full_barriers[i]->init(1);
        }
        cutlass::arch::fence_barrier_init();
    }
    else if (warp_idx == 3)
    {
        Allocator().allocate(kNumTmemCols, tmem_ptr_in_smem);
    }
    comm::cluster_sync_with_relaxed_arrive();

    const auto scheduler = sched::MoEBackwardScheduler<
        BLOCK_M,
        kHidden,
        kIntermediateHidden,
        kNumExpertsPerRank,
        kNumExpertsPerWave,
        kNumSMs,
        kNumMaxRows>(
        tokens_per_expert,
        num_shared_rows,
        kNumMaxRows);

    uint32_t stage_idx = 0, phase = 0;
    auto     advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };
    const auto num_k_blocks_of = [](const sched::BwdTile& t) {
        switch (t.phase)
        {
        case sched::BwdPhase::DgradDown:
            return kHidden / BLOCK_K;
        case sched::BwdPhase::L1Replay:
            return kHidden / BLOCK_K;
        case sched::BwdPhase::DgradUp:
            return 2 * kIntermediateHidden / BLOCK_K;
        default:
            return t.num_rows / BLOCK_K;
        }
    };
    // The N side K-major: the dgrads and L1Replay (rows of dy / dg / du / x)
    const auto is_dgrad = [](const sched::BwdTile& t) {
        return t.phase == sched::BwdPhase::DgradDown or t.phase == sched::BwdPhase::DgradUp or
               t.phase == sched::BwdPhase::L1Replay;
    };

    constexpr uint32_t kDispatchBarrierIdx             = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx         = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx      = 3;
    constexpr uint32_t kBeforeDispatchPullBarrierTag   = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag  = 2;
    constexpr uint32_t kDispatchGridSyncIndex          = 0;
    constexpr uint32_t kEpilogueGridSyncIndex          = 1;

    constexpr uint32_t kNumDispatchRegisters    = 96;
    constexpr uint32_t kNumNonEpilogueRegisters = 40;
    constexpr uint32_t kNumEpilogueRegisters    = kNumEpilogueThreads == 128 ? 208 : 184;
    MEGAMOK_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads + kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                                  kNumEpilogueRegisters * kNumEpilogueThreads <=
                              64512,
                          "Too many registers");

    constexpr uint32_t kNumIBlocks             = kIntermediateHidden / LOAD_M;   // ds partials per row
    constexpr uint32_t kDgradDownTilesPerBlock = kIntermediateHidden / LOAD_M;
    constexpr uint32_t kDgradUpTilesPerBlock   = kHidden / LOAD_M;
    constexpr uint32_t kReplayTilesPerBlock    = 2 * kIntermediateHidden / LOAD_M;

    if (warp_idx < kNumDispatchWarps)
    {
        // ------------------------------------------------------------------------------------------
        // Dispatch: dO pulls (rank dedup, two-slot pipeline), then the reverse pre-reduced combine
        // ------------------------------------------------------------------------------------------
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        MEGAMOK_PROFILE_BEGIN(profiler_buffer, warp_idx == 0 && lane_idx == 0, 0u, kProfNumGroups, 0u);

        // More routed rows than the pool: passes with replay, if the caller gave the forward's tokens
        if (multi_pass and not allow_multi_pass)
        {
            if (sm_idx == 0 and thread_idx == 0)
                printf("MegaMoK warp-specialized backward: %u routed rows exceed the pool capacity %u "
                       "(MegaMoKConfig.macrobatch_size) and the replay inputs were not given\n",
                       static_cast<uint32_t>(__ldg(num_rows_ptr)),
                       kNumMaxRows);
            MEGAMOK_DEVICE_ASSERT(false and "warp-specialized backward pool capacity exceeded");
        }

        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace,
            sym_buffer,
            sm_idx,
            thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        const uint32_t     global_warp_idx = sm_idx * kNumDispatchWarps + warp_idx;
        const auto         row_ptr         = [&](const uint32_t& row) {
            return math::advance_ptr(dy_rows, static_cast<uint64_t>(row) * kTokenBytes);
        };
        const auto slot_buffer = [&](const uint32_t& slot) {
            return smem_send_buffers.get_rank_buffer(warp_idx * kNumPullSlots + slot).get_data_buffer(0);
        };
        const auto slot_mbarrier = [&](const uint32_t& slot) { return dispatch_barriers[warp_idx * kNumPullSlots + slot]; };

        uint32_t pull_phase[kNumPullSlots] = {};   // also carried into the deferred combine (same slots)
        if (multi_pass)
        {
            // Passes (scheduler/moe_forward_bwd.cuh), in the backward's order: the last first (the pool holds its
            // forward context), then the others, each once every CTA is done with the previous one. A replayed
            // pass pulls its tokens and router weights again (x_routed / row_weights) as well as its dO; every
            // row is pulled on its own (slot 0), padding rows are zeros (slot 1).
            for (uint32_t i = lane_idx; i < kTokenBytes / sizeof(uint4); i += 32)
                ptx::st_shared(slot_buffer(1).template get_base_ptr<uint4>() + i, 0u, 0u, 0u, 0u);
            cute::tma_store_fence();
            __syncwarp();
            const auto copy_row = [&](void* dst, const void* src) {   // elected lane
                if (src != nullptr)
                {
                    ptx::tma_load_1d(slot_buffer(0).get_base_ptr(), src, slot_mbarrier(0), kTokenBytes);
                    ptx::mbarrier_arrive_and_set_tx(slot_mbarrier(0), kTokenBytes);
                    ptx::mbarrier_wait_and_flip_phase(slot_mbarrier(0), pull_phase[0]);
                }
                ptx::tma_store_1d(dst, slot_buffer(src != nullptr ? 0 : 1).get_base_ptr(), kTokenBytes);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            uint32_t       first[kNumExpertsPerRank + 1];
            const uint32_t num_passes = scheduler.plan_passes(first);
#    pragma unroll 1
            for (uint32_t q = 0; q < num_passes; ++q)
            {
                const uint32_t p         = num_passes - 1 - q;
                uint32_t       row_begin = 0, row_end = 0;
                for (uint32_t e = 0; e < first[p + 1]; ++e)
                    (e < first[p] ? row_begin : row_end) += scheduler.rows_of(e);
                row_end += row_begin;
                if (q > 0)
                {
                    if (cute::elect_one_sync())
                    {
                        comm::wait_until([&]() { return ptx::ld_acq(pass_done + q - 1) == kNumSMs; }, [&]() { printf("MegaMoK warp-specialized backward pass barrier timeout: rank=%u, sm=%u, pass=%u, "
                                                                                                                     "arrived=%u, expected=%u\n",
                                                                                                                     sym_buffer.rank_idx,
                                                                                                                     sm_idx,
                                                                                                                     q,
                                                                                                                     ptx::ld_acq(pass_done + q - 1),
                                                                                                                     kNumSMs); }, 256);
                    }
                    __syncwarp();
                }
                const uint32_t counters = q * kNumCounterBlocks;
#    pragma unroll 1
                for (uint32_t row = row_begin + global_warp_idx; row < row_end; row += kNumGlobalWarps)
                {
                    const uint32_t pool_row   = row - row_begin;
                    const int      peer       = __ldg(schedule_peer_rank + row);
                    const uint32_t token_topk = peer >= 0 ? static_cast<uint32_t>(__ldg(schedule_peer_token_idx + row)) : 0u;
                    if (cute::elect_one_sync())
                    {
                        const auto src = [&](const auto& buffer) -> const void* {
                            return peer >= 0 ? sym_buffer.map(buffer.get_data_buffer(token_topk / kNumTopk).get_base_ptr(),
                                                              static_cast<uint32_t>(peer))
                                             : nullptr;
                        };
                        if (q > 0 or pull_x)
                        {
                            if (q > 0)
                            {
                                row_weights[pool_row] = peer >= 0 ? *sym_buffer.map(
                                                                        topk_w_buffer.template get_base_ptr<float>() + token_topk,
                                                                        static_cast<uint32_t>(peer))
                                                                  : 0.0f;
                            }
                            copy_row(math::advance_ptr(x_routed, static_cast<uint64_t>(pool_row) * kTokenBytes), src(x_buffer));
                            ptx::red_add_rel(x_arrival + counters + pool_row / BLOCK_M, 1);
                        }
                        copy_row(row_ptr(pool_row), src(grad_out_buffer));
                        ptx::red_add_rel(dy_arrival + counters + pool_row / BLOCK_M, 1);
                    }
                    __syncwarp();
                }
            }
        }
        else
        {
            // One pass, rank dedup: each (source rank, token)'s dO -- and, when the forward did not keep x_routed, its
            // token -- is pulled once and stored into all of the unique's rows; padding rows are zeros
            const uint32_t num_uniques  = static_cast<uint32_t>(__ldg(dedup_meta + 0));
            const uint32_t num_pad_rows = static_cast<uint32_t>(__ldg(dedup_meta + 2));
            const auto     next_unique  = [&](uint32_t uid) {
                for (; uid < num_uniques; uid += kNumGlobalWarps)
                    if (__ldg(uniq_peer_rank + uid) >= 0)
                        return uid;
                return num_uniques;
            };
            const auto pull_dedup = [&](const auto& src_buffer, void* dst, uint32_t* counts) {
                const auto dst_row = [&](const uint32_t& row) {
                    return math::advance_ptr(dst, static_cast<uint64_t>(row) * kTokenBytes);
                };
                // Padding rows: zeros
                if (global_warp_idx < num_pad_rows)
                {
                    for (uint32_t i = lane_idx; i < kTokenBytes / sizeof(uint4); i += 32)
                        ptx::st_shared(slot_buffer(0).template get_base_ptr<uint4>() + i, 0u, 0u, 0u, 0u);
                    cute::tma_store_fence();
                    __syncwarp();
                    for (uint32_t i = global_warp_idx; i < num_pad_rows; i += kNumGlobalWarps)
                    {
                        const uint32_t row = static_cast<uint32_t>(__ldg(pad_rows + i));
                        if (cute::elect_one_sync())
                        {
                            ptx::tma_store_1d(dst_row(row), slot_buffer(0).get_base_ptr(), kTokenBytes);
                            cute::tma_store_arrive();
                            ptx::tma_store_wait<0>();
                            ptx::red_add_rel(counts + row / BLOCK_M, 1);
                        }
                        __syncwarp();
                    }
                }
                // Uniques: one pull each, stored into all of the unique's rows (two slots: the next unique's load is
                // in flight while the current one is stored)
                const auto issue_unique = [&](const uint32_t& uid, const uint32_t& slot, int& my_row) {
                    const uint32_t peer = static_cast<uint32_t>(__ldg(uniq_peer_rank + uid));
                    const uint32_t src_token_idx = static_cast<uint32_t>(__ldg(uniq_peer_token + uid));
                    if (cute::elect_one_sync())
                    {
                        ptx::tma_load_1d(slot_buffer(slot).get_base_ptr(),
                                         sym_buffer.map(src_buffer.get_data_buffer(src_token_idx).get_base_ptr(), peer),
                                         slot_mbarrier(slot),
                                         kTokenBytes);
                        ptx::mbarrier_arrive_and_set_tx(slot_mbarrier(slot), kTokenBytes);
                    }
                    __syncwarp();
                    my_row = lane_idx < kNumTopk ? __ldg(uniq_rows + uid * kNumTopk + lane_idx) : -1;
                };
                const auto retire_unique = [&](const int& my_row) {
                    const bool elected = cute::elect_one_sync();
                    if (elected)
                        ptx::tma_store_wait<0>();
#    pragma unroll 1
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                    {
                        const int row = __shfl_sync(0xffffffff, my_row, j);
                        if (elected and row >= 0)
                            ptx::red_add_rel(counts + row / BLOCK_M, 1);
                    }
                    __syncwarp();
                };
                uint32_t uid = next_unique(global_warp_idx), slot = 0;
                int      cur_row = -1, prev_row = -1;
                bool     has_prev = false;
                if (uid < num_uniques)
                    issue_unique(uid, slot, cur_row);
                while (uid < num_uniques)
                {
                    const uint32_t next_uid = next_unique(uid + kNumGlobalWarps);
                    if (has_prev)
                        retire_unique(prev_row);
                    int next_row = -1;
                    if (next_uid < num_uniques)
                        issue_unique(next_uid, slot ^ 1, next_row);
                    const bool elected = cute::elect_one_sync();
                    if (elected)
                        ptx::mbarrier_wait_and_flip_phase(slot_mbarrier(slot), pull_phase[slot]);
#    pragma unroll 1
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                    {
                        const int row = __shfl_sync(0xffffffff, cur_row, j);
                        if (elected and row >= 0)
                            ptx::tma_store_1d(dst_row(row), slot_buffer(slot).get_base_ptr(), kTokenBytes);
                    }
                    if (elected)
                        cute::tma_store_arrive();
                    __syncwarp();
                    prev_row = cur_row, has_prev = true;
                    uid = next_uid, cur_row = next_row, slot ^= 1;
                }
                if (has_prev)
                    retire_unique(prev_row);
            };
            pull_dedup(grad_out_buffer, dy_rows, dy_arrival);
            if (pull_x)
                pull_dedup(x_buffer, x_routed, x_arrival);
        }   // single pass

        if (deferred_combine and not multi_pass and not pre_reduce)
        {
            // Deferred per-row combine (moe_forward_deferred_combine.cuh, the forward's in reverse): the
            // DgradUp epilogue left the routed rows' dx in dx_rows. Same slots and values as its per-row writes.
            moe::deferred_row_combine<BLOCK_M, kNumGlobalWarps, kTokenBytes, kDgradUpTilesPerBlock>(
                global_warp_idx,
                lane_idx,
                static_cast<uint32_t>(__ldg(num_rows_ptr)),
                schedule_peer_rank,
                schedule_peer_token_idx,
                b2_done,
                dx_rows,
                slot_buffer,
                slot_mbarrier,
                pull_phase,
                [&](const uint32_t& peer_rank, const uint32_t& token_topk_idx) {
                    const auto dst = combine_token_buffer.get_rank_buffer(token_topk_idx % kNumTopk)
                                         .get_data_buffer(token_topk_idx / kNumTopk)
                                         .get_base_ptr();
                    return static_cast<void*>(sym_buffer.map(dst, peer_rank));
                });
        }

        // Reverse pre-reduced combine: a unique is ready once its rows' dx blocks are complete
        {
            constexpr uint32_t kWidth      = kNumTopk + 2;
            constexpr uint32_t kChunkBytes = 32 * sizeof(uint4);
            MEGAMOK_STATIC_ASSERT(kTokenBytes % kChunkBytes == 0, "Invalid hidden size");
#    if not defined(MEGAMOK_BWD_PRE_REDUCE)
            const uint32_t num_combines = 0;   // Per-row dX combine.
#    else
            const uint32_t num_combines = pre_reduce ? static_cast<uint32_t>(__ldg(dedup_meta + 1)) : 0u;
#    endif
            for (uint32_t c = global_warp_idx; c < num_combines; c += kNumGlobalWarps)
            {
                const int*     meta         = comb_meta + static_cast<uint64_t>(c) * kWidth;
                const uint32_t dst_rank_idx = static_cast<uint32_t>(__ldg(meta + 0));
                const uint32_t dst_slot     = static_cast<uint32_t>(__ldg(meta + 1));
                const int      my_row       = lane_idx < kNumTopk ? __ldg(meta + 2 + lane_idx) : -1;
                if (my_row >= 0)
                {
                    while (ptx::ld_acq(b2_done + my_row / BLOCK_M) != kDgradUpTilesPerBlock)
                        ;
                    // Router-weight gradient of this row: its ds partials in a fixed order
                    float ds = 0.0f;
#    pragma unroll
                    for (uint32_t b = 0; b < kNumIBlocks; ++b)
                        ds += __ldcg(ds_parts + static_cast<uint64_t>(my_row) * kNumIBlocks + b);
                    const uint32_t token_topk_idx                                                         = static_cast<uint32_t>(__ldg(schedule_peer_token_idx + my_row));
                    *sym_buffer.map(d_router_buffer.get_base_ptr<float>() + token_topk_idx, dst_rank_idx) = ds;
                }
                __syncwarp();
                const auto dst_token = combine_token_buffer.get_rank_buffer(dst_slot % kNumTopk)
                                           .get_data_buffer(dst_slot / kNumTopk);
                int rows[kNumTopk];
#    pragma unroll
                for (uint32_t j = 0; j < kNumTopk; ++j)
                    rows[j] = __shfl_sync(0xffffffff, my_row, j);
#    pragma unroll 2
                for (uint32_t chunk = 0; chunk < kTokenBytes / kChunkBytes; ++chunk)
                {
                    const uint32_t byte_offset = chunk * kChunkBytes + lane_idx * static_cast<uint32_t>(sizeof(uint4));
                    uint4          packed[kNumTopk];
#    pragma unroll
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                    {
                        packed[j] = make_uint4(0u, 0u, 0u, 0u);
                        if (rows[j] >= 0)
                            packed[j] = __ldcg(reinterpret_cast<const uint4*>(math::advance_ptr(
                                dx_rows,
                                static_cast<uint64_t>(rows[j]) * kTokenBytes + byte_offset)));
                    }
                    float2 acc[4] = {};
#    pragma unroll
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                    {
                        if (rows[j] < 0)
                            continue;
                        const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&packed[j]);
#    pragma unroll
                        for (uint32_t l = 0; l < 4; ++l)
                            ptx::accumulate(acc[l], bf16_values[l]);
                    }
                    uint4 out;
                    auto  out_bf16 = reinterpret_cast<nv_bfloat162*>(&out);
#    pragma unroll
                    for (uint32_t l = 0; l < 4; ++l)
                        out_bf16[l] = __float22bfloat162_rn(acc[l]);
                    *sym_buffer.map(math::advance_ptr<uint4>(dst_token.get_base_ptr(), byte_offset), dst_rank_idx) = out;
                }
            }
            __threadfence_system();
        }

        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        MEGAMOK_PROFILE_END(profiler_buffer, warp_idx == 0 && lane_idx == 0, 0u, kProfNumGroups, 0u);
    }
    else if (warp_idx == kNumDispatchWarps)
    {
        // ------------------------------------------------------------------------------------------
        // TMA: N side (rows of dy / dg / du for the dgrads, columns of h' / x for the wgrads)
        // ------------------------------------------------------------------------------------------
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        scheduler.for_each_tile([&](const sched::BwdTile& t) {
            const uint32_t num_k_blocks = num_k_blocks_of(t);
            const bool     shared       = scheduler.is_shared_expert(t.expert);
            // Inputs of this tile (the shared expert's dO is local); counters of the current pass
            const uint32_t counters = scheduler.current_pass * kNumCounterBlocks;
            if (t.phase == sched::BwdPhase::DgradDown and shared)
            {
            }
            else if (t.phase == sched::BwdPhase::L1Replay)
            {
                const auto block = (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M;
                while (ptx::ld_acq(x_arrival + counters + block) != BLOCK_M)
                    ;
            }
            else if (t.phase == sched::BwdPhase::DgradDown)
            {
                const auto block = (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M;
                while (ptx::ld_acq(dy_arrival + counters + block) != BLOCK_M)
                    ;
                // A replayed pass: the block's gate / up are recomputed (the epilogue reads them)
                if (scheduler.current_pass > 0)
                    while (ptx::ld_acq(r_done + counters + block) != kReplayTilesPerBlock)
                        ;
            }
            else if (t.phase == sched::BwdPhase::DgradUp)
            {
                const auto block = (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M;
                while (ptx::ld_acq(b1_done + counters + block) != kDgradDownTilesPerBlock)
                    ;
            }
            else
            {
                for (uint32_t b = t.row_begin / BLOCK_M; b < (t.row_begin + t.num_rows) / BLOCK_M; ++b)
                    while (ptx::ld_acq(b1_done + counters + b) != kDgradDownTilesPerBlock)
                        ;
                // WgradUp's x rows: pulled in this kernel unless the forward context holds them
                if (t.phase == sched::BwdPhase::WgradUp and not shared and (pull_x or scheduler.current_pass > 0))
                {
                    for (uint32_t b = t.row_begin / BLOCK_M; b < (t.row_begin + t.num_rows) / BLOCK_M; ++b)
                        while (ptx::ld_acq(x_arrival + counters + b) != BLOCK_M)
                            ;
                }
            }
            asm volatile("fence.proxy.async.global;" ::: "memory");   // dg / du / h' were written by generic stores

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
            {
                empty_barriers[stage_idx]->wait(phase ^ 1);
                if (cute::elect_one_sync())
                {
                    const uint32_t k_idx = k_block_idx * BLOCK_K;
                    if (is_dgrad(t))
                    {
                        uint32_t                   row  = t.row_begin + t.n_block * BLOCK_M + cta_rank * LOAD_N;
                        const cute::TmaDescriptor* desc = &tm_dy_k;
                        uint32_t                   kk   = k_idx;
                        if (shared and t.phase == sched::BwdPhase::DgradDown)
                            desc = &tm_do_k, row -= kNumMaxRows;
                        if (t.phase == sched::BwdPhase::L1Replay)
                            desc = &tm_x_k;
                        if (t.phase == sched::BwdPhase::DgradUp)
                        {
                            desc = k_idx < kIntermediateHidden ? &tm_dg_k : &tm_du_k;
                            kk   = k_idx % kIntermediateHidden;
                        }
                        tma::copy<BLOCK_K, LOAD_N, kSwizzle, bf16_t>(desc, full_barriers[stage_idx], smem_n[stage_idx], kk, row, 2);
                    }
                    else
                    {
                        const uint32_t col     = t.n_block * BLOCK_M + cta_rank * LOAD_N;
                        const bool     local_x = shared and t.phase == sched::BwdPhase::WgradUp;
                        const auto     desc    = t.phase == sched::BwdPhase::WgradDown ? &tm_hp_mn : (local_x ? &tm_x_local_mn : &tm_x_mn);
                        tma::copy<LOAD_N, BLOCK_K, kSwizzle, bf16_t>(desc, full_barriers[stage_idx], smem_n[stage_idx], col, t.row_begin + k_idx - (local_x ? kNumMaxRows : 0u), 2);
                    }
                    if (is_leader_cta)
                        full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_N_SIZE_PER_STAGE * 2);
                    else
                        full_barriers[stage_idx]->arrive(0u);
                }
                __syncwarp();
            }
        });
    }
    else if (warp_idx == kNumDispatchWarps + 1)
    {
        // ------------------------------------------------------------------------------------------
        // TMA: M side (W2^T / W1^T for the dgrads, dy^T / [dg | du]^T for the wgrads), MN-major
        // ------------------------------------------------------------------------------------------
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        scheduler.for_each_tile([&](const sched::BwdTile& t) {
            const uint32_t num_k_blocks = num_k_blocks_of(t);
            const uint32_t m_idx        = t.m_pair * 256 + cta_rank * LOAD_M;
            if (not is_dgrad(t))
            {
                // dy^T / [dg | du]^T: every row block of the expert must be through DgradDown (which also
                // means its dy has arrived); this producer can otherwise run up to kNumStages ahead of the other
                const uint32_t counters = scheduler.current_pass * kNumCounterBlocks;
                for (uint32_t b = t.row_begin / BLOCK_M; b < (t.row_begin + t.num_rows) / BLOCK_M; ++b)
                    while (ptx::ld_acq(b1_done + counters + b) != kDgradDownTilesPerBlock)
                        ;
                asm volatile("fence.proxy.async.global;" ::: "memory");
            }
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
            {
                empty_barriers[stage_idx]->wait(phase ^ 1);
                if (cute::elect_one_sync())
                {
                    const uint32_t             k_idx = k_block_idx * BLOCK_K;
                    const cute::TmaDescriptor* desc;
                    uint32_t                   inner  = m_idx, outer;
                    const bool                 shared = scheduler.is_shared_expert(t.expert);
                    const bool                 split  = split_weights and not shared;
                    if (t.phase == sched::BwdPhase::L1Replay)
                    {
                        // W1 rows j (gate rows, then up rows), K-major: inner H, outer e * 2I + j
                        desc  = split ? &expert_maps.w1_k[t.expert] : &tm_w1_k;
                        outer = (split ? 0u : t.expert * 2 * kIntermediateHidden) + m_idx;
                        tma::copy<BLOCK_K, LOAD_M, kSwizzle, bf16_t>(desc, full_barriers[stage_idx], smem_m[stage_idx], k_idx, outer, 2);
                        if (is_leader_cta)
                            full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_M_SIZE_PER_STAGE * 2);
                        else
                            full_barriers[stage_idx]->arrive(0u);
                    }
                    else
                    {
                        switch (t.phase)
                        {
                        case sched::BwdPhase::DgradDown:   // W2^T: inner I, outer e * H + h
                            desc  = shared ? &tm_sw2_mn : (split ? &expert_maps.w2_mn[t.expert] : &tm_w2_mn);
                            outer = ((shared or split) ? 0u : t.expert * kHidden) + k_idx;
                            break;
                        case sched::BwdPhase::DgradUp:   // W1^T: inner H, outer e * 2I + j
                            desc  = shared ? &tm_sw1_mn : (split ? &expert_maps.w1_mn[t.expert] : &tm_w1_mn);
                            outer = ((shared or split) ? 0u : t.expert * 2 * kIntermediateHidden) + k_idx;
                            break;
                        case sched::BwdPhase::WgradDown:   // dy^T: inner H, outer rows (the shared expert: dO)
                            desc  = shared ? &tm_do_mn : &tm_dy_mn;
                            outer = t.row_begin + k_idx - (shared ? kNumMaxRows : 0u);
                            break;
                        default:   // [dg | du]^T: inner I, outer rows
                            desc  = m_idx < kIntermediateHidden ? &tm_dg_mn : &tm_du_mn;
                            inner = m_idx % kIntermediateHidden, outer = t.row_begin + k_idx;
                            break;
                        }
                        tma::copy<LOAD_M, BLOCK_K, kSwizzle, bf16_t>(desc, full_barriers[stage_idx], smem_m[stage_idx], inner, outer, 2);
                        if (is_leader_cta)
                            full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_M_SIZE_PER_STAGE * 2);
                        else
                            full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        });
    }
    else if (warp_idx == kNumDispatchWarps + 2)
    {
        // ------------------------------------------------------------------------------------------
        // MMA (leader CTA)
        // ------------------------------------------------------------------------------------------
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if (is_leader_cta)
        {
            const auto instr_dgrad = cute::UMMA::make_instr_desc<bf16_t, bf16_t, float, UMMA_M, UMMA_N, cute::UMMA::Major::MN, cute::UMMA::Major::K>();
            const auto instr_wgrad = cute::UMMA::make_instr_desc<bf16_t, bf16_t, float, UMMA_M, UMMA_N, cute::UMMA::Major::MN, cute::UMMA::Major::MN>();
            // L1Replay: both sides K-major, the forward L1's operand layout
            const auto instr_replay = cute::UMMA::make_instr_desc<bf16_t, bf16_t, float, UMMA_M, UMMA_N, cute::UMMA::Major::K, cute::UMMA::Major::K>();
            auto       m_desc       = mma::sm100::make_umma_desc<cute::UMMA::Major::MN, LOAD_M, BLOCK_K, kSwizzle>(smem_m[0], 0, 0);
            auto       m_desc_k     = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_M, BLOCK_K, kSwizzle>(smem_m[0], 0, 0);
            auto       n_desc_k     = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_N, BLOCK_K, kSwizzle>(smem_n[0], 0, 0);
            auto       n_desc_mn    = mma::sm100::make_umma_desc<cute::UMMA::Major::MN, LOAD_N, BLOCK_K, kSwizzle>(smem_n[0], 0, 0);
            MEGAMOK_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            const uint32_t m_desc_lo    = lane_idx < kNumStages ? m_desc.lo + lane_idx * SMEM_M_SIZE_PER_STAGE / 16 : 0u;
            const uint32_t m_desc_k_lo  = lane_idx < kNumStages ? m_desc_k.lo + lane_idx * SMEM_M_SIZE_PER_STAGE / 16 : 0u;
            const uint32_t n_desc_k_lo  = lane_idx < kNumStages ? n_desc_k.lo + lane_idx * SMEM_N_SIZE_PER_STAGE / 16 : 0u;
            const uint32_t n_desc_mn_lo = lane_idx < kNumStages ? n_desc_mn.lo + lane_idx * SMEM_N_SIZE_PER_STAGE / 16 : 0u;

            uint32_t current_iter_idx = 0;
            scheduler.for_each_tile([&](const sched::BwdTile& t) {
                const uint32_t num_k_blocks    = num_k_blocks_of(t);
                const bool     dgrad           = is_dgrad(t);
                const auto     accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto     accum_phase     = (current_iter_idx++ / kNumEpilogueStages) & 1;
                tmem_empty_barriers[accum_stage_idx]->wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();
                const bool replay             = t.phase == sched::BwdPhase::L1Replay;
                const auto runtime_instr_desc = static_cast<uint64_t>(
                                                    static_cast<uint32_t>(replay ? instr_replay : (dgrad ? instr_dgrad : instr_wgrad)))
                                                << 32;

                auto umma_arrive = [](const uint64_t* barrier) {
                    constexpr uint16_t kCTAMask = (1 << 2) - 1;
                    cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                };
#    pragma unroll 1
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
                {
                    full_barriers[stage_idx]->wait(phase);
                    ptx::tcgen05_after_thread_sync();
                    const auto m_lo = ptx::exchange(replay ? m_desc_k_lo : m_desc_lo, stage_idx);
                    const auto n_lo = ptx::exchange(dgrad ? n_desc_k_lo : n_desc_mn_lo, stage_idx);
                    if (cute::elect_one_sync())
                    {
#    pragma unroll
                        for (uint32_t k = 0; k < BLOCK_K / UMMA_K; ++k)
                        {
                            m_desc.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::MN, LOAD_M, kSwizzle, bf16_t>(m_lo, 0, k * UMMA_K);
                            if (replay)
                            {
                                m_desc_k.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_M, kSwizzle, bf16_t>(m_lo, 0, k * UMMA_K);
                                n_desc_k.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_N, kSwizzle, bf16_t>(n_lo, 0, k * UMMA_K);
                                ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(m_desc_k, n_desc_k, accum_stage_idx * UMMA_N, k_block_idx > 0 or k > 0, runtime_instr_desc);
                            }
                            else if (dgrad)
                            {
                                n_desc_k.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::K, LOAD_N, kSwizzle, bf16_t>(n_lo, 0, k * UMMA_K);
                                ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(m_desc, n_desc_k, accum_stage_idx * UMMA_N, k_block_idx > 0 or k > 0, runtime_instr_desc);
                            }
                            else
                            {
                                n_desc_mn.lo = mma::sm100::advance_umma_desc_lo<cute::UMMA::Major::MN, LOAD_N, kSwizzle, bf16_t>(n_lo, 0, k * UMMA_K);
                                ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(m_desc, n_desc_mn, accum_stage_idx * UMMA_N, k_block_idx > 0 or k > 0, runtime_instr_desc);
                            }
                        }
                    }
                    __syncwarp();
                    umma_arrive(reinterpret_cast<uint64_t*>(empty_barriers[stage_idx]));
                    if (k_block_idx == num_k_blocks - 1)
                        umma_arrive(reinterpret_cast<uint64_t*>(tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                }
            });
            if (current_iter_idx > 0)
            {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages]->wait(accum_phase_idx);
            }
        }
    }
    else if (warp_idx == kNumDispatchWarps + 3)
    {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
    }
    else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps)
    {
        // ------------------------------------------------------------------------------------------
        // Epilogue warpgroups: each covers WG_BLOCK_M of the tile's N columns, its 4 warps the 128 TMEM lanes
        // ------------------------------------------------------------------------------------------
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();
        MEGAMOK_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(tmem_ptr_in_smem) == 0);
        const auto         epilogue_warp_idx   = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto         epilogue_wg_idx     = epilogue_warp_idx / 4;
        const auto         epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto         warp_idx_in_wg      = epilogue_warp_idx % 4;
        const uint32_t     my_lane             = warp_idx_in_wg * 32 + lane_idx;   // TMEM lane = M row within the CTA
        constexpr uint32_t ATOM_M              = 8;
        constexpr uint32_t kNumBankGroupBytes  = 16u;
        constexpr uint32_t kChunkCols          = 16;

        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // DgradDown gate / up chunk n of this warpgroup (counted over its tiles): slot n % kNumGuSlots
        MEGAMOK_STATIC_ASSERT(kChunkCols == kGuChunkRows, "A gate / up chunk per TMEM load");
        const auto gu_slot = [&](const uint32_t& n) {
            const uint32_t k = n % kNumGuSlots;
            return reinterpret_cast<bf16_t*>(k == 0 ? smem_cd + epilogue_wg_idx * SMEM_GU_SLOT_SIZE
                                                    : smem_gu + (epilogue_wg_idx * (kNumGuSlots - 1) + k - 1) * SMEM_GU_SLOT_SIZE);
        };
        const auto gu_barrier = [&](const uint32_t& n) {
            return gu_full_barriers[epilogue_wg_idx * kNumGuSlots + n % kNumGuSlots];
        };
        uint32_t gu_chunk = 0;

        uint32_t current_iter_idx = 0;
        scheduler.for_each_tile([&](const sched::BwdTile& t) {
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            const uint32_t m_base = t.m_pair * 256 + cta_rank * LOAD_M;   // this CTA's first M row
            const uint32_t col_base = epilogue_wg_idx * WG_BLOCK_M;        // this warpgroup's first N column
            const bool shared = scheduler.is_shared_expert(t.expert);
            const uint32_t tmem_col0 = accum_stage_idx * UMMA_N + col_base;

            // DgradDown, before its accumulator is ready: the first gate / up chunks (TMA, kNumGuSlots ahead of
            // the TMEM loads) and the router weights of the warpgroup's rows (lane l: rows l + 32 j)
            constexpr uint32_t kNumChunks = WG_BLOCK_M / kChunkCols;
            MEGAMOK_STATIC_ASSERT(WG_BLOCK_M % 32 == 0, "Router weights in whole warps");
            const uint32_t row0 = t.row_begin + t.n_block * BLOCK_M + col_base;
            const uint32_t src_row0 = shared ? row0 - kNumMaxRows : row0;  // the shared expert: its token rows
            const auto issue_gu = [&](const uint32_t& c) {  // the elected thread of the warpgroup's first warp
                const auto slot = gu_slot(gu_chunk + c);
                const auto barrier = gu_barrier(gu_chunk + c);
                barrier->arrive_and_expect_tx(SMEM_GU_SLOT_SIZE);
                tma::copy<LOAD_M, kChunkCols, 0, bf16_t>(shared ? &tm_gate_shared_load : &tm_gate_load, barrier, slot,
                                                          m_base, src_row0 + c * kChunkCols);
                tma::copy<LOAD_M, kChunkCols, 0, bf16_t>(shared ? &tm_up_shared_load : &tm_up_load, barrier,
                                                          slot + kChunkCols * LOAD_M, m_base, src_row0 + c * kChunkCols);
            };
            float s_rows[WG_BLOCK_M / 32];
            if (t.phase == sched::BwdPhase::DgradDown) {
                // A replayed pass: this tile's gate / up and router weights are recomputed in this kernel
                if (scheduler.current_pass > 0 and not shared) {
                    const uint32_t block = (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M;
                    while (ptx::ld_acq(r_done + scheduler.current_pass * kNumCounterBlocks + block) != kReplayTilesPerBlock);
                }
                if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                    // The TMA reads what the replayed pass wrote (acquired above); it writes slots that generic loads
                    // (and, slot 0, STSM) accessed last
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                    cute::tma_store_fence();
#    pragma unroll
                    for (uint32_t c = 0; c < kNumGuSlots and c < kNumChunks; ++c)
                        issue_gu(c);
                }
                __syncwarp();
#    pragma unroll
                for (uint32_t j = 0; j < WG_BLOCK_M / 32; ++ j)
                    s_rows[j] = shared ? 1.0f : __ldcg(row_weights + row0 + j * 32 + lane_idx);
            }

            // DgradUp with the per-row combine, before its accumulator is ready: the destinations of the warp's
            // rows (lane l: the warp's row q = l + 32 m of the tile, see below)
            constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M;
            constexpr uint32_t kDstRowsPerLane = kNumStoreBlocks * (STORE_BLOCK_M / 8) * 2 / 32;
            MEGAMOK_STATIC_ASSERT(kDstRowsPerLane >= 1 and kNumStoreBlocks * (STORE_BLOCK_M / 8) * 2 % 32 == 0, "Invalid split");
            const bool replay = t.phase == sched::BwdPhase::L1Replay;
            // Shared dX always goes straight to slot K; it has no dedup entry.
            const bool     local_dx  = replay or (not shared and
                                             (pre_reduce or (deferred_combine and not multi_pass)));
            const uint32_t meta_row0 = scheduler.current_pass_row_begin + row0;   // schedule row (routed experts)
            int            dst_peer[kDstRowsPerLane];
            uint32_t       dst_slot[kDstRowsPerLane];
            if (t.phase == sched::BwdPhase::DgradUp and not local_dx and not shared)
            {
#    pragma unroll
                for (uint32_t m = 0; m < kDstRowsPerLane; ++m)
                {
                    const uint32_t q         = lane_idx + 32 * m;   // store block q / 8, step (q % 8) / 2, half q % 2
                    const uint32_t row_in_wg = (q / 8) * STORE_BLOCK_M + (q % 8) / 2 * 8 + warp_idx_in_wg * 2 + q % 2;
                    dst_peer[m]              = __ldg(schedule_peer_rank + meta_row0 + row_in_wg);
                    dst_slot[m]              = static_cast<uint32_t>(__ldg(schedule_peer_token_idx + meta_row0 + row_in_wg));
                }
            }
            // One DgradUp tile per row block writes the rows' router-weight gradients (ds partials summed in order),
            // read once the block's DgradDown tiles are done
            const bool writes_ds = not pre_reduce and t.phase == sched::BwdPhase::DgradUp and not shared and t.m_pair == 0 and cta_rank == 0 and
                                   warp_idx_in_wg * 32 + lane_idx < WG_BLOCK_M;
            int      ds_peer = -1;
            uint32_t ds_slot = 0;
            float    ds      = 0.0f;
            if (writes_ds)
            {
                const uint32_t block = (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M;
                while (ptx::ld_acq(b1_done + scheduler.current_pass * kNumCounterBlocks + block) != kDgradDownTilesPerBlock)
                    ;
                const uint32_t row = row0 + warp_idx_in_wg * 32 + lane_idx;
                ds_peer            = __ldg(schedule_peer_rank + meta_row0 + warp_idx_in_wg * 32 + lane_idx);
                ds_slot            = static_cast<uint32_t>(__ldg(schedule_peer_token_idx + meta_row0 + warp_idx_in_wg * 32 + lane_idx));
#    pragma unroll
                for (uint32_t b = 0; b < kNumIBlocks; ++b)
                    ds += __ldcg(ds_parts + static_cast<uint64_t>(row) * kNumIBlocks + b);
            }

            tmem_full_barriers[accum_stage_idx]->wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            if (t.phase == sched::BwdPhase::DgradDown)
            {
                // TMEM: dh^T [i (lanes), rows (columns)]. Each thread: one i, 16 rows at a time.
                const uint32_t i = m_base + my_lane;
                const uint32_t i_block = m_base / LOAD_M;
                constexpr float kLimit = kActivationClamp;
                float ds_chunks[kNumChunks];  // lanes < 16: the warp's ds of a row of each chunk
#    pragma unroll
                for (uint32_t j = 0; j < kNumChunks; ++ j)
                    ds_chunks[j] = 0.0f;
#    pragma unroll 1
                for (uint32_t c = 0; c < kNumChunks; ++c)
                {
                    uint32_t v[kChunkCols];
                    cute::SM100_TMEM_LOAD_32dp32b16x::copy(tmem_col0 + c * kChunkCols,
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
                    // The chunk's router weights: rows c * 16 + r, held by lanes (c % 2) * 16 + r in s_rows[c / 2]
                    float s_lane = s_rows[0];
#    pragma unroll
                    for (uint32_t j = 1; j < WG_BLOCK_M / 32; ++ j)
                        s_lane = c / 2 == j ? s_rows[j] : s_lane;
                    const auto g_smem = reinterpret_cast<const uint16_t*>(gu_slot(gu_chunk + c)) + my_lane;
                    const auto u_smem = g_smem + kChunkCols * LOAD_M;
                    gu_barrier(gu_chunk + c)->wait(((gu_chunk + c) / kNumGuSlots) & 1);
                    cutlass::arch::fence_view_async_tmem_load();
                    float ds_local[kChunkCols];
                    const uint64_t out_off = static_cast<uint64_t>(row0 + c * kChunkCols) * kIntermediateHidden + i;
                    // The chunk's 16 elements; `exact` takes the IEEE reciprocal with its slow path (a branch per
                    // element, which keeps the compiler from interleaving them), else its fast path alone, which is
                    // the same value for 1 <= x < 2^126 (any lane's x beyond: the chunk again, exactly)
                    const auto dswiglu = [&](const bool exact) {
                        bool fast_ok = true;
#    pragma unroll
                        for (uint32_t r = 0; r < kChunkCols; ++r)
                        {
                            // Match BF16 linear dgrad before the weighted SwiGLU backward.
                            const float dh        = __bfloat162float(__float2bfloat16_rn(__uint_as_float(v[r])));
                            float g = __bfloat162float(__ushort_as_bfloat16(ptx::ld_shared(g_smem + r * LOAD_M)));
                            float u = __bfloat162float(__ushort_as_bfloat16(ptx::ld_shared(u_smem + r * LOAD_M)));
                            const float s = __shfl_sync(0xffffffff, s_lane, (c % 2) * kChunkCols + r);
                            const bool gate_pass = g <= kLimit;
                            const bool up_pass = u >= -kLimit and u <= kLimit;
                            g = fminf(g, kLimit);
                            u = fminf(fmaxf(u, -kLimit), kLimit);
                            const float denom = 1.0f + __expf(-g);
                            fast_ok = fast_ok and denom < 0x1p126f;
                            const float sig = exact ? 1.0f / denom : math::rcp_rn_fast_path(denom);
                            const float silu = g * sig;
                            const float dsilu = (1.0f - silu) * sig + silu;
                            const float act = silu * u;
                            const float da = s * dh;
                            ds_local[r] = dh * act;
                            const uint64_t off = out_off + r * kIntermediateHidden;
                            dg_rows[off] = __float2bfloat16_rn(gate_pass ? dsilu * u * da : 0.0f);
                            du_rows[off] = __float2bfloat16_rn(up_pass ? silu * da : 0.0f);
                            hp_rows[off] = __float2bfloat16_rn(s * act);
                        }
                        return fast_ok;
                    };
                    if (not __all_sync(0xffffffff, dswiglu(false)))
                        dswiglu(true);
// ds over the warp's 32 i: transpose-reduce (each round halves the rows a lane holds),
// then across the two half-warps; lane l ends with row T(l) = bit-reversed l[3:0]
// (bitwise selects: a `?:` on the lane bit becomes a divergent branch around the shuffles)
#    pragma unroll
                    for (uint32_t half = kChunkCols / 2, m = 1; half >= 1; half /= 2, m *= 2) {
                        const uint32_t upper = (lane_idx & m) ? 0xffffffffu : 0u;
#    pragma unroll
                        for (uint32_t r = 0; r < half; ++ r) {
                            const uint32_t lo = __float_as_uint(ds_local[r]), hi = __float_as_uint(ds_local[r + half]);
                            const float send = __uint_as_float((lo & upper) | (hi & ~upper));
                            const float keep = __uint_as_float((hi & upper) | (lo & ~upper));
                            ds_local[r] = keep + __shfl_xor_sync(0xffffffff, send, m);
                        }
                    }
                    const float ds_warp = ds_local[0] + __shfl_xor_sync(0xffffffff, ds_local[0], 16);
#    pragma unroll
                    for (uint32_t j = 0; j < kNumChunks; ++ j)
                        ds_chunks[j] = c == j ? ds_warp : ds_chunks[j];
                    // The warpgroup is done with the slot: the chunk kNumGuSlots ahead goes into it
                    if (c + kNumGuSlots < kNumChunks)
                    {
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            cute::tma_store_fence();
                            issue_gu(c + kNumGuSlots);
                        }
                        __syncwarp();
                    }
                }
                gu_chunk += kNumChunks;
                // ds over the CTA's 128 i: the warps' sums of each row (lane l < 16 of chunk c: row c * 16 + T(l),
                // T = bit-reversed l[3:0]) through the warpgroup's dx store tile (its gate / up chunks are consumed),
                // then the 4 warps in order, one row per thread
                MEGAMOK_STATIC_ASSERT(4 * WG_BLOCK_M * sizeof(float) <= SMEM_GU_SLOT_SIZE, "ds partials per dx tile");
                const auto smem_ds = reinterpret_cast<float*>(smem_cd + epilogue_wg_idx * SMEM_GU_SLOT_SIZE);
                ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                if (lane_idx < kChunkCols) {
                    const uint32_t r = ((lane_idx & 1) << 3) | ((lane_idx & 2) << 1) | ((lane_idx & 4) >> 1) | ((lane_idx & 8) >> 3);
#    pragma unroll
                    for (uint32_t c = 0; c < kNumChunks; ++ c)
                        smem_ds[warp_idx_in_wg * WG_BLOCK_M + c * kChunkCols + r] = ds_chunks[c];
                }
                ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                if (kNumChunks > 0 and not shared)
                {   // the shared expert has no router weight
                    const uint32_t r = warp_idx_in_wg * 32 + lane_idx;
                    float sum = 0.0f;
#    pragma unroll
                    for (uint32_t w = 0; w < 4; ++ w)
                        sum += smem_ds[w * WG_BLOCK_M + r];
                    ds_parts[static_cast<uint64_t>(row0 + r) * kNumIBlocks + i_block] = sum;
                }
                ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                ptx::tcgen05_before_thread_sync();
                tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                __threadfence();
                asm volatile("fence.proxy.async.global;" ::: "memory");
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::red_add_rel(b1_done + scheduler.current_pass * kNumCounterBlocks +
                                     (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M, 1);
                __syncwarp();
            }
            else if (t.phase == sched::BwdPhase::DgradUp or t.phase == sched::BwdPhase::L1Replay)
            {
                // TMEM: dx^T [h (lanes), rows (columns)] -> BF16 tile via STSM -> the source ranks' combine slots,
                // or a TMA store into dx_rows (pre-reduced / deferred combine of the routed rows). L1Replay: the same
                // path with [g | u]^T [j (lanes), rows] -> TMA stores into the gate / up pools.
                // The tile leaves TMEM in rounds of up to kNumGuSlots + kNumHeldBlocks store blocks (into the dx store
                // tile and the gate / up slot, the others into registers) before its rows are written out; TMEM is
                // released after the last round's loads (with two epilogue warpgroups, at once), so the MMAs go on
                constexpr uint32_t kNumHeldBlocks = 2;
                constexpr uint32_t kRoundBlocks = kNumGuSlots + kNumHeldBlocks;
                constexpr uint32_t kNumRounds = (kNumStoreBlocks + kRoundBlocks - 1) / kRoundBlocks;
                const cute::TmaDescriptor* store_desc = replay ? (m_base < kIntermediateHidden ? &tm_gate_store : &tm_up_store)
                                                               : &tm_dx_store;
                const uint32_t store_col = replay ? m_base % kIntermediateHidden : m_base;
                const auto store_tile = [&](const uint32_t& b) {  // the round's block b: a [STORE_BLOCK_M, LOAD_M] tile
                    return b % kNumGuSlots == 0 ? smem_cd + epilogue_wg_idx * SMEM_GU_SLOT_SIZE
                                                : smem_gu + (epilogue_wg_idx * (kNumGuSlots - 1) + b % kNumGuSlots - 1) * SMEM_GU_SLOT_SIZE;
                };
                const auto stsm = [&](const uint32_t& b, const uint32_t& a, const uint32_t (&packed)[4]) {
                    const uint32_t row = lane_idx % 8;
                    const uint32_t col = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                    const auto smem_ptr = store_tile(b) + (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzle +
                        a * ATOM_M * kSwizzle + row * (kNumBankGroupBytes * 8) + (col ^ row) * kNumBankGroupBytes;
                    ptx::SM90_U32x4_STSM_T<uint32_t>::copy(packed[0], packed[1], packed[2], packed[3], smem_ptr);
                };
#    pragma unroll
                for (uint32_t round = 0; round < kNumRounds; ++ round) {
                    const uint32_t num_blocks = math::constexpr_min(kRoundBlocks, kNumStoreBlocks - round * kRoundBlocks);
                    if (round > 0) {  // the previous round's tiles are free again
                        if (local_dx and warp_idx_in_wg == 0 and cute::elect_one_sync())
                            ptx::tma_store_wait<0>();
                        __syncwarp();
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                    }
                    uint32_t held[kNumHeldBlocks][STORE_BLOCK_M / ATOM_M][4];  // the round's blocks beyond the tiles
#    pragma unroll
                    for (uint32_t b = 0; b < kRoundBlocks; ++ b) {
                        if (b >= num_blocks)
                            break;
                        const uint32_t s = round * kRoundBlocks + b;
                        uint32_t values[STORE_BLOCK_M / ATOM_M][ATOM_M];
#    pragma unroll
                        for (uint32_t a = 0; a < STORE_BLOCK_M / ATOM_M; ++ a) {
                            const uint32_t tmem_addr = tmem_col0 + s * STORE_BLOCK_M + a * ATOM_M;
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr, values[a][0], values[a][1], values[a][2], values[a][3]);
                            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000, values[a][4], values[a][5], values[a][6], values[a][7]);
                        }
                        cutlass::arch::fence_view_async_tmem_load();
#    pragma unroll
                        for (uint32_t a = 0; a < STORE_BLOCK_M / ATOM_M; ++ a) {
                            uint32_t packed[4];
#    pragma unroll
                            for (uint32_t k = 0; k < 4; ++ k)
                                packed[k] = math::cast_into_bf16_and_pack(values[a][2 * k], values[a][2 * k + 1]);
                            if (b < kNumGuSlots) {
                                stsm(b, a, packed);
                            } else {
#    pragma unroll
                                for (uint32_t k = 0; k < 4; ++ k)
                                    held[b - kNumGuSlots][a][k] = packed[k];
                            }
                        }
                    }
                    if (round == kNumRounds - 1) {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                    }
                    cute::tma_store_fence();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

#    pragma unroll
                    for (uint32_t b = 0; b < kRoundBlocks; ++ b) {
                        if (b >= num_blocks)
                            break;
                        const uint32_t s = round * kRoundBlocks + b;
                        if (b >= kNumGuSlots) {
                            // A registered block goes into the tile of the block kNumGuSlots before it once its rows
                            // are out
                            if (local_dx and warp_idx_in_wg == 0 and cute::elect_one_sync())
                                ptx::tma_store_wait<kNumGuSlots - 1>();
                            __syncwarp();
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
#    pragma unroll
                            for (uint32_t a = 0; a < STORE_BLOCK_M / ATOM_M; ++ a)
                                stsm(b, a, held[b - kNumGuSlots][a]);
                            cute::tma_store_fence();
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                        }
                        if (local_dx) {
                            if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
#    pragma unroll
                                for (uint32_t h = 0; h < LOAD_M / 64; ++ h) {
                                    cute::SM90_TMA_STORE_2D::copy(store_desc, store_tile(b) + h * STORE_BLOCK_M * kSwizzle,
                                                                  store_col + h * 64, row0 + s * STORE_BLOCK_M);
                                }
                                cute::tma_store_arrive();
                            }
                            __syncwarp();
                            continue;
                        }
                        // Per-row combine: each dx row goes straight into the source rank's [k, token] slot
                        // (two rows per warp per step, 16 bytes per lane)
                        const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                        const uint32_t bank_group_idx = lane_idx % 8;
#    pragma unroll
                        for (uint32_t j = 0; j < STORE_BLOCK_M / 8; ++ j) {
                            const uint32_t row_in_store = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                            const uint32_t row = row0 + s * STORE_BLOCK_M + row_in_store;
                            int src_peer_rank;
                            uint32_t token_topk_idx;
                            if (shared) {
                                src_peer_rank = static_cast<int>(sym_buffer.rank_idx);
                                token_topk_idx = (row - kNumMaxRows) * (kNumTopk + 1) + kNumTopk;  // slot kNumTopk
                            } else {
                                // The warp's row q = s * 8 + 2 j + (lane / 16): lane q % 32, register q / 32
                                const uint32_t m = (s * (STORE_BLOCK_M / 8) * 2 + j * 2) / 32;
                                const uint32_t src_lane = (s * (STORE_BLOCK_M / 8) * 2 + j * 2) % 32 + lane_idx / 16;
                                src_peer_rank = __shfl_sync(0xffffffff, dst_peer[m], src_lane);
                                token_topk_idx = __shfl_sync(0xffffffff, dst_slot[m], src_lane);
                                if (src_peer_rank < 0)
                                    continue;  // padding row
                                token_topk_idx = token_topk_idx / kNumTopk * (kNumTopk + 1) + token_topk_idx % kNumTopk;
                            }
                            const auto smem_ptr = store_tile(b) + (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzle +
                                row_in_store * kSwizzle + (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                            const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));
                            const auto dst_token = combine_token_buffer.get_rank_buffer(token_topk_idx % (kNumTopk + 1))
                                                   .get_data_buffer(token_topk_idx / (kNumTopk + 1));
                            const auto dst_ptr = math::advance_ptr<float4>(
                                dst_token.get_base_ptr(),
                                m_base * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                            *sym_buffer.map(dst_ptr, static_cast<uint32_t>(src_peer_rank)) = packed;
                        }
                    }
                }
                // dx_rows / the gate and up pools: this warpgroup's stores of the tile have landed, ordered before
                // the b2_done / r_done count (DgradDown reads gate / up with generic loads)
                if (local_dx and warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                    ptx::tma_store_wait<0>();
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();
                if (writes_ds and ds_peer >= 0)
                    *sym_buffer.map(d_router_buffer.get_base_ptr<float>() + ds_slot, static_cast<uint32_t>(ds_peer)) = ds;
                // The block's count, for its pre-reduced / deferred combine and the replayed DgradDown (the per-row
                // combine has no reader of it); either way the warpgroup's next tile reuses the shared-memory tiles
                if (local_dx) {
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                        ptx::red_add_rel((replay ? r_done : b2_done) + scheduler.current_pass * kNumCounterBlocks +
                                         (t.row_begin + t.n_block * BLOCK_M) / BLOCK_M, 1);
                    __syncwarp();
                } else {
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);
                }
            }
            else
            {
                // Wgrad: TMEM [M row (lanes), N column]; add into the FP32 gradient, 16 columns at a time
                float* out_row;
                if (t.phase == sched::BwdPhase::WgradDown) {  // dW2_e [H, I]: M = h, N = i
                    float* base = shared ? d_shared_w2 : (d_w2_ptrs != nullptr ? d_w2_ptrs[t.expert]
                                                          : d_w2 + static_cast<uint64_t>(t.expert) * kHidden * kIntermediateHidden);
                    out_row = base + static_cast<uint64_t>(m_base + my_lane) * kIntermediateHidden;
                } else {                                      // dW1_e [2I, H]: M = j, N = h
                    float* base = shared ? d_shared_w1 : (d_w1_ptrs != nullptr ? d_w1_ptrs[t.expert]
                                                          : d_w1 + static_cast<uint64_t>(t.expert) * 2 * kIntermediateHidden * kHidden);
                    out_row = base + static_cast<uint64_t>(m_base + my_lane) * kHidden;
                }
                const uint32_t n0 = t.n_block * BLOCK_M + col_base;
#    pragma unroll 1
                for (uint32_t c = 0; c < WG_BLOCK_M; c += kChunkCols) {
                    uint32_t v[kChunkCols];
                    cute::SM100_TMEM_LOAD_32dp32b16x::copy(tmem_col0 + c,
                        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13], v[14], v[15]);
                    cutlass::arch::fence_view_async_tmem_load();
                    auto dst = reinterpret_cast<float4*>(out_row + n0 + c);
#    pragma unroll
                    for (uint32_t q = 0; q < kChunkCols / 4; ++ q) {
                        float4 acc = dst[q];
                        acc.x += __uint_as_float(v[q * 4 + 0]);
                        acc.y += __uint_as_float(v[q * 4 + 1]);
                        acc.z += __uint_as_float(v[q * 4 + 2]);
                        acc.w += __uint_as_float(v[q * 4 + 3]);
                        dst[q] = acc;
                    }
                }
                ptx::tcgen05_before_thread_sync();
                tmem_empty_barriers[accum_stage_idx]->arrive(0u);
            } }, [&](const uint32_t& q) {
            // Passes: this CTA is done with the q-th processed pass (its pool reads ended with the GEMMs, its pool
            // and gradient stores with the tiles), so the dispatch warps may refill the pool
            if (multi_pass) {
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::red_add_rel(pass_done + q, 1);
                __syncwarp();
            } });

        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Every rank's combine writes (and d_router_weights) are in once all dispatch / epilogue warps are done
        __threadfence_system();
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumEpilogueThreads, kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag>(
            workspace,
            sym_buffer,
            sm_idx,
            epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); });

        // dX in k order: pre-reduced, the leader slot (smallest k) of each destination rank, else every slot
        constexpr uint32_t kNumUint4PerLane = kTokenBytes / sizeof(uint4) / 32;
        for (uint32_t token_idx = sm_idx * kNumEpilogueWarps + epilogue_warp_idx; token_idx < num_tokens;
             token_idx += kNumSMs * kNumEpilogueWarps)
        {
            const int expert   = lane_idx < kNumTopk ? static_cast<int>(__ldg(topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
            const int dst_rank = expert >= 0 ? expert / static_cast<int>(kNumExpertsPerRank) : -1;
            bool      leader   = expert >= 0;
#    if defined(MEGAMOK_BWD_PRE_REDUCE)
            // The sender's mode determines which slots it wrote, independently
            // of whether this token's source rank itself needed replay.
            const bool peer_pre_reduce = dst_rank >= 0 and ptx::ld_acq_sys(sym_buffer.map(combine_mode, dst_rank)) != 0;
#        pragma unroll
            for (uint32_t j = 0; j < kNumTopk; ++j)
            {
                const int other = __shfl_sync(0xffffffff, dst_rank, j);
                leader          = leader and not(peer_pre_reduce and j < lane_idx and other == dst_rank);
            }
#    else
            (void)dst_rank;
#    endif
            MEGAMOK_STATIC_ASSERT(kNumTopk < 32, "The shared expert's slot needs a mask bit");
            uint32_t mask                      = __ballot_sync(0xffffffff, leader) | (num_shared_rows > 0 ? 1u << kNumTopk : 0u);
            float2   acc[kNumUint4PerLane * 4] = {};
            while (mask)
            {
                const uint32_t slot = __ffs(mask) - 1;
                mask ^= 1u << slot;
                const auto src = combine_token_buffer.get_rank_buffer(slot).get_data_buffer(token_idx).get_base_ptr<uint4>();
#    pragma unroll
                for (uint32_t q = 0; q < kNumUint4PerLane; ++q)
                {
                    const auto packed      = __ldcg(src + q * 32 + lane_idx);
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&packed);
#    pragma unroll
                    for (uint32_t l = 0; l < 4; ++l)
                        ptx::accumulate(acc[q * 4 + l], bf16_values[l]);
                }
            }
            auto dst = reinterpret_cast<uint4*>(math::advance_ptr(d_x, static_cast<uint64_t>(token_idx) * kTokenBytes));
#    pragma unroll
            for (uint32_t q = 0; q < kNumUint4PerLane; ++q)
            {
                uint4 out;
                auto  out_bf16 = reinterpret_cast<nv_bfloat162*>(&out);
#    pragma unroll
                for (uint32_t l = 0; l < 4; ++l)
                    out_bf16[l] = __float22bfloat162_rn(acc[q * 4 + l]);
                dst[q * 32 + lane_idx] = out;
            }
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        MEGAMOK_DEVICE_ASSERT(false and "This kernel only supports sm_100f");
#endif
}

}   // namespace megamok
