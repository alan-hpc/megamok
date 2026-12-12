// Warp-specialized BF16 forward, derived from DeepGEMM's SM100 Mega-MoE.
// Fixed row-table slots order dispatch, expert GEMMs and NVLink combine.
// Gate/up are saved before clamping; backward rebuilds weighted activations.
#pragma once

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

// [profiler] per-SM Perfetto probes; zero-cost / no-op unless -DMEGAMOK_ENABLE_PROFILER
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
#include <megamok/scheduler/forward_task_stream.cuh>
#include <megamok/scheduler/moe_forward.cuh>

// Match HybridEP division and BF16 combine rounding. Set either switch to 0
// to use the original arithmetic; global fast math remains disabled.
#ifndef MEGAMOK_FWD_DIV_FULL
#    define MEGAMOK_FWD_DIV_FULL 1
#endif
#if MEGAMOK_FWD_DIV_FULL != 0 && MEGAMOK_FWD_DIV_FULL != 1
#    error "MEGAMOK_FWD_DIV_FULL must be 0 or 1"
#endif
#ifndef MEGAMOK_FWD_RANK_ROUNDED_COMBINE
#    define MEGAMOK_FWD_RANK_ROUNDED_COMBINE 1
#endif
#if MEGAMOK_FWD_RANK_ROUNDED_COMBINE != 0 && MEGAMOK_FWD_RANK_ROUNDED_COMBINE != 1
#    error "MEGAMOK_FWD_RANK_ROUNDED_COMBINE must be 0 or 1"
#endif

namespace megamok {

// Per-local-expert weight descriptors, for experts stored in separate allocations (MCore's per-expert
// parameters / MegaMoK's SplitRoutedWeight): FC1 as a one-expert 5D gate/up-interleaving map, FC2 as a 2D map.
template<uint32_t kNumExperts>
struct ExpertTmaDescriptors
{
    cute::TmaDescriptor fc1[kNumExperts];
    cute::TmaDescriptor fc2[kNumExperts];
};

template<
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden,
    uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t kNumTopk,
    uint32_t kNumExpertsPerWave,
    uint32_t BLOCK_M,
    uint32_t BLOCK_N,
    uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M,
    uint32_t kNumMaxRows,
    uint32_t kNumStages,
    uint32_t kNumDispatchThreads,
    uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs,
    uint32_t kNumRanks,
    float    kActivationClamp,
    bool     kFastMath,
    uint32_t L1_SHAPE_N              = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K              = kHidden,
    uint32_t L2_SHAPE_N              = kHidden,
    uint32_t L2_SHAPE_K              = kIntermediateHidden,
    uint32_t kNumDispatchWarps       = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps       = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups  = kNumEpilogueWarps / 4,
    uint32_t kNumThreads             = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumTokensPerWarp       = 32 / kNumTopk,
    uint32_t kNumExpertsPerRank      = kNumExperts / kNumRanks>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void sm100_bf16_moe_forward_impl(void*          y,
                                                                                  const uint32_t num_tokens,
                                                                                  void*          profiler_buffer,           /* [profiler] before grid_constant block */
                                                                                  const int*     schedule_peer_rank,        // [kNumMaxRows] row table, -1 = padding row
                                                                                  const int*     schedule_peer_token_idx,   // [kNumMaxRows] source token * topk + k
                                                                                  const int*     tokens_per_expert,         // [experts per rank] padded row counts
                                                                                  const int*     num_rows_ptr,              // [1] padded routed rows R
                                                                                  float*         row_weights,               // [kNumMaxRows] out: router weight per pool row
                                                                                  // Arrival counters, [kNumExpertsPerRank passes][kNumCounterBlocks], zeroed before launch
                                                                                  uint32_t* l1_arrival_counts,
                                                                                  uint64_t* l2_arrival_masks,
                                                                                  void*     x_routed,   // [kNumMaxRows, kHidden] out (context x_routed)
                                                                                  // Rank dedup (SonicMoE reordering, dedup_schedule); nullptr = per-row pulls
                                                                                  const int* uniq_peer_rank_arg,   // [uniq capacity] -1 = padding entry
                                                                                  const int* uniq_peer_token,      // [uniq capacity]
                                                                                  const int* uniq_rows,            // [uniq capacity, topk] -1 padded
                                                                                  const int* comb_meta,            // [uniq capacity, topk + 2] peer, slot, rows ascending
                                                                                  const int* pad_rows,             // [pad capacity]
                                                                                  const int* dedup_meta,           // [4] padded uniques, valid uniques, pad rows, minibatches
                                                                                  // Pre-reduced combine (needs dedup); nullptr = per-row NVLink writes from the L2 epilogue
                                                                                  uint32_t* l2_done_counts,   // [kNumCounterBlocks] zeroed before launch
                                                                                  void*     y_rows_arg,       // [kNumMaxRows, kHidden] scratch: weighted expert outputs
                                                                                  // With y_rows: 1 = the dispatch warps push the rows one by one (deferred per-row
                                                                                  // combine, no dedup needed), 0 = expert-side pre-reduction
                                                                                  const uint32_t deferred_combine,
                                                                                  // Passes (R > kNumMaxRows, scheduler/moe_forward.cuh): allowed only when the backward
                                                                                  // replays the earlier passes (the pools then hold the last pass); pass_done[p] counts
                                                                                  // the CTAs done with pass p, zeroed before launch
                                                                                  const uint32_t allow_multi_pass,
                                                                                  uint32_t*      pass_done,
                                                                                  // Shared expert in the kernel: rows = this rank's tokens (0 = none); its gate / up go into
                                                                                  // the pools' rows kNumMaxRows + token, its hidden into its own tensor, its output into
                                                                                  // the extra combine slot kNumTopk
                                                                                  const uint32_t          num_shared_rows,
                                                                                  const uint32_t          split_weights,   // 1: routed weights through expert_maps
                                                                                  const __grid_constant__ ExpertTmaDescriptors<kNumExperts / kNumRanks> expert_maps,
                                                                                  const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_gate_output,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_up_output,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_y_rows,
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_x_local,             // x [T, H] (sym buffer)
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_shared_w1,           // [1, 2I, H] 5D
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_shared_w2,           // [H, I]
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_shared_hidden_out,   // [T, I] store
                                                                                  const __grid_constant__ cute::TmaDescriptor tensor_map_shared_hidden_in   // [T, I] load
#if MEGAMOK_STAGED_FORWARD
                                                                                  , const sched::ForwardLaunchPhase launch_phase,
                                                                                  const uint32_t launch_pass
#endif
)
{
    // FP16-adapt: dropped 4 *_sf TMA descriptors (l1/l2 acts_sf, weights_sf) — BF16 has no scale factors.
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using Barrier   = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    // Template checks
    MEGAMOK_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    MEGAMOK_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    MEGAMOK_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    MEGAMOK_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    // Thread indices
    const bool     is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx        = blockIdx.x;
    const uint32_t thread_idx    = threadIdx.x;
    const uint32_t warp_idx      = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx      = ptx::get_lane_idx();

#    if MEGAMOK_STAGED_FORWARD
    const bool dispatch_phase = launch_phase == sched::ForwardLaunchPhase::Dispatch;
    const bool compute_phase  = launch_phase == sched::ForwardLaunchPhase::Compute or
                                launch_phase == sched::ForwardLaunchPhase::ComputeL1 or
                                launch_phase == sched::ForwardLaunchPhase::ComputeL2;
    const bool push_phase     = launch_phase == sched::ForwardLaunchPhase::Push;
    const bool reduce_phase   = launch_phase == sched::ForwardLaunchPhase::Reduce;
    uint32_t pass_first = 0, pass_end = 0, pass_row_begin = 0, pass_row_end = 0;
    if (dispatch_phase or compute_phase)
    {
        // Stream order protects pool reuse. Each rank independently packs whole experts into its local passes.
        for (uint32_t pass = 0;; ++pass)
        {
            if (pass_first == kNumExpertsPerRank)
                return;
            pass_end = sched::moe_pass_end<kNumMaxRows, kNumExpertsPerRank>(tokens_per_expert, pass_first);
            for (uint32_t e = pass_first; e < pass_end; ++e)
                pass_row_end += static_cast<uint32_t>(__ldg(tokens_per_expert + e));
            if (pass == launch_pass)
                break;
            pass_first = pass_end;
            pass_row_begin = pass_row_end;
        }
    }
#    else
    constexpr bool dispatch_phase = true, compute_phase = true, push_phase = true, reduce_phase = true;
#    endif

    // [profiler] 5 warp-role tracks: 0=Dispatch 1=TMA-A 2=TMA-B 3=MMA 4=Epilogue
    constexpr uint32_t kProfNumGroups = 5;
    MEGAMOK_PROFILER_INIT(profiler_buffer, kProfNumGroups);

    // The GEMM descriptors are used only during compute.
    if (compute_phase and warp_idx == 0)
    {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_gate_output);
        cute::prefetch_tma_descriptor(&tensor_map_up_output);
        if (y_rows_arg != nullptr)
            cute::prefetch_tma_descriptor(&tensor_map_y_rows);
        if (num_shared_rows > 0)
        {
            cute::prefetch_tma_descriptor(&tensor_map_x_local);
            cute::prefetch_tma_descriptor(&tensor_map_shared_w1);
            cute::prefetch_tma_descriptor(&tensor_map_shared_w2);
            cute::prefetch_tma_descriptor(&tensor_map_shared_hidden_out);
            cute::prefetch_tma_descriptor(&tensor_map_shared_hidden_in);
        }
    }

    // Workspaces
    const auto workspace = layout::Workspace(
        sym_buffer.get_base_ptr(),
        kNumRanks,
        kNumExperts,
        kNumMaxTokensPerRank,
        kNumTopk);

    // Token and buffer layouts  (FP16-adapt: all tokens are BF16, no FP8/SF buffers)
    constexpr auto bf16_token_layout              = layout::Data(kHidden * sizeof(nv_bfloat16));
    constexpr auto bf16_intermediate_token_layout = layout::Data(kIntermediateHidden * sizeof(nv_bfloat16));
    constexpr auto input_topk_idx_layout          = layout::Data(kNumTopk * sizeof(int64_t), false);
    constexpr auto input_topk_weights_layout      = layout::Data(kNumTopk * sizeof(float), false);

    // Symmetric buffer: barrier/grid-sync header, then the registered inputs and the combine slots.
    // The L1/L2 pools are ordinary tensors in the row-table layout (x_routed, hidden scratch, gate/up outputs).
    constexpr uint32_t kSymHeaderBytes = 1024;
    MEGAMOK_STATIC_ASSERT(layout::Workspace::kNumBarrierSignalBytes <= kSymHeaderBytes, "Invalid header");
    const auto input_token_buffer = layout::Buffer(
        bf16_token_layout,
        1,
        kNumMaxTokensPerRank,
        math::advance_ptr(sym_buffer.get_base_ptr(), kSymHeaderBytes));
    const auto input_topk_idx_buffer = layout::Buffer(
        input_topk_idx_layout,
        1,
        kNumMaxTokensPerRank,
        input_token_buffer.get_end_ptr());
    const auto input_topk_weights_buffer = layout::Buffer(
        input_topk_weights_layout,
        1,
        kNumMaxTokensPerRank,
        input_topk_idx_buffer.get_end_ptr());
    const auto combine_token_buffer = layout::Buffer(
        bf16_token_layout,
        kNumTopk + 1,
        kNumMaxTokensPerRank,
        input_topk_weights_buffer.get_end_ptr());
    constexpr uint32_t kSharedPoolBlockOffset = kNumMaxRows / BLOCK_M;
    // Arrival counters per pass: the routed pool blocks, then the shared expert's
    constexpr uint32_t kNumCounterBlocks = (kNumMaxRows + kNumMaxTokensPerRank) / BLOCK_M;

    // Passes: R > kNumMaxRows runs the experts in several passes through the pool (per-row pulls, per-row
    // combine from the epilogue; dedup, the pre-reduced and the deferred combine are single-pass options)
    const bool       multi_pass     = static_cast<uint32_t>(__ldg(num_rows_ptr)) > kNumMaxRows;
    const int* const uniq_peer_rank = multi_pass ? nullptr : uniq_peer_rank_arg;
    void* const      y_rows         = multi_pass ? nullptr : y_rows_arg;
    // Each expert rank can independently enter replay. Publish its actual
    // combine mode in the unused header, ordered by the existing NVLink barriers.
    constexpr uint32_t kCombineModeOffset = kSymHeaderBytes - sizeof(uint32_t);
    MEGAMOK_STATIC_ASSERT(kCombineModeOffset >= layout::Workspace::kNumBarrierSignalBytes, "Invalid header");
    auto* const combine_mode = math::advance_ptr<uint32_t>(sym_buffer.get_base_ptr(), kCombineModeOffset);
#    if !MEGAMOK_STAGED_FORWARD
    if (sm_idx == 0 and thread_idx == 0 and y_rows_arg != nullptr and not deferred_combine)
    {
        *combine_mode = y_rows != nullptr;
        __threadfence_system();
    }
#    endif

    // BF16 data types
    using a_dtype_t = cutlass::bfloat16_t;   // FP16-adapt: was float_e4m3_t (FP8)
    using b_dtype_t = cutlass::bfloat16_t;   // FP16-adapt: was float_e2m1 (FP4)

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M  = 128;
    constexpr uint32_t UMMA_M       = LAYOUT_AD_M * 2;
    constexpr uint32_t UMMA_N       = BLOCK_M;       // Swap AB
    constexpr uint32_t UMMA_K       = 16;            // FP16-adapt: was 32 (MX block); BF16 tcgen05 K=16
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;   // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    MEGAMOK_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    MEGAMOK_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");
    // FP16-adapt: K block must give exactly one 128B swizzle atom (BLOCK_K*sizeof == 128).
    // FP8(1B): BLOCK_K=128. BF16(2B): BLOCK_K=64.  (was: BLOCK_K == 128)
    MEGAMOK_STATIC_ASSERT(BLOCK_K * sizeof(a_dtype_t) == 128, "Invalid block K (need one 128B swizzle atom)");

    // Swizzle configs
    // FP16-adapt: cap at the 128B swizzle max. BLOCK_K*sizeof(bf16)=256 > 128 (FP8 was 128*1=128).
    constexpr uint32_t kSwizzleAMode  = cute::min<uint32_t>(BLOCK_K * sizeof(a_dtype_t), 128u);
    constexpr uint32_t kSwizzleBMode  = cute::min<uint32_t>(BLOCK_K * sizeof(b_dtype_t), 128u);
    constexpr uint32_t kSwizzleCDMode = 128;
    MEGAMOK_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Shared memory sizes
    // FP16-adapt: L1 CD output is BF16 (was FP8 e4m3, BLOCK_N/2 post-SwiGLU, 2 TMA stages); L2 output BF16.
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t SMEM_EXPERT_COUNT_SIZE =
        math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment);
    // Two pull slots per dispatch warp (the next token's NVLink load overlaps the current one's stores)
    constexpr uint32_t kNumPullSlots        = 2;
    constexpr uint32_t kNumDispatchBarriers = kNumDispatchWarps * kNumPullSlots;
    constexpr uint32_t SMEM_SEND_BUFFER_SIZE =
        math::constexpr_align(bf16_token_layout.get_num_bytes() * kNumDispatchBarriers, kSharedMemoryAlignment);
    constexpr uint32_t SMEM_A_SIZE_PER_STAGE = LOAD_BLOCK_M * BLOCK_K * sizeof(a_dtype_t);
    constexpr uint32_t SMEM_B_SIZE_PER_STAGE = LOAD_BLOCK_N * BLOCK_K * sizeof(b_dtype_t);
    constexpr uint32_t SMEM_CD_L1_SIZE =
        kNumEpilogueWarpgroups * STORE_BLOCK_M * L1_OUT_BLOCK_N * sizeof(nv_bfloat16) * kNumTMAStoreStages;
    constexpr uint32_t SMEM_CD_L2_SIZE =
        kNumEpilogueWarpgroups * STORE_BLOCK_M * BLOCK_N * sizeof(nv_bfloat16);
    constexpr uint32_t SMEM_CD_SIZE              = SMEM_CD_L1_SIZE > SMEM_CD_L2_SIZE ? SMEM_CD_L1_SIZE : SMEM_CD_L2_SIZE;
    constexpr uint32_t SMEM_CD_L1_SIZE_PER_STAGE = SMEM_CD_L1_SIZE / kNumTMAStoreStages;
    // The L1 epilogue also stores the BF16 gate and up (pre-activation) for the backward
    constexpr uint32_t SMEM_CD_GU_SIZE = 2 * SMEM_CD_L1_SIZE;
    constexpr uint32_t SMEM_BEFORE_BARRIER_SIZE =
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE + SMEM_CD_SIZE + SMEM_CD_GU_SIZE +
        kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE);
    MEGAMOK_STATIC_ASSERT(SMEM_CD_SIZE % kSharedMemoryAlignment == 0 and
                              SMEM_A_SIZE_PER_STAGE % kSharedMemoryAlignment == 0 and
                              SMEM_B_SIZE_PER_STAGE % kSharedMemoryAlignment == 0,
                          "Shared memory of CD/A/B must be aligned to 1024 bytes");

    // Tensor memory size  (FP16-adapt: no SFA/SFB tmem columns)
    constexpr uint32_t kNumAccumTmemCols = UMMA_N * kNumEpilogueStages;
    constexpr uint32_t kNumTmemCols      = utils::get_num_aligned_tmem_cols<kNumAccumTmemCols>();
    MEGAMOK_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // Assign shared memory for dispatch warps
    const auto smem_expert_count = reinterpret_cast<uint32_t*>(smem_buffer);
    const auto smem_send_buffers = layout::Buffer(
        bf16_token_layout,
        kNumDispatchBarriers,
        1,
        math::advance_ptr(smem_buffer, SMEM_EXPERT_COUNT_SIZE));

    // GEMM shared memory: C/D, A, B
    // NOTES: GEMM shared memory starts after the dispatch region, aligned to 1024 bytes
    auto smem_gemm_base = math::advance_ptr(
        smem_buffer,
        SMEM_EXPERT_COUNT_SIZE + SMEM_SEND_BUFFER_SIZE);

    // D/A/B shared memory
    auto smem_cd      = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<uint8_t>(smem_gemm_base, i * SMEM_CD_L1_SIZE_PER_STAGE);
    });
    auto smem_cd_l2   = smem_cd[0];
    auto smem_cd_gate = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<uint8_t>(smem_gemm_base, SMEM_CD_SIZE + i * SMEM_CD_L1_SIZE_PER_STAGE);
    });
    auto smem_cd_up   = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<uint8_t>(smem_gemm_base, SMEM_CD_SIZE + SMEM_CD_L1_SIZE + i * SMEM_CD_L1_SIZE_PER_STAGE);
    });
    auto smem_a       = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<a_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + SMEM_CD_GU_SIZE + i * SMEM_A_SIZE_PER_STAGE);
    });
    auto smem_b       = utils::PatternVisitor([=](const uint32_t& i) {
        return math::advance_ptr<b_dtype_t>(smem_gemm_base, SMEM_CD_SIZE + SMEM_CD_GU_SIZE + kNumStages * SMEM_A_SIZE_PER_STAGE + i * SMEM_B_SIZE_PER_STAGE);
    });

    // FP16-adapt: dropped SF (SFA/SFB) smem and the epilogue amax-reduction smem (no FP8 quant).
    // Barriers and tensor memory pointer — placed right after the A/B GEMM smem region.
    auto barrier_start_ptr   = reinterpret_cast<Barrier*>(math::advance_ptr<uint8_t>(smem_gemm_base,
                                                                                   SMEM_CD_SIZE + SMEM_CD_GU_SIZE + kNumStages * (SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE)));
    auto dispatch_barriers   = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (i); });
    auto full_barriers       = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + i); });
    auto empty_barriers      = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages + i); });
    auto tmem_full_barriers  = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + i); });
    auto tmem_empty_barriers = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages + i); });
    auto combine_barriers    = utils::PatternVisitor([=](const uint32_t& i) { return barrier_start_ptr + (kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages * 2 + i); });
    auto tmem_ptr_in_smem    = reinterpret_cast<uint32_t*>(barrier_start_ptr + kNumDispatchBarriers + kNumStages * 2 + kNumEpilogueStages * 2 + kNumEpilogueWarps * 2);

#    if MEGAMOK_USE_SCHEDULER_WARP
    auto* const task_ring = reinterpret_cast<sched::ForwardTaskRing*>(math::advance_ptr<uint8_t>(tmem_ptr_in_smem, 64));
#    endif

#    if MEGAMOK_USE_SCHEDULER_WARP == 2
    constexpr uint32_t clc_offset = math::constexpr_align(uint32_t(sizeof(sched::ForwardTaskRing)),
                                                          uint32_t(alignof(sched::ForwardClcScratch)));
    auto* const clc_scratch = math::advance_ptr<sched::ForwardClcScratch>(task_ring, clc_offset);
#    endif

    // Both CTAs must enter the cluster before allocating their shared TMEM columns.
    if (compute_phase)
        comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (not MEGAMOK_STAGED_FORWARD and warp_idx == 0)
    {
        // Clean shared memory
        if (cute::elect_one_sync())
            ptx::st_shared_bulk(smem_expert_count, kNumExperts * sizeof(uint32_t));
    }
    else if (warp_idx == 1 and (dispatch_phase or (push_phase and y_rows != nullptr and deferred_combine)))
    {
        // The deferred push reuses the dispatch warp's TMA slots.
#    pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchBarriers; i += 32)
            dispatch_barriers[i]->init(1);
        cutlass::arch::fence_barrier_init();
    }
    else if (warp_idx == 2)
    {
        // Init GEMM barriers
        if (compute_phase and cute::elect_one_sync())
        {
#    pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++i)
            {
                // Arrive at all CTAs
                full_barriers[i]->init(2 * 2);
                empty_barriers[i]->init(1);
            }
#    pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++i)
            {
                // Arrive at all CTAs
                tmem_full_barriers[i]->init(1);
                // Arrive only at the leader CTA
                tmem_empty_barriers[i]->init(2 * kNumEpilogueThreads);
            }
#    if MEGAMOK_USE_SCHEDULER_WARP
            // TMA-A, TMA-B, all epilogue warps and the leader CTA's MMA warp.
            task_ring->init(2 + kNumEpilogueWarps + uint32_t(is_leader_cta));
#    endif
#    if MEGAMOK_USE_SCHEDULER_WARP == 2
            clc_scratch->init();
#    endif
        }
        if (reduce_phase and cute::elect_one_sync())
        {
#    pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++i)
                combine_barriers[i]->init(1);
        }
        cutlass::arch::fence_barrier_init();
    }
    else if (compute_phase and warp_idx == 3)
    {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, tmem_ptr_in_smem);
    }
    // NOTES: Using `.relaxed` is allowed here since `fence_barrier_init` is `.release.cluster`,
    // and `barrier.cluster.wait.aligned` is by default `.acquire`
    if (compute_phase)
        comm::cluster_sync_with_relaxed_arrive();
    else
        __syncthreads();

    // A co-resident kernel can already own TMEM columns on these SMs.
    const auto accumulator_base = [&]() -> uint32_t {
#    if MEGAMOK_STAGED_FORWARD
        return compute_phase ? ptx::ld_shared(tmem_ptr_in_smem) : 0;
#    else
        return 0;
#    endif
    };

    // Task scheduler
    auto scheduler = sched::MoEForwardScheduler<
        BLOCK_M,
        BLOCK_N,
        BLOCK_K,
        L1_SHAPE_N,
        L1_SHAPE_K,
        L2_SHAPE_N,
        L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumExpertsPerWave,
        kNumSMs,
        kNumRanks,
        kNumMaxRows>(tokens_per_expert, num_shared_rows, kSharedPoolBlockOffset);
#    if MEGAMOK_STAGED_FORWARD && MEGAMOK_USE_SCHEDULER_WARP != 2
    scheduler.set_launch_phase(launch_phase, launch_pass);
#    endif

#    if MEGAMOK_USE_SCHEDULER_WARP
    sched::WarpPublishedSchedule<decltype(scheduler)> task_source{*task_ring, scheduler};
#    else
    auto& task_source = scheduler;
#    endif

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto     advance_pipeline = [&](uint32_t& k_block_idx) {
        ++k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx             = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx         = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx      = 3;

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag  = 1;
    constexpr uint32_t kBeforeCombineReduceBarrierTag = 2;

    // Adjust registers
    constexpr uint32_t kNumDispatchRegisters    = 96;   // The pre-reduced combine keeps a unique's rows in flight
    constexpr uint32_t kNumNonEpilogueRegisters = 40;
    // 1 or 2 epilogue warpgroups (2 halve the per-tile epilogue time; the register file then caps them at 184)
    constexpr uint32_t kNumEpilogueRegisters = kNumEpilogueThreads == 128 ? 208 : 184;
    MEGAMOK_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                                  kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                                  kNumEpilogueRegisters * kNumEpilogueThreads <=
                              64512,
                          "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // Different warp roles
    if (warp_idx < kNumDispatchWarps)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        if (not dispatch_phase and not push_phase)
            return;
        MEGAMOK_PROFILE_BEGIN(profiler_buffer, warp_idx == 0 && lane_idx == 0, 0u, kProfNumGroups, 0u);   // [prof] Dispatch

        // Dispatch warps. The rows come from the row table, built before the launch from the
        // all-gathered routing, so there is no counting / slot-allocation phase and no atomic decides the
        // row order: row `r` of x_routed is the same token on every run. Each warp pulls one routed row at a
        // time into x_routed and zero-fills padding rows; every row counts towards its block's L1 arrival.
        MEGAMOK_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
        constexpr uint32_t kTokenBytes = kHidden * sizeof(nv_bfloat16);
        const uint32_t     num_rows    = static_cast<uint32_t>(__ldg(num_rows_ptr));
        bool               fits        = num_rows % BLOCK_M == 0 and (allow_multi_pass or num_rows <= kNumMaxRows);
        for (uint32_t e = 0; e < kNumExpertsPerRank; ++e)
            fits = fits and static_cast<uint32_t>(__ldg(tokens_per_expert + e)) <= kNumMaxRows;
        if (not fits)
        {
            if (sm_idx == 0 and thread_idx == 0)
                printf("MegaMoK warp-specialized forward: %u routed rows on rank %u exceed the pool capacity %u "
                       "(MegaMoKConfig.macrobatch_size); rows beyond it run in passes, and one expert's "
                       "rows must fit\n",
                       num_rows,
                       sym_buffer.rank_idx,
                       kNumMaxRows);
            MEGAMOK_DEVICE_ASSERT(false and "warp-specialized forward pool capacity exceeded");
        }

#    if !MEGAMOK_STAGED_FORWARD
        // Barrier before pulling: every rank's inputs are in its symmetric buffer, and every rank has
        // finished the previous launch (whose final reduction read the combine slots this launch writes)
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads, kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
            workspace,
            sym_buffer,
            sm_idx,
            thread_idx,
            [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); });

        // Ensure the epilogue barrier cannot run with the pull barrier (both use SM 0's NVLink counters)
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

#    endif

        // Per-slot mbarrier phases, carried from the pulls to the deferred combine (both use the warp's slots)
        uint32_t   phase[kNumPullSlots] = {};
        uint32_t&  pull_mbarrier_phase  = phase[0];
        const auto pull_buffer          = smem_send_buffers.get_rank_buffer(warp_idx * kNumPullSlots).get_data_buffer(0);
        const auto pull_mbarrier        = dispatch_barriers[warp_idx * kNumPullSlots];
        const auto slot_buffer          = [&](const uint32_t& slot) {
            return smem_send_buffers.get_rank_buffer(warp_idx * kNumPullSlots + slot).get_data_buffer(0);
        };
        const auto         slot_mbarrier   = [&](const uint32_t& slot) { return dispatch_barriers[warp_idx * kNumPullSlots + slot]; };
        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        const uint32_t     global_warp_idx = sm_idx * kNumDispatchWarps + warp_idx;
        const auto         row_ptr         = [&](const uint32_t& pool_row) {
            return math::advance_ptr(x_routed, static_cast<uint64_t>(pool_row) * kTokenBytes);
        };
        const auto zero_pull_buffer = [&]() {
            for (uint32_t i = lane_idx; i < kTokenBytes / sizeof(uint4); i += 32)
                ptx::st_shared(pull_buffer.get_base_ptr<uint4>() + i, 0u, 0u, 0u, 0u);
            cute::tma_store_fence();
            __syncwarp();
        };
        // Padding row: zero activation and router weight.
        const auto store_padding_row = [&](const uint32_t& pool_row, uint32_t* l1_counts) {
            if (cute::elect_one_sync())
            {
                row_weights[pool_row] = 0.0f;
                ptx::tma_store_1d(row_ptr(pool_row), pull_buffer.get_base_ptr(), kTokenBytes);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
                ptx::red_add_rel(l1_counts + pool_row / BLOCK_M, 1);
            }
            __syncwarp();
        };
        const auto pull_rank = [&](const int& peer_rank) { return static_cast<uint32_t>(peer_rank); };

        // Per-row pulls of the schedule rows [row_begin, row_end) into pool rows from 0: every routed row
        // fetches its token over NVLink
        bool       pull_buffer_zeroed = false;
        const auto pull_rows          = [&](const uint32_t& row_begin, const uint32_t& row_end, uint32_t* l1_counts) {
            for (uint32_t row = row_begin + global_warp_idx; row < row_end; row += kNumGlobalWarps)
            {
                const uint32_t pool_row  = row - row_begin;
                const int      peer_rank = __ldg(schedule_peer_rank + row);
                if (peer_rank >= 0)
                {
                    const uint32_t src_token_topk_idx = static_cast<uint32_t>(__ldg(schedule_peer_token_idx + row));
                    const uint32_t src_token_idx      = src_token_topk_idx / kNumTopk;
                    const uint32_t pull_rank_idx      = pull_rank(peer_rank);
                    if (cute::elect_one_sync())
                    {
                        ptx::tma_load_1d(
                            pull_buffer.get_base_ptr(),
                            sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), pull_rank_idx),
                            pull_mbarrier,
                            kTokenBytes);
                        row_weights[pool_row] = *sym_buffer.map(
                            input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                            pull_rank_idx);
                        ptx::mbarrier_arrive_and_set_tx(pull_mbarrier, kTokenBytes);
                        ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                        ptx::tma_store_1d(row_ptr(pool_row), pull_buffer.get_base_ptr(), kTokenBytes);
                        cute::tma_store_arrive();
                        ptx::tma_store_wait<0>();
                        ptx::red_add_rel(l1_counts + pool_row / BLOCK_M, 1);
                    }
                    __syncwarp();
                    pull_buffer_zeroed = false;
                }
                else
                {
                    if (not pull_buffer_zeroed)
                    {
                        zero_pull_buffer();
                        pull_buffer_zeroed = true;
                    }
                    store_padding_row(pool_row, l1_counts);
                }
            }
        };

        if (dispatch_phase and multi_pass)
        {
#    if MEGAMOK_STAGED_FORWARD
            pull_rows(pass_row_begin, pass_row_end, l1_arrival_counts + launch_pass * kNumCounterBlocks);
#    else
            // Passes (scheduler/moe_forward.cuh): each pass's rows go into the pool from row 0, with the pass's
            // counters; a pass starts once every CTA's epilogue is done with the previous one (its pool rows,
            // gate / up / hidden included, are reused)
            uint32_t row_begin = 0;
#    pragma unroll 1
            for (uint32_t first = 0, pass = 0; first < kNumExpertsPerRank; ++pass)
            {
                const uint32_t end     = sched::moe_pass_end<kNumMaxRows, kNumExpertsPerRank>(tokens_per_expert, first);
                uint32_t       row_end = row_begin;
                for (uint32_t e = first; e < end; ++e)
                    row_end += static_cast<uint32_t>(__ldg(tokens_per_expert + e));
                if (pass > 0)
                {
                    if (cute::elect_one_sync())
                    {
                        comm::wait_until([&]() { return ptx::ld_acq(pass_done + pass - 1) == kNumSMs; }, [&]() { printf("MegaMoK warp-specialized forward pass barrier timeout: rank=%u, sm=%u, pass=%u, "
                                                                                                                        "arrived=%u, expected=%u\n",
                                                                                                                        sym_buffer.rank_idx,
                                                                                                                        sm_idx,
                                                                                                                        pass,
                                                                                                                        ptx::ld_acq(pass_done + pass - 1),
                                                                                                                        kNumSMs); }, 256);
                    }
                    __syncwarp();
                }
                pull_rows(row_begin, row_end, l1_arrival_counts + pass * kNumCounterBlocks);
                row_begin = row_end, first = end;
            }
#    endif
        }
        else if (dispatch_phase and uniq_peer_rank == nullptr)
        {
            pull_rows(0, num_rows, l1_arrival_counts);
        }
        else if (dispatch_phase)
        {
            // Rank dedup (SonicMoE's reordering across EP): each (source rank, token) is pulled once and
            // stored into all of its expert rows. Padding rows first, while the buffer holds zeros.
            const uint32_t num_uniques  = static_cast<uint32_t>(__ldg(dedup_meta + 0));
            const uint32_t num_pad_rows = static_cast<uint32_t>(__ldg(dedup_meta + 2));
            if (global_warp_idx < num_pad_rows)
            {
                zero_pull_buffer();
                for (uint32_t i = global_warp_idx; i < num_pad_rows; i += kNumGlobalWarps)
                    store_padding_row(static_cast<uint32_t>(__ldg(pad_rows + i)), l1_arrival_counts);
            }
            // The router weights of this warp's uniques' rows, up front with one unique per lane: in the pull loop
            // each was a chain of dependent loads ending in a remote one (row, its token slot, the peer's weight)
            // that held up the next pull. The loop's release of a row's arrival count follows these stores (same
            // warp, after the __syncwarp).
            for (uint32_t first = global_warp_idx; first < num_uniques; first += 32 * kNumGlobalWarps)
            {
                const uint32_t uid  = first + lane_idx * kNumGlobalWarps;
                const int      peer = uid < num_uniques ? __ldg(uniq_peer_rank + uid) : -1;
                if (peer >= 0)
                {
                    const uint32_t weight_rank = pull_rank(peer);
                    int            rows[kNumTopk];
                    float          weights[kNumTopk];
#    pragma unroll
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                        rows[j] = __ldg(uniq_rows + uid * kNumTopk + j);
#    pragma unroll
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                    {
                        weights[j] = 0.0f;
                        if (rows[j] >= 0)
                        {
                            const uint32_t token_topk_idx = static_cast<uint32_t>(__ldg(schedule_peer_token_idx + rows[j]));
                            weights[j]                    = *sym_buffer.map(input_topk_weights_buffer.get_base_ptr<float>() + token_topk_idx,
                                                         weight_rank);
                        }
                    }
#    pragma unroll
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                        if (rows[j] >= 0)
                            row_weights[rows[j]] = weights[j];
                }
            }
            __syncwarp();
            // Two-slot software pipeline per warp: while one unique's rows are being stored from its slot,
            // the next unique's NVLink load is in flight into the other slot.
            const auto next_unique = [&](uint32_t uid) {
                for (; uid < num_uniques; uid += kNumGlobalWarps)
                    if (__ldg(uniq_peer_rank + uid) >= 0)
                        return uid;   // skips segment padding
                return num_uniques;
            };
            // Start the load of unique `uid` into `slot`; returns this lane's row of the unique
            const auto issue_unique = [&](const uint32_t& uid, const uint32_t& slot, int& my_row) {
                const uint32_t peer          = pull_rank(__ldg(uniq_peer_rank + uid));
                const uint32_t src_token_idx = static_cast<uint32_t>(__ldg(uniq_peer_token + uid));
                if (cute::elect_one_sync())
                {
                    ptx::tma_load_1d(
                        slot_buffer(slot).get_base_ptr(),
                        sym_buffer.map(input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), peer),
                        slot_mbarrier(slot),
                        kTokenBytes);
                    ptx::mbarrier_arrive_and_set_tx(slot_mbarrier(slot), kTokenBytes);
                }
                __syncwarp();
                my_row = lane_idx < kNumTopk ? __ldg(uniq_rows + uid * kNumTopk + lane_idx) : -1;
            };
            // The elected lane waits for the stores of the previous unique, then releases its rows
            const auto retire_unique = [&](const int& my_row) {
                const bool elected = cute::elect_one_sync();
                if (elected)
                    ptx::tma_store_wait<0>();
#    pragma unroll 1
                for (uint32_t j = 0; j < kNumTopk; ++j)
                {
                    const int row = __shfl_sync(0xffffffff, my_row, j);
                    if (elected and row >= 0)
                        ptx::red_add_rel(l1_arrival_counts + row / BLOCK_M, 1);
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
                // The other slot is free once the previous unique's stores have completed
                if (has_prev)
                    retire_unique(prev_row);
                int next_row = -1;
                if (next_uid < num_uniques)
                    issue_unique(next_uid, slot ^ 1, next_row);
                // Current unique: wait for its token, store it into every expert row with the row's weight
                const bool elected = cute::elect_one_sync();
                if (elected)
                    ptx::mbarrier_wait_and_flip_phase(slot_mbarrier(slot), phase[slot]);
#    pragma unroll 1
                for (uint32_t j = 0; j < kNumTopk; ++j)
                {
                    const int row = __shfl_sync(0xffffffff, cur_row, j);
                    if (elected and row >= 0)
                        ptx::tma_store_1d(row_ptr(row), slot_buffer(slot).get_base_ptr(), kTokenBytes);
                }
                if (elected)
                    cute::tma_store_arrive();
                __syncwarp();
                prev_row = cur_row, has_prev = true;
                uid = next_uid, cur_row = next_row, slot ^= 1;
            }
            if (has_prev)
                retire_unique(prev_row);
        }

        if (push_phase and y_rows != nullptr and deferred_combine)
        {
            // Deferred per-row combine (moe_forward_deferred_combine.cuh): the L2 epilogue left every routed
            // row's weighted output in y_rows; push the rows to their source ranks' combine slots as their M
            // blocks finish. Same slots and values as the epilogue's own per-row writes: bitwise identical.
            moe::deferred_row_combine<BLOCK_M, kNumGlobalWarps, kTokenBytes, L2_SHAPE_N / BLOCK_N>(
                global_warp_idx,
                lane_idx,
                num_rows,
                schedule_peer_rank,
                schedule_peer_token_idx,
                l2_done_counts,
                y_rows,
                slot_buffer,
                slot_mbarrier,
                phase,
                [&](const uint32_t& peer_rank, const uint32_t& token_topk_idx) {
                    const auto dst = combine_token_buffer.get_rank_buffer(token_topk_idx % kNumTopk)
                                         .get_data_buffer(token_topk_idx / kNumTopk)
                                         .get_base_ptr();
                    return static_cast<void*>(sym_buffer.map(dst, peer_rank));
                });
        }
        else if (push_phase and y_rows != nullptr)
        {
            // Pre-reduced combine: once all of a unique's expert rows have left L2 (their M blocks are done),
            // sum them in FP32 (rows ascending: deterministic) and write one row straight into the source
            // rank's combine slot of the pair's smallest k. comb_meta lists the uniques by their last row,
            // i.e. in the order they become ready.
            constexpr uint32_t kWidth            = kNumTopk + 2;
            constexpr uint32_t kNumL2BlockNsPerM = L2_SHAPE_N / BLOCK_N;
            constexpr uint32_t kChunkBytes       = 32 * sizeof(uint4);
            MEGAMOK_STATIC_ASSERT(kTokenBytes % kChunkBytes == 0, "Invalid hidden size");
            const uint32_t num_combines = static_cast<uint32_t>(__ldg(dedup_meta + 1));
            for (uint32_t c = global_warp_idx; c < num_combines; c += kNumGlobalWarps)
            {
                const int*     meta         = comb_meta + static_cast<uint64_t>(c) * kWidth;
                const uint32_t dst_rank_idx = static_cast<uint32_t>(__ldg(meta + 0));
                const uint32_t dst_slot     = static_cast<uint32_t>(__ldg(meta + 1));
                const int      my_row       = lane_idx < kNumTopk ? __ldg(meta + 2 + lane_idx) : -1;
                if (my_row >= 0)
                {
                    const auto done_ptr = l2_done_counts + my_row / BLOCK_M;
                    while (ptx::ld_acq(done_ptr) != kNumL2BlockNsPerM)
                        ;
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
                    // All of the unique's rows in flight at once, then summed in ascending row order
                    uint4 packed[kNumTopk];
#    pragma unroll
                    for (uint32_t j = 0; j < kNumTopk; ++j)
                    {
                        packed[j] = make_uint4(0u, 0u, 0u, 0u);
                        if (rows[j] >= 0)
                            packed[j] = __ldcg(reinterpret_cast<const uint4*>(math::advance_ptr(
                                y_rows,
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
                    const auto dst_ptr = math::advance_ptr<uint4>(dst_token.get_base_ptr(), byte_offset);
                    *sym_buffer.map(dst_ptr, dst_rank_idx) = out;
                }
            }
            __threadfence_system();
        }

#    if !MEGAMOK_STAGED_FORWARD
        // Matches the epilogue's barrier after its NVLink barrier (no workspace cleanup here: the arrival
        // counters are zeroed before each launch)
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
#    endif
        MEGAMOK_PROFILE_END(profiler_buffer, warp_idx == 0 && lane_idx == 0, 0u, kProfNumGroups, 0u);   // [prof] end Dispatch
    }
    else if (warp_idx == kNumDispatchWarps)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if (not compute_phase)
            return;
        MEGAMOK_PROFILE_BEGIN(profiler_buffer, lane_idx == 0, 1u, kProfNumGroups, 1u);   // [prof] TMA-A

        // GEMM TMA load warp for tokens  (FP16-adapt: no SFA)
        task_source.for_each_block([&](const sched::BlockPhase& block_phase,
                                     const uint32_t&          local_expert_idx,
                                     const uint32_t&          num_k_blocks,
                                     const uint32_t&          m_block_idx,
                                     const uint32_t&          n_block_idx) {
            const bool shared           = scheduler.is_shared_expert(local_expert_idx);
            const auto tensor_map_a_ptr = block_phase == sched::BlockPhase::Linear2
                                              ? (shared ? &tensor_map_shared_hidden_in : &tensor_map_l2_acts)
                                              : (shared ? &tensor_map_x_local : &tensor_map_l1_acts);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_block_idx;

            // Wait the entire token arrival for linear 1 (the shared expert's tokens are local)
            if (block_phase == sched::BlockPhase::Linear1)
            {
                if (not shared)
                {
                    const auto ptr      = l1_arrival_counts + scheduler.current_pass * kNumCounterBlocks + pool_block_idx;
                    const auto expected = scheduler.template get_valid_m<false>();
                    while (ptx::ld_acq(ptr) != expected)
                        ;
                }
            }
            else
            {
                // The L1 output N is halved by SwiGLU into L1_OUT_BLOCK_N. Each L2 K-block (BLOCK_K)
                // consumes (BLOCK_K / L1_OUT_BLOCK_N) L1 N-blocks' arrival.
                //   FP8 : BLOCK_K=128, L1_OUT_BLOCK_N=BLOCK_N/2=64 -> 2x (was BLOCK_K==BLOCK_N).
                //   BF16: BLOCK_K=64  == L1_OUT_BLOCK_N=64          -> 1x.
                MEGAMOK_STATIC_ASSERT(BLOCK_K % L1_OUT_BLOCK_N == 0, "Invalid block sizes");
                constexpr uint32_t kL1BlocksPerL2K = BLOCK_K / L1_OUT_BLOCK_N;
                const auto         ptr             = l2_arrival_masks + scheduler.current_pass * kNumCounterBlocks + pool_block_idx;
                const uint32_t     nbits           = kL1BlocksPerL2K * num_k_blocks;
                // Full mask of `nbits` bits; guard the nbits==64 shift UB.
                const uint64_t expected = nbits >= 64u ? ~uint64_t{0} : ((1ull << nbits) - 1);
                while (ptx::ld_acq_gpu(ptr) != expected)
                    ;
            }

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
            {
                // Wait consumer release
                empty_barriers[stage_idx]->wait(phase ^ 1);

                // Compute token offset from pool block index (the shared expert's tensors start at its row 0)
                uint32_t m_idx = shared ? m_block_idx * BLOCK_M : pool_block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K;

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += scheduler.template get_valid_m<true>() / 2;

                // TMA copy tokens, then arrive at full barrier  (FP16-adapt: no SFA copy)
                if (cute::elect_one_sync())
                {
                    tma::copy<BLOCK_K, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr,
                        full_barriers[stage_idx],
                        smem_a[stage_idx],
                        k_idx,
                        m_idx,
                        2);
                    // 2-CTA TMA load credits 2x the per-CTA box to the leader barrier (A is split
                    // across M: each CTA loads LOAD_BLOCK_M=BLOCK_M/2 rows; total = 2*SMEM_A).
                    if (is_leader_cta)
                    {
                        full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE * 2);
                    }
                    else
                    {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        });
        MEGAMOK_PROFILE_END(profiler_buffer, lane_idx == 0, 1u, kProfNumGroups, 1u);   // [prof] end TMA-A
    }
    else if (warp_idx == kNumDispatchWarps + 1)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if (not compute_phase)
            return;
        MEGAMOK_PROFILE_BEGIN(profiler_buffer, lane_idx == 0, 2u, kProfNumGroups, 2u);   // [prof] TMA-B

        // GEMM TMA load warp for weights  (FP16-adapt: no SFB)
        task_source.for_each_block([&](const sched::BlockPhase& block_phase,
                                     const uint32_t&          local_expert_idx,
                                     const uint32_t&          num_k_blocks,
                                     const uint32_t&          m_block_idx,
                                     const uint32_t&          n_block_idx) {
            const auto shape_n = block_phase == sched::BlockPhase::Linear2 ? L2_SHAPE_N : L1_SHAPE_N;
            const bool is_l1   = block_phase != sched::BlockPhase::Linear2;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
            {
                // Wait consumer release
                empty_barriers[stage_idx]->wait(phase ^ 1);

                uint32_t k_idx = k_block_idx * BLOCK_K;

                // TMA copy weights, then arrive  (FP16-adapt: no SFB copy)
                if (cute::elect_one_sync())
                {
                    if (is_l1)
                    {
                        // L1: gran-8 gate/up interleave delivered from CONTIGUOUS weights via the 5D
                        // descriptor (kernel epilogue unchanged). group coord = n_block*(BLOCK_N/16);
                        // 16 = 2(gu)*8(w8) rows per group.
                        const bool                 shared = scheduler.is_shared_expert(local_expert_idx);
                        const bool                 split  = split_weights and not shared;
                        const cute::TmaDescriptor* desc   = shared ? &tensor_map_shared_w1
                                                                   : (split ? &expert_maps.fc1[local_expert_idx] : &tensor_map_l1_weights);
                        tma::copy_5d<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                            desc,
                            full_barriers[stage_idx],
                            smem_b[stage_idx],
                            k_idx,
                            0u,
                            0u,
                            n_block_idx * (BLOCK_N / 16u),
                            (shared or split) ? 0u : local_expert_idx,
                            2);
                    }
                    else
                    {
                        const bool                 shared = scheduler.is_shared_expert(local_expert_idx);
                        const bool                 split  = split_weights and not shared;
                        uint32_t                   n_idx  = ((shared or split) ? 0u : local_expert_idx * shape_n) + n_block_idx * BLOCK_N;
                        const cute::TmaDescriptor* desc   = shared ? &tensor_map_shared_w2
                                                                   : (split ? &expert_maps.fc2[local_expert_idx] : &tensor_map_l2_weights);
                        tma::copy<BLOCK_K, LOAD_BLOCK_N, kSwizzleBMode, b_dtype_t>(
                            desc,
                            full_barriers[stage_idx],
                            smem_b[stage_idx],
                            k_idx,
                            n_idx,
                            2);
                    }
                    // 2-CTA TMA load credits 2x the box to the leader barrier (B broadcast: each CTA
                    // loads the full LOAD_BLOCK_N; total = 2*SMEM_B). BF16 deadlocks unless 2x.
                    if (is_leader_cta)
                    {
                        full_barriers[stage_idx]->arrive_and_expect_tx(SMEM_B_SIZE_PER_STAGE * 2);
                    }
                    else
                    {
                        full_barriers[stage_idx]->arrive(0u);
                    }
                }
                __syncwarp();
            }
        });
        MEGAMOK_PROFILE_END(profiler_buffer, lane_idx == 0, 2u, kProfNumGroups, 2u);   // [prof] end TMA-B
    }
    else if (warp_idx == kNumDispatchWarps + 2)
    {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if (not compute_phase)
            return;
#    ifndef MEGAMOK_PROFILE_BLOCKS
        MEGAMOK_PROFILE_BEGIN(profiler_buffer, lane_idx == 0, 3u, kProfNumGroups, 3u);   // [prof] MMA (coarse span)
#    endif

        // GEMM MMA issue warp (only the leader CTA will run)
        if (is_leader_cta)
        {
            const uint32_t tmem_base = accumulator_base();
            // Make instruction descriptor  (FP16-adapt: plain BF16 UMMA, no block scaling / SF)
            // NOTES: always swap A/B
            auto instr_desc = cute::UMMA::make_instr_desc<
                b_dtype_t,
                a_dtype_t,
                float,
                UMMA_M,
                UMMA_N,
                cute::UMMA::Major::K,
                cute::UMMA::Major::K>();

            MEGAMOK_STATIC_ASSERT(kNumStages <= 32, "Too many stages");
            auto     a_desc    = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_M, BLOCK_K, kSwizzleAMode>(smem_a[0], 0, 0);
            auto     b_desc    = mma::sm100::make_umma_desc<cute::UMMA::Major::K, LOAD_BLOCK_N, BLOCK_K, kSwizzleBMode>(smem_b[0], 0, 0);
            uint32_t a_desc_lo = lane_idx < kNumStages ? a_desc.lo + lane_idx * SMEM_A_SIZE_PER_STAGE / 16 : 0u;
            uint32_t b_desc_lo = lane_idx < kNumStages ? b_desc.lo + lane_idx * SMEM_B_SIZE_PER_STAGE / 16 : 0u;

            // Checks for MMA instructions
            MEGAMOK_STATIC_ASSERT((UMMA_M == 64 and UMMA_N % 8 == 0 and 8 <= UMMA_N and UMMA_N <= 256) or
                                      (UMMA_M == 128 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256) or
                                      (UMMA_M == 256 and UMMA_N % 16 == 0 and 16 <= UMMA_N and UMMA_N <= 256),
                                  "Invalid MMA instruction shape");

            // Persistently schedule over blocks
            uint32_t current_iter_idx = 0;
            task_source.for_each_block([&](const sched::BlockPhase& block_phase,
                                         const uint32_t&          local_expert_idx,
                                         const uint32_t&          num_k_blocks,
                                         const uint32_t&          m_block_idx,
                                         const uint32_t&          n_block_idx) {
#    ifdef MEGAMOK_PROFILE_BLOCKS
                // [prof] per-block compute slice: group 3, event 5=L1 / 6=L2, cursor=2*iter(+1)
                // NOTE: opt-in only — these hot-loop probes distort absolute timing (~17x);
                // use for STRUCTURE (tile counts, L1/L2 ratio), not absolute latency.
                const uint32_t _prof_iter = current_iter_idx;
                const uint32_t _prof_ev   = (block_phase == sched::BlockPhase::Linear1) ? 5u : 6u;
                MEGAMOK_PROFILE_BEGIN_AT(profiler_buffer, lane_idx == 0, 3u, kProfNumGroups, 2u * _prof_iter, _prof_ev);
#    endif


                // Dynamic update of UMMA N based on effective M
                mma::sm100::update_instr_desc_with_umma_n(instr_desc, scheduler.template get_valid_m<true>());

                // Wait tensor memory empty barrier arrival
                const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
                const auto accum_phase     = (current_iter_idx++ / kNumEpilogueStages) & 1;
                tmem_empty_barriers[accum_stage_idx]->wait(accum_phase ^ 1);
                ptx::tcgen05_after_thread_sync();

                // Empty barrier arrival
                auto empty_barrier_arrive = [&](const bool& do_tmem_full_arrive) {
                    auto umma_arrive = [](const uint64_t* barrier) {
                        constexpr uint16_t kCTAMask = (1 << 2) - 1;
                        cutlass::arch::umma_arrive_multicast_2x1SM(barrier, kCTAMask);
                    };
                    umma_arrive(reinterpret_cast<uint64_t*>(empty_barriers[stage_idx]));

                    // NOTES: the tensor memory accumulator pipeline has nothing to do with multicasting
                    if (do_tmem_full_arrive)
                        umma_arrive(reinterpret_cast<uint64_t*>(tmem_full_barriers[accum_stage_idx]));
                    __syncwarp();
                };

// Launch MMAs
#    pragma unroll 2
                for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx))
                {
                    // Wait TMA load completion
                    full_barriers[stage_idx]->wait(phase);
                    ptx::tcgen05_after_thread_sync();

                    const auto a_desc_base_lo = ptx::exchange(a_desc_lo, stage_idx);
                    const auto b_desc_base_lo = ptx::exchange(b_desc_lo, stage_idx);
                    if (cute::elect_one_sync())
                    {
                        // FP16-adapt: no UTCCP SF->TMEM copy. Issue plain BF16 UMMA.
                        const auto runtime_instr_desc =
                            static_cast<uint64_t>(static_cast<uint32_t>(instr_desc)) << 32;
#    pragma unroll
                        for (uint32_t k = 0; k < BLOCK_K / UMMA_K; ++k)
                        {
                            a_desc.lo = mma::sm100::advance_umma_desc_lo<
                                cute::UMMA::Major::K,
                                LOAD_BLOCK_M,
                                kSwizzleAMode,
                                a_dtype_t>(a_desc_base_lo, 0, k * UMMA_K);
                            b_desc.lo = mma::sm100::advance_umma_desc_lo<
                                cute::UMMA::Major::K,
                                LOAD_BLOCK_N,
                                kSwizzleBMode,
                                b_dtype_t>(b_desc_base_lo, 0, k * UMMA_K);
                            ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(
                                b_desc,
                                a_desc,
                                tmem_base + accum_stage_idx * UMMA_N,
                                k_block_idx > 0 or k > 0,
                                runtime_instr_desc);
                        }
                    }
                    __syncwarp();

                    // Commit to the mbarrier object
                    // No explicit `tcgen05.fence::before_thread_sync` is needed, as this is implicitly performed by `tcgen05.commit`
                    empty_barrier_arrive(k_block_idx == num_k_blocks - 1);
                }
#    ifdef MEGAMOK_PROFILE_BLOCKS
                MEGAMOK_PROFILE_END_AT(profiler_buffer, lane_idx == 0, 3u, kProfNumGroups, 2u * _prof_iter + 1u, _prof_ev);   // [prof] end L1/L2 block
#    endif
            });

            // To safely deconstruct barriers, we need another round of waits
            if (current_iter_idx > 0)
            {
                const auto accum_phase_idx = ((current_iter_idx - 1) / kNumEpilogueStages) & 1;
                tmem_empty_barriers[(current_iter_idx - 1) % kNumEpilogueStages]->wait(accum_phase_idx);
            }
        }
#    ifndef MEGAMOK_PROFILE_BLOCKS
        MEGAMOK_PROFILE_END(profiler_buffer, lane_idx == 0, 3u, kProfNumGroups, 3u);   // [prof] end MMA (coarse span)
#    endif
    }
    else if (warp_idx == kNumDispatchWarps + 3)
    {
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();
        if (not compute_phase)
            return;
#    if MEGAMOK_USE_SCHEDULER_WARP == 2
        task_source.template produce_clc<BLOCK_M, kNumExpertsPerRank,
                                         L1_SHAPE_N / BLOCK_N, L1_SHAPE_K / BLOCK_K,
                                         L2_SHAPE_N / BLOCK_N, L2_SHAPE_K / BLOCK_K>(
            *clc_scratch, launch_pass, pass_first, pass_end, pass_row_begin);
#    elif MEGAMOK_USE_SCHEDULER_WARP == 1
        task_source.produce();
#    endif
    }
    else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps)
    {
        // Adjust registers
        if (not compute_phase and not reduce_phase)
            return;
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();
#    ifndef MEGAMOK_PROFILE_BLOCKS
        MEGAMOK_PROFILE_BEGIN(profiler_buffer, warp_idx == kNumDispatchWarps + kNumMMANonEpilogueWarps && lane_idx == 0, 4u, kProfNumGroups, 4u);   // [prof] Epilogue (coarse span)
#    endif

        const uint32_t tmem_base = accumulator_base();
#    if !MEGAMOK_STAGED_FORWARD
        MEGAMOK_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(tmem_ptr_in_smem) == 0);
#    endif

        // GEMM epilogue warps
        const auto epilogue_warp_idx   = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx     = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg      = epilogue_warp_idx % 4;
        MEGAMOK_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                                  kNumEpilogueWarps % 4 == 0,
                              "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M` size
        //  - `STORE_BLOCK_M` in further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M         = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t ATOM_M             = 8;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        constexpr uint32_t kNumAtomsPerStore  = STORE_BLOCK_M / ATOM_M;
        MEGAMOK_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        MEGAMOK_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M == 0, "Invalid warpgroup block M");
        MEGAMOK_STATIC_ASSERT(STORE_BLOCK_M % ATOM_M == 0, "Invalid store block M");
        MEGAMOK_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

#    if !MEGAMOK_STAGED_FORWARD
        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);
#    endif

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        if (compute_phase)
            task_source.for_each_block([&](const sched::BlockPhase& block_phase,
                                     const uint32_t&          local_expert_idx,
                                     const uint32_t&          num_k_blocks,
                                     const uint32_t&          m_block_idx,
                                     const uint32_t&          n_block_idx) {
#    ifdef MEGAMOK_PROFILE_BLOCKS
            // [prof] per-tile Act&Combine: group 4, event 7=Act(post-L1 SwiGLU) / 8=Combine(post-L2)
            const uint32_t _ep_iter = current_iter_idx;
            const uint32_t _ep_ev   = (block_phase == sched::BlockPhase::Linear1) ? 7u : 8u;
            MEGAMOK_PROFILE_BEGIN_AT(profiler_buffer, warp_idx == kNumDispatchWarps + kNumMMANonEpilogueWarps && lane_idx == 0, 4u, kProfNumGroups, 2u * _ep_iter, _ep_ev);
#    endif
            // L2 tiles of routed experts: the destination (source rank, token * topk + k) of each row this lane
            // writes, loaded before the accumulator wait so that their latency hides behind the MMAs (inside the
            // store loop these dependent loads, not NVLink, set the epilogue's pace)
            constexpr uint32_t kL2RowsPerLane = (WG_BLOCK_M / STORE_BLOCK_M) * (STORE_BLOCK_M / 8);
            int                l2_peer_rank[kL2RowsPerLane];
            uint32_t           l2_token_topk[kL2RowsPerLane];
            if (block_phase == sched::BlockPhase::Linear2 and not scheduler.is_shared_expert(local_expert_idx))
            {
                const uint32_t row_begin = scheduler.current_pass_row_begin +
                                           (scheduler.get_current_pool_block_offset() + m_block_idx) * BLOCK_M;
                const uint32_t num_valid = scheduler.template get_valid_m<false>();
#    pragma unroll
                for (uint32_t i = 0; i < kL2RowsPerLane; ++i)
                {
                    const uint32_t m_in_block = epilogue_wg_idx * WG_BLOCK_M + (i / (STORE_BLOCK_M / 8)) * STORE_BLOCK_M +
                                                (i % (STORE_BLOCK_M / 8)) * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                    const bool valid = m_in_block < num_valid;
                    l2_peer_rank[i]  = valid ? __ldg(schedule_peer_rank + row_begin + m_in_block) : -1;
                    l2_token_topk[i] = valid ? static_cast<uint32_t>(__ldg(schedule_peer_token_idx + row_begin + m_in_block)) : 0u;
                }
            }

            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase     = (current_iter_idx++ / kNumEpilogueStages) & 1;
            tmem_full_barriers[accum_stage_idx]->wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m        = ptx::exchange(scheduler.template get_valid_m<false>(), 0);
            const uint32_t pool_block_idx = scheduler.get_current_pool_block_offset() + m_block_idx;
            uint32_t       m_idx          = pool_block_idx * BLOCK_M;   // shared expert: kNumMaxRows + its row
            uint32_t       n_idx          = n_block_idx * BLOCK_N;
            const bool     shared         = scheduler.is_shared_expert(local_expert_idx);

            if (block_phase == sched::BlockPhase::Linear1)
            {
                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                //   (values[0], values[2]), (values[1], values[3]),
                //   (values[4], values[6]), (values[5], values[7])
                float stored_cached_weight = 0;

#    pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++s)
                {
                    // Early break if the entire store block is beyond the valid token range
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m)
                    {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        break;
                    }

                    // Iterate all atoms in the store block
                    float2         swiglu_values[kNumAtomsPerStore * 2];   // FP16-adapt: no amax_values
                    __nv_bfloat162 gate_values[kNumAtomsPerStore * 2], up_values[kNumAtomsPerStore * 2];
#    pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++i)
                    {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        MEGAMOK_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if ((j * ATOM_M) % 32 == 0 and (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M))
                        {
                            stored_cached_weight = shared ? 1.0f : row_weights[m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx];
                        }

                        // Load weights from register cache
                        const float2 weights = {
                            ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                            ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)};

                        // Load from TMEM
                        uint32_t tmem_addr = tmem_base + accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0],
                                                               values[1],
                                                               values[2],
                                                               values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4],
                                                               values[5],
                                                               values[6],
                                                               values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Signal tensor memory consumed on the last atom
                        if (j == WG_BLOCK_M / ATOM_M - 1)
                        {
                            ptx::tcgen05_before_thread_sync();
                            tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        }

                        // Apply SwiGLU: silu(gate) * up
                        // Gate/up pairs: (0, 2), (1, 3), (4, 6), (5, 7)
                        auto fp32_values = reinterpret_cast<float*>(values);
#    pragma unroll
                        for (uint32_t k = 0; k < 2; ++k)
                        {
                            auto bf16_gate         = __float22bfloat162_rn(make_float2(fp32_values[k * 4], fp32_values[k * 4 + 1]));
                            auto bf16_up           = __float22bfloat162_rn(make_float2(fp32_values[k * 4 + 2], fp32_values[k * 4 + 3]));
                            gate_values[i * 2 + k] = bf16_gate;   // Save before clamping.
                            up_values[i * 2 + k]   = bf16_up;

                            // Clamp  (FP16-adapt: explicit float->bf162, torch disables implicit bf16 conversions)
                            if constexpr (kActivationClamp != cute::numeric_limits<float>::infinity())
                            {
                                const __nv_bfloat162 cpos = __float2bfloat162_rn(kActivationClamp);
                                const __nv_bfloat162 cneg = __float2bfloat162_rn(-kActivationClamp);
                                bf16_gate                 = __hmin2(bf16_gate, cpos);
                                bf16_up                   = __hmax2(bf16_up, cneg);
                                bf16_up                   = __hmin2(bf16_up, cpos);
                            }

                            // SwiGLU
                            auto gate         = __bfloat1622float2(bf16_gate);
                            auto neg_gate_exp = make_float2(
                                kFastMath ? __expf(-gate.x) : expf(-gate.x),
                                kFastMath ? __expf(-gate.y) : expf(-gate.y));
                            const auto denom = __fadd2_rn({1.0f, 1.0f}, neg_gate_exp);
                            if constexpr (kFastMath)
                            {
                                gate = __fmul2_rn(gate, {math::fast_rcp(denom.x), math::fast_rcp(denom.y)});
                            }
                            else
                            {
#    if MEGAMOK_FWD_DIV_FULL
                                asm("div.full.f32 %0, %1, %2;" : "=f"(gate.x) : "f"(gate.x), "f"(denom.x));
                                asm("div.full.f32 %0, %1, %2;" : "=f"(gate.y) : "f"(gate.y), "f"(denom.y));
#    else
                                gate = {gate.x / denom.x, gate.y / denom.y};
#    endif
                            }
                            const auto up            = __bfloat1622float2(bf16_up);
                            swiglu_values[i * 2 + k] = __fmul2_rn(__fmul2_rn(gate, up), weights);
                        }
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

// FP16-adapt: store the SwiGLU result as BF16 via x2 transposed STSM (no amax / FP8
// quant / SF). Mirrors the proven L2 x4 BF16 store but L1 N = L1_OUT_BLOCK_N = 64 =
// one 128B swizzle atom (half of L2's BLOCK_N=128 = 2 atoms), so NO (warp/2) N-half
// split, and x2 (4 SwiGLU bf16/lane) instead of x4 (8 raw bf16/lane).
#    pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++i)
                    {
                        // L1 N = 64 bf16 = one 128B atom = 8 col-groups; each of the 4 warps owns 2
                        // col-groups (16 bf16) via warp_idx_in_wg*2, and x2's 2 matrices (lane/8) pick
                        // the col-group within the warp's pair.
                        const uint32_t row      = lane_idx % 8;
                        const uint32_t col      = warp_idx_in_wg * 2 + lane_idx / 8;
                        const auto     smem_ptr = smem_cd[tma_stage_idx] +
                                              epilogue_wg_idx * STORE_BLOCK_M * L1_OUT_BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                                              i * ATOM_M * kSwizzleCDMode +
                                              row * (kNumBankGroupBytes * 8) +
                                              (col ^ row) * kNumBankGroupBytes;
                        // Pack the 4 SwiGLU outputs (float2 x2) into 2 bf16x2 registers for the STSM.
                        const __nv_bfloat162 p0 = __float22bfloat162_rn(swiglu_values[i * 2 + 0]);
                        const __nv_bfloat162 p1 = __float22bfloat162_rn(swiglu_values[i * 2 + 1]);
                        ptx::SM90_U32x2_STSM_T<uint32_t>::copy(
                            *reinterpret_cast<const uint32_t*>(&p0),
                            *reinterpret_cast<const uint32_t*>(&p1),
                            smem_ptr);
                        // The gate and up tiles, same layout as the SwiGLU tile
                        const uint32_t smem_offset = static_cast<uint32_t>(smem_ptr - smem_cd[tma_stage_idx]);
                        ptx::SM90_U32x2_STSM_T<uint32_t>::copy(
                            *reinterpret_cast<const uint32_t*>(&gate_values[i * 2 + 0]),
                            *reinterpret_cast<const uint32_t*>(&gate_values[i * 2 + 1]),
                            smem_cd_gate[tma_stage_idx] + smem_offset);
                        ptx::SM90_U32x2_STSM_T<uint32_t>::copy(
                            *reinterpret_cast<const uint32_t*>(&up_values[i * 2 + 0]),
                            *reinterpret_cast<const uint32_t*>(&up_values[i * 2 + 1]),
                            smem_cd_up[tma_stage_idx] + smem_offset);
                        __syncwarp();
                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync())
                    {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                        cute::tma_store_fence();
                        const uint32_t out_m_idx = m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M;
                        const uint32_t smem_store_offset =
                            epilogue_wg_idx * STORE_BLOCK_M * L1_OUT_BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16));
                        if (shared)
                            cute::SM90_TMA_STORE_2D::copy(&tensor_map_shared_hidden_out, smem_cd[tma_stage_idx] + smem_store_offset, out_n_idx, out_m_idx - kNumMaxRows);
                        else
                            cute::SM90_TMA_STORE_2D::copy(
                                &tensor_map_l1_output,
                                smem_cd[tma_stage_idx] + smem_store_offset,
                                out_n_idx,
                                out_m_idx);
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_gate_output,
                            smem_cd_gate[tma_stage_idx] + smem_store_offset,
                            out_n_idx,
                            out_m_idx);
                        cute::SM90_TMA_STORE_2D::copy(
                            &tensor_map_up_output,
                            smem_cd_up[tma_stage_idx] + smem_store_offset,
                            out_n_idx,
                            out_m_idx);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                {
                    MEGAMOK_STATIC_ASSERT(L2_SHAPE_K <= 64 * L1_OUT_BLOCK_N, "L2 shape K is too large");
                    ptx::red_or_rel_gpu(l2_arrival_masks + scheduler.current_pass * kNumCounterBlocks + pool_block_idx,
                                        1ull << n_block_idx);
                }
                __syncwarp();
            }
            else
            {
                MEGAMOK_STATIC_ASSERT(STORE_BLOCK_M % 8 == 0, "Invalid store M");
                constexpr uint32_t kNumRowsPerWarp = STORE_BLOCK_M / 8;

// L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
#    pragma unroll
                for (uint32_t s = 0; s < WG_BLOCK_M / STORE_BLOCK_M; ++s)
                {
                    // Early break if the entire store block is beyond the valid token range
                    // TODO: check performance
                    if (epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M >= valid_m)
                    {
                        ptx::tcgen05_before_thread_sync();
                        tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        break;
                    }

#    pragma unroll
                    for (uint32_t i = 0; i < STORE_BLOCK_M / ATOM_M; ++i)
                    {
                        // Load from TMEM using .16x256b shape to satisfy STSM layout requirements
                        // Start from lane index 0 and 16
                        uint32_t tmem_addr = tmem_base + accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + i * ATOM_M;
                        uint32_t values[ATOM_M];
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                               values[0],
                                                               values[1],
                                                               values[2],
                                                               values[3]);
                        cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                               values[4],
                                                               values[5],
                                                               values[6],
                                                               values[7]);
                        cutlass::arch::fence_view_async_tmem_load();

                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Signal tensor memory consumed
                        if (s == WG_BLOCK_M / STORE_BLOCK_M - 1 and i == STORE_BLOCK_M / ATOM_M - 1)
                        {
                            ptx::tcgen05_before_thread_sync();
                            tmem_empty_barriers[accum_stage_idx]->arrive(0u);
                        }

                        // Store into shared memory
                        // NOTES: only use first 16 lanes for address
                        // NOTES: 2 warps share a BF16 swizzle atom
                        uint32_t   row      = lane_idx % 8;
                        uint32_t   col      = (epilogue_warp_idx % 2) * 4 + lane_idx / 8;
                        const auto smem_ptr = smem_cd_l2 +
                                              epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                                              (warp_idx_in_wg / 2) * STORE_BLOCK_M * kSwizzleCDMode +
                                              i * ATOM_M * kSwizzleCDMode +
                                              row * (kNumBankGroupBytes * 8) +
                                              (col ^ row) * kNumBankGroupBytes;
                        ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
                            math::cast_into_bf16_and_pack(values[0], values[1]),
                            math::cast_into_bf16_and_pack(values[2], values[3]),
                            math::cast_into_bf16_and_pack(values[4], values[5]),
                            math::cast_into_bf16_and_pack(values[6], values[7]),
                            smem_ptr);
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    if (y_rows != nullptr and not shared)
                    {
                        // Pre-reduced combine: keep the weighted expert outputs local (the combine warps pre-reduce them
                        // per source token and rank); the two 64-column halves are separate swizzle atoms
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync())
                        {
                            cute::tma_store_fence();
#    pragma unroll
                            for (uint32_t h = 0; h < BLOCK_N / 64; ++h)
                            {
                                cute::SM90_TMA_STORE_2D::copy(
                                    &tensor_map_y_rows,
                                    smem_cd_l2 + epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                                        h * STORE_BLOCK_M * kSwizzleCDMode,
                                    n_idx + h * 64,
                                    m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M);
                            }
                            cute::tma_store_arrive();
                            cute::tma_store_wait<0>();   // the next store block reuses this shared memory
                        }
                        __syncwarp();
                        continue;
                    }

                    // Write into remote buffers
                    // One warp per row, now the layout is different from shared memory storing
                    const uint32_t row_in_atom    = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

#    pragma unroll
                    for (uint32_t j = 0; j < kNumRowsPerWarp; ++j)
                    {
                        const uint32_t row_in_store   = j * 8 + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        uint32_t dst_rank_idx, dst_token_idx, dst_topk_idx;
                        if (shared)
                        {
                            // The shared expert's output: this rank's extra combine slot
                            dst_rank_idx  = sym_buffer.rank_idx;
                            dst_token_idx = m_idx + m_idx_in_block - kNumMaxRows;
                            dst_topk_idx  = kNumTopk;
                        }
                        else
                        {
                            // Schedule row = the pass's first row + pool row (loaded before the accumulator wait)
                            const int src_peer_rank = l2_peer_rank[s * kNumRowsPerWarp + j];
                            if (src_peer_rank < 0)
                                continue;   // padding row
                            const uint32_t src_token_topk_idx = l2_token_topk[s * kNumRowsPerWarp + j];
                            dst_rank_idx                      = static_cast<uint32_t>(src_peer_rank);
                            dst_token_idx                     = src_token_topk_idx / kNumTopk;
                            dst_topk_idx                      = src_token_topk_idx % kNumTopk;
                        }

                        // Read from shared memory
                        const auto smem_ptr = smem_cd_l2 +
                                              epilogue_wg_idx * STORE_BLOCK_M * BLOCK_N * static_cast<uint32_t>(sizeof(nv_bfloat16)) +
                                              (lane_idx % 16 / 8) * STORE_BLOCK_M * kSwizzleCDMode +
                                              row_in_store * kSwizzleCDMode +
                                              (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        // Write into remote
                        const auto dst_token = combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                                   .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // y_rows (pre-reduced / deferred combine): this warpgroup's stores of the tile have landed and are
                // ordered before the done count (the pre-reduced combine reads y_rows with generic loads)
                if (y_rows != nullptr and not shared and warp_idx_in_wg == 0 and cute::elect_one_sync())
                {
                    ptx::tma_store_wait<0>();
                    asm volatile("fence.proxy.async.global;" ::: "memory");
                }
                __syncwarp();

                // Ensure the next epilogue safe to use shared memory (and, with y_rows, every warpgroup's
                // y_rows stores of this tile are complete)
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);

                // Pre-reduced / deferred combine: this tile of the block's rows is in y_rows
                if (y_rows != nullptr and epilogue_warp_idx == 0 and cute::elect_one_sync())
                    ptx::red_add_rel(l2_done_counts + pool_block_idx, 1);
                __syncwarp();
            }
#    ifdef MEGAMOK_PROFILE_BLOCKS
            MEGAMOK_PROFILE_END_AT(profiler_buffer, warp_idx == kNumDispatchWarps + kNumMMANonEpilogueWarps && lane_idx == 0, 4u, kProfNumGroups, 2u * _ep_iter + 1u, _ep_ev);   // [prof] end Act/Combine
#    endif
        },
                                 [&](const uint32_t& pass) {
                                     // Passes: this CTA is done with pass `pass` (its pool reads ended with the GEMMs, its L1 stores were
                                     // waited for before the L2 arrival masks), so the dispatch warps may refill the pool
                                     if (not MEGAMOK_STAGED_FORWARD and multi_pass)
                                     {
                                         ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                                         if (epilogue_warp_idx == 0 and cute::elect_one_sync())
                                             ptx::red_add_rel(pass_done + pass, 1);
                                         __syncwarp();
                                     }
                                 });

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (compute_phase and epilogue_warp_idx == 0)
            Allocator().free(tmem_base, kNumTmemCols);
        if (not reduce_phase)
            return;

#    if !MEGAMOK_STAGED_FORWARD
        // Wait for this CTA's dispatch warps: with the pre-reduced combine they push the rows after the pulls
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // NVLink barrier (grid sync + cross-rank signal + grid sync): every rank's combine writes are in
        comm::nvlink_barrier<kNumRanks, kNumSMs, kNumEpilogueThreads, kEpilogueGridSyncIndex, kBeforeCombineReduceBarrierTag>(
            workspace,
            sym_buffer,
            sm_idx,
            epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); });

#    endif

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        // 1 token, 1 topk latency: ~3 us
        constexpr uint32_t kNumHiddenBytes   = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots            = 3;
        // Bound registers for the group and routed accumulators.
        constexpr uint32_t kNumMaxRegistersForBuffer = MEGAMOK_FWD_RANK_ROUNDED_COMBINE ? 32 : 128;

        // NOTES: either 1 or 2 chunks for simplicity
        // NOTES: Restrict on both smem and register
        constexpr uint32_t kNumChunks =
            kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= SMEM_BEFORE_BARRIER_SIZE and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
        constexpr uint32_t kNumChunkBytes   = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4   = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        MEGAMOK_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        MEGAMOK_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= SMEM_BEFORE_BARRIER_SIZE, "Hidden is too large");
        MEGAMOK_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        MEGAMOK_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        MEGAMOK_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        MEGAMOK_STATIC_ASSERT(kNumTopk <= 32, "Top-k must fit in a single warp");

        // Verify combined shared memory budget at runtime
        MEGAMOK_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= static_cast<uint32_t>(
                                                                                         reinterpret_cast<uint8_t*>(barrier_start_ptr) - smem_buffer));

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer  = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return combine_barriers[i + epilogue_warp_idx * 2];
        });

        // Iterate over all tokens
        uint32_t combine_phase  = 0;
        uint32_t load_stage_idx = 0;
        for (uint32_t token_idx = sm_idx * kNumEpilogueWarps + epilogue_warp_idx;
             token_idx < num_tokens;
             token_idx += kNumSMs * kNumEpilogueWarps)
        {
            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            MEGAMOK_STATIC_ASSERT(kNumTopk <= 32, "Invalid number of topk");
            const int stored_topk_slot_idx = lane_idx < kNumTopk ? static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
            bool      slot_has_row         = stored_topk_slot_idx >= 0;
            if (y_rows_arg != nullptr and not deferred_combine)
            {
                // Pre-reduced combine: the pair (token, destination rank) wrote one row, into its smallest k
                const int  dst_rank        = stored_topk_slot_idx >= 0 ? stored_topk_slot_idx / static_cast<int>(kNumExpertsPerRank) : -1;
                const bool peer_pre_reduce = dst_rank >= 0 and ptx::ld_acq_sys(sym_buffer.map(combine_mode, dst_rank)) != 0;
#    pragma unroll
                for (uint32_t j = 0; j < kNumTopk; ++j)
                {
                    const int other = __shfl_sync(0xffffffff, dst_rank, j);
                    slot_has_row    = slot_has_row and not(peer_pre_reduce and j < lane_idx and other == dst_rank);
                }
            }
            MEGAMOK_STATIC_ASSERT(kNumTopk < 32, "The shared expert's slot needs a mask bit");
            const uint32_t total_mask = __ballot_sync(0xffffffff, slot_has_row) | (num_shared_rows > 0 ? 1u << kNumTopk : 0u);

            // Iterate all chunks
            for (uint32_t chunk = 0; chunk < kNumChunks; ++chunk)
            {
                const uint32_t chunk_byte_offset = chunk * kNumChunkBytes;

                // Move mask and load
                uint32_t   mask               = total_mask;
                const auto move_mask_and_load = [&](const uint32_t& i) {
                    if (mask)
                    {
                        // Move
                        const uint32_t slot_idx = __ffs(mask) - 1;
                        mask ^= 1 << slot_idx;

                        // Load
                        if (cute::elect_one_sync())
                        {
                            const auto src_ptr = math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot_idx)
                                    .get_data_buffer(token_idx)
                                    .get_base_ptr(),
                                chunk_byte_offset);
                            ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                            ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                        }
                        __syncwarp();
                        return true;
                    }
                    return false;
                };

#    if MEGAMOK_FWD_RANK_ROUNDED_COMBINE
                const auto reduce_mask = [&](float2* sum) {
                    bool do_reduce = move_mask_and_load(load_stage_idx);
                    while (do_reduce)
                    {
                        // Prefetch the next slot while accumulating the current one.
                        do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                        combine_load_barriers[load_stage_idx]->wait(combine_phase);
#        pragma unroll
                        for (uint32_t j = 0; j < kNumUint4PerLane; ++j)
                        {
                            const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                            const auto bf16_values  = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
#        pragma unroll
                            for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                                ptx::accumulate(sum[j * kNumElemsPerUint4 + l], bf16_values[l]);
                        }
                        combine_phase ^= load_stage_idx;
                        load_stage_idx ^= 1;
                    }
                };

                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                // Every sender has completed all passes at the existing final barrier.
                // Group the receiver's live slots by expert sender rank. Already pre-reduced
                // senders have one live BF16 slot; multi-pass senders keep their per-row slots.
                const int sender_rank = stored_topk_slot_idx >= 0 ? stored_topk_slot_idx / static_cast<int>(kNumExpertsPerRank) : -1;
                for (uint32_t sender = 0; sender < kNumRanks; ++sender)
                {
                    mask = __ballot_sync(0xffffffff, slot_has_row and sender_rank == static_cast<int>(sender));
                    if (mask == 0)
                        continue;
                    float2 group_sum[kNumUint4PerLane * kNumElemsPerUint4] = {};
                    reduce_mask(group_sum);
#        pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane * kNumElemsPerUint4; ++j)
                        ptx::accumulate(reduced[j], __float22bfloat162_rn(group_sum[j]));
                }
                // Round routed separately, then add the fused shared expert's BF16 slot.
#        pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane * kNumElemsPerUint4; ++j)
                    reduced[j] = __bfloat1622float2(__float22bfloat162_rn(reduced[j]));
                mask = total_mask & (1u << kNumTopk);
                reduce_mask(reduced);
#    else
                // Original flat accumulation.
                bool   do_reduce                                     = move_mask_and_load(load_stage_idx);
                float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
                while (do_reduce)
                {
                    do_reduce = move_mask_and_load(load_stage_idx ^ 1);
                    combine_load_barriers[load_stage_idx]->wait(combine_phase);
#        pragma unroll
                    for (uint32_t j = 0; j < kNumUint4PerLane; ++j)
                    {
                        const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                        const auto bf16_values  = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
#        pragma unroll
                        for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                            ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                    }
                    combine_phase ^= load_stage_idx;
                    load_stage_idx ^= 1;
                }
#    endif

// Cast
#    pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++j)
                {
                    uint4 casted;
                    auto  casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
#    pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                    // Wait share memory release and write
                    if (j == 0)
                    {
                        ptx::tma_store_wait<0>();
                        __syncwarp();
                    }
                    ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                                   casted.x,
                                   casted.y,
                                   casted.z,
                                   casted.w);
                }
                __syncwarp();

                // TMA store the token chunk
                if (cute::elect_one_sync())
                {
                    cute::tma_store_fence();
                    ptx::tma_store_1d(
                        math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                        combine_store_buffer,
                        kNumChunkBytes);
                    cute::tma_store_arrive();
                }
                __syncwarp();
            }
        }
#    ifndef MEGAMOK_PROFILE_BLOCKS
        MEGAMOK_PROFILE_END(profiler_buffer, warp_idx == kNumDispatchWarps + kNumMMANonEpilogueWarps && lane_idx == 0, 4u, kProfNumGroups, 4u);   // [prof] end Epilogue (coarse span)
#    endif
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        MEGAMOK_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

}   // namespace megamok
