/*************************************************************************
 * Host launcher of the warp-specialized forward on the row table.
 *
 * The symmetric buffer holds only the barrier header, the registered inputs
 * (x, top-k ids, top-k weights) and the combine slots; the L1/L2 pools are
 * ordinary tensors in the row-table layout passed per launch (x_routed, hidden
 * scratch, gate / up outputs), so TMA descriptors are encoded per launch.
 *************************************************************************/
#ifndef MEGAMOK_JIT_KERNELS_MOE_FORWARD_CUH_
#define MEGAMOK_JIT_KERNELS_MOE_FORWARD_CUH_

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include <megamok/impls/sm100_bf16_moe_forward.cuh>

#include "tma_desc.cuh"

namespace megamok {
namespace launch {

#if MEGAMOK_STAGED_FORWARD
// Stream ordering joins all local work before this launch. Elastic mode needs
// only one CTA to exchange rank signals; fixed mode retains the grid rendezvous.
template<uint32_t Ranks, uint32_t CTAs, uint32_t Experts, uint32_t Tokens, uint32_t TopK, uint32_t Tag>
__global__ void forward_rank_gate(const __grid_constant__ layout::SymBuffer<Ranks> sym,
                                  const int* rows, uint32_t capacity, bool publish_combine_mode)
{
    constexpr uint32_t threads = (Ranks + 31) / 32 * 32;
    if constexpr (Tag == 1)
    {
        if (publish_combine_mode && blockIdx.x == 0 && threadIdx.x == 0)
        {
            auto* mode = math::advance_ptr<uint32_t>(sym.get_base_ptr(), 1024 - sizeof(uint32_t));
            *mode = static_cast<uint32_t>(*rows) <= capacity;
            __threadfence_system();
        }
    }
    __syncthreads();
    layout::Workspace workspace(sym.get_base_ptr(), Ranks, Experts, Tokens, TopK);
    comm::nvlink_barrier<Ranks, CTAs, threads, Tag == 1 ? 0 : 1, Tag>(
        workspace, sym, blockIdx.x, threadIdx.x, [] { __syncthreads(); }, CTAs != 1, CTAs != 1);
}
#endif

struct BufferOffsetsV2
{
    int64_t total_bytes = 0;
    int64_t x_off = 0, topk_idx_off = 0, topk_w_off = 0, combine_off = 0;
};

// Template params 1:1 with sm100_bf16_moe_forward_impl. NROWS is the row capacity of the row-table-layout
// pools (the macrobatch size): x_routed / gate / up / hidden have NROWS rows.
template<uint32_t NMaxTok, uint32_t H, uint32_t I, uint32_t E, uint32_t TOPK, uint32_t EPW, uint32_t BM, uint32_t BN, uint32_t BK, uint32_t SBM, uint32_t NROWS, uint32_t STAGES, uint32_t DTH, uint32_t NETH, uint32_t ETH, uint32_t NSMS, uint32_t NRANKS, bool FAST = false, float CLAMP_VALUE = 1.0e30f>
struct InstanceV2
{
    static constexpr float    CLAMP   = CLAMP_VALUE;
    static constexpr uint32_t kBlockM = BM;
    static constexpr uint32_t LE      = E / NRANKS;
    static constexpr uint32_t LOAD_BM = BM / 2, LOAD_BN = BN;
    static constexpr uint32_t kSwizzle    = BK * sizeof(nv_bfloat16);
    static constexpr uint32_t kNumThreads = DTH + NETH + ETH;
    static constexpr uint32_t kDispWarps  = DTH / 32;
    static constexpr uint32_t kEpiWarps   = ETH / 32;
    static constexpr uint32_t kEpiWG      = kEpiWarps / 4;
    static constexpr uint32_t kEpiStages = 2, kTMAStoreStages = 2;
    static constexpr uint32_t L1_OUT_BN       = BN / 2;
    static constexpr uint32_t kSymHeaderBytes = 1024;   // == kernel's kSymHeaderBytes

    static_assert(NROWS % BM == 0, "row capacity must be a multiple of BLOCK_M");
    static_assert(256 % BM == 0, "the row table pads every expert to 256 rows; BLOCK_M must divide 256");

    static constexpr auto kernel_ptr = &megamok::sm100_bf16_moe_forward_impl<
        NMaxTok,
        H,
        I,
        E,
        TOPK,
        EPW,
        BM,
        BN,
        BK,
        SBM,
        NROWS,
        STAGES,
        DTH,
        NETH,
        ETH,
        NSMS,
        NRANKS,
        CLAMP,
        FAST>;

    static constexpr uint32_t alignup(uint32_t x, uint32_t a)
    {
        return (x + a - 1) / a * a;
    }

    // Mirrors the kernel's dynamic shared memory: the layout inherited from DeepGEMM plus the gate / up store tiles.
    static constexpr uint32_t smem_bytes()
    {
        const uint32_t EXPERT_COUNT    = alignup(E * 4u, 1024u);
        const uint32_t SEND_BUFFER     = alignup(H * (uint32_t)sizeof(nv_bfloat16) * kDispWarps * 2, 1024u);   // 2 pull slots
        const uint32_t A               = LOAD_BM * BK * (uint32_t)sizeof(nv_bfloat16);
        const uint32_t Bw              = LOAD_BN * BK * (uint32_t)sizeof(nv_bfloat16);
        const uint32_t CD_L1           = kEpiWG * SBM * L1_OUT_BN * (uint32_t)sizeof(nv_bfloat16) * kTMAStoreStages;
        const uint32_t CD_L2           = kEpiWG * SBM * BN * (uint32_t)sizeof(nv_bfloat16);
        const uint32_t CD              = CD_L1 > CD_L2 ? CD_L1 : CD_L2;
        const uint32_t CD_GU           = 2 * CD_L1;
        const uint32_t before_barriers = EXPERT_COUNT + SEND_BUFFER + CD + CD_GU + STAGES * (A + Bw);
        const uint32_t n_barriers      = kDispWarps * 2 + STAGES * 2 + kEpiStages * 2 + kEpiWarps * 2;
        const uint32_t base_bytes = before_barriers + n_barriers * 8u + 64u;
#if MEGAMOK_USE_SCHEDULER_WARP == 2
        return alignup(base_bytes + sizeof(sched::ForwardTaskRing), alignof(sched::ForwardClcScratch)) +
               sizeof(sched::ForwardClcScratch);
#elif MEGAMOK_USE_SCHEDULER_WARP
        return base_bytes + sizeof(sched::ForwardTaskRing);
#else
        return base_bytes;
#endif
    }

    static BufferOffsetsV2 compute_layout()
    {
        using namespace megamok::layout;
        const auto      bf16_token     = Data(H * sizeof(nv_bfloat16));
        const auto      topk_idx_l     = Data(TOPK * sizeof(int64_t), false);
        const auto      topk_w_l       = Data(TOPK * sizeof(float), false);
        void*           base           = reinterpret_cast<void*>(static_cast<uintptr_t>(kSymHeaderBytes));
        const auto      input_token    = Buffer(bf16_token, 1, NMaxTok, base);
        const auto      input_topk_idx = Buffer(topk_idx_l, 1, NMaxTok, input_token.get_end_ptr());
        const auto      input_topk_w   = Buffer(topk_w_l, 1, NMaxTok, input_topk_idx.get_end_ptr());
        const auto      combine        = Buffer(bf16_token, TOPK + 1, NMaxTok, input_topk_w.get_end_ptr());   // + shared expert slot
        BufferOffsetsV2 o;
        o.total_bytes  = reinterpret_cast<int64_t>(combine.get_end_ptr());
        o.x_off        = reinterpret_cast<int64_t>(input_token.base);
        o.topk_idx_off = reinterpret_cast<int64_t>(input_topk_idx.base);
        o.topk_w_off   = reinterpret_cast<int64_t>(input_topk_w.base);
        o.combine_off  = reinterpret_cast<int64_t>(combine.base);
        return o;
    }

    // sym_buffer_ptrs[NRANKS]: every rank's symmetric-buffer base. Schedule arrays are the row table's
    // (schedule_peer_rank / schedule_peer_token_idx / tokens_per_expert / num_tokens). l1/l2 arrival
    // arrays have NROWS / BM entries and must be zero. Weights are this rank's local experts:
    // w1 [LE, 2I, H] (gate rows then up rows per expert), w2 [LE, H, I].
    // Rank dedup (dedup_schedule outputs) and the pre-reduced combine (l2_done + y_rows) are optional: nullptr
    // selects per-row pulls / per-row combine writes. With y_rows, deferred_combine = 1 pushes the rows one by
    // one from the dispatch warps (no pre-reduction, no dedup needed) instead of the expert-side pre-reduction.
    // l1 / l2 arrival arrays hold LE passes of (NROWS + NMaxTok) / BM blocks; with allow_multi_pass, more routed
    // rows than NROWS run in passes (pass_done: LE counters, zeroed).
    static cudaError_t launch(void* y, const int64_t* sym_buffer_ptrs, int rank_idx, const int* peer_rank, const int* peer_token_idx, const int* tokens_per_expert, const int* num_rows, float* row_weights, uint32_t* l1_arrival, uint64_t* l2_arrival, void* x_routed, void* hidden, void* gate, void* up, void* w1, void* w2, const int* uniq_peer_rank, const int* uniq_peer_token, const int* uniq_rows, const int* comb_meta, const int* pad_rows, const int* dedup_meta, uint32_t* l2_done, void* y_rows, uint32_t deferred_combine, uint32_t allow_multi_pass, uint32_t* pass_done, uint32_t num_tokens, uint32_t num_shared_rows, void* shared_w1, void* shared_w2, void* shared_hidden, const int64_t* w1_ptrs, const int64_t* w2_ptrs,   // per-expert weights (or nullptr)
                              cudaStream_t stream,
                              void*        dbg = nullptr)
    {
        // With the shared expert, the gate / up pools (and arrival arrays) have NROWS routed + NMaxTok shared rows
        const uint32_t NROWS_ALL     = NROWS + (num_shared_rows > 0 ? NMaxTok : 0u);
        auto           tm_l1_acts    = make_tma_2d(x_routed, H, NROWS, BK, LOAD_BM, H, kSwizzle);
        auto           tm_l1_weights = make_tma_5d_glu(w1, H, I, LE, BK, BN / 16, kSwizzle);
        auto           tm_l1_output  = make_tma_2d(hidden, I, NROWS, BN / 2, SBM, I, kSwizzle);
        auto           tm_l2_acts    = make_tma_2d(hidden, I, NROWS, BK, LOAD_BM, I, kSwizzle);
        auto           tm_l2_weights = make_tma_2d(w2, I, LE * H, BK, LOAD_BN, I, kSwizzle);
        auto           tm_gate       = make_tma_2d(gate, I, NROWS_ALL, BN / 2, SBM, I, kSwizzle);
        auto           tm_up         = make_tma_2d(up, I, NROWS_ALL, BN / 2, SBM, I, kSwizzle);
        CUtensorMap    tm_x_local{}, tm_shared_w1{}, tm_shared_w2{}, tm_shared_hidden_out{}, tm_shared_hidden_in{};
        if (num_shared_rows > 0)
        {
            auto* x_local        = reinterpret_cast<uint8_t*>(sym_buffer_ptrs[rank_idx]) + compute_layout().x_off;
            tm_x_local           = make_tma_2d(x_local, H, NMaxTok, BK, LOAD_BM, H, kSwizzle);
            tm_shared_w1         = make_tma_5d_glu(shared_w1, H, I, 1, BK, BN / 16, kSwizzle);
            tm_shared_w2         = make_tma_2d(shared_w2, I, H, BK, LOAD_BN, I, kSwizzle);
            tm_shared_hidden_out = make_tma_2d(shared_hidden, I, NMaxTok, BN / 2, SBM, I, kSwizzle);
            tm_shared_hidden_in  = make_tma_2d(shared_hidden, I, NMaxTok, BK, LOAD_BM, I, kSwizzle);
        }
        // Experts in separate allocations: one descriptor per expert (the kernel picks it by local expert). They
        // depend only on the weights' addresses, which stay put across steps: built once per address list (the
        // binding holds the GIL, so the cache is not shared between threads)
        megamok::ExpertTmaDescriptors<LE> expert_maps{};
        const uint32_t                    split_weights = w1_ptrs != nullptr ? 1u : 0u;
        if (split_weights)
        {
            static std::map<std::vector<int64_t>, megamok::ExpertTmaDescriptors<LE>> cache;
            std::vector<int64_t>                                                     key(w1_ptrs, w1_ptrs + LE);
            key.insert(key.end(), w2_ptrs, w2_ptrs + LE);
            auto it = cache.find(key);
            if (it == cache.end())
            {
                megamok::ExpertTmaDescriptors<LE> maps{};
                for (uint32_t e = 0; e < LE; ++e)
                {
                    auto m1 = make_tma_5d_glu(reinterpret_cast<void*>(w1_ptrs[e]), H, I, 1, BK, BN / 16, kSwizzle);
                    auto m2 = make_tma_2d(reinterpret_cast<void*>(w2_ptrs[e]), I, H, BK, LOAD_BN, I, kSwizzle);
                    std::memcpy(&maps.fc1[e], &m1, sizeof(m1));
                    std::memcpy(&maps.fc2[e], &m2, sizeof(m2));
                }
                it = cache.emplace(std::move(key), maps).first;
            }
            expert_maps = it->second;
        }
        CUtensorMap tm_y_rows{};
        if (y_rows != nullptr)
            tm_y_rows = make_tma_2d(y_rows, H, NROWS, 64, SBM, H, kSwizzle);

        std::vector<int64_t>               ptrs(sym_buffer_ptrs, sym_buffer_ptrs + NRANKS);
        megamok::layout::SymBuffer<NRANKS> sym(ptrs, rank_idx);

        const uint32_t smem = smem_bytes();
        // The shared-memory attribute once per device
        static int  attribute_device = -1;
        int         device           = 0;
        cudaError_t e                = cudaGetDevice(&device);
        if (e != cudaSuccess)
            return e;
        if (device != attribute_device)
        {
            e = cudaFuncSetAttribute((const void*)kernel_ptr, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
            if (e != cudaSuccess)
                return e;
            attribute_device = device;
        }

        cudaLaunchConfig_t cfg = {};
        cfg.gridDim            = dim3(NSMS, 1, 1);
        cfg.blockDim           = dim3(kNumThreads, 1, 1);
        cfg.dynamicSmemBytes   = smem;
        cfg.stream             = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id             = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim = {2, 1, 1};
        cfg.attrs              = attr;
        cfg.numAttrs           = 1;

#if MEGAMOK_STAGED_FORWARD
        // The original profiler allocates tracks for one fixed grid only.
        if (dbg != nullptr)
            return cudaErrorNotSupported;

        using Phase = sched::ForwardLaunchPhase;
        const auto run = [&](Phase phase, uint32_t pass, uint32_t ctas) {
            cfg.gridDim.x = ctas;
            return cudaLaunchKernelEx(&cfg, kernel_ptr, y, num_tokens, dbg, peer_rank, peer_token_idx, tokens_per_expert, num_rows, row_weights, l1_arrival, l2_arrival, x_routed, uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, dedup_meta, l2_done, y_rows, deferred_combine, allow_multi_pass, pass_done, num_shared_rows, split_weights, expert_maps, sym, tm_l1_acts, tm_l1_weights, tm_l1_output, tm_l2_acts, tm_l2_weights, tm_gate, tm_up, tm_y_rows, tm_x_local, tm_shared_w1, tm_shared_w2, tm_shared_hidden_out, tm_shared_hidden_in, phase, pass);
        };

        constexpr uint32_t gate_ctas = MEGAMOK_USE_ELASTIC_SM ? 1 : NSMS;
        constexpr uint32_t gate_threads = (NRANKS + 31) / 32 * 32;
        const bool pre_reduce = y_rows != nullptr && !deferred_combine;
        forward_rank_gate<NRANKS, gate_ctas, E, NMaxTok, TOPK, 1>
            <<<gate_ctas, gate_threads, 0, stream>>>(sym, num_rows, NROWS, pre_reduce);
        if ((e = cudaGetLastError()) != cudaSuccess)
            return e;

        // All EP ranks stay asynchronous, including during CUDA graph capture.
        // The padded row table is on-device. Every adjacent pair of nonempty
        // greedy passes contains more than NROWS rows in total.
        constexpr uint64_t max_rows = uint64_t(NMaxTok) * NRANKS * TOPK + uint64_t(LE) * 255;
        constexpr uint64_t pass_bound = max_rows <= NROWS ? 1 : 2 * (max_rows / NROWS) + 1;
        const uint32_t passes = allow_multi_pass ? static_cast<uint32_t>(std::min<uint64_t>(LE, pass_bound)) : 1;
        for (uint32_t pass = 0; pass < passes; ++pass)
        {
            if ((e = run(Phase::Dispatch, pass, NSMS)) != cudaSuccess)
                return e;
#if MEGAMOK_USE_SCHEDULER_WARP == 2
            // One two-CTA launch ID per possible output M block, plus the shared
            // expert in pass zero. Device-side counts identify the valid IDs.
            constexpr uint32_t routed_blocks = (std::min<uint64_t>(max_rows, NROWS) + BM - 1) / BM;
            const uint32_t shared_blocks = pass == 0 ? (num_shared_rows + BM - 1) / BM : 0;
            if ((e = run(Phase::Compute, pass, 2 * (routed_blocks + shared_blocks))) != cudaSuccess)
                return e;
#else
            if ((e = run(Phase::ComputeL1, pass, NSMS)) != cudaSuccess ||
                (e = run(Phase::ComputeL2, pass, NSMS)) != cudaSuccess)
                return e;
#endif
        }
        if (y_rows != nullptr && (e = run(Phase::Push, 0, NSMS)) != cudaSuccess)
            return e;
        forward_rank_gate<NRANKS, gate_ctas, E, NMaxTok, TOPK, 2>
            <<<gate_ctas, gate_threads, 0, stream>>>(sym, num_rows, NROWS, false);
        if ((e = cudaGetLastError()) != cudaSuccess)
            return e;
        return run(Phase::Reduce, 0, NSMS);
#else
        return cudaLaunchKernelEx(&cfg, kernel_ptr, y, num_tokens, dbg, peer_rank, peer_token_idx, tokens_per_expert, num_rows, row_weights, l1_arrival, l2_arrival, x_routed, uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, dedup_meta, l2_done, y_rows, deferred_combine, allow_multi_pass, pass_done, num_shared_rows, split_weights, expert_maps, sym, tm_l1_acts, tm_l1_weights, tm_l1_output, tm_l2_acts, tm_l2_weights, tm_gate, tm_up, tm_y_rows, tm_x_local, tm_shared_w1, tm_shared_w2, tm_shared_hidden_out, tm_shared_hidden_in);
#endif
    }
};

}   // namespace launch
}   // namespace megamok

#endif   // MEGAMOK_JIT_KERNELS_MOE_FORWARD_CUH_
