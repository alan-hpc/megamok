/*************************************************************************
 * Host launcher of the warp-specialized backward.
 *
 * Symmetric buffer: barrier header, dO, top-k ids, d_router_weights (written by the expert ranks),
 * combine slots, and the forward's tokens and router weights (pulled again by replayed passes). Everything
 * else is an ordinary tensor in the row-table layout.
 *************************************************************************/
#ifndef MEGAMOK_JIT_KERNELS_MOE_BACKWARD_CUH_
#define MEGAMOK_JIT_KERNELS_MOE_BACKWARD_CUH_

#include <cstdint>
#include <cstring>
#include <map>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

#include <megamok/impls/sm100_bf16_moe_backward.cuh>

#include "moe_backward_args.h"
#include "tma_desc.cuh"

namespace megamok {
namespace launch {

struct BwdOffsets
{
    int64_t total_bytes = 0, grad_out_off = 0, topk_idx_off = 0, d_router_off = 0, combine_off = 0, x_off = 0,
            topk_w_off = 0;
};

template<uint32_t NMaxTok, uint32_t H, uint32_t I, uint32_t E, uint32_t TOPK, uint32_t EPW, uint32_t BM, uint32_t NROWS, uint32_t STAGES, uint32_t DTH, uint32_t NETH, uint32_t ETH, uint32_t NSMS, uint32_t NRANKS, float CLAMP_VALUE = 1.0e30f>
struct BwdInstance
{
    static constexpr uint32_t LE         = E / NRANKS;
    static constexpr uint32_t kThreads   = DTH + NETH + ETH;
    static constexpr uint32_t kDispWarps = DTH / 32, kEpiWarps = ETH / 32, kEpiWG = kEpiWarps / 4;
    static constexpr uint32_t kSymHeaderBytes = 1024;
    static_assert(NROWS % BM == 0, "row capacity must be a multiple of BLOCK_M");

    static constexpr auto kernel_ptr = &megamok::sm100_bf16_moe_backward_impl<
        NMaxTok,
        H,
        I,
        E,
        TOPK,
        EPW,
        BM,
        NROWS,
        STAGES,
        DTH,
        NETH,
        ETH,
        NSMS,
        NRANKS,
        CLAMP_VALUE>;

    static constexpr uint32_t alignup(uint32_t x, uint32_t a)
    {
        return (x + a - 1) / a * a;
    }

    static constexpr uint32_t smem_bytes()
    {
        const uint32_t SEND       = alignup(H * 2u * kDispWarps * 2u, 1024u);
        const uint32_t CD         = alignup(kEpiWG * 32u * 128u * 2u, 1024u);
        const uint32_t GU         = kEpiWG * 1u * (2u * 16u * 128u * 2u);   // DgradDown gate / up: 1 slot per warpgroup beyond CD
        const uint32_t stage      = 128u * 64u * 2u + (BM / 2u) * 64u * 2u;
        const uint32_t n_barriers = kDispWarps * 2u + STAGES * 2u + 2u * 2u + kEpiWarps * 2u + kEpiWG * 2u;
        return SEND + CD + GU + STAGES * stage + n_barriers * 8u + 64u;
    }

    static BwdOffsets compute_layout()
    {
        using namespace megamok::layout;
        const auto token    = Data(H * sizeof(nv_bfloat16));
        const auto topk_idx = Data(TOPK * sizeof(int64_t), false);
        const auto topk_f   = Data(TOPK * sizeof(float), false);
        void*      base     = reinterpret_cast<void*>(static_cast<uintptr_t>(kSymHeaderBytes));
        const auto grad_out = Buffer(token, 1, NMaxTok, base);
        const auto ids      = Buffer(topk_idx, 1, NMaxTok, grad_out.get_end_ptr());
        const auto d_router = Buffer(topk_f, 1, NMaxTok, ids.get_end_ptr());
        const auto combine  = Buffer(token, TOPK + 1, NMaxTok, d_router.get_end_ptr());   // + the shared expert's slot
        const auto x        = Buffer(token, 1, NMaxTok, combine.get_end_ptr());
        const auto topk_w   = Buffer(topk_f, 1, NMaxTok, x.get_end_ptr());
        BwdOffsets o;
        o.total_bytes  = reinterpret_cast<int64_t>(topk_w.get_end_ptr());
        o.x_off        = reinterpret_cast<int64_t>(x.base);
        o.topk_w_off   = reinterpret_cast<int64_t>(topk_w.base);
        o.grad_out_off = reinterpret_cast<int64_t>(grad_out.base);
        o.topk_idx_off = reinterpret_cast<int64_t>(ids.base);
        o.d_router_off = reinterpret_cast<int64_t>(d_router.base);
        o.combine_off  = reinterpret_cast<int64_t>(combine.base);
        return o;
    }

    using Args = BwdArgs;

    static cudaError_t launch(const Args& a, const int64_t* sym_buffer_ptrs, int rank_idx, cudaStream_t stream)
    {
        constexpr uint32_t SW = 128;
        // With the shared expert, the row pools (dg / du / h' / dx) have NROWS routed + NMaxTok shared rows
        const uint32_t ROWS        = NROWS + (a.num_shared_rows > 0 ? NMaxTok : 0u);
        auto           tm_w2_mn    = make_tma_2d(a.w2, I, LE * H, 64, 64, I, SW);
        auto           tm_w1_mn    = make_tma_2d(a.w1, H, LE * 2 * I, 64, 64, H, SW);
        auto           tm_dy_k     = make_tma_2d(a.dy, H, NROWS, 64, BM / 2, H, SW);
        auto           tm_dg_k     = make_tma_2d(a.dg, I, ROWS, 64, BM / 2, I, SW);
        auto           tm_du_k     = make_tma_2d(a.du, I, ROWS, 64, BM / 2, I, SW);
        auto           tm_dy_mn    = make_tma_2d(a.dy, H, NROWS, 64, 64, H, SW);
        auto           tm_hp_mn    = make_tma_2d(a.hp, I, ROWS, 64, 64, I, SW);
        auto           tm_dg_mn    = make_tma_2d(a.dg, I, ROWS, 64, 64, I, SW);
        auto           tm_du_mn    = make_tma_2d(a.du, I, ROWS, 64, 64, I, SW);
        auto           tm_x_mn     = make_tma_2d(const_cast<void*>(a.x_routed), H, NROWS, 64, 64, H, SW);
        auto           tm_dx_store = make_tma_2d(a.dx, H, ROWS, 64, 32, H, SW);
        // L1Replay: x rows K-major (N side), W1 K-major (M side), stores into the routed gate / up pool rows
        auto tm_x_k        = make_tma_2d(a.x_routed, H, NROWS, 64, BM / 2, H, SW);
        auto tm_w1_k       = make_tma_2d(a.w1, H, LE * 2 * I, 64, 128, H, SW);
        auto tm_gate_store = make_tma_2d(const_cast<void*>(a.gate), I, NROWS, 64, 32, I, SW);
        auto tm_up_store   = make_tma_2d(const_cast<void*>(a.up), I, NROWS, 64, 32, I, SW);
        // DgradDown: gate / up [16 rows, 128 i] chunks, unswizzled
        auto tm_gate_load = make_tma_2d(const_cast<void*>(a.gate), I, NROWS, 128, 16, I, 0);
        auto tm_up_load   = make_tma_2d(const_cast<void*>(a.up), I, NROWS, 128, 16, I, 0);
        // Per-expert weight descriptors, built once per address list (see the forward launcher)
        megamok::ExpertTmaDescriptorsBwd<LE> expert_maps{};
        const uint32_t                       split_weights = a.w1_ptrs != nullptr ? 1u : 0u;
        if (split_weights)
        {
            static std::map<std::vector<int64_t>, megamok::ExpertTmaDescriptorsBwd<LE>> cache;
            std::vector<int64_t>                                                        key(a.w1_ptrs, a.w1_ptrs + LE);
            key.insert(key.end(), a.w2_ptrs, a.w2_ptrs + LE);
            auto it = cache.find(key);
            if (it == cache.end())
            {
                megamok::ExpertTmaDescriptorsBwd<LE> maps{};
                for (uint32_t e = 0; e < LE; ++e)
                {
                    auto m2 = make_tma_2d(reinterpret_cast<void*>(a.w2_ptrs[e]), I, H, 64, 64, I, SW);
                    auto m1 = make_tma_2d(reinterpret_cast<void*>(a.w1_ptrs[e]), H, 2 * I, 64, 64, H, SW);
                    auto k1 = make_tma_2d(reinterpret_cast<void*>(a.w1_ptrs[e]), H, 2 * I, 64, 128, H, SW);
                    std::memcpy(&maps.w2_mn[e], &m2, sizeof(m2));
                    std::memcpy(&maps.w1_mn[e], &m1, sizeof(m1));
                    std::memcpy(&maps.w1_k[e], &k1, sizeof(k1));
                }
                it = cache.emplace(std::move(key), maps).first;
            }
            expert_maps = it->second;
        }
        CUtensorMap tm_do_k{}, tm_do_mn{}, tm_x_local_mn{}, tm_sw1_mn{}, tm_sw2_mn{}, tm_gate_shared_load{}, tm_up_shared_load{};
        if (a.num_shared_rows > 0)
        {
            auto* grad_out      = reinterpret_cast<uint8_t*>(sym_buffer_ptrs[rank_idx]) + compute_layout().grad_out_off;
            tm_do_k             = make_tma_2d(grad_out, H, NMaxTok, 64, BM / 2, H, SW);
            tm_do_mn            = make_tma_2d(grad_out, H, NMaxTok, 64, 64, H, SW);
            tm_x_local_mn       = make_tma_2d(const_cast<void*>(a.x_local), H, a.num_shared_rows, 64, 64, H, SW);
            tm_sw1_mn           = make_tma_2d(a.shared_w1, H, 2 * I, 64, 64, H, SW);
            tm_sw2_mn           = make_tma_2d(a.shared_w2, I, H, 64, 64, I, SW);
            tm_gate_shared_load = make_tma_2d(const_cast<void*>(a.gate_shared), I, a.num_shared_rows, 128, 16, I, 0);
            tm_up_shared_load   = make_tma_2d(const_cast<void*>(a.up_shared), I, a.num_shared_rows, 128, 16, I, 0);
        }

        std::vector<int64_t>               ptrs(sym_buffer_ptrs, sym_buffer_ptrs + NRANKS);
        megamok::layout::SymBuffer<NRANKS> sym(ptrs, rank_idx);

        const uint32_t smem             = smem_bytes();
        static int     attribute_device = -1;   // the shared-memory attribute once per device
        int            device           = 0;
        cudaError_t    e                = cudaGetDevice(&device);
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
        cfg.blockDim           = dim3(kThreads, 1, 1);
        cfg.dynamicSmemBytes   = smem;
        cfg.stream             = stream;
        cudaLaunchAttribute attr[1];
        attr[0].id             = cudaLaunchAttributeClusterDimension;
        attr[0].val.clusterDim = {2, 1, 1};
        cfg.attrs              = attr;
        cfg.numAttrs           = 1;
        return cudaLaunchKernelEx(&cfg, kernel_ptr, a.d_x, a.num_tokens, a.dbg, a.peer_rank, a.peer_token_idx, a.tokens_per_expert, a.num_rows, a.uniq_peer_rank, a.uniq_peer_token, a.uniq_rows, a.comb_meta, a.pad_rows, a.dedup_meta, a.row_weights, reinterpret_cast<const nv_bfloat16*>(a.gate), reinterpret_cast<const nv_bfloat16*>(a.up), a.dy, reinterpret_cast<nv_bfloat16*>(a.dg), reinterpret_cast<nv_bfloat16*>(a.du), reinterpret_cast<nv_bfloat16*>(a.hp), a.ds_parts, a.dx, a.x_routed, a.d_w1, a.d_w2, a.dy_arrival, a.b1_done, a.b2_done, a.x_arrival, a.r_done, a.allow_multi_pass, a.pass_done, a.pull_x, a.deferred_combine, a.num_shared_rows, reinterpret_cast<const nv_bfloat16*>(a.gate_shared), reinterpret_cast<const nv_bfloat16*>(a.up_shared), a.d_shared_w1, a.d_shared_w2, split_weights, expert_maps, a.d_w1_ptrs, a.d_w2_ptrs, sym, tm_w2_mn, tm_w1_mn, tm_dy_k, tm_dg_k, tm_du_k, tm_dy_mn, tm_hp_mn, tm_dg_mn, tm_du_mn, tm_x_mn, tm_dx_store, tm_do_k, tm_do_mn, tm_x_local_mn, tm_sw1_mn, tm_sw2_mn, tm_x_k, tm_w1_k, tm_gate_store, tm_up_store, tm_gate_load, tm_up_load, tm_gate_shared_load, tm_up_shared_load);
    }
};

}   // namespace launch
}   // namespace megamok

#endif   // MEGAMOK_JIT_KERNELS_MOE_BACKWARD_CUH_
