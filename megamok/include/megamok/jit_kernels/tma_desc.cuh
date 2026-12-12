/*************************************************************************
 * TMA descriptors of the warp-specialized launchers (BF16 operands).
 *************************************************************************/
#ifndef MEGAMOK_JIT_KERNELS_TMA_DESC_CUH_
#define MEGAMOK_JIT_KERNELS_TMA_DESC_CUH_

#include <cuda.h>
#include <cuda_bf16.h>

namespace megamok {
namespace launch {

// 2D TMA descriptor (bf16). With a non-zero swizzle the smem inner box must be
// swizzle_bytes/elem (one swizzle atom); this override matches the kernel's
// make_umma_desc expectation. Runtime args, so not templated.
inline CUtensorMap make_tma_2d(void* ptr, int gin, int gout, int sin, int sout, int gstride, int sw)
{
    if (sw != 0)
        sin = sw / static_cast<int>(sizeof(nv_bfloat16));
    CUtensorMap        tm;
    const cuuint64_t   gd[2] = {(cuuint64_t)gin, (cuuint64_t)gout};
    const cuuint32_t   sd[2] = {(cuuint32_t)sin, (cuuint32_t)sout};
    const cuuint64_t   gs[1] = {(cuuint64_t)(gstride * (int)sizeof(nv_bfloat16))};
    const cuuint32_t   es[2] = {1, 1};
    CUtensorMapSwizzle s     = sw == 128  ? CU_TENSOR_MAP_SWIZZLE_128B
                               : sw == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                               : sw == 32 ? CU_TENSOR_MAP_SWIZZLE_32B
                                          : CU_TENSOR_MAP_SWIZZLE_NONE;
    cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gd, gs, sd, es, CU_TENSOR_MAP_INTERLEAVE_NONE, s, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return tm;
}

// 5D TMA descriptor for the L1 weights: delivers the kernel's gran-8 gate/up interleave straight
// from CONTIGUOUS HBM weights [LE, 2I, H] (rows are [gate(I); up(I)] per expert). The row axis is
// decomposed (group=I/8, gu=2, w8=8); dims inner->outer are [H, w8, gu, group, expert], with the
// gu dim strided by I*H (jump gate->up) and expert by 2I*H. Box loads [BK, 8, 2, n_groups_box, 1].
// Bit-identical to a host-side gran-8 interleave + 2D TMA (sw=128), so the kernel epilogue is unchanged
// while the HBM weights stay contiguous (no host permute).
inline CUtensorMap make_tma_5d_glu(void* ptr, int H, int I, int LE, int BK, int n_groups_box, int sw)
{
    int              sin = (sw != 0) ? sw / static_cast<int>(sizeof(nv_bfloat16)) : BK;
    CUtensorMap      tm{};
    const cuuint64_t gd[5] = {(cuuint64_t)H, 8, 2, (cuuint64_t)(I / 8), (cuuint64_t)LE};
    const cuuint64_t gs[4] = {
        (cuuint64_t)((size_t)H * sizeof(nv_bfloat16)),            // w8: +1 row
        (cuuint64_t)((size_t)I * H * sizeof(nv_bfloat16)),        // gu: +I rows (gate->up)
        (cuuint64_t)((size_t)8 * H * sizeof(nv_bfloat16)),        // group: +8 rows
        (cuuint64_t)((size_t)2 * I * H * sizeof(nv_bfloat16))};   // expert: +2I rows
    const cuuint32_t   sd[5] = {(cuuint32_t)sin, 8, 2, (cuuint32_t)n_groups_box, 1};
    const cuuint32_t   es[5] = {1, 1, 1, 1, 1};
    CUtensorMapSwizzle s     = sw == 128  ? CU_TENSOR_MAP_SWIZZLE_128B
                               : sw == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                               : sw == 32 ? CU_TENSOR_MAP_SWIZZLE_32B
                                          : CU_TENSOR_MAP_SWIZZLE_NONE;
    cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 5, ptr, gd, gs, sd, es, CU_TENSOR_MAP_INTERLEAVE_NONE, s, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    return tm;
}

}   // namespace launch
}   // namespace megamok

#endif   // MEGAMOK_JIT_KERNELS_TMA_DESC_CUH_
