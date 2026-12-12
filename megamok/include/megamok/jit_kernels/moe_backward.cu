// One JIT-built specialization of the warp-specialized backward (megamok/jit/moe.py passes the shape as -D macros).
#include <cstdint>
#include <cuda_runtime.h>

#include <megamok/jit_kernels/moe_backward.cuh>

#ifndef MEGAMOK_NUM_MAX_ROWS
#    error "moe_backward.cu must be built through megamok/jit/moe.py"
#endif
#ifndef MEGAMOK_BLOCK_M
#    define MEGAMOK_BLOCK_M 256
#endif
#ifndef MEGAMOK_NUM_STAGES
#    define MEGAMOK_NUM_STAGES 4
#endif
// The backward's shared memory fits one stage more than the forward's
#ifndef MEGAMOK_NUM_BWD_STAGES
#    define MEGAMOK_NUM_BWD_STAGES (MEGAMOK_NUM_STAGES + 1)
#endif
#ifndef MEGAMOK_NUM_EPILOGUE_THREADS
#    define MEGAMOK_NUM_EPILOGUE_THREADS 256
#endif

namespace mm = megamok::launch;
using Kernel = mm::BwdInstance<
    MEGAMOK_NUM_MAX_TOKENS_PER_RANK,
    MEGAMOK_HIDDEN,
    MEGAMOK_INTERMEDIATE,
    MEGAMOK_NUM_EXPERTS,
    MEGAMOK_TOPK,
    MEGAMOK_EXPERTS_PER_WAVE,
    MEGAMOK_BLOCK_M,
    MEGAMOK_NUM_MAX_ROWS,
    MEGAMOK_NUM_BWD_STAGES,
    128,
    128,
    MEGAMOK_NUM_EPILOGUE_THREADS,
    MEGAMOK_NUM_SMS,
    MEGAMOK_NUM_RANKS,
    MEGAMOK_ACTIVATION_CLAMP>;

extern "C" int moe_backward_smem_bytes()
{
    return static_cast<int>(Kernel::smem_bytes());
}

// out[7] = total, dO, topk_idx, d_router_weights, combine, x, topk weights
extern "C" void moe_backward_layout(int64_t* out)
{
    const auto o = Kernel::compute_layout();
    out[0] = o.total_bytes, out[1] = o.grad_out_off, out[2] = o.topk_idx_off, out[3] = o.d_router_off, out[4] = o.combine_off;
    out[5] = o.x_off, out[6] = o.topk_w_off;
}

extern "C" int moe_backward_launch(const void* args, const int64_t* sym_ptrs, int rank_idx, void* stream)
{
    return static_cast<int>(Kernel::launch(*reinterpret_cast<const Kernel::Args*>(args), sym_ptrs, rank_idx, static_cast<cudaStream_t>(stream)));
}
