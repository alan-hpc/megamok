// One JIT-built specialization of the warp-specialized forward (row table, row-table-layout pools).
//
// megamok/jit/moe.py passes the shape as -D macros (MEGAMOK_*, see MoEShape.compile_definitions).
#include <cstdint>
#include <cuda_runtime.h>

#include <megamok/jit_kernels/moe_forward.cuh>

#ifndef MEGAMOK_NUM_MAX_ROWS
#    error "moe_forward.cu must be built through megamok/jit/moe.py"
#endif

#ifndef MEGAMOK_BLOCK_M
#    define MEGAMOK_BLOCK_M 64
#endif
#ifndef MEGAMOK_NUM_STAGES
#    define MEGAMOK_NUM_STAGES 4
#endif
#define MEGAMOK_BLOCK_N 128
#define MEGAMOK_BLOCK_K 64
#define MEGAMOK_STORE_BLOCK_M 32
#define MEGAMOK_NUM_DISPATCH_THREADS 128
#define MEGAMOK_NUM_NON_EPILOGUE_THREADS 128
#ifndef MEGAMOK_NUM_EPILOGUE_THREADS
#    define MEGAMOK_NUM_EPILOGUE_THREADS 128
#endif

namespace mm = megamok::launch;

using Kernel = mm::InstanceV2<
    MEGAMOK_NUM_MAX_TOKENS_PER_RANK,
    MEGAMOK_HIDDEN,
    MEGAMOK_INTERMEDIATE,
    MEGAMOK_NUM_EXPERTS,
    MEGAMOK_TOPK,
    MEGAMOK_EXPERTS_PER_WAVE,
    MEGAMOK_BLOCK_M,
    MEGAMOK_BLOCK_N,
    MEGAMOK_BLOCK_K,
    MEGAMOK_STORE_BLOCK_M,
    MEGAMOK_NUM_MAX_ROWS,
    MEGAMOK_NUM_STAGES,
    MEGAMOK_NUM_DISPATCH_THREADS,
    MEGAMOK_NUM_NON_EPILOGUE_THREADS,
    MEGAMOK_NUM_EPILOGUE_THREADS,
    MEGAMOK_NUM_SMS,
    MEGAMOK_NUM_RANKS,
    MEGAMOK_FAST_MATH,
    MEGAMOK_ACTIVATION_CLAMP>;

static_assert(MEGAMOK_NUM_EXPERTS % MEGAMOK_NUM_RANKS == 0, "experts must divide EP ranks");

extern "C" int moe_forward_smem_bytes()
{
    return static_cast<int>(Kernel::smem_bytes());
}

extern "C" int moe_forward_block_m()
{
    return static_cast<int>(MEGAMOK_BLOCK_M);
}

// out[5] = total, x, topk_idx, topk_w, combine.
extern "C" void moe_forward_layout(int64_t* out)
{
    const auto o = Kernel::compute_layout();
    out[0]       = o.total_bytes;
    out[1]       = o.x_off;
    out[2]       = o.topk_idx_off;
    out[3]       = o.topk_w_off;
    out[4]       = o.combine_off;
}

extern "C" int moe_forward_launch(void* y, const int64_t* sym_ptrs, int rank_idx, const int* peer_rank, const int* peer_token_idx, const int* tokens_per_expert, const int* num_rows, float* row_weights, uint32_t* l1_arrival, uint64_t* l2_arrival, void* x_routed, void* hidden, void* gate, void* up, void* w1, void* w2, const int* uniq_peer_rank, const int* uniq_peer_token, const int* uniq_rows, const int* comb_meta, const int* pad_rows, const int* dedup_meta, uint32_t* l2_done, void* y_rows, int deferred_combine, int allow_multi_pass, uint32_t* pass_done, int num_tokens, int num_shared_rows, void* shared_w1, void* shared_w2, void* shared_hidden, const int64_t* w1_ptrs, const int64_t* w2_ptrs, void* stream, void* dbg)
{
    if (num_tokens < 0 || num_tokens > static_cast<int>(MEGAMOK_NUM_MAX_TOKENS_PER_RANK))
    {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(Kernel::launch(y, sym_ptrs, rank_idx, peer_rank, peer_token_idx, tokens_per_expert, num_rows, row_weights, l1_arrival, l2_arrival, x_routed, hidden, gate, up, w1, w2, uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, dedup_meta, l2_done, y_rows, static_cast<uint32_t>(deferred_combine != 0), static_cast<uint32_t>(allow_multi_pass != 0), pass_done, static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(num_shared_rows), shared_w1, shared_w2, shared_hidden, w1_ptrs, w2_ptrs, static_cast<cudaStream_t>(stream), dbg));
}
