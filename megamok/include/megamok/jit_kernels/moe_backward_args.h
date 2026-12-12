// Launch arguments of the warp-specialized backward, shared by the binding (host compiler) and the launcher.
#ifndef MEGAMOK_JIT_KERNELS_MOE_BACKWARD_ARGS_H_
#define MEGAMOK_JIT_KERNELS_MOE_BACKWARD_ARGS_H_

#include <cstdint>

namespace megamok {
namespace launch {

struct BwdArgs
{
    void*       d_x;
    uint32_t    num_tokens;
    void*       dbg;
    const int * peer_rank, *peer_token_idx, *tokens_per_expert, *num_rows;
    const int * uniq_peer_rank, *uniq_peer_token, *uniq_rows, *comb_meta, *pad_rows, *dedup_meta;
    float*      row_weights;
    const void *gate, *up;
    void*       x_routed;   // a replayed pass rewrites row_weights / x / gate / up
    void*       dy;
    void *      dg, *du, *hp;
    float*      ds_parts;
    void*       dx;
    float *     d_w1, *d_w2;
    uint32_t *  dy_arrival, *b1_done, *b2_done;
    uint32_t    deferred_combine;   // 1: the dispatch warps push the routed rows' dx (see the kernel)
    // Passes (more routed rows than the pool): replay counters and the per-pass done counts
    uint32_t  allow_multi_pass;
    uint32_t *x_arrival, *r_done, *pass_done;
    uint32_t  pull_x;   // 1: x_routed is scratch (the forward did not keep it): the kernel pulls every row's token
    void *    w1, *w2;
    // Shared expert in the kernel (num_shared_rows 0 = none)
    uint32_t    num_shared_rows;
    const void *gate_shared, *up_shared, *x_local;
    float *     d_shared_w1, *d_shared_w2;
    void *      shared_w1, *shared_w2;
    // Experts in separate allocations (w1_ptrs == nullptr: contiguous w1 / w2): host arrays of per-expert
    // weight addresses, and device arrays of per-expert FP32 gradient buffers (or nullptr: d_w1 / d_w2)
    const int64_t *w1_ptrs, *w2_ptrs;
    float* const*  d_w1_ptrs;
    float* const*  d_w2_ptrs;
};

}   // namespace launch
}   // namespace megamok

#endif   // MEGAMOK_JIT_KERNELS_MOE_BACKWARD_ARGS_H_
