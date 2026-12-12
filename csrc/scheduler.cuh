// Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
#pragma once

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

#include <ATen/ops/empty.h>
#include <ATen/ops/full.h>
#include <ATen/ops/zeros.h>

#include <algorithm>
#include <cooperative_groups.h>
#include <limits>
#include <vector>

namespace scheduler {

static constexpr int WARP_THREADS = 32;

struct config
{
    static constexpr int EXPERT_PADDING = 256;   // row alignment for contiguous grouped GEMM
    static constexpr int NUM_THREADS    = 1024;
    static constexpr int NUM_WARPS      = NUM_THREADS / WARP_THREADS;
};

struct globals
{
    const int* topk;                         // (world_size, num_local_tokens, topk)
    int*       schedule_peer_rank;           // (schedule_capacity,) must be initialized to -1
    int*       schedule_peer_token_idx;      // (schedule_capacity,) original_token_idx * topk + k
    int*       num_tokens;                   // (1,) total padded token count, must be zero-initialized
    int*       tokens_per_expert;            // (num_local_experts,) padded per-expert token counts
    int*       tokens_per_expert_and_peer;   // (num_local_experts * world_size,) zero-initialized
    int        world_size, num_local_tokens, topk_size, num_local_experts, schedule_capacity;
    int        rank;   // this (destination) rank
};

// Stage 1: Count the number of tokens routed from each peer rank to each local expert
static __global__ __launch_bounds__(config::NUM_THREADS, 1) void count_kernel(const __grid_constant__ globals G)
{
    const int world_size        = G.world_size;
    const int num_local_tokens  = G.num_local_tokens;
    const int topk              = G.topk_size;
    const int rank_stride       = num_local_tokens * topk;
    const int num_global_tokens = world_size * rank_stride;
    const int num_local_experts = G.num_local_experts;
    const int first_expert      = G.rank * num_local_experts;
    const int last_expert       = first_expert + num_local_experts;

    extern __shared__ int tokens_per_expert_and_peer[];   // (num_local_experts, world_size)
    for (int i = threadIdx.x; i < G.num_local_experts * G.world_size; i += blockDim.x)
        tokens_per_expert_and_peer[i] = 0;
    __syncthreads();

    const int grid_stride = gridDim.x * blockDim.x;
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < num_global_tokens; idx += grid_stride)
    {
        const int peer_rank      = idx / rank_stride;
        const int peer_token_idx = idx - peer_rank * rank_stride;
        const int expert_idx     = G.topk[peer_rank * rank_stride + peer_token_idx];
        if (expert_idx >= first_expert && expert_idx < last_expert)
            atomicAdd(&tokens_per_expert_and_peer[(expert_idx - first_expert) * world_size + peer_rank], 1);
    }
    __syncthreads();

    for (int i = threadIdx.x; i < G.num_local_experts * G.world_size; i += blockDim.x)
        if (tokens_per_expert_and_peer[i] != 0)
            atomicAdd(&G.tokens_per_expert_and_peer[i], tokens_per_expert_and_peer[i]);
}

// Stage 2: Pad each expert's total token count by EXPERT_PADDING and accumulate the total count
static __global__ __launch_bounds__(config::NUM_THREADS, 1) void pad_kernel(const __grid_constant__ globals G)
{
    const int local_expert = blockIdx.x;
    const int world_size   = G.world_size;
    int       num_tokens   = 0;
    for (int peer_rank = 0; peer_rank < world_size; ++peer_rank)
        num_tokens += G.tokens_per_expert_and_peer[local_expert * world_size + peer_rank];
    const int padded_num_tokens       = (num_tokens + config::EXPERT_PADDING - 1) / config::EXPERT_PADDING * config::EXPERT_PADDING;
    G.tokens_per_expert[local_expert] = padded_num_tokens;
    atomicAdd(&G.num_tokens[0], padded_num_tokens);
}

// Stage 3: Schedule each token into its expert's 256-padded segment
static __global__ __launch_bounds__(config::NUM_THREADS, 1) void schedule_kernel(const __grid_constant__ globals G)
{
    const int world_size        = G.world_size;
    const int num_local_tokens  = G.num_local_tokens;
    const int topk              = G.topk_size;
    const int rank_stride       = num_local_tokens * topk;
    const int num_local_experts = G.num_local_experts;
    const int first_expert      = G.rank * num_local_experts;
    const int lane = threadIdx.x % WARP_THREADS, warp = threadIdx.x / WARP_THREADS;

    if (G.num_tokens[0] > G.schedule_capacity)
        asm volatile("{trap;}");

    extern __shared__ int tokens_per_peer_rank[];   // (world_size,) this expert's per-peer-rank counts
    __shared__ int        cumulative_tokens_from_peer_rank[config::NUM_WARPS];

    for (int idx = blockIdx.x; idx < num_local_experts * world_size; idx += gridDim.x)
    {
        const int local_expert = idx / world_size;
        const int peer_rank    = idx % world_size;

        // Base row of this expert's padded segment
        int expert_base = 0;
        for (int expert_idx = 0; expert_idx < local_expert; ++expert_idx)
            expert_base += G.tokens_per_expert[expert_idx];

        for (int rank = threadIdx.x; rank < world_size; rank += blockDim.x)
            tokens_per_peer_rank[rank] = G.tokens_per_expert_and_peer[local_expert * world_size + rank];
        __syncthreads();

        // Step 1. Count the number of tokens routed from this peer rank to this expert
        int _tokens_from_peer_rank = 0;
        for (int peer_token_idx = threadIdx.x; peer_token_idx < rank_stride; peer_token_idx += blockDim.x)
        {
            const int expert_idx = G.topk[peer_rank * rank_stride + peer_token_idx];
            _tokens_from_peer_rank += (expert_idx - first_expert == local_expert) ? 1 : 0;
        }
        // Step 2. Cumulative sum within a warp: thread i's `inclusive` will have the sum from thread 0 to thread i
        int inclusive = _tokens_from_peer_rank;
        for (int offset = 1; offset < WARP_THREADS; offset *= 2)
        {
            const int n = __shfl_up_sync(0xffffffff, inclusive, offset);
            if (lane >= offset)
                inclusive += n;
        }
        if (lane == WARP_THREADS - 1)
            cumulative_tokens_from_peer_rank[warp] = inclusive;
        __syncthreads();
        // Step 3: Cumulative sum across warps
        if (warp == 0)
        {
            int warp_total = (lane < config::NUM_WARPS) ? cumulative_tokens_from_peer_rank[lane] : 0;
            for (int offset = 1; offset < WARP_THREADS; offset *= 2)
            {
                const int n = __shfl_up_sync(0xffffffff, warp_total, offset);
                if (lane >= offset)
                    warp_total += n;
            }
            if (lane < config::NUM_WARPS)
                cumulative_tokens_from_peer_rank[lane] = warp_total;
        }
        __syncthreads();
        int j = (warp == 0 ? 0 : cumulative_tokens_from_peer_rank[warp - 1]) + inclusive - _tokens_from_peer_rank;

        for (int peer_token_idx = threadIdx.x; peer_token_idx < rank_stride; peer_token_idx += blockDim.x)
        {
            const int expert_idx = G.topk[peer_rank * rank_stride + peer_token_idx];
            if (expert_idx - first_expert == local_expert)
            {
                int dst_token_idx = expert_base;
                for (int rank = 0; rank < world_size; ++rank)
                {
                    const int num_tokens = tokens_per_peer_rank[rank];
                    dst_token_idx += min(num_tokens, j);
                    dst_token_idx += (rank < peer_rank && num_tokens > j) ? 1 : 0;
                }
                G.schedule_peer_rank[dst_token_idx]      = peer_rank;
                G.schedule_peer_token_idx[dst_token_idx] = peer_token_idx;   // original_token_idx * topk + k
                ++j;
            }
        }
        __syncthreads();   // before the next iteration reuses cumulative_tokens_from_peer_rank
    }
}

// ---------------------------------------------------------------------------------------------
// Chunked replacement for schedule_kernel with an identical result. schedule_kernel gives every
// (local expert, peer) pair its own block that scans the peer's whole top-k table twice; here each
// block ranks one CHUNK of a peer's entries for all local experts at once: per-chunk expert counts,
// a prefix over chunks, then a stable in-chunk rank (warp match + per-expert prefix over warps).
// schedule_kernel ranks the entries of an (expert, peer) pair in its thread-strided visiting order,
// i.e. by (idx % LEGACY_THREADS, idx / LEGACY_THREADS); the chunks walk that same order
// (q -> idx = (q % per) * LEGACY_THREADS + q / per), so every entry lands on the same row.
// Requires rank_stride % LEGACY_THREADS == 0; otherwise the legacy kernel runs.
// ---------------------------------------------------------------------------------------------
namespace fast {

static constexpr int CHUNK          = 4096;
static constexpr int THREADS        = 1024;
static constexpr int LEGACY_THREADS = config::NUM_THREADS;   // schedule_kernel's block size

// Position q of the legacy visiting order -> entry index
static __device__ __forceinline__ int legacy_entry(const int q, const int per)
{
    return (q % per) * LEGACY_THREADS + q / per;
}
static constexpr int WARPS = THREADS / WARP_THREADS;

struct globals
{
    const int* topk;   // (world_size, num_local_tokens * topk)
    int*       schedule_peer_rank;
    int*       schedule_peer_token_idx;
    const int* tokens_per_expert;            // (num_local_experts,) padded
    const int* tokens_per_expert_and_peer;   // (num_local_experts * world_size,)
    int*       chunk_counts;                 // (world_size * num_chunks * num_local_experts,) -> exclusive prefix
    const int* num_tokens;                   // (1,) padded routed rows
    int        rank_stride, num_chunks, num_local_experts, world_size, first_expert, schedule_capacity;
};

static __global__ void chunk_count_kernel(const globals g)
{
    extern __shared__ int counts[];   // (num_local_experts,)
    const int             peer = blockIdx.y, chunk = blockIdx.x;
    for (int e = threadIdx.x; e < g.num_local_experts; e += blockDim.x)
        counts[e] = 0;
    __syncthreads();
    const int  begin = chunk * CHUNK, end = min(begin + CHUNK, g.rank_stride);
    const int* topk = g.topk + static_cast<size_t>(peer) * g.rank_stride;
    const int  per  = g.rank_stride / LEGACY_THREADS;
    for (int q = begin + threadIdx.x; q < end; q += blockDim.x)
    {
        const int e = topk[legacy_entry(q, per)] - g.first_expert;
        if (e >= 0 && e < g.num_local_experts)
            atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < g.num_local_experts; e += blockDim.x)
        g.chunk_counts[(peer * g.num_chunks + chunk) * g.num_local_experts + e] = counts[e];
}

static __global__ void chunk_scan_kernel(const globals g)
{
    const int peer = blockIdx.x;
    for (int e = threadIdx.x; e < g.num_local_experts; e += blockDim.x)
    {
        int running = 0;
        for (int chunk = 0; chunk < g.num_chunks; ++chunk)
        {
            int&      v     = g.chunk_counts[(peer * g.num_chunks + chunk) * g.num_local_experts + e];
            const int count = v;
            v               = running;
            running += count;
        }
    }
}

static __global__ void place_kernel(const globals g)
{
    extern __shared__ int smem[];
    const int             Le = g.num_local_experts, W = g.world_size;
    int*                  warp_count  = smem;                      // (WARPS, Le)
    int*                  carry       = warp_count + WARPS * Le;   // (Le,)
    int*                  expert_base = carry + Le;                // (Le,)
    int*                  per_peer    = expert_base + Le;          // (Le, W)
    const int             peer = blockIdx.y, chunk = blockIdx.x;
    const int             lane = threadIdx.x % WARP_THREADS, warp = threadIdx.x / WARP_THREADS;
    if (*g.num_tokens > g.schedule_capacity)
        asm volatile("{trap;}");   // routed rows overflow the schedule
    for (int i = threadIdx.x; i < Le * W; i += blockDim.x)
        per_peer[i] = g.tokens_per_expert_and_peer[i];
    for (int e = threadIdx.x; e < Le; e += blockDim.x)
        carry[e] = 0;
    if (threadIdx.x == 0)
    {
        int base = 0;
        for (int e = 0; e < Le; ++e)
        {
            expert_base[e] = base;
            base += g.tokens_per_expert[e];
        }
    }
    const int*     topk        = g.topk + static_cast<size_t>(peer) * g.rank_stride;
    const int*     chunk_base  = g.chunk_counts + (peer * g.num_chunks + chunk) * Le;
    const unsigned lanemask_lt = (1u << lane) - 1u;
    const int      per         = g.rank_stride / LEGACY_THREADS;
    for (int iter = 0; iter < CHUNK / THREADS; ++iter)
    {
        for (int i = threadIdx.x; i < WARPS * Le; i += blockDim.x)
            warp_count[i] = 0;
        __syncthreads();
        const int  q     = chunk * CHUNK + iter * THREADS + threadIdx.x;
        const int  idx   = q < g.rank_stride ? legacy_entry(q, per) : 0;
        int        e     = q < g.rank_stride ? topk[idx] - g.first_expert : -1;
        const bool valid = e >= 0 && e < Le;
        if (!valid)
            e = -1;
        const unsigned same         = __match_any_sync(0xffffffffu, e);
        const int      rank_in_warp = __popc(same & lanemask_lt);
        if (valid && rank_in_warp == 0)
            warp_count[warp * Le + e] = __popc(same);
        __syncthreads();
        for (int x = threadIdx.x; x < Le; x += blockDim.x)
        {
            int running = carry[x];
            for (int w = 0; w < WARPS; ++w)
            {
                const int count        = warp_count[w * Le + x];
                warp_count[w * Le + x] = running;
                running += count;
            }
            carry[x] = running;
        }
        __syncthreads();
        if (valid)
        {
            const int j   = chunk_base[e] + warp_count[warp * Le + e] + rank_in_warp;
            int       dst = expert_base[e];
            for (int r = 0; r < W; ++r)
            {
                const int n = per_peer[e * W + r];
                dst += min(n, j);
                dst += (r < peer && n > j) ? 1 : 0;
            }
            g.schedule_peer_rank[dst]      = peer;
            g.schedule_peer_token_idx[dst] = idx;
        }
        __syncthreads();   // warp_count is cleared by the next iteration
    }
}

}   // namespace fast

static __host__ std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> schedule_entrypoint(
    const at::Tensor& topk_all,
    const int         num_local_experts,
    const int         schedule_capacity,
    const int         rank,
    const bool        legacy = false   // the original per-(expert, peer) schedule_kernel, kept for verification
)
{
    const int world_size = static_cast<int>(topk_all.size(0));
    TORCH_CHECK(topk_all.is_cuda() && topk_all.is_contiguous() && topk_all.scalar_type() == at::kInt, "topk_all must be contiguous CUDA int32");

    at::Tensor schedule_peer_rank         = at::empty({schedule_capacity}, topk_all.options().dtype(at::kInt));
    at::Tensor schedule_peer_token_idx    = at::empty({schedule_capacity}, topk_all.options().dtype(at::kInt));
    at::Tensor num_tokens                 = at::zeros({1}, topk_all.options().dtype(at::kInt));
    at::Tensor tokens_per_expert          = at::empty({num_local_experts}, topk_all.options().dtype(at::kInt));
    at::Tensor tokens_per_expert_and_peer = at::zeros({num_local_experts * world_size}, topk_all.options().dtype(at::kInt));
    schedule_peer_rank.fill_(-1);

    globals G{
        .topk                       = topk_all.data_ptr<int>(),
        .schedule_peer_rank         = schedule_peer_rank.data_ptr<int>(),
        .schedule_peer_token_idx    = schedule_peer_token_idx.data_ptr<int>(),
        .num_tokens                 = num_tokens.data_ptr<int>(),
        .tokens_per_expert          = tokens_per_expert.data_ptr<int>(),
        .tokens_per_expert_and_peer = tokens_per_expert_and_peer.data_ptr<int>(),
        .world_size                 = world_size,
        .num_local_tokens           = static_cast<int>(topk_all.size(1)),
        .topk_size                  = static_cast<int>(topk_all.size(2)),
        .num_local_experts          = num_local_experts,
        .schedule_capacity          = schedule_capacity,
        .rank                       = rank,
    };

    auto stream = at::cuda::getCurrentCUDAStream();
    scheduler::count_kernel<<<(G.world_size * G.num_local_tokens * G.topk_size + config::NUM_THREADS - 1) / config::NUM_THREADS, config::NUM_THREADS, num_local_experts * world_size * sizeof(int), stream>>>(G);
    scheduler::pad_kernel<<<num_local_experts, 1, 0, stream>>>(G);
    if (legacy || (topk_all.size(1) * topk_all.size(2)) % fast::LEGACY_THREADS != 0)
    {
        scheduler::schedule_kernel<<<num_local_experts * world_size, config::NUM_THREADS, world_size * sizeof(int), stream>>>(G);
    }
    else
    {
        const int     rank_stride  = static_cast<int>(topk_all.size(1) * topk_all.size(2));
        const int     num_chunks   = (rank_stride + fast::CHUNK - 1) / fast::CHUNK;
        at::Tensor    chunk_counts = at::empty({world_size * num_chunks * num_local_experts}, topk_all.options().dtype(at::kInt));
        fast::globals F{
            topk_all.data_ptr<int>(),
            schedule_peer_rank.data_ptr<int>(),
            schedule_peer_token_idx.data_ptr<int>(),
            tokens_per_expert.data_ptr<int>(),
            tokens_per_expert_and_peer.data_ptr<int>(),
            chunk_counts.data_ptr<int>(),
            num_tokens.data_ptr<int>(),
            rank_stride,
            num_chunks,
            num_local_experts,
            world_size,
            rank * num_local_experts,
            schedule_capacity,
        };
        const dim3 chunk_grid(num_chunks, world_size);
        fast::chunk_count_kernel<<<chunk_grid, fast::THREADS, num_local_experts * sizeof(int), stream>>>(F);
        fast::chunk_scan_kernel<<<world_size, std::min(1024, std::max(32, num_local_experts)), 0, stream>>>(F);
        const size_t place_smem = (fast::WARPS * num_local_experts + 2 * num_local_experts + num_local_experts * world_size) * sizeof(int);
        TORCH_CHECK(place_smem <= 48 * 1024, "MegaMoK schedule: too many local experts for the chunked schedule");
        fast::place_kernel<<<chunk_grid, fast::THREADS, place_smem, stream>>>(F);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "MegaMoK schedule kernel launch failed");
    }

    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {schedule_peer_rank, schedule_peer_token_idx, num_tokens, tokens_per_expert};
}

// ---------------------------------------------------------------------------------------------
// Rank-level dedup metadata ("reorder" in SonicMoE terms, applied across expert parallelism).
//
// A token routed to several experts on this rank appears once per expert in the routed schedule.
// Here every distinct (peer rank, token) pair becomes one "unique": the forward dispatch pulls it once
// and replicates it into all of its expert rows, and the combine pre-reduces those rows before
// pushing a single row back. Uniques are numbered in order of their first routed row and grouped
// into per-minibatch segments padded to UNIQ_ALIGN entries, so a dispatch task never straddles two
// minibatches. comb_meta lists the uniques in order of their last routed row, which is the order in
// which their combine inputs become ready, with everything the pre-reduced combine needs per unique.
// ---------------------------------------------------------------------------------------------
namespace dedup {

static constexpr int UNIQ_ALIGN      = 128;   // megakernel config::DISPATCH_Mb
static constexpr int THREADS         = 1024;
static constexpr int ROWS_PER_THREAD = 8;
static constexpr int MAX_TOPK        = 16;   // megakernel DEDUP_MAX_TOPK

static __host__ __device__ inline int num_minibatches_capacity(int schedule_capacity, int minibatch_size)
{
    return (schedule_capacity + minibatch_size - 1) / minibatch_size;
}
static __host__ inline int uniq_capacity(int world_size, int num_local_tokens, int schedule_capacity, int minibatch_size)
{
    const int pairs  = world_size * num_local_tokens;
    const int padded = pairs + UNIQ_ALIGN * num_minibatches_capacity(schedule_capacity, minibatch_size);
    return (padded + UNIQ_ALIGN - 1) / UNIQ_ALIGN * UNIQ_ALIGN;
}

// Exclusive block scan of two counters (1024 threads).
static __device__ __forceinline__ int2 block_exclusive_scan2(int2 v, int2& total)
{
    __shared__ int2 warp_sums[THREADS / WARP_THREADS];
    const int       lane = threadIdx.x % WARP_THREADS, warp = threadIdx.x / WARP_THREADS;
    int2            inc = v;
#pragma unroll
    for (int offset = 1; offset < WARP_THREADS; offset *= 2)
    {
        const int x = __shfl_up_sync(0xffffffff, inc.x, offset);
        const int y = __shfl_up_sync(0xffffffff, inc.y, offset);
        if (lane >= offset)
        {
            inc.x += x;
            inc.y += y;
        }
    }
    if (lane == WARP_THREADS - 1)
        warp_sums[warp] = inc;
    __syncthreads();
    if (warp == 0)
    {
        int2 w = lane < THREADS / WARP_THREADS ? warp_sums[lane] : make_int2(0, 0);
#pragma unroll
        for (int offset = 1; offset < WARP_THREADS; offset *= 2)
        {
            const int x = __shfl_up_sync(0xffffffff, w.x, offset);
            const int y = __shfl_up_sync(0xffffffff, w.y, offset);
            if (lane >= offset)
            {
                w.x += x;
                w.y += y;
            }
        }
        if (lane < THREADS / WARP_THREADS)
            warp_sums[lane] = w;
    }
    __syncthreads();
    const int2 before = warp == 0 ? make_int2(0, 0) : warp_sums[warp - 1];
    total             = warp_sums[THREADS / WARP_THREADS - 1];
    __syncthreads();   // warp_sums is reused by the next call
    return make_int2(before.x + inc.x - v.x, before.y + inc.y - v.y);
}

struct globals
{
    const int* peer_rank;         // (schedule_capacity,)
    const int* peer_token_idx;    // (schedule_capacity,) token * topk + k
    const int* num_tokens;        // (1,) padded routed rows R
    int*       first_row;         // (world_size * num_local_tokens,) init INT_MAX
    int*       last_row;          // (world_size * num_local_tokens,) init -1
    int*       first_local;       // (schedule_capacity,) index of a first-use row among its minibatch's first-use rows
    int*       last_local;        // (schedule_capacity,) same for last-use rows
    int*       mb_counts;         // (2 * num_minibatches_capacity,) first-use / last-use counts per minibatch
    int*       uniq_segment;      // (num_minibatches_capacity + 1,) unique-space start of each minibatch segment
    int*       comb_segment;      // (num_minibatches_capacity + 1,) comb_order start of each minibatch
    int*       pair_uid;          // (world_size * num_local_tokens,)
    int*       uniq_count;        // (uniq_capacity,) zero-initialized
    int*       uniq_peer_rank;    // (uniq_capacity,) out, -1 for padding
    int*       uniq_peer_token;   // (uniq_capacity,) out
    int*       uniq_rows;         // (uniq_capacity * topk,) out, -1 padded; order within a unique is unspecified
    int*       comb_order;        // (uniq_capacity,) uniques by last routed row
    int*       comb_meta;         // (uniq_capacity, topk + 2) out, in comb_order: peer rank, destination slot
                                  // (token * topk + the pair's smallest k), routed rows ascending (-1 padded)
    int* pad_rows;                // (pad_capacity,) out, expert-padding rows of [0, R)
    int* meta;                    // (4,) out: padded unique count, valid unique count, padding rows, num minibatches
    int  num_local_tokens, topk, minibatch_size, num_minibatches_capacity, pad_capacity;
    int  world_size, uniq_capacity;
};

static __global__ void pair_range_kernel(const globals g)
{
    const int R = *g.num_tokens;
    for (int r = blockIdx.x * blockDim.x + threadIdx.x; r < R; r += gridDim.x * blockDim.x)
    {
        const int p = g.peer_rank[r];
        if (p < 0)
            continue;
        const int pair = p * g.num_local_tokens + g.peer_token_idx[r] / g.topk;
        atomicMin(&g.first_row[pair], r);
        atomicMax(&g.last_row[pair], r);
    }
}

// One block per minibatch: rank first-use / last-use rows within the minibatch, collect padding rows.
static __device__ __forceinline__ void minibatch_scan_block(const globals& g, const int mb)
{
    const int R     = *g.num_tokens;
    const int begin = mb * g.minibatch_size, end = min(begin + g.minibatch_size, R);
    int2      carry = make_int2(0, 0);
    for (int base = begin; base < end; base += THREADS * ROWS_PER_THREAD)
    {
        bool is_first[ROWS_PER_THREAD], is_last[ROWS_PER_THREAD];
        int2 count = make_int2(0, 0);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i)
        {
            const int r = base + threadIdx.x * ROWS_PER_THREAD + i;
            is_first[i] = is_last[i] = false;
            if (r < end)
            {
                const int p = g.peer_rank[r];
                if (p >= 0)
                {
                    const int pair = p * g.num_local_tokens + g.peer_token_idx[r] / g.topk;
                    is_first[i]    = g.first_row[pair] == r;
                    is_last[i]     = g.last_row[pair] == r;
                }
                else
                {
                    const int slot = atomicAdd(&g.meta[2], 1);
                    if (slot < g.pad_capacity)
                        g.pad_rows[slot] = r;
                }
            }
            count.x += is_first[i];
            count.y += is_last[i];
        }
        int2 total;
        int2 offset = block_exclusive_scan2(count, total);
#pragma unroll
        for (int i = 0; i < ROWS_PER_THREAD; ++i)
        {
            const int r = base + threadIdx.x * ROWS_PER_THREAD + i;
            if (is_first[i])
                g.first_local[r] = carry.x + offset.x++;
            if (is_last[i])
                g.last_local[r] = carry.y + offset.y++;
        }
        carry.x += total.x;
        carry.y += total.y;
    }
    if (threadIdx.x == 0)
    {
        g.mb_counts[2 * mb]     = carry.x;
        g.mb_counts[2 * mb + 1] = carry.y;
    }
}
static __global__ void minibatch_scan_kernel(const globals g)
{
    minibatch_scan_block(g, blockIdx.x);
}

// Single block: segment offsets (first-use segments padded to UNIQ_ALIGN) and totals.
static __device__ __forceinline__ void segment_block(const globals& g)
{
    const int R      = *g.num_tokens;
    const int num_mb = (R + g.minibatch_size - 1) / g.minibatch_size;
    int2      carry  = make_int2(0, 0);
    for (int base = 0; base < g.num_minibatches_capacity; base += THREADS)
    {
        const int mb = base + threadIdx.x;
        int2      v  = make_int2(0, 0);
        if (mb < num_mb)
        {
            v.x = (g.mb_counts[2 * mb] + UNIQ_ALIGN - 1) / UNIQ_ALIGN * UNIQ_ALIGN;
            v.y = g.mb_counts[2 * mb + 1];
        }
        int2       total;
        const int2 offset = block_exclusive_scan2(v, total);
        if (mb < g.num_minibatches_capacity)
        {
            g.uniq_segment[mb] = carry.x + offset.x;
            g.comb_segment[mb] = carry.y + offset.y;
        }
        carry.x += total.x;
        carry.y += total.y;
    }
    if (threadIdx.x == 0)
    {
        g.uniq_segment[g.num_minibatches_capacity] = carry.x;
        g.comb_segment[g.num_minibatches_capacity] = carry.y;
        g.meta[0]                                  = carry.x;
        g.meta[1]                                  = carry.y;
        g.meta[2]                                  = min(g.meta[2], g.pad_capacity);
        g.meta[3]                                  = num_mb;
    }
}
static __global__ void segment_kernel(const globals g)
{
    segment_block(g);
}

static __device__ __forceinline__ void assign_rows(const globals& g, const int first, const int stride)
{
    const int R = *g.num_tokens;
    for (int r = first; r < R; r += stride)
    {
        const int p = g.peer_rank[r];
        if (p < 0)
            continue;
        const int token = g.peer_token_idx[r] / g.topk;
        const int pair  = p * g.num_local_tokens + token;
        if (g.first_row[pair] == r)
        {
            const int uid          = g.uniq_segment[r / g.minibatch_size] + g.first_local[r];
            g.uniq_peer_rank[uid]  = p;
            g.uniq_peer_token[uid] = token;
            g.pair_uid[pair]       = uid;
        }
    }
}
static __global__ void assign_kernel(const globals g)
{
    assign_rows(g, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

static __device__ __forceinline__ void fill_rows(const globals& g, const int first, const int stride)
{
    const int R = *g.num_tokens;
    for (int r = first; r < R; r += stride)
    {
        const int p = g.peer_rank[r];
        if (p < 0)
            continue;
        const int pair                   = p * g.num_local_tokens + g.peer_token_idx[r] / g.topk;
        const int uid                    = g.pair_uid[pair];
        const int slot                   = atomicAdd(&g.uniq_count[uid], 1);
        g.uniq_rows[uid * g.topk + slot] = r;
        if (g.last_row[pair] == r)
            g.comb_order[g.comb_segment[r / g.minibatch_size] + g.last_local[r]] = uid;
    }
}
static __global__ void fill_kernel(const globals g)
{
    fill_rows(g, blockIdx.x * blockDim.x + threadIdx.x, gridDim.x * blockDim.x);
}

static __device__ __forceinline__ void comb_meta_rows(const globals& g, const int first, const int stride)
{
    const int num_valid = g.meta[1];
    const int width     = g.topk + 2;
    for (int p = first; p < num_valid; p += stride)
    {
        const int uid = g.comb_order[p];
        int       rows[MAX_TOPK];
        int       n = 0, slot = std::numeric_limits<int>::max();
#pragma unroll
        for (int j = 0; j < MAX_TOPK; ++j)
        {
            const int row = j < g.topk ? g.uniq_rows[uid * g.topk + j] : -1;
            if (row < 0)
                continue;
            slot  = min(slot, g.peer_token_idx[row]);   // all rows share the token, so this is its smallest k
            int b = n++;                                // insertion sort: the combine sums rows in ascending order for a deterministic result
            for (; b > 0 && rows[b - 1] > row; --b)
                rows[b] = rows[b - 1];
            rows[b] = row;
        }
        int* out = g.comb_meta + static_cast<size_t>(p) * width;
        out[0]   = g.uniq_peer_rank[uid];
        out[1]   = slot;
        for (int j = 0; j < g.topk; ++j)
            out[2 + j] = j < n ? rows[j] : -1;
    }
}

// All dedup phases in one cooperative launch: every phase depends on the previous one grid-wide, and
// as separate kernels (plus the fills of their outputs) the sequence was launch-bound.
static __global__ void __launch_bounds__(THREADS) fused_dedup_kernel(const globals g)
{
    namespace cg        = cooperative_groups;
    cg::grid_group grid = cg::this_grid();
    const int      gtid = blockIdx.x * blockDim.x + threadIdx.x, gsize = gridDim.x * blockDim.x;
    const int      pairs = g.world_size * g.num_local_tokens;
    for (int i = gtid; i < pairs; i += gsize)
    {
        g.first_row[i] = std::numeric_limits<int>::max();
        g.last_row[i]  = -1;
    }
    for (int i = gtid; i < g.uniq_capacity; i += gsize)
    {
        g.uniq_peer_rank[i]  = -1;
        g.uniq_peer_token[i] = 0;
        g.uniq_count[i]      = 0;
    }
    for (int i = gtid; i < g.uniq_capacity * g.topk; i += gsize)
        g.uniq_rows[i] = -1;
    if (gtid < 4)
        g.meta[gtid] = 0;
    grid.sync();
    {   // first / last routed row of every pair
        const int R = *g.num_tokens;
        for (int r = gtid; r < R; r += gsize)
        {
            const int p = g.peer_rank[r];
            if (p < 0)
                continue;
            const int pair = p * g.num_local_tokens + g.peer_token_idx[r] / g.topk;
            atomicMin(&g.first_row[pair], r);
            atomicMax(&g.last_row[pair], r);
        }
    }
    grid.sync();
    for (int mb = blockIdx.x; mb < g.num_minibatches_capacity; mb += gridDim.x)
        minibatch_scan_block(g, mb);
    grid.sync();
    if (blockIdx.x == 0)
        segment_block(g);
    grid.sync();
    assign_rows(g, gtid, gsize);
    grid.sync();
    fill_rows(g, gtid, gsize);
    grid.sync();
    comb_meta_rows(g, gtid, gsize);
}


// Returns (uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, meta).
static __host__ std::vector<at::Tensor> dedup_schedule_entrypoint(
    const at::Tensor& schedule_peer_rank,
    const at::Tensor& schedule_peer_token_idx,
    const at::Tensor& num_tokens,
    const int         world_size,
    const int         num_local_tokens,
    const int         topk,
    const int         num_local_experts,
    const int         minibatch_size)
{
    TORCH_CHECK(schedule_peer_rank.is_cuda() && schedule_peer_rank.scalar_type() == at::kInt && schedule_peer_rank.is_contiguous(),
                "schedule_peer_rank must be contiguous CUDA int32");
    TORCH_CHECK(minibatch_size > 0 && minibatch_size % 256 == 0, "minibatch_size must be a positive multiple of 256");
    TORCH_CHECK(topk > 0 && topk <= MAX_TOPK, "dedup_schedule supports topk <= ", MAX_TOPK);
    const int  capacity   = static_cast<int>(schedule_peer_rank.numel());
    const int  num_mb_cap = num_minibatches_capacity(capacity, minibatch_size);
    const int  u_cap      = uniq_capacity(world_size, num_local_tokens, capacity, minibatch_size);
    const int  pad_cap    = num_local_experts * 256;
    const int  pairs      = world_size * num_local_tokens;
    const auto iopt       = schedule_peer_rank.options();

    at::Tensor first_row    = at::empty({pairs}, iopt);
    at::Tensor last_row     = at::empty({pairs}, iopt);
    at::Tensor first_local  = at::empty({capacity}, iopt);
    at::Tensor last_local   = at::empty({capacity}, iopt);
    at::Tensor mb_counts    = at::empty({2 * num_mb_cap}, iopt);
    at::Tensor uniq_segment = at::empty({num_mb_cap + 1}, iopt);
    at::Tensor comb_segment = at::empty({num_mb_cap + 1}, iopt);
    at::Tensor pair_uid     = at::empty({pairs}, iopt);
    // Initialized inside fused_dedup_kernel
    at::Tensor uniq_count      = at::empty({u_cap}, iopt);
    at::Tensor uniq_peer_rank  = at::empty({u_cap}, iopt);
    at::Tensor uniq_peer_token = at::empty({u_cap}, iopt);
    at::Tensor uniq_rows       = at::empty({static_cast<int64_t>(u_cap) * topk}, iopt);
    at::Tensor comb_order      = at::empty({u_cap}, iopt);
    at::Tensor comb_meta       = at::empty({static_cast<int64_t>(u_cap) * (topk + 2)}, iopt);
    at::Tensor pad_rows        = at::empty({pad_cap}, iopt);
    at::Tensor meta            = at::empty({4}, iopt);

    globals g{
        schedule_peer_rank.data_ptr<int>(),
        schedule_peer_token_idx.data_ptr<int>(),
        num_tokens.data_ptr<int>(),
        first_row.data_ptr<int>(),
        last_row.data_ptr<int>(),
        first_local.data_ptr<int>(),
        last_local.data_ptr<int>(),
        mb_counts.data_ptr<int>(),
        uniq_segment.data_ptr<int>(),
        comb_segment.data_ptr<int>(),
        pair_uid.data_ptr<int>(),
        uniq_count.data_ptr<int>(),
        uniq_peer_rank.data_ptr<int>(),
        uniq_peer_token.data_ptr<int>(),
        uniq_rows.data_ptr<int>(),
        comb_order.data_ptr<int>(),
        comb_meta.data_ptr<int>(),
        pad_rows.data_ptr<int>(),
        meta.data_ptr<int>(),
        num_local_tokens,
        topk,
        minibatch_size,
        num_mb_cap,
        pad_cap,
        world_size,
        u_cap,
    };
    auto stream = at::cuda::getCurrentCUDAStream();
    int  sms    = 0;
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, schedule_peer_rank.get_device());
    int blocks_per_sm = 0;
    cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks_per_sm, fused_dedup_kernel, THREADS, 0);
    const int grid   = std::max(1, std::min(sms * std::max(1, blocks_per_sm), std::max(num_mb_cap, (capacity + THREADS - 1) / THREADS)));
    void*     args[] = {&g};
    TORCH_CHECK(cudaLaunchCooperativeKernel(reinterpret_cast<void*>(fused_dedup_kernel), grid, THREADS, args, 0, stream) == cudaSuccess,
                "MegaMoK dedup_schedule cooperative launch failed");
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "MegaMoK dedup_schedule kernel launch failed");
    return {uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, meta};
}

}   // namespace dedup

}   // namespace scheduler
