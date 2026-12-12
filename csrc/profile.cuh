#pragma once

// Per-task timeline probes for the SM-partitioned megakernels, adapted from the warp-specialized
// engine's per-SM profiler (megamok/include/megamok/profiler.cuh). That profiler gives every (block, warp
// role) a fixed slot; the SM-partitioned CTAs instead claim many tasks through Cluster Launch Control and
// most of the oversized grid exits immediately, so here every probed task appends one record through a
// global atomic cursor.
//
// Buffer (uint32): [0] cursor, [1] capacity in records, then records of 6 words:
//   tag = (smid << 16) | (cta_rank << 15) | task, aux, t_begin lo/hi, t_end lo/hi
// Timestamps are %globaltimer nanoseconds, comparable across SMs. Records past the capacity are
// dropped (the cursor still counts them). Compiled only with -DMEGAMOK_PROFILE; otherwise every macro
// expands to nothing and the kernels are unchanged.

#include <cstdint>

namespace megamok_prof {

enum Task : uint32_t
{
    // forward
    kFwdDispatch     = 1,
    kFwdCombine      = 2,
    kFwdSharedGate   = 3,
    kFwdSharedUp     = 4,
    kFwdSharedSwiglu = 5,
    kFwdSharedDown   = 6,
    kFwdRoutedGate   = 7,
    kFwdRoutedUp     = 8,
    kFwdRoutedSwiglu = 9,
    kFwdRoutedDown   = 10,
    // backward
    kBwdReverseCombine       = 16,
    kBwdReverseDispatch      = 17,
    kBwdReplayDispatch       = 18,
    kBwdPreloadRouterWeights = 19,
    kBwdSharedDgradDown      = 20,
    kBwdSharedSwiglu         = 21,
    kBwdSharedDgradGateUp    = 22,
    kBwdSharedWgradDown      = 23,
    kBwdSharedWgradGate      = 24,
    kBwdSharedWgradUp        = 25,
    kBwdReplayGate           = 26,
    kBwdReplayUp             = 27,
    kBwdReplaySwiglu         = 28,
    kBwdRoutedDgradDown      = 29,
    kBwdRoutedSwiglu         = 30,
    kBwdRoutedDgradGateUp    = 31,
    kBwdRoutedWgradDown      = 32,
    kBwdRoutedWgradGate      = 33,
    kBwdRoutedWgradUp        = 34,
    // sub-phases of the pre-reduced combine (rank dedup)
    kCombineMeta     = 40,   // metadata, readiness wait and per-row weights of a task
    kCombineReduce   = 41,   // warp 0's register reduce and peer stores of its uniques
    kDswigluEpilogue = 42,   // fused SwiGLU-backward epilogue of a routed dgrad-down task
    kDswigluLoads    = 43,   // MEGAMOK_PROFILE_DSWIGLU: its TMEM + gate/up loads (sum over subtiles)
    kDswigluMath     = 44,   // ... its element math
    kDswigluStores   = 45,   // ... its staged stores
};

static constexpr uint32_t kHeaderWords = 2;
static constexpr uint32_t kRecordWords = 6;

__host__ __device__ constexpr uint32_t aux(int macrobatch, int index)
{
    return (static_cast<uint32_t>(macrobatch) << 16) | (static_cast<uint32_t>(index) & 0xFFFFu);
}

}   // namespace megamok_prof

#ifdef MEGAMOK_PROFILE

namespace megamok_prof {

__device__ uint32_t* g_buffer = nullptr;

__device__ __forceinline__ uint64_t now()
{
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ uint32_t smid()
{
    uint32_t s;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(s));
    return s;
}

__device__ __forceinline__ void record(uint32_t task, uint32_t aux_word, uint64_t t_begin, uint32_t cta_rank)
{
    uint32_t* buf = g_buffer;
    if (buf == nullptr || task == 0)
        return;
    const uint64_t t_end = now();
    const uint32_t slot  = atomicAdd(buf, 1u);
    if (slot >= buf[1])
        return;
    uint32_t* r = buf + kHeaderWords + slot * kRecordWords;
    r[0]        = (smid() << 16) | ((cta_rank & 1u) << 15) | (task & 0x7FFFu);
    r[1]        = aux_word;
    r[2]        = static_cast<uint32_t>(t_begin);
    r[3]        = static_cast<uint32_t>(t_begin >> 32);
    r[4]        = static_cast<uint32_t>(t_end);
    r[5]        = static_cast<uint32_t>(t_end >> 32);
}

}   // namespace megamok_prof

// Open a probe scope in the current block: every thread reads the timer (cheap), thread 0 writes.
#    define MEGAMOK_PROF_BEGIN()                              \
        const uint64_t _megamok_t0   = ::megamok_prof::now(); \
        uint32_t       _megamok_task = 0, _megamok_aux = 0
#    define MEGAMOK_PROF_SET(task, aux_word) (_megamok_task = (task), _megamok_aux = (aux_word))
#    define MEGAMOK_PROF_END(cta_rank)                                                        \
        do                                                                                    \
        {                                                                                     \
            if (threadIdx.x == 0)                                                             \
                ::megamok_prof::record(_megamok_task, _megamok_aux, _megamok_t0, (cta_rank)); \
        } while (0)

#else

#    define MEGAMOK_PROF_BEGIN() ((void)0)
#    define MEGAMOK_PROF_SET(task, aux_word) ((void)0)
#    define MEGAMOK_PROF_END(cta_rank) ((void)0)

#endif   // MEGAMOK_PROFILE
