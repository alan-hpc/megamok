// A CTA-local, single-producer/multi-reader stream for the static forward schedule.
#pragma once

#include <cutlass/arch/barrier.h>
#include <megamok/scheduler/moe_forward.cuh>

#ifndef MEGAMOK_USE_SCHEDULER_WARP
#    define MEGAMOK_USE_SCHEDULER_WARP 0
#endif
#if MEGAMOK_USE_SCHEDULER_WARP != 0 && MEGAMOK_USE_SCHEDULER_WARP != 1
#    error "MEGAMOK_USE_SCHEDULER_WARP must be 0 or 1"
#endif

#if MEGAMOK_USE_SCHEDULER_WARP
namespace megamok::sched {

enum class ForwardMessageKind : uint32_t { Tile, PassEnd, Done };

struct ForwardMessage
{
    ForwardMessageKind kind;
    uint32_t pass;
    BlockPhase phase;
    uint32_t expert, k_blocks, m, n;
    uint32_t expert_rows, pool_block_offset, pass_row_begin;
};

struct ForwardTaskRing
{
    using Barrier = cutlass::arch::ClusterBarrier;
    static constexpr uint32_t kDepth = 2;
    ForwardMessage messages[kDepth];
    Barrier ready[kDepth], read[kDepth];

    CUTLASS_DEVICE void init(uint32_t consumers)
    {
        for (uint32_t i = 0; i < kDepth; ++i)
        {
            ready[i].init(1);
            read[i].init(consumers);
        }
    }

    // One lane publishes for its entire warp. Each reader acknowledges as soon
    // as it has copied the descriptor, before waiting for operands or TMEM.
    CUTLASS_DEVICE void publish(uint32_t sequence, ForwardMessage const& message)
    {
        if (ptx::get_lane_idx() == 0)
        {
            const uint32_t slot = sequence % kDepth;
            if (sequence >= kDepth)
                read[slot].wait(((sequence / kDepth) - 1) & 1);
            messages[slot] = message;
            ready[slot].arrive();
        }
        __syncwarp();
    }

    CUTLASS_DEVICE ForwardMessage receive(uint32_t sequence)
    {
        const uint32_t slot = sequence % kDepth;
        ready[slot].wait((sequence / kDepth) & 1);
        const ForwardMessage message = messages[slot];
        __syncwarp();  // Every lane has loaded its copy before this warp releases the slot.
        if (ptx::get_lane_idx() == 0)
            read[slot].arrive();
        return message;
    }
};

template<class Scheduler>
struct WarpPublishedSchedule
{
    ForwardTaskRing& ring;
    Scheduler& state;

    // All lanes participate in the static enumerator's shuffles. Only this
    // warp enumerates work; the peer CTA enumerates its own adjacent N tile.
    CUTLASS_DEVICE void produce()
    {
        uint32_t sequence = 0;
        state.for_each_block([&](BlockPhase phase, uint32_t expert, uint32_t k_blocks, uint32_t m, uint32_t n) {
            ring.publish(sequence++, {ForwardMessageKind::Tile, state.current_pass, phase, expert, k_blocks, m, n,
                                      state.current_num_tokens, state.current_pool_block_offset, state.current_pass_row_begin});
        }, [&](uint32_t pass) {
            ring.publish(sequence++, {ForwardMessageKind::PassEnd, pass});
        });
        ring.publish(sequence, {ForwardMessageKind::Done});
    }

    template<class Func, class PassEnd>
    CUTLASS_DEVICE void for_each_block(Func&& func, PassEnd&& pass_end)
    {
        for (uint32_t sequence = 0;; ++sequence)
        {
            const auto msg = ring.receive(sequence);
            if (msg.kind == ForwardMessageKind::Done)
                return;
            if (msg.kind == ForwardMessageKind::PassEnd)
            {
                pass_end(msg.pass);
                continue;
            }
            state.current_pass = msg.pass;
            state.current_pass_row_begin = msg.pass_row_begin;
            state.current_pool_block_offset = msg.pool_block_offset;
            state.current_num_tokens = msg.expert_rows;
            state.m_block_idx = msg.m;
            func(msg.phase, msg.expert, msg.k_blocks, msg.m, msg.n);
        }
    }

    template<class Func>
    CUTLASS_DEVICE void for_each_block(Func&& func)
    {
        for_each_block(func, [](uint32_t) {});
    }
};

}   // namespace megamok::sched
#endif
