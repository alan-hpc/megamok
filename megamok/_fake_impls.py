# Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
import torch

from . import ops as _ops  # noqa: F401


@torch.library.register_fake("megamok::all_gather_top_experts")
def _all_gather_top_experts_fake(
    top_experts: torch.Tensor,
    all_gather_top_experts_buffer: torch.Tensor,
    all_gather_top_experts_buffer_multicast_ptr: int,
    rank: int,
    chunk_bytes: int,
) -> None:
    return None


@torch.library.register_fake("megamok::barrier_all")
def _barrier_all_fake(
    barrier_buffer: torch.Tensor,
    barrier_buffer_ptrs: list[int],
    barrier_buffer_multicast_ptr: int,
    target: torch.Tensor,
) -> None:
    return None


@torch.library.register_fake("megamok::schedule")
def _schedule_fake(
    topk_all: torch.Tensor,
    num_local_experts: int,
    schedule_capacity: int,
    rank: int,
) -> tuple[
    torch.Tensor, torch.Tensor,  # schedule_peer_rank, schedule_peer_token_idx
    torch.Tensor, torch.Tensor,  # num_tokens, tokens_per_expert
]:
    return (
        topk_all.new_empty((schedule_capacity,), dtype=torch.int32),
        topk_all.new_empty((schedule_capacity,), dtype=torch.int32),
        topk_all.new_empty((1,), dtype=torch.int32),
        topk_all.new_empty((num_local_experts,), dtype=torch.int32),
    )


@torch.library.register_fake("megamok::dedup_schedule")
def _dedup_schedule_fake(
    schedule_peer_rank: torch.Tensor,
    schedule_peer_token_idx: torch.Tensor,
    num_tokens: torch.Tensor,
    world_size: int,
    num_local_tokens: int,
    topk: int,
    num_local_experts: int,
    minibatch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    capacity = schedule_peer_rank.numel()
    num_minibatches = (capacity + minibatch_size - 1) // minibatch_size
    uniq_capacity = (world_size * num_local_tokens + 128 * num_minibatches + 127) // 128 * 128
    new = schedule_peer_rank.new_empty
    return (
        new((uniq_capacity,)), new((uniq_capacity,)), new((uniq_capacity * topk,)),
        new((uniq_capacity * (topk + 2),)), new((num_local_experts * 256,)), new((4,)),
    )
