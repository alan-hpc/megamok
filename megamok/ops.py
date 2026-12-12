# Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
from typing import Any

import torch

from . import _C


@torch.library.custom_op("megamok::all_gather_top_experts", mutates_args=("all_gather_top_experts_buffer",))
def all_gather_top_experts(
    top_experts: torch.Tensor,
    all_gather_top_experts_buffer: torch.Tensor,
    all_gather_top_experts_buffer_multicast_ptr: int,
    rank: int,
    chunk_bytes: int,
) -> None:
    """All-gathers top-expert assignments across expert-parallel ranks.

    Inputs:
        top_experts:                                 int32 [num_local_tokens, topk]
        all_gather_top_experts_buffer:               int32 [ep_size, num_local_tokens, topk]
        all_gather_top_experts_buffer_multicast_ptr: int
        rank:                                        int
        chunk_bytes:                                 int

    Outputs:
        None
    """
    if (not top_experts.is_cuda or top_experts.dtype != torch.int32 or not top_experts.is_contiguous() or top_experts.ndim != 2):
        raise ValueError("top_experts must be contiguous CUDA int32 [num_local_tokens, topk]")
    if not all_gather_top_experts_buffer.is_cuda:
        raise ValueError("all_gather_top_experts_buffer must be a CUDA tensor")
    if all_gather_top_experts_buffer.dtype != torch.int32:
        raise TypeError("all_gather_top_experts_buffer must have dtype torch.int32")
    if not all_gather_top_experts_buffer.is_contiguous():
        raise ValueError("all_gather_top_experts_buffer must be contiguous")
    if all_gather_top_experts_buffer.ndim != 3:
        raise ValueError("all_gather_top_experts_buffer must have shape (ep_size, num_local_tokens, topk)")
    if any(size <= 0 for size in top_experts.shape):
        raise ValueError("top_experts dimensions must be positive")
    if any(size <= 0 for size in all_gather_top_experts_buffer.shape):
        raise ValueError("all_gather_top_experts_buffer dimensions must be positive")
    ep_size = all_gather_top_experts_buffer.shape[0]
    if ep_size not in (1, 4, 8, 16, 32, 64):
        raise ValueError("all_gather_top_experts_buffer ep_size must be one of 1, 4, 8, 16, 32, 64")
    if (all_gather_top_experts_buffer.device != top_experts.device
            or tuple(all_gather_top_experts_buffer.shape[1:]) != tuple(top_experts.shape)):
        raise ValueError("all_gather_top_experts_buffer must match top_experts shape and device")
    if type(all_gather_top_experts_buffer_multicast_ptr) is not int or all_gather_top_experts_buffer_multicast_ptr <= 0:
        raise TypeError("all_gather_top_experts_buffer_multicast_ptr must be a positive integer")
    if type(rank) is not int or not 0 <= rank < ep_size:
        raise ValueError("rank must be an integer in [0, ep_size)")
    if type(chunk_bytes) is not int or chunk_bytes <= 0:
        raise ValueError("chunk_bytes must be a positive integer")
    if chunk_bytes % 16 != 0:
        raise ValueError("chunk_bytes must be divisible by 16")
    rank_buffer_bytes = top_experts.numel() * top_experts.element_size()
    if rank_buffer_bytes % chunk_bytes != 0:
        raise ValueError("chunk_bytes must divide one rank's route-buffer bytes")

    if ep_size == 1:
        all_gather_top_experts_buffer[0].copy_(top_experts)
    else:
        _C.all_gather_top_experts(top_experts, all_gather_top_experts_buffer, all_gather_top_experts_buffer_multicast_ptr, rank, chunk_bytes)


@torch.library.custom_op("megamok::barrier_all", mutates_args=("barrier_buffer", "target"))
def barrier_all(
    barrier_buffer: torch.Tensor,
    barrier_buffer_ptrs: list[int],
    barrier_buffer_multicast_ptr: int,
    target: torch.Tensor,
) -> None:
    """Synchronizes all expert-parallel ranks at device-side.

    Inputs:
        barrier_buffer:               int32 [1]
        barrier_buffer_ptrs:          list[int] [ep_size]
        barrier_buffer_multicast_ptr: int
        target:                       int32 [1]

    Outputs:
        None
    """
    if not barrier_buffer.is_cuda:
        raise ValueError("barrier_buffer must be a CUDA tensor")
    if barrier_buffer.dtype != torch.int32:
        raise TypeError("barrier_buffer must have dtype torch.int32")
    if not barrier_buffer.is_contiguous():
        raise ValueError("barrier_buffer must be contiguous")
    if tuple(barrier_buffer.shape) != (1,):
        raise ValueError("barrier_buffer must have shape (1,)")
    if not isinstance(barrier_buffer_ptrs, list) or any(
        type(pointer) is not int or pointer <= 0 for pointer in barrier_buffer_ptrs):
        raise TypeError("barrier_buffer_ptrs must be a list of positive integers")
    ep_size = len(barrier_buffer_ptrs)
    if ep_size not in (1, 4, 8, 16, 32, 64):
        raise ValueError("barrier_buffer_ptrs length must be one of 1, 4, 8, 16, 32, 64")
    if type(barrier_buffer_multicast_ptr) is not int or barrier_buffer_multicast_ptr <= 0:
        raise TypeError("barrier_buffer_multicast_ptr must be a positive integer")
    if (not target.is_cuda or target.device != barrier_buffer.device
            or target.dtype != torch.int32 or not target.is_contiguous()
            or tuple(target.shape) != (1,)):
        raise ValueError("target must be contiguous int32 [1] on the barrier CUDA device")

    if ep_size == 1:
        return
    else:
        _C.barrier_all(barrier_buffer, barrier_buffer_ptrs, barrier_buffer_multicast_ptr, target)


@torch.library.custom_op("megamok::schedule", mutates_args=())
def schedule(
    topk_all: torch.Tensor,
    num_local_experts: int,
    schedule_capacity: int,
    rank: int,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Builds the routed-token schedule for the current expert-parallel rank.

    Inputs:
        topk_all:          int32 [ep_size, num_local_tokens, topk]
        num_local_experts: int
        schedule_capacity: int
        rank:              int

    Outputs:
        schedule_peer_rank:      int32 [schedule_capacity]
        schedule_peer_token_idx: int32 [schedule_capacity]
        num_tokens:              int32 [1]
        tokens_per_expert:       int32 [num_local_experts]
    """
    if topk_all.ndim != 3:
        raise ValueError("topk_all must have shape (ep_size, num_local_tokens, topk)")
    ep_size, num_local_tokens, topk = topk_all.shape
    if ep_size not in (1, 4, 8, 16, 32, 64):
        raise ValueError("topk_all ep_size must be one of 1, 4, 8, 16, 32, 64")
    if num_local_tokens < 512 or num_local_tokens % 256 != 0:
        raise ValueError(
            "topk_all num_local_tokens must be at least 512 and divisible by 256"
        )
    if not 0 < topk <= 255:
        raise ValueError("topk_all topk must be in [1, 255]")
    if type(num_local_experts) is not int or num_local_experts <= 0:
        raise ValueError("num_local_experts must be a positive integer")
    if (type(schedule_capacity) is not int or schedule_capacity <= 0
            or schedule_capacity % 256 != 0):
        raise ValueError("schedule_capacity must be positive and divisible by 256")
    if schedule_capacity < num_local_tokens * topk:
        raise ValueError("schedule_capacity must hold at least one rank's routed tokens")
    if type(rank) is not int or not 0 <= rank < ep_size:
        raise ValueError("rank must be an integer in [0, ep_size)")

    return _C.schedule(topk_all, num_local_experts, schedule_capacity, rank)


def _make_routed_storage_table(
    expert_tensors: list[torch.Tensor], *, precision: str
) -> torch.Tensor:
    """Build a reusable device table of per-expert pointers.

    This is a one-time setup operation and must run before CUDA graph capture.
    The returned tensor owns only pointers; it does not copy weight data.
    """
    if not isinstance(expert_tensors, list) or not expert_tensors:
        raise TypeError("expert_tensors must be a nonempty list of tensors")
    first = expert_tensors[0]
    if not isinstance(first, torch.Tensor):
        raise TypeError("each expert tensor must be a torch.Tensor")
    if not first.is_cuda or not first.is_contiguous() or first.ndim != 2:
        raise ValueError("each expert tensor must be a contiguous CUDA matrix")
    for tensor in expert_tensors:
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.device != first.device
            or tensor.dtype != first.dtype
            or tensor.shape != first.shape
            or not tensor.is_contiguous()
        ):
            raise ValueError("all expert tensors must have identical dtype, shape, and device")
    if precision == "bf16":
        if first.dtype != torch.bfloat16:
            raise TypeError("BF16 expert tensors must have dtype bfloat16")
        return _C.make_routed_weight_storage_table_bf16(expert_tensors)
    if precision == "wgrad":
        if first.dtype not in (torch.float32, torch.bfloat16):
            raise TypeError("expert main grads must have dtype float32 or bfloat16")
        return _C.make_routed_d_weight_storage_table(expert_tensors)
    raise ValueError(f"unsupported routed storage-table precision: {precision}")


def make_routed_weight_storage_table_bf16(
    expert_tensors: list[torch.Tensor],
) -> torch.Tensor:
    return _make_routed_storage_table(expert_tensors, precision="bf16")


def make_routed_d_weight_storage_table(
    expert_tensors: list[torch.Tensor],
) -> torch.Tensor:
    return _make_routed_storage_table(expert_tensors, precision="wgrad")


# Custom-op schemas have no optional tensor lists: the six dedup_schedule outputs travel as named tensors.
DEDUP_ARG_NAMES = ("dedup_uniq_peer_rank", "dedup_uniq_peer_token", "dedup_uniq_rows",
                   "dedup_comb_meta", "dedup_pad_rows", "dedup_meta")


def dedup_op_kwargs(dedup: tuple[torch.Tensor, ...] | None) -> dict:
    return {} if dedup is None else dict(zip(DEDUP_ARG_NAMES, dedup, strict=True))


@torch.library.custom_op("megamok::dedup_schedule", mutates_args=())
def dedup_schedule(
    schedule_peer_rank: torch.Tensor,
    schedule_peer_token_idx: torch.Tensor,
    num_tokens: torch.Tensor,
    world_size: int,
    num_local_tokens: int,
    topk: int,
    num_local_experts: int,
    minibatch_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds the rank-level dedup metadata for a routed schedule.

    Every distinct (peer rank, token) pair of the schedule becomes one unique, numbered by its first
    routed row and grouped into per-minibatch segments padded to 128 entries.

    Inputs:
        schedule_peer_rank:      int32 [schedule_capacity]
        schedule_peer_token_idx: int32 [schedule_capacity]
        num_tokens:              int32 [1]
        world_size, num_local_tokens, topk, num_local_experts, minibatch_size: int

    Outputs:
        uniq_peer_rank:  int32 [uniq_capacity], -1 for padding
        uniq_peer_token: int32 [uniq_capacity]
        uniq_rows:       int32 [uniq_capacity * topk], routed rows of each unique, -1 padded
        comb_meta:       int32 [uniq_capacity * (topk + 2)], uniques ordered by their last routed row: peer
                         rank, destination slot (token * topk + smallest k), routed rows ascending (-1 padded)
        pad_rows:        int32 [num_local_experts * 256], expert-padding rows
        meta:            int32 [4], padded uniques, valid uniques, padding rows, minibatches
    """
    for name, tensor in (("schedule_peer_rank", schedule_peer_rank), ("schedule_peer_token_idx", schedule_peer_token_idx),
                         ("num_tokens", num_tokens)):
        if not tensor.is_cuda or tensor.dtype != torch.int32 or not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous CUDA int32")
    if not 0 < topk <= 16:
        raise ValueError("rank dedup supports topk in [1, 16]")
    if minibatch_size <= 0 or minibatch_size % 256 != 0:
        raise ValueError("minibatch_size must be positive and divisible by 256")
    return tuple(_C.dedup_schedule(schedule_peer_rank, schedule_peer_token_idx, num_tokens,
                                   world_size, num_local_tokens, topk, num_local_experts, minibatch_size))


def _validate_shared_grad_output(shared_grad_output: torch.Tensor, d_y_buffer: torch.Tensor) -> None:
    if (
        not shared_grad_output.is_cuda
        or shared_grad_output.dtype != torch.bfloat16
        or not shared_grad_output.is_contiguous()
        or shared_grad_output.device != d_y_buffer.device
        or shared_grad_output.shape != d_y_buffer.shape
    ):
        raise ValueError("shared_grad_output must be contiguous CUDA BF16 with d_y_buffer's shape/device")






def _bwd_dedup_kwargs(rank_dedup, dedup_tensors, slot_flags, slot_flag_ptrs, ep_size) -> dict:
    if rank_dedup not in (0, 1, 2):
        raise ValueError("rank_dedup must be 0, 1 or 2")
    if not rank_dedup:
        return {}
    if dedup_tensors is None or len(dedup_tensors) != 6:
        raise ValueError("rank_dedup needs the six dedup_schedule tensors")
    if slot_flags is None or slot_flag_ptrs is None or len(slot_flag_ptrs) != ep_size:
        raise ValueError("rank_dedup needs the slot-flag buffer on every rank")
    return {"rank_dedup": rank_dedup, "dedup_tensors": list(dedup_tensors), "slot_flag_ptrs": list(slot_flag_ptrs)}
