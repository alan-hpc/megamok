# Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

from .ops import (
    all_gather_top_experts,
    barrier_all,
    dedup_schedule,
    schedule,
)


@dataclass(frozen=True, slots=True)
class MegaMoKConfig:
    minibatch_size: int = 4096
    macrobatch_size: int = 131072
    schedule_capacity_multiplier: float = 0.5
    all_gather_top_experts_chunk_bytes: int = 2048
    # 0 builds dedup metadata lazily and retains hidden_routed; 1/2 build it with the
    # schedule and omit hidden_routed. Forward pulls/pushes use the ws_* switches.
    # Backward rebuilds weighted activations; multi-pass dispatch uses per-row pulls.
    rank_dedup: int = 0
    # The warp-specialized engine runs the routed experts, and with ws_shared_in_kernel the shared expert,
    # in one persistent launch on the row table with the communication in the warps of every SM.
    # ws_num_sms 0 means every SM; ws_cutlass_dir (else MEGAMOK_CUTLASS_DIR) points at CUTLASS headers
    # supporting the GPU.
    ws_num_sms: int = 0
    ws_cutlass_dir: str | None = None
    # Warp-specialized tile: BLOCK_M token rows per GEMM tile (32/64/128/256), experts_per_wave local experts
    # per L1 -> L2 wave (0 = all in one wave), 128 or 256 epilogue threads.
    ws_block_m: int = 256
    ws_experts_per_wave: int = 1
    ws_epilogue_threads: int = 256
    # Warp-specialized: run the shared expert inside the forward kernel (its L1 first, overlapping the dispatch)
    ws_shared_in_kernel: bool = True
    # Warp-specialized forward options: rank dedup of dispatch pulls and the combine pre-reduced on
    # the expert side. Metadata is built lazily if rank_dedup=0.
    ws_dedup: bool = True
    ws_pre_reduce: bool = False
    # Warp-specialized forward and backward: the L2 / DgradUp epilogue keeps the per-row outputs local and the
    # dispatch warps push them to the source ranks as their blocks finish (same results; NVLink back-pressure
    # no longer stalls the epilogue and, through TMEM, the MMAs)
    ws_deferred_combine: bool = False
    # Warp-specialized forward with its backward: False keeps x_routed out of the forward context to save
    # rows * hidden * 2 bytes per layer. Backward then pulls the tokens again.
    ws_save_x_routed: bool = True
    # The backward obtains dedup metadata lazily if absent. More routed rows than macrobatch_size run in passes.


@dataclass(frozen=True, slots=True)
class MegaMoKSchedule:
    peer_rank: torch.Tensor          # (schedule_capacity,) int32
    peer_token_idx: torch.Tensor     # (schedule_capacity,) int32
    num_tokens: torch.Tensor         # (1,) int32
    tokens_per_expert: torch.Tensor  # (num_local_experts,) int32
    top_experts: torch.Tensor  # (num_local_tokens, topk) int32; -1 marks no route
    # rank dedup (dedup_schedule outputs): uniq_peer_rank, uniq_peer_token, uniq_rows, comb_meta, pad_rows, meta
    dedup: tuple[torch.Tensor, ...] | None = None


@dataclass(frozen=True, slots=True)
class MegaMoKForwardContext:
    x_routed: torch.Tensor
    gate_shared: torch.Tensor
    gate_routed: torch.Tensor
    up_shared: torch.Tensor
    up_routed: torch.Tensor
    hidden_shared: torch.Tensor
    hidden_routed: torch.Tensor | None  # None: rebuilt in backward (rank_dedup >= 1)
    # Per-forward tensors, never workspace/ring-buffer views. Ungated keeps neither.
    shared_output: torch.Tensor | None = None
    shared_output_gate: torch.Tensor | None = None
    # The router weight of every routed row, consumed by the backward
    routed_row_weights: torch.Tensor | None = None


@dataclass(frozen=True, slots=True)
class SplitRoutedWeight:
    """One logical BF16 routed matrix stored in independent per-expert allocations.

    ``data`` is a representative expert tensor required by the Tensor-based
    custom-op interface; the pointer table selects the actual expert
    allocation at runtime. The table owns no payload storage: MCore parameters
    already own every expert payload, so no parallel ``data_tensors``
    collection is needed.

    Gate and up may intentionally share the same full ``[2I, H]`` data and
    pointer table. MegaMoK then applies its logical gate/up row offsets
    without repacking that FC1 parameter.
    """

    data: torch.Tensor
    storage_table: torch.Tensor


@dataclass(slots=True)
class MegaMoKWorkspace:
    group_name: str                                   # () str
    ep_rank: int                                      # () int
    ep_size: int                                      # () int
    device: torch.device                              # () torch.device
    num_local_tokens: int                             # () int
    hidden_size: int                                  # () int
    topk: int                                         # () int
    schedule_capacity: int                            # () int
    x_buffer: torch.Tensor                            # (num_local_tokens, hidden_size) bfloat16
    x_buffer_handle: Any                              # () SymmetricMemory handle
    x_buffer_ptrs: list[int]                          # (ep_size,) uintptr64
    combine_buffer: torch.Tensor                      # (num_local_tokens * topk, hidden_size) bfloat16
    combine_buffer_handle: Any                        # () SymmetricMemory handle
    combine_buffer_ptrs: list[int]                    # (ep_size,) uintptr64
    d_y_buffer: torch.Tensor                          # (num_local_tokens, hidden_size) bfloat16
    d_y_buffer_handle: Any                            # () SymmetricMemory handle
    d_y_buffer_ptrs: list[int]                        # (ep_size,) uintptr64
    d_x_routed_buffer: torch.Tensor                   # (num_local_tokens * topk, hidden_size) bfloat16
    d_x_routed_buffer_handle: Any                     # () SymmetricMemory handle
    d_x_routed_buffer_ptrs: list[int]                 # (ep_size,) uintptr64
    router_weight_buffer: torch.Tensor                # (num_local_tokens, topk) float32
    router_weight_buffer_handle: Any                  # () SymmetricMemory handle
    router_weight_buffer_ptrs: list[int]              # (ep_size,) uintptr64
    d_router_weight_buffer: torch.Tensor              # (num_local_tokens, topk) float32
    d_router_weight_buffer_handle: Any                # () SymmetricMemory handle
    d_router_weight_buffer_ptrs: list[int]            # (ep_size,) uintptr64
    all_gather_top_experts_buffer: torch.Tensor       # (ep_size, num_local_tokens, topk) int32
    all_gather_top_experts_buffer_handle: Any         # () SymmetricMemory handle
    all_gather_top_experts_buffer_multicast_ptr: int  # () uintptr64
    barrier_buffer: torch.Tensor                      # (1,) int32
    barrier_buffer_handle: Any                        # () SymmetricMemory handle
    barrier_buffer_ptrs: list[int]                    # (ep_size,) uintptr64
    barrier_buffer_multicast_ptr: int                 # () uintptr64
    barrier_target: torch.Tensor                      # (1,) int32
    slot_flags: torch.Tensor | None = None            # (num_local_tokens * topk,) uint8, rank-dedup combine slots
    slot_flags_handle: Any = None                     # () SymmetricMemory handle
    slot_flags_ptrs: list[int] | None = None          # (ep_size,) uintptr64
    # Execution buffers belong to this workspace, including when it is caller-owned.
    _warp_specialized_workspaces: dict[tuple[str, Any], Any] = field(default_factory=dict, init=False, repr=False)


_WORKSPACE_CACHE: dict[tuple[str, int, int, int, int, int], MegaMoKWorkspace] = {}


def validate_workspace_args(
    config: MegaMoKConfig,
    group: dist.ProcessGroup,
    *,
    device: torch.device,
    num_local_tokens: int,
    hidden_size: int,
    topk: int,
) -> None:
    """Validates the arguments used to create or retrieve a workspace.

    Inputs:
        config:           MegaMoKConfig
        group:            torch.distributed.ProcessGroup
        device:           torch.device
        num_local_tokens: int
        hidden_size:      int
        topk:             int

    Outputs:
        None
    """
    if (
        type(config.schedule_capacity_multiplier) not in (int, float)
        or not math.isfinite(config.schedule_capacity_multiplier)
        or config.schedule_capacity_multiplier <= 0
    ):
        raise ValueError("schedule_capacity_multiplier must be a positive finite number")
    if config.rank_dedup not in (0, 1, 2):
        raise ValueError("rank_dedup must be 0, 1 or 2")
    if not dist.is_initialized():
        raise RuntimeError("torch.distributed must be initialized")
    if not isinstance(group, dist.ProcessGroup):
        raise TypeError("group must be a torch.distributed.ProcessGroup")
    if not isinstance(device, torch.device):
        raise TypeError("device must be a torch.device")
    if device.type != "cuda":
        raise ValueError("device must be a CUDA device")
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    if device_index != torch.cuda.current_device():
        raise ValueError("MegaMoK workspace device must be the current CUDA device")
    if torch.cuda.get_device_capability(device) not in ((10, 0), (10, 3)):
        raise NotImplementedError("MegaMoK currently requires an SM100 or SM103 GPU")
    if type(num_local_tokens) is not int or num_local_tokens < 512:
        raise ValueError("num_local_tokens must be an integer at least 512")
    if num_local_tokens % 256 != 0:
        raise ValueError("num_local_tokens must be divisible by 256")
    if type(hidden_size) is not int or hidden_size <= 0:
        raise ValueError("hidden_size must be a positive integer")
    if hidden_size % 256 != 0:
        raise ValueError("hidden_size must be divisible by 256")
    if type(topk) is not int or not 0 < topk <= 255:
        raise ValueError("topk must be an integer in [1, 255]")

    group_name = group.group_name
    if not isinstance(group_name, str) or not group_name:
        raise RuntimeError("process group must have a nonempty group_name")
    ep_rank = dist.get_rank(group=group)
    ep_size = dist.get_world_size(group=group)
    if ep_size not in (1, 4, 8, 16, 32, 64):
        raise ValueError("MegaMoK EP size must be one of 1, 4, 8, 16, 32, 64")
    if not 0 <= ep_rank < ep_size:
        raise RuntimeError("current process is not a member of the EP process group")


def create_workspace(
    config: MegaMoKConfig,
    group: dist.ProcessGroup,
    *,
    device: torch.device,
    num_local_tokens: int,
    hidden_size: int,
    topk: int,
) -> MegaMoKWorkspace:
    """Creates a new caller-owned workspace, including its lazy JIT execution buffers.

    Calls sharing a workspace must be ordered on every EP rank. Independent workspaces do not imply
    that concurrent persistent grids can safely share the GPU.

    Inputs:
        config:           MegaMoKConfig
        group:            torch.distributed.ProcessGroup
        device:           torch.device
        num_local_tokens: int
        hidden_size:      int
        topk:             int

    Outputs:
        workspace: MegaMoKWorkspace
    """
    validate_workspace_args(
        config,
        group,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_size,
        topk=topk,
    )

    device_index = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    group_name = group.group_name
    ep_rank = dist.get_rank(group=group)
    ep_size = dist.get_world_size(group=group)
    schedule_capacity_factor = max(2, math.ceil(ep_size * config.schedule_capacity_multiplier))

    local_shape = torch.tensor([num_local_tokens, hidden_size, topk], dtype=torch.int64, device=device)
    gathered_shapes = torch.empty(ep_size * local_shape.numel(), dtype=torch.int64, device=device)
    dist.all_gather_into_tensor(gathered_shapes, local_shape, group=group)
    gathered_shapes = gathered_shapes.view(ep_size, local_shape.numel())
    if not torch.all(gathered_shapes == local_shape).item():  # .item() here is fine since this is one-time setup
        raise ValueError("MegaMoK requires identical token, hidden, and top-k shapes on every EP rank")
    if ep_size > 1:
        symm_mem.enable_symm_mem_for_group(group_name)

    schedule_capacity = num_local_tokens * topk * schedule_capacity_factor

    def allocate_buffer(*shape: int, dtype: torch.dtype, zero: bool = False) -> tuple[torch.Tensor, Any, list[int]]:
        if ep_size == 1:
            if zero:
                buffer = torch.zeros(*shape, dtype=dtype, device=device)
            else:
                buffer = torch.empty(*shape, dtype=dtype, device=device)
            handle = None
            ptrs = [int(buffer.data_ptr())]
        else:
            buffer = symm_mem.empty(*shape, dtype=dtype, device=device)
            if zero:
                buffer.zero_()
            handle = symm_mem.rendezvous(buffer, group_name)
            ptrs = [int(handle.buffer_ptrs[peer_rank]) for peer_rank in range(ep_size)]
        return buffer, handle, ptrs

    x_buffer, x_buffer_handle, x_buffer_ptrs = allocate_buffer(num_local_tokens, hidden_size, dtype=torch.bfloat16)
    combine_buffer, combine_buffer_handle, combine_buffer_ptrs = allocate_buffer(num_local_tokens * topk, hidden_size, dtype=torch.bfloat16)
    d_y_buffer, d_y_buffer_handle, d_y_buffer_ptrs = allocate_buffer(num_local_tokens, hidden_size, dtype=torch.bfloat16)
    d_x_routed_buffer, d_x_routed_buffer_handle, d_x_routed_buffer_ptrs = allocate_buffer(num_local_tokens * topk, hidden_size, dtype=torch.bfloat16)
    router_weight_buffer, router_weight_buffer_handle, router_weight_buffer_ptrs = allocate_buffer(num_local_tokens, topk, dtype=torch.float32)
    d_router_weight_buffer, d_router_weight_buffer_handle, d_router_weight_buffer_ptrs = allocate_buffer(num_local_tokens, topk, dtype=torch.float32)

    all_gather_top_experts_buffer, all_gather_top_experts_buffer_handle, _ = allocate_buffer(ep_size, num_local_tokens, topk, dtype=torch.int32)
    all_gather_top_experts_buffer_multicast_ptr = int(
        all_gather_top_experts_buffer.data_ptr()
        if all_gather_top_experts_buffer_handle is None
        else all_gather_top_experts_buffer_handle.multicast_ptr
    )

    barrier_buffer, barrier_buffer_handle, barrier_buffer_ptrs = allocate_buffer(1, dtype=torch.int32, zero=True)
    barrier_buffer_multicast_ptr = int(
        barrier_buffer.data_ptr()
        if barrier_buffer_handle is None
        else barrier_buffer_handle.multicast_ptr
    )
    barrier_target = torch.zeros(1, dtype=torch.int32, device=device)
    slot_flags, slot_flags_handle, slot_flags_ptrs = allocate_buffer(num_local_tokens * topk, dtype=torch.uint8, zero=True)

    dist.barrier(group=group, async_op=True, device_ids=[device_index]).block_current_stream()

    workspace = MegaMoKWorkspace(
        group_name=group_name, ep_rank=ep_rank, ep_size=ep_size, device=device,
        num_local_tokens=num_local_tokens, hidden_size=hidden_size, topk=topk,
        schedule_capacity=schedule_capacity,
        x_buffer=x_buffer, x_buffer_handle=x_buffer_handle, x_buffer_ptrs=x_buffer_ptrs,
        combine_buffer=combine_buffer, combine_buffer_handle=combine_buffer_handle,
        combine_buffer_ptrs=combine_buffer_ptrs,
        d_y_buffer=d_y_buffer, d_y_buffer_handle=d_y_buffer_handle,
        d_y_buffer_ptrs=d_y_buffer_ptrs,
        d_x_routed_buffer=d_x_routed_buffer, d_x_routed_buffer_handle=d_x_routed_buffer_handle,
        d_x_routed_buffer_ptrs=d_x_routed_buffer_ptrs,
        router_weight_buffer=router_weight_buffer,
        router_weight_buffer_handle=router_weight_buffer_handle,
        router_weight_buffer_ptrs=router_weight_buffer_ptrs,
        d_router_weight_buffer=d_router_weight_buffer,
        d_router_weight_buffer_handle=d_router_weight_buffer_handle,
        d_router_weight_buffer_ptrs=d_router_weight_buffer_ptrs,
        all_gather_top_experts_buffer=all_gather_top_experts_buffer,
        all_gather_top_experts_buffer_handle=all_gather_top_experts_buffer_handle,
        all_gather_top_experts_buffer_multicast_ptr=all_gather_top_experts_buffer_multicast_ptr,
        barrier_buffer=barrier_buffer, barrier_buffer_handle=barrier_buffer_handle,
        barrier_buffer_ptrs=barrier_buffer_ptrs,
        barrier_buffer_multicast_ptr=barrier_buffer_multicast_ptr,
        barrier_target=barrier_target,
        slot_flags=slot_flags, slot_flags_handle=slot_flags_handle, slot_flags_ptrs=slot_flags_ptrs,
    )
    return workspace


def get_workspace(
    config: MegaMoKConfig,
    group: dist.ProcessGroup,
    *,
    device: torch.device,
    num_local_tokens: int,
    hidden_size: int,
    topk: int,
) -> MegaMoKWorkspace:
    """Returns a cached workspace, creating and caching one if absent.

    Matching calls share communication buffers and counters. Use ``create_workspace`` for a separate
    owner, and order all uses (including CUDA graph replays) of the same workspace on every EP rank.

    Inputs:
        config:           MegaMoKConfig
        group:            torch.distributed.ProcessGroup
        device:           torch.device
        num_local_tokens: int
        hidden_size:      int
        topk:             int

    Outputs:
        workspace: MegaMoKWorkspace
    """
    validate_workspace_args(
        config,
        group,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_size,
        topk=topk,
    )

    device_index = device.index if device.index is not None else torch.cuda.current_device()
    device = torch.device("cuda", device_index)
    group_name = group.group_name
    ep_size = dist.get_world_size(group=group)
    schedule_capacity_factor = max(2, math.ceil(ep_size * config.schedule_capacity_multiplier))

    cache_key = (group_name, device_index, num_local_tokens, hidden_size, topk, schedule_capacity_factor)
    cached_workspace = _WORKSPACE_CACHE.get(cache_key)
    if cached_workspace is not None:
        return cached_workspace

    workspace = create_workspace(
        config,
        group,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_size,
        topk=topk,
    )
    _WORKSPACE_CACHE[cache_key] = workspace
    return workspace


def clear_workspace_cache() -> None:
    """Clears cached workspaces after all participating ranks synchronize.

    Inputs:
        None

    Outputs:
        None
    """
    for workspace in _WORKSPACE_CACHE.values():
        barrier_all(workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
                    workspace.barrier_buffer_multicast_ptr, workspace.barrier_target)
        torch.cuda.synchronize(workspace.device)
    _WORKSPACE_CACHE.clear()


def build_schedule(
    workspace: MegaMoKWorkspace,
    config: MegaMoKConfig,
    top_experts: torch.Tensor,
    *,
    num_local_experts: int,
) -> MegaMoKSchedule:
    """All-gathers routing choices and builds this rank's padded expert schedule.

    Inputs:
        workspace:         MegaMoKWorkspace
        config:            MegaMoKConfig
        top_experts:       int32 or int64 [num_local_tokens, topk]
        num_local_experts: int

    Outputs:
        schedule: MegaMoKSchedule
    """
    if not isinstance(workspace, MegaMoKWorkspace):
        raise TypeError("workspace must be a MegaMoKWorkspace")
    if not isinstance(config, MegaMoKConfig):
        raise TypeError("config must be a MegaMoKConfig")
    device_properties = torch.cuda.get_device_properties(workspace.device)
    if (type(config.minibatch_size) is not int or config.minibatch_size <= 0
            or config.minibatch_size % 256 != 0):
        raise ValueError("minibatch_size must be positive and divisible by 256")
    if (type(config.macrobatch_size) is not int or config.macrobatch_size <= 0
            or config.macrobatch_size % config.minibatch_size != 0):
        raise ValueError("macrobatch_size must be a positive multiple of minibatch_size")
    if (type(config.all_gather_top_experts_chunk_bytes) is not int
            or config.all_gather_top_experts_chunk_bytes <= 0
            or config.all_gather_top_experts_chunk_bytes % 16 != 0):
        raise ValueError("all_gather_top_experts_chunk_bytes must be a positive multiple of 16")
    if (config.all_gather_top_experts_chunk_bytes + 1024
            > device_properties.shared_memory_per_block_optin):
        raise ValueError("all_gather_top_experts_chunk_bytes exceeds device dynamic shared-memory capacity")
    route_buffer_bytes = workspace.num_local_tokens * workspace.topk * 4
    if route_buffer_bytes % config.all_gather_top_experts_chunk_bytes != 0:
        raise ValueError("all_gather_top_experts_chunk_bytes must divide one rank's route-buffer bytes")
    if not top_experts.is_cuda or top_experts.device != workspace.device:
        raise ValueError("top_experts must be on the workspace CUDA device")
    if top_experts.dtype not in (torch.int32, torch.int64):
        raise TypeError("top_experts must have dtype torch.int32 or torch.int64")
    if not top_experts.is_contiguous():
        raise ValueError("top_experts must be contiguous")
    if tuple(top_experts.shape) != (workspace.num_local_tokens, workspace.topk):
        raise ValueError("top_experts must have shape (num_local_tokens, topk)")
    if type(num_local_experts) is not int or num_local_experts <= 0:
        raise ValueError("num_local_experts must be a positive integer")

    top_experts_int32 = (
        top_experts if top_experts.dtype == torch.int32 else top_experts.to(torch.int32)
    )
    all_gather_top_experts(
        top_experts_int32, workspace.all_gather_top_experts_buffer,
        workspace.all_gather_top_experts_buffer_multicast_ptr, workspace.ep_rank,
        config.all_gather_top_experts_chunk_bytes,
    )
    barrier_all(workspace.barrier_buffer, workspace.barrier_buffer_ptrs,
                workspace.barrier_buffer_multicast_ptr, workspace.barrier_target)
    (schedule_peer_rank, schedule_peer_token_idx,
     num_tokens, tokens_per_expert) = schedule(
        workspace.all_gather_top_experts_buffer, num_local_experts,
        workspace.schedule_capacity, workspace.ep_rank)
    dedup = None
    if config.rank_dedup:
        dedup = dedup_schedule(
            schedule_peer_rank, schedule_peer_token_idx, num_tokens, workspace.ep_size,
            workspace.num_local_tokens, workspace.topk, num_local_experts, config.minibatch_size)
    return MegaMoKSchedule(
        peer_rank=schedule_peer_rank, peer_token_idx=schedule_peer_token_idx,
        num_tokens=num_tokens, tokens_per_expert=tokens_per_expert,
        top_experts=top_experts_int32, dedup=dedup,
    )


def validate_inputs(
    config: MegaMoKConfig,
    workspace: MegaMoKWorkspace,
    schedule: MegaMoKSchedule,
    x: torch.Tensor,
    router_weights: torch.Tensor | None = None,
    grad_output: torch.Tensor | None = None,
) -> None:
    """Validates runtime inputs against the workspace and schedule.

    Inputs:
        config:         MegaMoKConfig
        workspace:      MegaMoKWorkspace
        schedule:       MegaMoKSchedule
        x:              bfloat16 [num_local_tokens, hidden_size]
        router_weights: float32 [num_local_tokens, topk] | None
        grad_output:    bfloat16 [num_local_tokens, hidden_size] | None

    Outputs:
        None
    """
    if not isinstance(config, MegaMoKConfig):
        raise TypeError("config must be a MegaMoKConfig")
    if not isinstance(workspace, MegaMoKWorkspace):
        raise TypeError("workspace must be a MegaMoKWorkspace")
    if not isinstance(schedule, MegaMoKSchedule):
        raise TypeError("schedule must be a MegaMoKSchedule")
    expected_activation_shape = (workspace.num_local_tokens, workspace.hidden_size)
    tensors = [("x", x, torch.bfloat16, expected_activation_shape)]
    if grad_output is not None:
        tensors.append(("grad_output", grad_output, torch.bfloat16, expected_activation_shape))
    if router_weights is not None:
        tensors.append(("router_weights", router_weights, torch.float32, (workspace.num_local_tokens, workspace.topk)))
    tensors.append(("schedule.top_experts", schedule.top_experts, torch.int32,
                    (workspace.num_local_tokens, workspace.topk)))
    for tensor_name, tensor, expected_dtype, expected_shape in tensors:
        if not tensor.is_cuda or tensor.device != workspace.device or tensor.dtype != expected_dtype or not tensor.is_contiguous():
            raise ValueError(f"{tensor_name} must be contiguous {expected_dtype} on the workspace CUDA device")
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(f"{tensor_name} shape does not match the workspace")
    if schedule.peer_rank.numel() != workspace.schedule_capacity:
        raise ValueError("schedule capacity does not match the workspace")


def forward(
    config: MegaMoKConfig,
    workspace: MegaMoKWorkspace,
    schedule: MegaMoKSchedule,
    x: torch.Tensor,
    router_weights: torch.Tensor,
    shared_gate_weights: torch.Tensor,
    shared_up_weights: torch.Tensor,
    shared_down_weights: torch.Tensor,
    routed_gate_weights: torch.Tensor | SplitRoutedWeight,
    routed_up_weights: torch.Tensor | SplitRoutedWeight,
    routed_down_weights: torch.Tensor | SplitRoutedWeight,
    swiglu_limit: float | None = None,
    *,
    shared_output_gate_weight: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    MegaMoKForwardContext,
]:
    """Runs the MoE forward pass.

    Routed weights are BF16 and use one of two representations:
      * ``torch.Tensor``: contiguous single-grouped payload.
      * ``SplitRoutedWeight``: pointer-backed non-single payloads stored
        in independent per-expert allocations.

    Inputs:
        config:              MegaMoKConfig
        workspace:           MegaMoKWorkspace
        schedule:            MegaMoKSchedule
        x:                   bfloat16 [num_local_tokens, hidden_size]
        router_weights:      float32 [num_local_tokens, topk]
        shared_gate_weights: bfloat16 [intermediate_size, hidden_size]
        shared_up_weights:   bfloat16 [intermediate_size, hidden_size]
        shared_down_weights: bfloat16 [hidden_size, intermediate_size]
        routed_gate_weights: bfloat16 [num_local_experts, intermediate_size, hidden_size]
        routed_up_weights:   bfloat16 [num_local_experts, intermediate_size, hidden_size]
        routed_down_weights: bfloat16 [num_local_experts, hidden_size, intermediate_size]
        swiglu_limit:        float | None
        shared_output_gate_weight: optional BF16 [1, H] output gate

    Outputs:
        output:          bfloat16 [num_local_tokens, hidden_size]
        forward_context: MegaMoKForwardContext
    """
    validate_inputs(config, workspace, schedule, x, router_weights)
    from . import warp_specialized

    return warp_specialized.forward(config, workspace, schedule, x, router_weights, shared_gate_weights,
                                    shared_up_weights, shared_down_weights, routed_gate_weights,
                                    routed_up_weights, routed_down_weights, swiglu_limit,
                                    shared_output_gate_weight=shared_output_gate_weight)


def backward(
    config: MegaMoKConfig,
    workspace: MegaMoKWorkspace,
    schedule: MegaMoKSchedule,
    forward_context: MegaMoKForwardContext,
    grad_output: torch.Tensor,
    x: torch.Tensor,
    router_weights: torch.Tensor,
    shared_gate_weights: torch.Tensor,
    shared_up_weights: torch.Tensor,
    shared_down_weights: torch.Tensor,
    routed_gate_weights: torch.Tensor | SplitRoutedWeight,
    routed_up_weights: torch.Tensor | SplitRoutedWeight,
    routed_down_weights: torch.Tensor | SplitRoutedWeight,
    swiglu_limit: float | None = None,
    main_grads: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None = None,
    main_grad_storage_tables: tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]
    | None = None,
    *,
    shared_output_gate_weight: torch.Tensor | None = None,
    shared_output_gate_main_grad: torch.Tensor | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
]:
    """Runs the MoE backward pass.

    Routed weights are BF16: contiguous weights use ``torch.Tensor`` and
    pointer-backed non-single weights use ``SplitRoutedWeight``.

    Inputs:
        config:              MegaMoKConfig
        workspace:           MegaMoKWorkspace
        schedule:            MegaMoKSchedule
        forward_context:     MegaMoKForwardContext
        grad_output:         bfloat16 [num_local_tokens, hidden_size]
        x:                   bfloat16 [num_local_tokens, hidden_size]
        router_weights:      float32 [num_local_tokens, topk]
        shared_gate_weights: bfloat16 [intermediate_size, hidden_size]
        shared_up_weights:   bfloat16 [intermediate_size, hidden_size]
        shared_down_weights: bfloat16 [hidden_size, intermediate_size]
        routed_gate_weights: bfloat16 [num_local_experts, intermediate_size, hidden_size]
        routed_up_weights:   bfloat16 [num_local_experts, intermediate_size, hidden_size]
        routed_down_weights: bfloat16 [num_local_experts, hidden_size, intermediate_size]
        swiglu_limit:        float | None
        main_grads:          optional BF16/FP32 buffers in MegaMoK's ABI order:
                             shared gate, routed gate, shared up, routed up,
                             shared down, routed down. If provided, wgrad is
                             accumulated in-place instead of returned freshly.
        main_grad_storage_tables:
                             None for contiguous single-grouped main grads;
                             for non-single weights, pointer tables ordered
                             as routed gate, routed up, routed down. Gate/up may
                             share the same combined-FC1 table.
        shared_output_gate_weight: the same unchanged BF16 [1, H] weight passed to forward, or None
        shared_output_gate_main_grad: optional BF16/FP32 [1, H] additive accumulation buffer

    Outputs:
        The six returned weight-gradient entries are fresh gradients when
        ``main_grads is None``; otherwise they alias the supplied accumulation
        buffers. For split weights, routed entries are representative tensors
        while the storage tables address every expert buffer.

        d_x:                   bfloat16 [num_local_tokens, hidden_size]
        d_router_weights:      float32 [num_local_tokens, topk]
        d_routed_gate_weights: bfloat16 [num_local_experts, intermediate_size, hidden_size]
        d_routed_up_weights:   bfloat16 [num_local_experts, intermediate_size, hidden_size]
        d_routed_down_weights: bfloat16 [num_local_experts, hidden_size, intermediate_size]
        d_shared_gate_weights: bfloat16 [intermediate_size, hidden_size]
        d_shared_up_weights:   bfloat16 [intermediate_size, hidden_size]
        d_shared_down_weights: bfloat16 [hidden_size, intermediate_size]
        d_shared_output_gate_weight: fresh float32 [1, H], or an alias of the
                                    BF16/FP32 accumulation buffer; None for ungated
    """
    validate_inputs(config, workspace, schedule, x, router_weights, grad_output)
    if not isinstance(forward_context, MegaMoKForwardContext):
        raise TypeError("forward_context must be a MegaMoKForwardContext")
    from . import warp_specialized

    return warp_specialized.backward(config, workspace, schedule, forward_context, grad_output, x,
                                     router_weights, shared_gate_weights, shared_up_weights,
                                     shared_down_weights, routed_gate_weights, routed_up_weights,
                                     routed_down_weights, swiglu_limit, main_grads, main_grad_storage_tables)
