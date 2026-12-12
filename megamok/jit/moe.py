"""Shapes, workspaces and launches for the warp-specialized MoE kernels.

The row table fixes each routed row's location. Forward saves BF16 gate/up
before clamping; backward rebuilds the weighted activation from that context.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist

from .compiler import NO_CLAMP, build, target_arch

_BLOCK_N = 128
_BLOCK_K = 64
_EXPERT_PADDING = 256


@dataclass(frozen=True)
class MoEShape:
    """Compile-time shape of one warp-specialized kernel specialization."""

    num_max_tokens_per_rank: int
    hidden_size: int
    intermediate_size: int
    num_experts: int
    topk: int
    num_ranks: int
    num_sms: int
    num_max_rows: int  # row capacity of the row-table-layout pools (the macrobatch size)
    activation_clamp: float | None = None
    fast_math: bool = False
    block_m: int = 64
    num_stages: int = 4
    experts_per_wave: int = 0  # local experts per L1 -> L2 wave; 0 = all of them in one wave
    num_epilogue_threads: int = 128  # 128 or 256 (two epilogue warpgroups)

    def __post_init__(self):
        if self.num_experts % self.num_ranks:
            raise ValueError("num_experts must be divisible by the EP size")
        if self.hidden_size % _BLOCK_N or self.intermediate_size % _BLOCK_K:
            raise ValueError(f"the warp-specialized engine requires hidden_size % {_BLOCK_N} == 0 and "
                             f"intermediate % {_BLOCK_K} == 0")
        if _EXPERT_PADDING % self.block_m or self.block_m % 32:
            raise ValueError("block_m must be a multiple of 32 dividing 256")
        if self.num_max_rows <= 0 or self.num_max_rows % _EXPERT_PADDING:
            raise ValueError("num_max_rows must be a positive multiple of 256")
        if self.num_sms <= 0 or self.num_sms % 2:
            raise ValueError("the warp-specialized engine launches 2-CTA clusters and needs an even num_sms")
        if self.topk > 32:
            raise ValueError("the warp-specialized engine supports top-k <= 32")
        if self.experts_per_wave < 0 or (self.num_experts // self.num_ranks) % (self.experts_per_wave or 1):
            raise ValueError("experts_per_wave must divide the local expert count")
        if self.activation_clamp is not None and not 0 < self.activation_clamp < NO_CLAMP:
            raise ValueError(f"invalid activation clamp {self.activation_clamp}")
        if self.num_epilogue_threads not in (128, 256) or self.block_m % (self.num_epilogue_threads // 128 * 32):
            raise ValueError("num_epilogue_threads must be 128 or 256 (256 needs block_m % 64 == 0)")

    @property
    def num_local_experts(self) -> int:
        return self.num_experts // self.num_ranks

    def compile_definitions(self) -> list[str]:
        clamp = NO_CLAMP if self.activation_clamp is None else float(self.activation_clamp)
        return [
            f"-DMEGAMOK_NUM_MAX_TOKENS_PER_RANK={self.num_max_tokens_per_rank}",
            f"-DMEGAMOK_HIDDEN={self.hidden_size}",
            f"-DMEGAMOK_INTERMEDIATE={self.intermediate_size}",
            f"-DMEGAMOK_NUM_EXPERTS={self.num_experts}",
            f"-DMEGAMOK_TOPK={self.topk}",
            f"-DMEGAMOK_EXPERTS_PER_WAVE={self.experts_per_wave or self.num_local_experts}",
            f"-DMEGAMOK_NUM_MAX_ROWS={self.num_max_rows}",
            f"-DMEGAMOK_NUM_SMS={self.num_sms}",
            f"-DMEGAMOK_NUM_RANKS={self.num_ranks}",
            f"-DMEGAMOK_FAST_MATH={'true' if self.fast_math else 'false'}",
            f"-DMEGAMOK_ACTIVATION_CLAMP={clamp!r}f",
            f"-DMEGAMOK_BLOCK_M={self.block_m}",
            f"-DMEGAMOK_NUM_STAGES={self.num_stages}",
            f"-DMEGAMOK_NUM_EPILOGUE_THREADS={self.num_epilogue_threads}",
        ]


_EXTENSIONS: dict = {}


def load_forward(shape: MoEShape, cutlass_dir: str | None = None, verbose: bool = False):
    """JIT-build (once per shape, architecture and source tree) and return the forward kernel's module."""
    key = (shape, target_arch())
    if key not in _EXTENSIONS:
        _EXTENSIONS[key] = build("moe_forward", shape, shape.compile_definitions(), cutlass_dir, verbose)
    return _EXTENSIONS[key]


def _byte_view(buffer: torch.Tensor, offset: int, dtype: torch.dtype, shape) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= dim
    nbytes = numel * torch.empty((), dtype=dtype).element_size()
    return buffer[offset:offset + nbytes].view(dtype).view(*shape)


def _validate_workspace_device(shape: MoEShape, ep_group: dist.ProcessGroup, device: torch.device) -> None:
    if dist.get_world_size(ep_group) != shape.num_ranks:
        raise RuntimeError("warp-specialized workspace: EP group size does not match the kernel shape")
    device_sms = torch.cuda.get_device_properties(device).multi_processor_count
    if shape.num_sms > device_sms:
        raise ValueError(f"num_sms must not exceed the device SM count ({device_sms}), got {shape.num_sms}")


class ForwardWorkspace:
    """One rank's symmetric buffer (inputs + combine slots) and the per-shape scratch."""

    def __init__(self, ext, shape: MoEShape, ep_group: dist.ProcessGroup, device: torch.device):
        import torch.distributed._symmetric_memory as symm_mem

        _validate_workspace_device(shape, ep_group, device)
        self.ext, self.shape, self.ep_group, self.device = ext, shape, ep_group, device
        self.rank = dist.get_rank(ep_group)
        if ext.block_m() != shape.block_m:
            raise RuntimeError("warp-specialized forward: extension BLOCK_M does not match the shape")
        total, x_off, topk_idx_off, topk_w_off, _combine_off = ext.layout()
        self.buffer = symm_mem.empty(total, dtype=torch.uint8, device=device)
        self.buffer.zero_()  # barrier header must start at zero on every rank
        torch.cuda.synchronize(device)
        enable_for_group = getattr(symm_mem, "enable_symm_mem_for_group", None)
        if enable_for_group is not None:
            enable_for_group(ep_group.group_name)
        handle = symm_mem.rendezvous(self.buffer, ep_group.group_name)
        self.peer_ptrs = [int(ptr) for ptr in handle.buffer_ptrs]
        dist.barrier(group=ep_group)

        n, k, h, i = shape.num_max_tokens_per_rank, shape.topk, shape.hidden_size, shape.intermediate_size
        rows = shape.num_max_rows
        self.x = _byte_view(self.buffer, x_off, torch.bfloat16, (n, h))
        self.topk_idx = _byte_view(self.buffer, topk_idx_off, torch.int64, (n, k))
        self.topk_w = _byte_view(self.buffer, topk_w_off, torch.float32, (n, k))
        self.hidden = torch.empty(rows, i, dtype=torch.bfloat16, device=device)
        blocks = (rows + n) // shape.block_m  # routed rows, then the shared expert's (one per token)
        # Up to one pass per local expert when the routed rows exceed the pool (allow_multi_pass); one zero_()
        # clears all arrival arrays: [l1 counts (passes x blocks) | l2 done | pass done | l2 masks (int64)]
        passes = shape.num_local_experts
        l2_start = (passes * blocks + blocks + passes + 1) // 2 * 2
        self._arrival = torch.zeros(l2_start + 2 * passes * blocks, dtype=torch.int32, device=device)
        self.l1_arrival = self._arrival[:passes * blocks]
        self.l2_done = self._arrival[passes * blocks:passes * blocks + blocks]
        self.pass_done = self._arrival[passes * blocks + blocks:passes * blocks + blocks + passes]
        self.l2_arrival = self._arrival[l2_start:l2_start + 2 * passes * blocks].view(torch.int64)
        self.y_rows = None  # pre-reduced / deferred-combine scratch, allocated on first use
        self.x_routed_scratch = None  # x_routed when the context does not keep it (save_x_routed=False)
        self.dbg = torch.empty(0, dtype=torch.uint8, device=device)

    def _check_ptrs(self, w_ptrs):
        if w_ptrs is None:
            return None, None
        if any(len(p) != self.shape.num_local_experts for p in w_ptrs):
            raise ValueError("warp-specialized forward: one weight address per local expert")
        return [int(p) for p in w_ptrs[0]], [int(p) for p in w_ptrs[1]]

    @torch.no_grad()
    def forward(self, x, topk_idx, topk_w, w1, w2, schedule_peer_rank, schedule_peer_token_idx,
                tokens_per_expert, num_rows, dedup=None, pre_reduce: bool = False, shared=None, w_ptrs=None,
                deferred_combine: bool = False, allow_multi_pass: bool = False, save_x_routed: bool = True):
        """Routed MoE forward on the row table.

        Args:
            x: [T, H] BF16 tokens of this rank. topk_idx: [T, K] int32 / int64 global expert ids (-1 unused).
            topk_w: [T, K] FP32 router weights. w1: [E_local, 2I, H] BF16 (gate rows, then up rows per
            expert). w2: [E_local, H, I] BF16. The rest is the row table (int32): peer rank and
            token * K + k per row, padded rows per local expert, and the padded row total. ``dedup`` is
            the ``dedup_schedule`` output (schedule.dedup): each (source rank, token) is pulled once.
            ``pre_reduce`` (needs ``dedup``): the expert outputs of a (token, rank) pair are summed on the
            expert side and pushed as one row. ``deferred_combine``: the L2 epilogue keeps every row's
            output local and the dispatch warps push the rows to their source ranks as their M blocks finish,
            so NVLink back-pressure does not stall the epilogue (same output, bitwise). ``allow_multi_pass``:
            more routed rows than ``num_max_rows`` run in passes of whole experts through the pool (per-row
            pulls and combine; the returned context is then the last pass's, for a backward that replays the
            others); without it they are a device-side error. ``save_x_routed=False``: x_routed goes to a
            scratch shared by all calls and None is returned in its place (the backward kernel then pulls the tokens
            again; saves rows x H x 2 bytes per call). ``shared`` = (w1 [2I, H], w2 [H, I]) runs the shared expert in
            the kernel (its tokens are this rank's; y then includes it). ``w_ptrs`` = (FC1 addresses, FC2
            addresses) of experts in separate allocations, [2I, H] and [H, I] each (w1 / w2 are then not read).
        Returns:
            y [T, H] BF16 (routed experts, plus the shared expert when given), x_routed [rows, H], gate [rows, I],
            up [rows, I], the router weight of every row [rows] (FP32) and, with ``shared``, the shared
            expert's gate, up and hidden [T, I] (else None): the forward context for the backward.
        """
        s = self.shape
        num_tokens = x.shape[0]
        if num_tokens > s.num_max_tokens_per_rank:
            raise RuntimeError("warp-specialized forward: more tokens than num_max_tokens_per_rank")
        self.x[:num_tokens].copy_(x)
        self.topk_idx[:num_tokens].copy_(topk_idx)
        self.topk_w[:num_tokens].copy_(topk_w)
        self._arrival.zero_()
        y = torch.empty(num_tokens, s.hidden_size, dtype=torch.bfloat16, device=self.device)
        if save_x_routed:
            x_routed = torch.empty(s.num_max_rows, s.hidden_size, dtype=torch.bfloat16, device=self.device)
        else:
            if self.x_routed_scratch is None:
                self.x_routed_scratch = torch.empty(s.num_max_rows, s.hidden_size, dtype=torch.bfloat16,
                                                    device=self.device)
            x_routed = self.x_routed_scratch
        pool_rows = s.num_max_rows + (s.num_max_tokens_per_rank if shared is not None else 0)
        gate_pool = torch.empty(pool_rows, s.intermediate_size, dtype=torch.bfloat16, device=self.device)
        up_pool = torch.empty_like(gate_pool)
        gate, up = gate_pool[:s.num_max_rows], up_pool[:s.num_max_rows]
        shared_args = shared_out = None
        if shared is not None:
            if num_tokens % s.block_m:
                raise ValueError("warp-specialized forward: the in-kernel shared expert needs "
                                 f"num_tokens % {s.block_m} == 0")
            hidden_shared = torch.empty(s.num_max_tokens_per_rank, s.intermediate_size, dtype=torch.bfloat16,
                                        device=self.device)
            shared_args = [shared[0].contiguous(), shared[1].contiguous(), hidden_shared]
            shared_out = (gate_pool[s.num_max_rows:s.num_max_rows + num_tokens],
                          up_pool[s.num_max_rows:s.num_max_rows + num_tokens], hidden_shared[:num_tokens])
        row_weights = torch.empty(s.num_max_rows, dtype=torch.float32, device=self.device)
        if pre_reduce and deferred_combine:
            raise ValueError("warp-specialized forward: choose the pre-reduced or the deferred combine, not both")
        if pre_reduce and dedup is None:
            raise ValueError("warp-specialized forward: the pre-reduced combine needs the dedup metadata")
        local_y = pre_reduce or deferred_combine
        if local_y and self.y_rows is None:
            self.y_rows = torch.empty(s.num_max_rows, s.hidden_size, dtype=torch.bfloat16, device=self.device)
        self.ext.launch(y, self.peer_ptrs, self.rank, schedule_peer_rank, schedule_peer_token_idx,
                        tokens_per_expert, num_rows, row_weights, self.l1_arrival, self.l2_arrival,
                        x_routed, self.hidden, gate_pool, up_pool, w1, w2, None if dedup is None else list(dedup),
                        self.l2_done if local_y else None, self.y_rows if local_y else None, deferred_combine,
                        allow_multi_pass, self.pass_done, num_tokens, shared_args,
                        *self._check_ptrs(w_ptrs), self.dbg)
        if not save_x_routed:
            x_routed = None
        if shared is None:
            return y, x_routed, gate, up, row_weights
        return (y, x_routed, gate, up, row_weights, *shared_out)


_BWD_EXTENSIONS: dict = {}


def load_backward(shape: MoEShape, cutlass_dir: str | None = None, verbose: bool = False):
    """JIT-build the backward kernel for ``shape`` (same tile parameters as the forward)."""
    key = (shape, target_arch())
    if key not in _BWD_EXTENSIONS:
        _BWD_EXTENSIONS[key] = build("moe_backward", shape, shape.compile_definitions(), cutlass_dir, verbose)
    return _BWD_EXTENSIONS[key]


class BackwardWorkspace:
    """Symmetric buffer (dO, top-k ids, d_router_weights, combine slots) and scratch of the backward kernel."""

    def __init__(self, ext, shape: MoEShape, ep_group: dist.ProcessGroup, device: torch.device):
        import torch.distributed._symmetric_memory as symm_mem

        _validate_workspace_device(shape, ep_group, device)
        self.ext, self.shape, self.ep_group, self.device = ext, shape, ep_group, device
        self.rank = dist.get_rank(ep_group)
        total, grad_out_off, topk_idx_off, d_router_off, _, x_off, topk_w_off = ext.layout()
        self.buffer = symm_mem.empty(total, dtype=torch.uint8, device=device)
        self.buffer.zero_()
        torch.cuda.synchronize(device)
        handle = symm_mem.rendezvous(self.buffer, ep_group.group_name)
        self.peer_ptrs = [int(ptr) for ptr in handle.buffer_ptrs]
        dist.barrier(group=ep_group)
        n, k, h, i = shape.num_max_tokens_per_rank, shape.topk, shape.hidden_size, shape.intermediate_size
        rows = shape.num_max_rows
        self.grad_out = _byte_view(self.buffer, grad_out_off, torch.bfloat16, (n, h))
        self.topk_idx = _byte_view(self.buffer, topk_idx_off, torch.int64, (n, k))
        self.d_router = _byte_view(self.buffer, d_router_off, torch.float32, (n, k))
        # The forward's tokens and router weights, for passes that replay their forward context
        self.x = _byte_view(self.buffer, x_off, torch.bfloat16, (n, h))
        self.topk_w = _byte_view(self.buffer, topk_w_off, torch.float32, (n, k))
        bf16 = dict(dtype=torch.bfloat16, device=device)
        all_rows = rows + n  # routed rows, then the shared expert's (one per token)
        self.dy = torch.empty(rows, h, **bf16)
        self.dg = torch.empty(all_rows, i, **bf16)
        self.du = torch.empty(all_rows, i, **bf16)
        self.hp = torch.empty(all_rows, i, **bf16)
        self.dx = torch.empty(all_rows, h, **bf16)
        self.ds_parts = torch.empty(all_rows, i // 128, dtype=torch.float32, device=device)
        self.x_routed = None  # scratch for the tokens when the forward context does not keep them
        # [dy arrival | DgradDown done | DgradUp done | x arrival | replay done] per pass, then the passes' done counts
        self.num_passes = shape.num_local_experts
        self.counters = torch.zeros(5 * self.num_passes * (all_rows // shape.block_m) + self.num_passes,
                                    dtype=torch.int32, device=device)

    @torch.no_grad()
    def backward(self, grad_out, topk_idx, x_routed, gate, up, row_weights, w1, w2, schedule_peer_rank,
                 schedule_peer_token_idx, tokens_per_expert, num_rows, dedup, d_w1=None, d_w2=None, shared=None,
                 w_ptrs=None, d_w_ptrs=None, deferred_combine: bool = False, x=None, topk_weights=None,
                 allow_multi_pass: bool = False):
        """Routed MoE backward on the row table and the forward kernel context.

        Returns d_x [T, H] BF16 (routed part), d_router_weights [T, K] FP32 and the FP32 weight
        gradients d_w1 [E_local, 2I, H] and d_w2 [E_local, H, I]: accumulated into the given buffers, or
        fresh ones. ``shared`` = (x [T, H], gate_shared [T, I], up_shared [T, I], w1 [2I, H], w2 [H, I],
        d_w1 [2I, H] FP32 or None, d_w2 [H, I] FP32 or None) runs the shared expert in the kernel: d_x then includes
        it, and its weight gradients are returned after the routed ones. ``w_ptrs``: per-expert weight addresses
        (see ``forward``); ``d_w_ptrs``: CUDA int64 [2, E_local] of per-expert FP32 gradient buffers ([2I, H] and
        [H, I]) the routed weight gradients accumulate into (d_w1 / d_w2 are then not used).
        ``deferred_combine``: the dispatch warps push the routed rows' dx (see ``forward``; same result).
        ``x_routed=None`` (a forward with save_x_routed=False; needs ``x``): the kernel pulls every row's token
        again into its own scratch. ``allow_multi_pass`` (with the forward's ``x`` [T, H] BF16 and ``topk_weights``
        [T, K] FP32): the context
        of a forward that ran in passes (allow_multi_pass there) -- the last pass is processed from it, the
        others replay their forward context first (pull x again, recompute gate / up), which rewrites the
        context tensors (one backward per forward). Without it, more routed rows than the pool are an error.
        """
        s = self.shape
        num_tokens = grad_out.shape[0]
        self.grad_out[:num_tokens].copy_(grad_out)
        self.topk_idx[:num_tokens].copy_(topk_idx)
        pull_x = x_routed is None
        if pull_x:
            if x is None:
                raise ValueError("warp-specialized backward: without x_routed it needs the forward's x")
            if self.x_routed is None:
                self.x_routed = torch.empty(s.num_max_rows, s.hidden_size, dtype=torch.bfloat16, device=self.device)
            x_routed = self.x_routed
        if allow_multi_pass and topk_weights is None:
            raise ValueError("warp-specialized backward: allow_multi_pass needs the forward's x and topk_weights")
        if allow_multi_pass or pull_x:
            if x is None:
                raise ValueError("warp-specialized backward: allow_multi_pass needs the forward's x and topk_weights")
            self.x[:num_tokens].copy_(x)
        if allow_multi_pass:
            self.topk_w[:num_tokens].copy_(topk_weights)
        self.d_router[:num_tokens].zero_()
        self.counters.zero_()
        le = s.num_local_experts
        if d_w_ptrs is not None:
            d_w1 = d_w2 = torch.empty(0, dtype=torch.float32, device=self.device)  # gradients go through d_w_ptrs
        if d_w1 is None:
            d_w1 = torch.zeros(le, 2 * s.intermediate_size, s.hidden_size, dtype=torch.float32, device=self.device)
        if d_w2 is None:
            d_w2 = torch.zeros(le, s.hidden_size, s.intermediate_size, dtype=torch.float32, device=self.device)
        w1_ptrs, w2_ptrs = (None, None) if w_ptrs is None else (
            [int(p) for p in w_ptrs[0]], [int(p) for p in w_ptrs[1]])
        if w_ptrs is not None and any(len(p) != le for p in w_ptrs):
            raise ValueError("warp-specialized backward: one weight address per local expert")
        d_x = torch.empty(num_tokens, s.hidden_size, dtype=torch.bfloat16, device=self.device)
        shared_args = None
        if shared is not None:
            if num_tokens % s.block_m:
                raise ValueError("warp-specialized backward: the in-kernel shared expert needs "
                                 f"num_tokens % {s.block_m} == 0")
            x, gate_shared, up_shared, sw1, sw2, d_sw1, d_sw2 = shared
            if d_sw1 is None:
                d_sw1 = torch.zeros(2 * s.intermediate_size, s.hidden_size, dtype=torch.float32, device=self.device)
            if d_sw2 is None:
                d_sw2 = torch.zeros(s.hidden_size, s.intermediate_size, dtype=torch.float32, device=self.device)
            shared_args = [x.contiguous(), gate_shared.contiguous(), up_shared.contiguous(), d_sw1, d_sw2,
                           sw1.contiguous(), sw2.contiguous()]
        self.ext.launch([d_x, schedule_peer_rank, schedule_peer_token_idx, tokens_per_expert, num_rows, *dedup,
                         row_weights, gate, up, x_routed, self.dy, self.dg, self.du, self.hp, self.ds_parts, self.dx,
                         d_w1, d_w2, self.counters, w1, w2], self.peer_ptrs, self.rank, num_tokens, shared_args,
                        w1_ptrs, w2_ptrs, d_w_ptrs, deferred_combine, allow_multi_pass, self.num_passes, pull_x)
        if shared is None:
            return d_x, self.d_router[:num_tokens].clone(), d_w1, d_w2
        return d_x, self.d_router[:num_tokens].clone(), d_w1, d_w2, shared_args[3], shared_args[4]


_BWD_WORKSPACES: dict = {}


def get_backward_workspace(shape: MoEShape, ep_group: dist.ProcessGroup, cutlass_dir: str | None = None,
                           *, cache: bool = True):
    """A backward workspace; ``cache=False`` creates caller-owned execution buffers.

    Cached workspaces are shared by shape, EP group and device. Calls and CUDA graph replays using the
    same workspace must be ordered on every EP rank; a separate workspace does not guarantee GPU residency.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    if not cache:
        return BackwardWorkspace(load_backward(shape, cutlass_dir), shape, ep_group, device)
    key = (shape, ep_group.group_name, device.index)
    workspace = _BWD_WORKSPACES.get(key)
    if workspace is None:
        workspace = BackwardWorkspace(load_backward(shape, cutlass_dir), shape, ep_group, device)
        _BWD_WORKSPACES[key] = workspace
    return workspace


_WORKSPACES: dict = {}


def get_forward_workspace(shape: MoEShape, ep_group: dist.ProcessGroup, cutlass_dir: str | None = None,
                          *, cache: bool = True):
    """A forward workspace; ``cache=False`` creates caller-owned execution buffers.

    Cached workspaces are shared by shape, EP group and device. Calls and CUDA graph replays using the
    same workspace must be ordered on every EP rank; a separate workspace does not guarantee GPU residency.
    """
    device = torch.device("cuda", torch.cuda.current_device())
    if not cache:
        return ForwardWorkspace(load_forward(shape, cutlass_dir), shape, ep_group, device)
    key = (shape, ep_group.group_name, device.index)
    workspace = _WORKSPACES.get(key)
    if workspace is None:
        workspace = ForwardWorkspace(load_forward(shape, cutlass_dir), shape, ep_group, device)
        _WORKSPACES[key] = workspace
    return workspace
