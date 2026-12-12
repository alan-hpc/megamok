"""MegaMoK's forward and backward on the warp-specialized engine.

The routed experts run in one persistent launch on the row table (``megamok.jit``): NVLink
dispatch, FC1 + SwiGLU, FC2 and the NVLink combine, every routed row where ``build_schedule`` puts it.
The kernel's pools are the routed forward context (x_routed, gate_routed, up_routed), so either backward
consumes them. The shared expert runs inside the forward kernel
(``ws_shared_in_kernel``) or as three BF16 GEMMs with MegaMoK's (clamped) SwiGLU. Both directions are deterministic.

The kernels are JIT-built per shape on first use (``precompile`` builds them ahead of training).
"""

from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .jit import moe

# The warp-specialized engine's symmetric buffer holds each rank's tokens in blocks of this many rows
_TOKEN_ALIGNMENT = 64


def unsupported(
    workspace,
    x: torch.Tensor,
    shared_gate_weights: torch.Tensor,
    routed_gate_weights,
    routed_up_weights,
    routed_down_weights,
    shared_output_gate_weight=None,
) -> str | None:
    """Why the warp-specialized forward declines this call, or None. Mirrors MoEShape's checks.

    Routed FC1 is accepted as separate gate and up tensors ([E, I, H] each) or, as MCore's
    single-grouped weights pass it, as one combined [E, 2I, H] tensor given for both (``gate is up``)."""
    if not x.is_cuda or torch.cuda.get_device_capability(x.device) not in ((10, 0), (10, 3)):
        return "the warp-specialized engine requires an SM100/SM103 GPU"
    if shared_output_gate_weight is not None:
        return "shared output gate is not supported"
    from .functional import SplitRoutedWeight

    weights = (routed_gate_weights, routed_up_weights, routed_down_weights)
    intermediate, hidden = shared_gate_weights.shape[0], workspace.hidden_size
    if all(isinstance(w, SplitRoutedWeight) for w in weights):
        # MCore's per-expert parameters: one combined [2I, H] FC1 and one [H, I] FC2 per expert, BF16
        if routed_gate_weights is not routed_up_weights:
            return "split routed weights must be BF16 with one combined FC1 per expert"
        if (tuple(routed_gate_weights.data.shape) != (2 * intermediate, hidden)
                or tuple(routed_down_weights.data.shape) != (hidden, intermediate)
                or routed_gate_weights.data.dtype != torch.bfloat16):
            return "split routed weights must be BF16 [2I, H] (FC1) and [H, I] (FC2) per expert"
    elif not all(isinstance(w, torch.Tensor) for w in weights):
        return "routed weights must be BF16 grouped tensors or BF16 SplitRoutedWeight (not MXFP8)"
    elif not all(w.dtype == torch.bfloat16 and w.is_contiguous() for w in weights):
        return "routed weights must be contiguous BF16 tensors"
    else:
        combined = routed_gate_weights is routed_up_weights
        experts = routed_gate_weights.shape[0]
        fc1_shape = (experts, (2 if combined else 1) * intermediate, hidden)
        if tuple(routed_gate_weights.shape) != fc1_shape or tuple(routed_up_weights.shape) != fc1_shape:
            return f"routed FC1 must be {list(fc1_shape)}, got {tuple(routed_gate_weights.shape)}"
        if tuple(routed_down_weights.shape) != (experts, hidden, intermediate):
            return f"routed FC2 must be {[experts, hidden, intermediate]}, got {tuple(routed_down_weights.shape)}"
    if hidden % 128 != 0 or intermediate % 64 != 0:
        return "the warp-specialized engine requires hidden_size % 128 == 0 and intermediate_size % 64 == 0"
    if workspace.topk > 32:
        return "the warp-specialized engine supports top-k <= 32"
    return None


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float | None) -> torch.Tensor:
    g, u = gate.float(), up.float()
    if limit is not None:
        g = g.clamp(max=limit)
        u = u.clamp(min=-limit, max=limit)
    return (F.silu(g) * u).to(torch.bfloat16)


_SHAPES: dict = {}


def _shape(config, workspace, num_local_experts: int, intermediate: int, swiglu_limit: float | None):
    # Cached: every MoE layer of a model asks for the same shape on every forward and backward
    key = (config, workspace.device, workspace.num_local_tokens, workspace.hidden_size, workspace.topk,
           workspace.ep_size, num_local_experts, intermediate, swiglu_limit)
    shape = _SHAPES.get(key)
    if shape is None:
        shape = _SHAPES[key] = _make_shape(config, workspace, num_local_experts, intermediate, swiglu_limit)
    return shape


def _execution_workspace(workspace, shape, group, cutlass_dir, *, backward: bool = False):
    # Keep execution buffers with the caller's workspace, like DeepGEMM's explicit SymmBuffer. Two
    # create_workspace() calls must not silently alias the JIT cache's counters and symmetric buffers.
    key = ("backward" if backward else "forward", shape)
    execution = workspace._warp_specialized_workspaces.get(key)
    if execution is None:
        factory = moe.get_backward_workspace if backward else moe.get_forward_workspace
        execution = factory(shape, group, cutlass_dir, cache=False)
        workspace._warp_specialized_workspaces[key] = execution
    return execution


def _make_shape(config, workspace, num_local_experts: int, intermediate: int, swiglu_limit: float | None):
    device_sms = torch.cuda.get_device_properties(workspace.device).multi_processor_count
    num_sms = config.ws_num_sms
    if type(num_sms) is not int or num_sms < 0 or num_sms % 2 or num_sms > device_sms:
        raise ValueError(f"ws_num_sms must be 0 (all SMs) or an even integer <= {device_sms}, got {num_sms!r}")
    tokens = (workspace.num_local_tokens + _TOKEN_ALIGNMENT - 1) // _TOKEN_ALIGNMENT * _TOKEN_ALIGNMENT
    return moe.MoEShape(
        num_max_tokens_per_rank=tokens,
        hidden_size=workspace.hidden_size,
        intermediate_size=intermediate,
        num_experts=num_local_experts * workspace.ep_size,
        topk=workspace.topk,
        num_ranks=workspace.ep_size,
        num_sms=(num_sms or device_sms) // 2 * 2,
        num_max_rows=config.macrobatch_size,
        activation_clamp=swiglu_limit,
        block_m=config.ws_block_m,
        experts_per_wave=config.ws_experts_per_wave,
        num_epilogue_threads=config.ws_epilogue_threads,
    )


def precompile(config, num_local_tokens: int, hidden_size: int, intermediate_size: int, num_experts: int,
               topk: int, ep_size: int, swiglu_limit: float | None = None) -> list[str]:
    """JIT-build the warp-specialized kernels a layer of this shape will use, before training starts.

    Without it the first forward (and backward) compiles them, several minutes inside the first step. Needs
    the training GPU visible (its architecture and SM count pick the build) but no process group; with
    ``TORCH_EXTENSIONS_DIR`` on a shared disk, later jobs and the other nodes find the builds there. Returns
    the extensions' names.
    """
    workspace = SimpleNamespace(device=torch.device("cuda", torch.cuda.current_device()),
                                num_local_tokens=num_local_tokens, hidden_size=hidden_size, topk=topk,
                                ep_size=ep_size)
    shape = _shape(config, workspace, num_experts // ep_size, intermediate_size, swiglu_limit)
    extensions = [moe.load_forward(shape, config.ws_cutlass_dir),
                  moe.load_backward(shape, config.ws_cutlass_dir)]
    return [ext.__name__ for ext in extensions]


def _dedup(config, workspace, schedule):
    """The rank-dedup metadata of the schedule (built here when the config does not request it)."""
    if schedule.dedup is not None:
        return schedule.dedup
    from . import ops

    return tuple(ops.dedup_schedule(schedule.peer_rank, schedule.peer_token_idx, schedule.num_tokens,
                                    workspace.ep_size, workspace.num_local_tokens, workspace.topk,
                                    schedule.tokens_per_expert.numel(), config.minibatch_size))


def _table_ptrs(table: torch.Tensor, num_experts: int, first: torch.Tensor) -> list[int]:
    """Decode per-expert pointers, caching on the live tensor until it changes."""
    # Inference tensors lack a version counter and cannot safely cache mutations.
    try:
        version = table._version
    except RuntimeError:
        version = None
    key = (table.data_ptr(), table.numel(), num_experts, first.data_ptr(), version)
    cached = getattr(table, "_megamok_decoded_ptrs", None) if version is not None else None
    if cached is None or cached[0] != key:
        raw = table.detach().cpu()
        entry = raw.numel() // num_experts
        if entry * num_experts != raw.numel() or entry % 8:
            raise RuntimeError("warp-specialized engine: unexpected storage-table layout")
        ptrs = [int(raw[e * entry:e * entry + 8].view(torch.int64).item()) for e in range(num_experts)]
        if ptrs[0] != first.data_ptr():
            raise RuntimeError("warp-specialized engine: storage table does not start at the representative tensor")
        if version is not None:
            table._megamok_decoded_ptrs = (key, ptrs)
        return ptrs
    return cached[1]


_DEVICE_PTRS: dict = {}


def _device_ptrs(ptrs_fc1: list[int], ptrs_fc2: list[int], device) -> torch.Tensor:
    key = (tuple(ptrs_fc1), tuple(ptrs_fc2), str(device))
    table = _DEVICE_PTRS.get(key)
    if table is None:
        table = torch.tensor([ptrs_fc1, ptrs_fc2], dtype=torch.int64).to(device)
        _DEVICE_PTRS[key] = table
    return table


def _split_weight_ptrs(gate, up, down, num_experts: int):
    """Per-expert FC1 ([2I, H]: gate and up share one SplitRoutedWeight) and FC2 addresses, or None for
    grouped tensors."""
    from .functional import SplitRoutedWeight

    if not isinstance(gate, SplitRoutedWeight):
        return None
    if gate is not up or not isinstance(down, SplitRoutedWeight):
        raise ValueError("MegaMoKConfig: split routed weights must be BF16 with one "
                         "combined [2I, H] FC1 per expert")
    return (_table_ptrs(gate.storage_table, num_experts, gate.data),
            _table_ptrs(down.storage_table, num_experts, down.data))


def _routed_weights(gate, up, down, w_ptrs):
    """The routed FC1 ([E, 2I, H]: per expert its gate rows, then its up rows) and FC2 the kernels read. Per-expert
    weights (``w_ptrs``) pass their representative tensors (the kernels reach every expert through the
    addresses); a combined FC1 (``gate is up``) is used in place; separate gate and up are concatenated on every
    call (weights change in place every optimizer step, without a version bump when written through ``.data``,
    so the copy is not cached)."""
    if w_ptrs is not None:
        return gate.data, down.data
    if gate is up:
        return gate, down
    with torch.no_grad():
        return torch.cat((gate, up), dim=1), down


def _shared_fc1(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """The shared expert's [2I, H] FC1 (gate rows, then up rows): in place when gate and up are adjacent rows of
    one tensor (MCore's shared FC1 narrowed), else concatenated."""
    rows, hidden = gate.shape
    item = gate.element_size()
    if (gate.is_contiguous() and up.is_contiguous() and gate.dtype == up.dtype and up.shape == gate.shape
            and up.data_ptr() == gate.data_ptr() + rows * hidden * item
            and up.untyped_storage().data_ptr() == gate.untyped_storage().data_ptr()
            and (gate.storage_offset() + 2 * rows * hidden) * item <= gate.untyped_storage().nbytes()):
        return torch.as_strided(gate, (2 * rows, hidden), (hidden, 1))
    with torch.no_grad():
        return torch.cat((gate, up), dim=0)


def _fp32_fc1_grad_view(gate_mg: torch.Tensor, up_mg: torch.Tensor):
    """The one FP32 [*, 2I, H] FC1 gradient the kernel can accumulate into, or None.

    None means gate and up are separate buffers: the backward then writes scratch and adds into each
    of them. Per-expert [E, I, H] main grads are always separate, since they cannot be viewed as one
    contiguous FC1.
    """
    if gate_mg is up_mg:
        return gate_mg if gate_mg.dtype == torch.float32 else None
    if gate_mg.dtype != torch.float32 or up_mg.dtype != torch.float32:
        return None
    if gate_mg.dim() != 2 or up_mg.dim() != 2:
        return None
    combined = _shared_fc1(gate_mg, up_mg)
    return combined if combined.data_ptr() == gate_mg.data_ptr() else None


def _shared_expert(x, shared_gate_weights, shared_up_weights, shared_down_weights, swiglu_limit):
    gate_shared = x @ shared_gate_weights.t()
    up_shared = x @ shared_up_weights.t()
    hidden_shared = _swiglu(gate_shared, up_shared, swiglu_limit)
    return gate_shared, up_shared, hidden_shared, hidden_shared @ shared_down_weights.t()


def forward(config, workspace, schedule, x, router_weights, shared_gate_weights, shared_up_weights,
            shared_down_weights, routed_gate_weights, routed_up_weights, routed_down_weights,
            swiglu_limit=None, *, shared_output_gate_weight=None):
    """``functional.forward``'s signature and outputs (output, MegaMoKForwardContext)."""
    from .functional import MegaMoKForwardContext

    reason = unsupported(workspace, x, shared_gate_weights, routed_gate_weights, routed_up_weights,
                         routed_down_weights, shared_output_gate_weight)
    if reason is not None:
        raise ValueError(f"MegaMoKConfig: {reason}")
    num_local_experts, intermediate = schedule.tokens_per_expert.numel(), shared_gate_weights.shape[0]
    w_ptrs = _split_weight_ptrs(routed_gate_weights, routed_up_weights, routed_down_weights, num_local_experts)
    group = dist.distributed_c10d._resolve_process_group(workspace.group_name)
    topk_weights = router_weights.float()
    shape = _shape(config, workspace, num_local_experts, intermediate, swiglu_limit)
    mega = _execution_workspace(workspace, shape, group, config.ws_cutlass_dir)
    fc1, down = _routed_weights(routed_gate_weights, routed_up_weights, routed_down_weights, w_ptrs)
    dedup = _dedup(config, workspace, schedule) if config.ws_dedup or config.ws_pre_reduce else None
    in_kernel = config.ws_shared_in_kernel and x.shape[0] % config.ws_block_m == 0
    shared_w = (_shared_fc1(shared_gate_weights, shared_up_weights), shared_down_weights) if in_kernel else None
    # More routed rows than the pool (macrobatch_size) run in passes (the backward replays the earlier
    # ones), and x_routed may stay out of the context (the backward pulls the tokens again)
    outputs = mega.forward(
        x, schedule.top_experts, topk_weights, fc1, down, schedule.peer_rank, schedule.peer_token_idx,
        schedule.tokens_per_expert, schedule.num_tokens, dedup=dedup, pre_reduce=config.ws_pre_reduce,
        shared=shared_w, w_ptrs=w_ptrs, deferred_combine=config.ws_deferred_combine,
        allow_multi_pass=True, save_x_routed=config.ws_save_x_routed)
    routed, x_routed, gate_routed, up_routed, row_weights = outputs[:5]
    # rank_dedup >= 1 rebuilds the routed hidden in its SwiGLU backward; rank_dedup 0 reads it
    hidden_routed = None if config.rank_dedup else _swiglu(gate_routed, up_routed, swiglu_limit)
    if in_kernel:
        # The kernel's output already includes the shared expert (one BF16 rounding of the sum)
        gate_shared, up_shared, hidden_shared = outputs[5:]
        return routed, MegaMoKForwardContext(
            x_routed=x_routed, gate_shared=gate_shared, gate_routed=gate_routed, up_shared=up_shared,
            up_routed=up_routed, hidden_shared=hidden_shared, hidden_routed=hidden_routed,
            routed_row_weights=row_weights)

    gate_shared, up_shared, hidden_shared, shared = _shared_expert(
        x, shared_gate_weights, shared_up_weights, shared_down_weights, swiglu_limit)
    output = (shared.float() + routed.float()).to(torch.bfloat16)
    return output, MegaMoKForwardContext(
        x_routed=x_routed,
        gate_shared=gate_shared,
        gate_routed=gate_routed,
        up_shared=up_shared,
        up_routed=up_routed,
        hidden_shared=hidden_shared,
        hidden_routed=hidden_routed,
        routed_row_weights=row_weights,
    )


def _mm_fp32(a, b):
    """a @ b of BF16 operands with an FP32 result (FP32 accumulation, no BF16 rounding of the result)."""
    try:
        return torch.mm(a, b, out_dtype=torch.float32)
    except TypeError:  # torch without out_dtype
        return torch.mm(a, b).float()


def _shared_backward(grad_output, x, ctx, shared_gate_weights, shared_up_weights, shared_down_weights, swiglu_limit):
    """The shared expert's backward with MegaMoK's SwiGLU backward: BF16 GEMMs, FP32 element-wise math."""
    gate, up = ctx.gate_shared.float(), ctx.up_shared.float()
    limit = float("inf") if swiglu_limit is None else float(swiglu_limit)
    gate_pass, up_pass = gate <= limit, (up >= -limit) & (up <= limit)
    gate_c, up_c = gate.clamp(max=limit), up.clamp(min=-limit, max=limit)
    sig = torch.sigmoid(gate_c)
    silu = gate_c * sig
    # BF16 linear dgrad rounds before SwiGLU and before shared/routed dX combine.
    d_hidden = (grad_output @ shared_down_weights).float()
    d_gate = (d_hidden * up_c * ((1 - silu) * sig + silu) * gate_pass).to(torch.bfloat16)
    d_up = (d_hidden * silu * up_pass).to(torch.bfloat16)
    d_x = _mm_fp32(torch.cat((d_gate, d_up), dim=1), torch.cat((shared_gate_weights, shared_up_weights), dim=0)).to(torch.bfloat16).float()
    d_w_gate = _mm_fp32(d_gate.t(), x)
    d_w_up = _mm_fp32(d_up.t(), x)
    d_w_down = _mm_fp32(grad_output.t(), ctx.hidden_shared)
    return d_x, d_w_gate, d_w_up, d_w_down


def backward(config, workspace, schedule, ctx, grad_output, x, router_weights, shared_gate_weights,
             shared_up_weights, shared_down_weights, routed_gate_weights, routed_up_weights, routed_down_weights,
             swiglu_limit=None, main_grads=None, main_grad_storage_tables=None):
    """``functional.backward``'s signature and outputs, the routed experts in the warp-specialized backward kernel."""
    if ctx.routed_row_weights is None:
        raise ValueError("the backward needs a forward context with routed row weights")

    num_local_experts = schedule.tokens_per_expert.numel()
    intermediate = shared_gate_weights.shape[0]
    w_ptrs = _split_weight_ptrs(routed_gate_weights, routed_up_weights, routed_down_weights, num_local_experts)
    if w_ptrs is not None and main_grads is None:
        raise ValueError("backward: split routed weights require main-grad accumulation")
    if (main_grad_storage_tables is not None) != (w_ptrs is not None):
        raise ValueError("backward: per-expert main-grad storage tables are required exactly for split routed weights")
    group = dist.distributed_c10d._resolve_process_group(workspace.group_name)
    shape = _shape(config, workspace, num_local_experts, intermediate, swiglu_limit)
    mega = _execution_workspace(workspace, shape, group, config.ws_cutlass_dir, backward=True)
    fc1, down = _routed_weights(routed_gate_weights, routed_up_weights, routed_down_weights, w_ptrs)

    # Weight gradients accumulate in FP32: straight into the FP32 main grads when their layout allows it
    d_w1 = d_w2 = d_sw1 = d_sw2 = d_w_ptrs = None
    if main_grads is not None:
        mg_shared_gate, mg_routed_gate, mg_shared_up, mg_routed_up, mg_shared_down, mg_routed_down = main_grads
        if main_grad_storage_tables is not None:
            # Per-expert main grads (representative tensors + pointer tables): accumulate through
            # their addresses
            fc1_table, up_table, fc2_table = main_grad_storage_tables
            if (fc1_table is not up_table or mg_routed_gate.dtype != torch.float32
                    or mg_routed_down.dtype != torch.float32):
                raise ValueError("backward: per-expert main grads must be FP32 with one "
                                 "combined FC1 table")
            d_w_ptrs = _device_ptrs(_table_ptrs(fc1_table, num_local_experts, mg_routed_gate),
                                    _table_ptrs(fc2_table, num_local_experts, mg_routed_down), grad_output.device)
        else:
            d_w1 = _fp32_fc1_grad_view(mg_routed_gate, mg_routed_up)
            d_w2 = mg_routed_down if mg_routed_down.dtype == torch.float32 else None
        d_sw1 = _fp32_fc1_grad_view(mg_shared_gate, mg_shared_up)
        d_sw2 = mg_shared_down if mg_shared_down.dtype == torch.float32 else None
    in_kernel = (config.ws_shared_in_kernel and x.shape[0] % config.ws_block_m == 0
                 and ctx.hidden_shared is not None)
    shared = None
    if in_kernel:
        shared = (x, ctx.gate_shared, ctx.up_shared, _shared_fc1(shared_gate_weights, shared_up_weights),
                  shared_down_weights, d_sw1, d_sw2)
    outputs = mega.backward(
        grad_output, schedule.top_experts, ctx.x_routed, ctx.gate_routed, ctx.up_routed,
        ctx.routed_row_weights, fc1, down, schedule.peer_rank, schedule.peer_token_idx,
        schedule.tokens_per_expert, schedule.num_tokens, _dedup(config, workspace, schedule), d_w1=d_w1, d_w2=d_w2,
        shared=shared, w_ptrs=w_ptrs, d_w_ptrs=d_w_ptrs, deferred_combine=config.ws_deferred_combine,
        x=x, topk_weights=router_weights.float(), allow_multi_pass=True)
    d_x, d_router, d_w1_out, d_w2_out = outputs[:4]
    if in_kernel:
        d_sw1_out, d_sw2_out = outputs[4:]
        d_sg, d_su, d_sd = d_sw1_out[:intermediate], d_sw1_out[intermediate:], d_sw2_out
    else:
        d_x_shared, d_sg, d_su, d_sd = _shared_backward(grad_output, x, ctx, shared_gate_weights, shared_up_weights,
                                                         shared_down_weights, swiglu_limit)
        d_x = (d_x.float() + d_x_shared).to(torch.bfloat16)
        d_sw1_out = d_sw2_out = None
    if main_grads is None:
        to_bf16 = lambda t: t.to(torch.bfloat16)
        return (d_x, d_router, to_bf16(d_w1_out[:, :intermediate]), to_bf16(d_w1_out[:, intermediate:]),
                to_bf16(d_w2_out), to_bf16(d_sg), to_bf16(d_su), to_bf16(d_sd), None)
    if d_w_ptrs is not None:
        pass  # the kernel accumulated into every expert's main grad
    elif d_w1 is None:
        mg_routed_gate.add_(d_w1_out[:, :intermediate].to(mg_routed_gate.dtype))
        mg_routed_up.add_(d_w1_out[:, intermediate:].to(mg_routed_up.dtype))
    if d_w_ptrs is None and d_w2 is None:
        mg_routed_down.add_(d_w2_out.to(mg_routed_down.dtype))
    # Shared expert: already in the main grads when the kernel accumulated into them
    if not (in_kernel and d_sw1 is not None):
        mg_shared_gate.add_(d_sg.to(mg_shared_gate.dtype))
        mg_shared_up.add_(d_su.to(mg_shared_up.dtype))
    if not (in_kernel and d_sw2 is not None):
        mg_shared_down.add_(d_sd.to(mg_shared_down.dtype))
    return (d_x, d_router, mg_routed_gate, mg_routed_up, mg_routed_down, mg_shared_gate, mg_shared_up,
            mg_shared_down, None)
