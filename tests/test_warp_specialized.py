# Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
"""Numerical correctness of the warp-specialized engine against the BF16 reference.

The engine needs rank-level dedup (``rank_dedup >= 1``) and a row pool that is a multiple of 256
and large enough for this rank's routed rows; the JIT kernels additionally require
``hidden_size % 128 == 0`` and ``intermediate_size % 64 == 0``.
"""

import itertools

import torch
import torch.distributed as dist

from megamok import functional
from megamok.functional import get_workspace

from .utils import (
    BF16_TOLERANCE,
    check_correctness,
    generate_inputs,
    run_forward_reference_bf16,
    run_fwd_epilogue_reference,
    run_reference_bf16,
    swiglu_params,
    ungated_backward_gradients,
)

BACKWARD_RESULT_NAMES = (
    "d_x", "d_router_weights",
    "d_w_routed_gate", "d_w_routed_up", "d_w_routed_down",
    "d_w_shared_gate", "d_w_shared_up", "d_w_shared_down",
)

_BLOCK_N = 128   # hidden-size alignment the JIT kernels require
_BLOCK_K = 64    # intermediate-size alignment
_ROW_PAD = 256   # row-pool granularity


def ws_shapes(world_size: int) -> tuple[tuple[str, int, int, int, int, int], ...]:
    """(name, routed experts, hidden, intermediate, top-k, local tokens).

    The engine's tiling fits hidden 2048. Hidden sizes of 4096 and above
    exceed the shared-memory budget and fail the launch, so they are out of scope here.
    """
    return (
        ("H2048/I512", 256, 2048, 512, 8, 2048),
        ("H2048/I1024", 256, 2048, 1024, 8, 2048),
        ("H2048/I2048", 256, 2048, 2048, 8, 2048),
    )


def ws_configs() -> tuple[tuple[str, int, int, bool, bool], ...]:
    """(name, minibatch, rank_dedup, shared_in_kernel, force_multi_pass).

    ``shared_in_kernel`` picks whether the shared expert runs inside the forward kernel (the token
    count is always a multiple of ws_block_m, so this flag alone decides it). ``force_multi_pass``
    sizes the row pool below the routed rows so whole experts are packed into several passes.
    """
    return (
        ("dedup pulls", 8192, 1, True, False),
        ("pre-reduced pushes", 8192, 2, True, False),
        ("small minibatch", 4096, 2, True, False),
        ("shared expert outside the kernel", 8192, 2, False, False),
        ("multi-pass row pool", 8192, 2, True, True),
    )


def test_ws_forward_matches_reference(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape, cfg, swiglu_param in itertools.product(ws_shapes(world_size), ws_configs(), swiglu_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        cfg_name, minibatch_size, rank_dedup, shared_in_kernel, force_multi_pass = cfg
        swiglu_param_name, swiglu_limit = swiglu_param
        num_local_experts = num_experts // world_size
        # Worst case every routed row lands on this rank, and each local expert pads up to 256 rows;
        # a smaller pool silently runs in several passes instead of failing.
        rows = num_local_tokens * world_size * topk + num_local_experts * _ROW_PAD
        # The pool must be a multiple of the minibatch (which is itself a multiple of 256).
        macrobatch_size = ((rows + minibatch_size - 1) // minibatch_size) * minibatch_size
        if force_multi_pass:
            # Just below the routed rows so whole experts are packed into a second pass. A much
            # smaller pool would need one expert's rows to exceed it, which the kernel cannot split.
            macrobatch_size = max(minibatch_size,
                                  macrobatch_size * 3 // 4 // minibatch_size * minibatch_size)
        config = functional.MegaMoKConfig(
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
            rank_dedup=rank_dedup,
            ws_shared_in_kernel=shared_in_kernel,
        )
        workspace = get_workspace(
            config, dist.group.WORLD, device=device, num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim, topk=topk,
        )
        inputs = generate_inputs(
            rank, device, num_experts, num_local_experts, topk, num_local_tokens,
            hidden_dim, intermediate_dim,
        )
        (x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
         w_routed_gate, w_routed_up, w_routed_down, _) = inputs
        schedule = functional.build_schedule(
            workspace, config, topk_experts, num_local_experts=num_local_experts,
        )
        output, _ = functional.forward(
            config, workspace, schedule, x, router_weights,
            w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down, swiglu_limit,
        )
        (reference_combine_buffer, _gate, _up, _hidden, reference_y_shared) = run_forward_reference_bf16(
            x, topk_experts, w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down, swiglu_limit,
        )
        expected = run_fwd_epilogue_reference(
            reference_y_shared, reference_combine_buffer, router_weights,
        )
        case = f"{shape_name}/{cfg_name}/{swiglu_param_name}"
        check_correctness(case, expected, output, BF16_TOLERANCE, print_stats=rank == 0)


def test_ws_backward_matches_reference(context: tuple[int, int, torch.device]) -> None:
    """The warp-specialized backward against the autograd BF16 reference.

    It needs ``rank_dedup >= 1`` so the forward context keeps the routed row weights.
    """
    rank, world_size, device = context
    for shape, cfg, swiglu_param in itertools.product(ws_shapes(world_size), ws_configs(), swiglu_params()):
        shape_name, num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = shape
        cfg_name, minibatch_size, rank_dedup, shared_in_kernel, force_multi_pass = cfg
        swiglu_param_name, swiglu_limit = swiglu_param
        num_local_experts = num_experts // world_size
        # Worst case every routed row lands on this rank, and each local expert pads up to 256 rows;
        # a smaller pool silently runs in several passes instead of failing.
        rows = num_local_tokens * world_size * topk + num_local_experts * _ROW_PAD
        # The pool must be a multiple of the minibatch (which is itself a multiple of 256).
        macrobatch_size = ((rows + minibatch_size - 1) // minibatch_size) * minibatch_size
        if force_multi_pass:
            # Just below the routed rows so whole experts are packed into a second pass. A much
            # smaller pool would need one expert's rows to exceed it, which the kernel cannot split.
            macrobatch_size = max(minibatch_size,
                                  macrobatch_size * 3 // 4 // minibatch_size * minibatch_size)
        config = functional.MegaMoKConfig(
            minibatch_size=minibatch_size, macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5, rank_dedup=rank_dedup,
            ws_shared_in_kernel=shared_in_kernel,
        )
        workspace = get_workspace(
            config, dist.group.WORLD, device=device, num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim, topk=topk,
        )
        inputs = generate_inputs(
            rank, device, num_experts, num_local_experts, topk, num_local_tokens,
            hidden_dim, intermediate_dim,
        )
        (x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
         w_routed_gate, w_routed_up, w_routed_down, d_output) = inputs
        schedule = functional.build_schedule(
            workspace, config, topk_experts, num_local_experts=num_local_experts,
        )
        _, forward_context = functional.forward(
            config, workspace, schedule, x, router_weights,
            w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down, swiglu_limit,
        )
        # Grouped routed weights: the backward returns BF16 gradients shaped like the weights,
        # so no main-grad buffers are needed (those are for MCore's per-expert allocations).
        actual = functional.backward(
            config, workspace, schedule, forward_context, d_output, x, router_weights,
            w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down, swiglu_limit,
        )
        reference = run_reference_bf16(
            x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
            w_routed_gate, w_routed_up, w_routed_down, d_output, swiglu_limit,
            group=dist.group.WORLD,
        )[1:]
        case = f"{shape_name}/{cfg_name}/{swiglu_param_name}"
        for name, expected, result in zip(
            BACKWARD_RESULT_NAMES, reference, ungated_backward_gradients(actual), strict=True
        ):
            check_correctness(f"{case}/{name}", expected, result,
                              BF16_TOLERANCE, print_stats=rank == 0)


def _skewed_routing(topk_experts: torch.Tensor, kind: str, num_local_experts: int) -> torch.Tensor:
    """Rewrite the routing so it concentrates on one rank or one expert."""
    tokens, topk = topk_experts.shape
    device = topk_experts.device
    if kind == "one_rank":
        # Every slot of every token lands on rank 0's local experts: that rank receives all routed
        # rows of the whole EP group (tokens x ranks x topk) while the others receive none.
        assert topk <= num_local_experts
        return torch.arange(topk, device=device, dtype=topk_experts.dtype).expand(tokens, topk).contiguous()
    if kind == "hot_expert":
        # Expert 0 takes one slot of every token; the rest keep their routing, moved off 0 to stay unique.
        out = topk_experts.clone()
        out[:, 1:] = torch.where(out[:, 1:] == 0, torch.full_like(out[:, 1:], num_local_experts), out[:, 1:])
        out[:, 0] = 0
        return out
    raise ValueError(kind)


def test_ws_skewed_routing_completes(context: tuple[int, int, torch.device]) -> None:
    """Heavily skewed routing must finish (no hang, no capacity trap) and stay numerically correct.

    ``one_rank`` is the worst case the schedule is sized for: one rank receives every routed row of
    the group. ``schedule_capacity_multiplier`` must cover it (ep_size x 1.0 is exactly enough).
    """
    rank, world_size, device = context
    num_experts, hidden_dim, intermediate_dim, topk, num_local_tokens = 256, 2048, 512, 8, 2048
    num_local_experts = num_experts // world_size
    for skew in ("one_rank", "hot_expert"):
        for swiglu_name, swiglu_limit in swiglu_params()[:1]:
            rows = num_local_tokens * world_size * topk + num_local_experts * _ROW_PAD
            macrobatch_size = ((rows + 8192 - 1) // 8192) * 8192
            config = functional.MegaMoKConfig(
                minibatch_size=8192, macrobatch_size=macrobatch_size,
                schedule_capacity_multiplier=1.5, rank_dedup=2,
            )
            workspace = get_workspace(
                config, dist.group.WORLD, device=device, num_local_tokens=num_local_tokens,
                hidden_size=hidden_dim, topk=topk,
            )
            inputs = generate_inputs(
                rank, device, num_experts, num_local_experts, topk, num_local_tokens,
                hidden_dim, intermediate_dim,
            )
            (x, topk_experts, router_weights, w_shared_gate, w_shared_up, w_shared_down,
             w_routed_gate, w_routed_up, w_routed_down, d_output) = inputs
            topk_experts = _skewed_routing(topk_experts, skew, num_local_experts)
            schedule = functional.build_schedule(
                workspace, config, topk_experts, num_local_experts=num_local_experts,
            )
            output, forward_context = functional.forward(
                config, workspace, schedule, x, router_weights,
                w_shared_gate, w_shared_up, w_shared_down,
                w_routed_gate, w_routed_up, w_routed_down, swiglu_limit,
            )
            gradients = functional.backward(
                config, workspace, schedule, forward_context, d_output, x, router_weights,
                w_shared_gate, w_shared_up, w_shared_down,
                w_routed_gate, w_routed_up, w_routed_down, swiglu_limit,
            )
            torch.cuda.synchronize()
            case = f"{skew}/{swiglu_name}"
            assert torch.isfinite(output).all(), f"{case}: forward output is not finite"
            for name, gradient in zip(BACKWARD_RESULT_NAMES, ungated_backward_gradients(gradients), strict=True):
                assert torch.isfinite(gradient).all(), f"{case}: {name} is not finite"
            functional.clear_workspace_cache()
