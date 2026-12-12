"""Check complete routed-gradient row coverage for each supported backward tile layout."""

import pytest
import torch.distributed as dist

from megamok import functional

from .utils import BF16_TOLERANCE, check_correctness, generate_inputs, run_reference_bf16


@pytest.mark.parametrize("block_m", [128, 256])
@pytest.mark.parametrize("epilogue_threads", [128, 256])
@pytest.mark.parametrize("deferred_combine", [False, True], ids=["direct", "deferred"])
def test_router_gradient_tiles(context, block_m, epilogue_threads, deferred_combine):
    rank, ranks, device = context
    tokens, hidden, intermediate, topk, local_experts = 512, 2048, 512, 2, 2
    x, routes, weights, *matrices, dy = generate_inputs(
        rank, device, local_experts * ranks, local_experts, topk, tokens, hidden, intermediate,
    )
    routes[::11, -1] = -1  # Exercise destination lookup with invalid routes and expert padding.
    config = functional.MegaMoKConfig(
        minibatch_size=256, macrobatch_size=2048, ws_block_m=block_m, rank_dedup=1,
        ws_epilogue_threads=epilogue_threads, ws_deferred_combine=deferred_combine,
    )
    workspace = functional.create_workspace(
        config, dist.group.WORLD, device=device, num_local_tokens=tokens, hidden_size=hidden, topk=topk,
    )
    schedule = functional.build_schedule(workspace, config, routes, num_local_experts=local_experts)
    _, ctx = functional.forward(config, workspace, schedule, x, weights, *matrices)
    grads = functional.backward(config, workspace, schedule, ctx, dy, x, weights, *matrices)
    reference = run_reference_bf16(x, routes, weights, *matrices, dy, group=dist.group.WORLD)
    for name, expected, actual in zip(("d_x", "d_router"), reference[1:3], grads[:2], strict=True):
        check_correctness(name, expected, actual, BF16_TOLERANCE, print_stats=rank == 0)
    assert (grads[1][routes < 0] == 0).all()
