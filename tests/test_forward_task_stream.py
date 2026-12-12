"""Run under torchrun with a forward scheduler warp or elastic SM scheduling enabled."""

import os

import pytest
import torch
import torch.distributed as dist

from megamok import functional
from .utils import (
    BF16_TOLERANCE,
    check_correctness,
    generate_inputs,
    run_forward_reference_bf16,
    run_fwd_epilogue_reference,
)


@pytest.mark.skipif(
    {"-DMEGAMOK_USE_SCHEDULER_WARP=1", "-DMEGAMOK_USE_SCHEDULER_WARP=2",
     "-DMEGAMOK_USE_ELASTIC_SM=1"}.isdisjoint(os.environ.get("MEGAMOK_EXTRA_DEFINES", "").split()),
    reason="requires a scheduler warp or elastic SM scheduling",
)
@pytest.mark.parametrize(
    "pool_rows,num_sms,epilogue_threads",
    [(1024, 8, 128), (512, 0, 256)],
    ids=["reuse-ring-slots", "pass-end-with-idle-ctas"],
)
def test_forward_task_stream(context, pool_rows, num_sms, epilogue_threads):
    rank, ranks, device = context
    tokens, hidden, intermediate, topk, local_experts = 512, 2048, 512, 2, 2
    x, _, weights, *matrices, _ = generate_inputs(
        rank, device, local_experts * ranks, local_experts, topk, tokens, hidden, intermediate,
    )
    # Exactly 512 rows per expert: a 512-row pool must end a pass even on
    # CTAs that have no tile in that pass. With 8 CTAs the two slots wrap repeatedly.
    pair = (rank * local_experts, ((rank + 1) % ranks) * local_experts + 1)
    routes = torch.tensor(pair, dtype=torch.int32, device=device).repeat(tokens, 1)
    cfg = functional.MegaMoKConfig(
        minibatch_size=256, macrobatch_size=pool_rows, rank_dedup=1,
        ws_num_sms=num_sms, ws_epilogue_threads=epilogue_threads,
    )
    workspace = functional.create_workspace(
        cfg, dist.group.WORLD, device=device, num_local_tokens=tokens, hidden_size=hidden, topk=topk,
    )
    schedule = functional.build_schedule(workspace, cfg, routes, num_local_experts=local_experts)
    output, _ = functional.forward(cfg, workspace, schedule, x, weights, *matrices)
    combine, _, _, _, shared = run_forward_reference_bf16(x, routes, *matrices)
    expected = run_fwd_epilogue_reference(shared, combine, weights)
    check_correctness("scheduler warp", expected, output, BF16_TOLERANCE, print_stats=rank == 0)
