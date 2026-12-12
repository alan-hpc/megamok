# Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
import itertools

import torch
import torch.distributed as dist

from megamok import functional
from megamok.functional import get_workspace

from .utils import (
    BF16_TOLERANCE,
    check_correctness,
    generate_inputs,
    generate_topk_experts,
    megamok_params,
    swiglu_params,
    run_all_gather_top_experts_reference,
    run_forward_reference_bf16,
    run_fwd_epilogue_reference,
    run_reference_bf16,
    run_schedule_reference,
    shapes,
    ungated_backward_gradients,
)

EXACT_TOLERANCE = (0.0, 0.0)
FORWARD_RESULT_NAMES = (
    "output",
    "gate_shared",
    "up_shared",
    "hidden_shared",
)
BACKWARD_RESULT_NAMES = (
    "d_x",
    "d_router_weights",
    "d_w_routed_gate",
    "d_w_routed_up",
    "d_w_routed_down",
    "d_w_shared_gate",
    "d_w_shared_up",
    "d_w_shared_down",
)


def test_build_schedule(context: tuple[int, int, torch.device]) -> None:
    rank, world_size, device = context
    for shape, params in itertools.product(shapes(world_size), megamok_params()):
        shape_name, num_experts, hidden_dim, _, topk, num_local_tokens = shape
        params_name, fwd_num_comm_sms, bwd_num_comm_sms, minibatch_size, macrobatch_size = params
        assert num_experts % world_size == 0
        num_local_experts = num_experts // world_size
        config = functional.MegaMoKConfig(
            minibatch_size=minibatch_size,
            macrobatch_size=macrobatch_size,
            schedule_capacity_multiplier=1.5,
        )
        workspace = get_workspace(
            config,
            dist.group.WORLD,
            device=device,
            num_local_tokens=num_local_tokens,
            hidden_size=hidden_dim,
            topk=topk,
        )
        topk_experts = generate_topk_experts(
            rank, device, num_experts, topk, num_local_tokens
        ).to(torch.int32)

        actual = functional.build_schedule(
            workspace,
            config,
            topk_experts,
            num_local_experts=num_local_experts,
        )
        topk_all = run_all_gather_top_experts_reference(topk_experts.to(torch.int32))
        reference = run_schedule_reference(
            topk_all,
            num_local_experts,
            workspace.schedule_capacity,
            rank,
        )
        valid_tokens = reference[0] >= 0
        for name, expected, result in (
            ("peer_rank", reference[0], actual.peer_rank),
            ("peer_token_idx", reference[1][valid_tokens],
             actual.peer_token_idx[valid_tokens]),
            ("num_tokens", reference[2], actual.num_tokens),
            ("tokens_per_expert", reference[3], actual.tokens_per_expert),
        ):
            check_correctness(
                f"{shape_name}/{params_name}/{name}",
                expected,
                result,
                EXACT_TOLERANCE,
                print_stats=rank == 0,
            )

    num_experts = world_size
    num_local_experts = 1
    hidden_dim = 256
    topk = 1
    num_local_tokens = 512
    config = functional.MegaMoKConfig(
        minibatch_size=256,
        macrobatch_size=256,
        schedule_capacity_multiplier=1.5,
        all_gather_top_experts_chunk_bytes=16,
    )
    workspace = get_workspace(
        config,
        dist.group.WORLD,
        device=device,
        num_local_tokens=num_local_tokens,
        hidden_size=hidden_dim,
        topk=topk,
    )
    topk_experts = generate_topk_experts(
        rank, device, num_experts, topk, num_local_tokens)

    actual = functional.build_schedule(
        workspace,
        config,
        topk_experts,
        num_local_experts=num_local_experts,
    )
    topk_all = run_all_gather_top_experts_reference(
        topk_experts.to(torch.int32))
    reference = run_schedule_reference(
        topk_all,
        num_local_experts,
        workspace.schedule_capacity,
        rank,
    )
    valid_tokens = reference[0] >= 0
    for name, expected, result in (
        ("peer_rank", reference[0], actual.peer_rank),
        ("peer_token_idx", reference[1][valid_tokens],
         actual.peer_token_idx[valid_tokens]),
        ("num_tokens", reference[2], actual.num_tokens),
        ("tokens_per_expert", reference[3], actual.tokens_per_expert),
    ):
        check_correctness(
            f"All combined minimums/{name}",
            expected,
            result,
            EXACT_TOLERANCE,
            print_stats=rank == 0,
        )

    valid_kwargs = {
        "workspace": workspace,
        "config": config,
        "top_experts": topk_experts,
        "num_local_experts": num_local_experts,
    }
    for failure_name, overrides, expected_exception in (
        ("workspace type", {"workspace": object()}, TypeError),
        ("config type", {"config": object()}, TypeError),
        (
            "minibatch alignment",
            {"config": functional.MegaMoKConfig(
                minibatch_size=128,
                macrobatch_size=256,
                all_gather_top_experts_chunk_bytes=16,
            )},
            ValueError,
        ),
        (
            "macrobatch multiple",
            {"config": functional.MegaMoKConfig(
                minibatch_size=256,
                macrobatch_size=384,
                all_gather_top_experts_chunk_bytes=16,
            )},
            ValueError,
        ),
        (
            "all-gather chunk alignment",
            {"config": functional.MegaMoKConfig(
                minibatch_size=256,
                macrobatch_size=256,
                all_gather_top_experts_chunk_bytes=15,
            )},
            ValueError,
        ),
        (
            "top experts dtype",
            {"top_experts": topk_experts.to(torch.float32)},
            TypeError,
        ),
        (
            "top experts shape",
            {"top_experts": topk_experts[:, :0]},
            ValueError,
        ),
        ("local experts", {"num_local_experts": 0}, ValueError),
    ):
        try:
            functional.build_schedule(**(valid_kwargs | overrides))
        except expected_exception:
            pass
        else:
            raise AssertionError(f"{failure_name} should have failed")
