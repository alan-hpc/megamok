"""One BF16 expert-parallel MoE training step on a single NVLink node.

After installing the wheel, run from the repository root:
    torchrun --standalone --nproc-per-node=8 examples/train_step.py
"""

import os

import torch
import torch.distributed as dist

from megamok import functional


def expert_weights(device, generator, hidden, intermediate, num_experts=None):
    prefix = () if num_experts is None else (num_experts,)
    # Gate/up project H -> I; down projects I -> H. Weights are [out, in].
    return tuple(
        torch.randn(*prefix, out_dim, in_dim, device=device, dtype=torch.bfloat16,
                    generator=generator) * in_dim**-0.5
        for out_dim, in_dim in ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))
    )


def train_step(device):
    rank, ranks = dist.get_rank(), dist.get_world_size()
    tokens, hidden, intermediate = 512, 2048, 512
    local_experts, topk = 2, 2
    shared_rng = torch.Generator(device=device).manual_seed(42)
    local_rng = torch.Generator(device=device).manual_seed(43 + rank)
    shared = expert_weights(device, shared_rng, hidden, intermediate)
    routed = expert_weights(device, local_rng, hidden, intermediate, local_experts)
    x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16, generator=local_rng)

    # Each token visits expert 0 on this rank and expert 1 on the next rank.
    expert_ids = [rank * local_experts, ((rank + 1) % ranks) * local_experts + 1]
    routes = torch.tensor(expert_ids, dtype=torch.int32, device=device).repeat(tokens, 1)
    router_weights = torch.full((tokens, topk), 1 / topk, device=device, dtype=torch.float32)
    config = functional.MegaMoKConfig(
        minibatch_size=256, macrobatch_size=tokens * topk, rank_dedup=1,
    )
    workspace = functional.create_workspace(
        config, dist.group.WORLD, device=device, num_local_tokens=tokens, hidden_size=hidden, topk=topk,
    )
    schedule = functional.build_schedule(workspace, config, routes, num_local_experts=local_experts)
    y, context = functional.forward(config, workspace, schedule, x, router_weights, *shared, *routed)

    # Global loss = sum of squared outputs / (2 * total tokens).
    total_tokens = tokens * ranks
    loss = y.float().square().sum() / (2 * total_tokens)
    dist.all_reduce(loss)
    dy = (y.float() / total_tokens).to(torch.bfloat16)
    dx, d_router, *weight_grads, d_shared_output_gate = functional.backward(
        config, workspace, schedule, context, dy, x, router_weights, *shared, *routed,
    )
    assert y.shape == dx.shape == x.shape and d_router.shape == router_weights.shape
    assert d_shared_output_gate is None  # The optional shared-output gate is disabled.

    # Backward returns routed gate/up/down first, followed by shared gate/up/down.
    for weight, grad in zip((*routed, *shared), weight_grads, strict=True):
        assert grad.shape == weight.shape
    for tensor in (y, dx, d_router, *weight_grads):
        if not torch.isfinite(tensor).all() or not tensor.any():
            raise RuntimeError("Expected finite, nonzero outputs and gradients on every rank")

    # Routed weights belong to their expert rank. Shared weights are replicas,
    # so their gradients need a sum across ranks before applying the same update.
    for index, (weight, grad) in enumerate(zip((*routed, *shared), weight_grads, strict=True)):
        update = grad.float()
        if index >= len(routed):
            dist.all_reduce(update)
        weight.copy_(weight.float().add_(update, alpha=-0.01))
    torch.cuda.synchronize(device)
    if rank == 0:
        print(f"Completed one EP{ranks} MoE training step: loss={loss.item():.6f}")


def main():
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        train_step(device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
