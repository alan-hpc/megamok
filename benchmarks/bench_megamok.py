# Adapted and modified for MegaMoK from Mixture-of-Kittens (Apache-2.0).
import os

import torch.distributed as dist

from benchmarks.utils import benchmark_bwd, benchmark_fwd, check_benchmark_correctness, get_num_local_experts, get_tflops, init_distributed
from megamok import functional
from tests.utils import BF16_TOLERANCE, generate_inputs, run_reference_bf16


NUM_LOCAL_TOKENS = int(os.environ.get("NUM_LOCAL_TOKENS", 2048))
HIDDEN_DIM = int(os.environ.get("HIDDEN_DIM", 2048))
INTERMEDIATE_DIM = int(os.environ.get("INTERMEDIATE_DIM", 512))
NUM_EXPERTS = int(os.environ.get("NUM_EXPERTS", 16))
TOPK = int(os.environ.get("TOPK", 4))
MINIBATCH_SIZE = int(os.environ.get("MINIBATCH_SIZE", 4096))
MACROBATCH_SIZE = int(os.environ.get("MACROBATCH_SIZE", 32 * MINIBATCH_SIZE))

BF16_CONFIG = functional.MegaMoKConfig(
    minibatch_size=MINIBATCH_SIZE,
    macrobatch_size=MACROBATCH_SIZE,
    schedule_capacity_multiplier=float(os.environ.get("SCHEDULE_CAPACITY_MULTIPLIER", 1.5)),
)


class MegaMoKBenchmark:
    def __init__(self, inputs):
        (
            self.x,
            self.topk_experts,
            self.router_weights,
            self.w_shared_gate,
            self.w_shared_up,
            self.w_shared_down,
            self.w_routed_gate,
            self.w_routed_up,
            self.w_routed_down,
            self.d_output,
        ) = inputs
        self.num_local_experts = self.w_routed_gate.shape[0]
        self.workspace = functional.get_workspace(BF16_CONFIG, dist.group.WORLD, device=self.x.device, num_local_tokens=self.x.shape[0], hidden_size=self.x.shape[1], topk=self.topk_experts.shape[1])

    def run_bf16_fwd(self):
        schedule = functional.build_schedule(self.workspace, BF16_CONFIG, self.topk_experts, num_local_experts=self.num_local_experts)
        output, forward_context = functional.forward(
            BF16_CONFIG,
            self.workspace,
            schedule,
            self.x,
            self.router_weights,
            self.w_shared_gate,
            self.w_shared_up,
            self.w_shared_down,
            self.w_routed_gate,
            self.w_routed_up,
            self.w_routed_down,
        )
        return output, (schedule, forward_context)

    def run_bf16_bwd(self, context):
        schedule, forward_context = context
        return functional.backward(
            BF16_CONFIG,
            self.workspace,
            schedule,
            forward_context,
            self.d_output,
            self.x,
            self.router_weights,
            self.w_shared_gate,
            self.w_shared_up,
            self.w_shared_down,
            self.w_routed_gate,
            self.w_routed_up,
            self.w_routed_down,
        )


def main() -> None:
    rank, world_size, device = init_distributed()
    num_local_experts = get_num_local_experts(NUM_EXPERTS, world_size)
    inputs = generate_inputs(rank, device, NUM_EXPERTS, num_local_experts, TOPK, NUM_LOCAL_TOKENS, HIDDEN_DIM, INTERMEDIATE_DIM)
    benchmark = MegaMoKBenchmark(inputs)

    if rank == 0:
        print(f"tokens/rank={NUM_LOCAL_TOKENS} experts={NUM_EXPERTS} ({num_local_experts}/rank) topk={TOPK} H={HIDDEN_DIM} I={INTERMEDIATE_DIM}")
        print(f"BF16 minibatch={MINIBATCH_SIZE}, macrobatch={MACROBATCH_SIZE}")

    reference = run_reference_bf16(*inputs)
    check_benchmark_correctness("BF16", benchmark.run_bf16_fwd, benchmark.run_bf16_bwd, reference, BF16_TOLERANCE, rank)
    del reference

    fwd_ms = benchmark_fwd(benchmark.run_bf16_fwd, device)
    bwd_ms = benchmark_bwd(benchmark.run_bf16_fwd, benchmark.run_bf16_bwd, device)
    if rank == 0:
        fwd_tflops = get_tflops(fwd_ms, NUM_LOCAL_TOKENS, TOPK, HIDDEN_DIM, INTERMEDIATE_DIM)
        bwd_tflops = get_tflops(bwd_ms, NUM_LOCAL_TOKENS, TOPK, HIDDEN_DIM, INTERMEDIATE_DIM, backward=True)
        print(f"BF16: forward {fwd_ms:.3f} ms, {fwd_tflops:.1f} TFLOP/s; backward {bwd_ms:.3f} ms, {bwd_tflops:.1f} TFLOP/s")

    dist.barrier()
    functional.clear_workspace_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
