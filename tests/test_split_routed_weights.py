import ctypes
import os
from concurrent.futures import ThreadPoolExecutor

import torch
import torch.distributed as dist
import pytest

from megamok import functional, ops
from .utils import BF16_TOLERANCE, check_correctness, generate_inputs, ungated_backward_gradients


def _current_cuda_context() -> int | None:
    driver = ctypes.CDLL("libcuda.so.1")
    driver.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    driver.cuCtxGetCurrent.restype = ctypes.c_int
    context = ctypes.c_void_p()
    assert driver.cuCtxGetCurrent(ctypes.byref(context)) == 0
    return context.value


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_storage_table_builds_on_fresh_host_thread(
    context: tuple[int, int, torch.device],
    dtype: torch.dtype,
) -> None:
    _, _, device = context
    expert_grads = [
        torch.empty((256, 256), dtype=dtype, device=device)
        for _ in range(2)
    ]

    def build_table() -> tuple[torch.Tensor, int | None, int | None]:
        before = _current_cuda_context()
        table = ops.make_routed_d_weight_storage_table(expert_grads)
        return table, before, _current_cuda_context()

    with ThreadPoolExecutor(max_workers=1) as executor:
        table, before, after = executor.submit(build_table).result(timeout=30)

    assert table.device == device
    assert (before, after) == (None, None)
    assert table.cpu().view(torch.int64).tolist() == [t.data_ptr() for t in expert_grads]


@pytest.mark.parametrize("routing", ["empty", "balanced", "hot"])
def test_split_weights_and_main_grads_match_grouped(context, routing):
    rank, world, device = context
    tokens, hidden, intermediate, experts, topk = 512, 256, 256, 4, 2
    rng = torch.Generator(device=device).manual_seed(1947 + rank)

    def rand(*shape):
        return torch.randn(*shape, generator=rng, device=device, dtype=torch.bfloat16) * hidden**-0.5

    x, dy = rand(tokens, hidden), rand(tokens, hidden)
    shared_fc1, shared_fc2 = rand(2 * intermediate, hidden), rand(hidden, intermediate)
    fc1, fc2 = rand(experts, 2 * intermediate, hidden), rand(experts, hidden, intermediate)
    split_fc1, split_fc2 = [w.clone() for w in fc1], [w.clone() for w in fc2]
    split_gate = functional.SplitRoutedWeight(split_fc1[0], ops.make_routed_weight_storage_table_bf16(split_fc1))
    split_down = functional.SplitRoutedWeight(split_fc2[0], ops.make_routed_weight_storage_table_bf16(split_fc2))
    routes = torch.full((tokens, topk), -1, dtype=torch.int64, device=device)
    if routing == "balanced":
        routes[:, 0] = torch.arange(tokens, device=device) % (world * experts)
        routes[:, 1] = (routes[:, 0] + 1) % (world * experts)
    elif routing == "hot":
        routes[:, 0], routes[:, 1] = 1, 3
    router = torch.full((tokens, topk), .5, device=device)
    config = functional.MegaMoKConfig(minibatch_size=256, macrobatch_size=world * tokens if routing == "hot" else 512,
                                     schedule_capacity_multiplier=2.0, rank_dedup=2)
    workspace = functional.get_workspace(config, dist.group.WORLD, device=device,
                                         num_local_tokens=tokens, hidden_size=hidden, topk=topk)
    schedule = functional.build_schedule(workspace, config, routes, num_local_experts=experts)
    shared = (shared_fc1[:intermediate], shared_fc1[intermediate:], shared_fc2)

    def run(weights, main_fc1, main_fc2, tables=None):
        shared_main1, shared_main2 = torch.zeros_like(shared_fc1, dtype=torch.float32), torch.zeros_like(shared_fc2, dtype=torch.float32)
        main_grads = (shared_main1[:intermediate], main_fc1, shared_main1[intermediate:], main_fc1, shared_main2, main_fc2)
        out, ctx = functional.forward(config, workspace, schedule, x, router, *shared, *weights, swiglu_limit=10.0)
        grads = functional.backward(config, workspace, schedule, ctx, dy, x, router, *shared, *weights,
                                    swiglu_limit=10.0, main_grads=main_grads, main_grad_storage_tables=tables)
        return out, grads[0], grads[1], shared_main1, shared_main2

    grouped_main1, grouped_main2 = torch.zeros_like(fc1, dtype=torch.float32), torch.zeros_like(fc2, dtype=torch.float32)
    expected = run((fc1, fc1, fc2), grouped_main1, grouped_main2)
    split_main1 = [torch.zeros_like(w, dtype=torch.float32) for w in split_fc1]
    split_main2 = [torch.zeros_like(w, dtype=torch.float32) for w in split_fc2]
    table1, table2 = ops.make_routed_d_weight_storage_table(split_main1), ops.make_routed_d_weight_storage_table(split_main2)
    actual = run((split_gate, split_gate, split_down), split_main1[0], split_main2[0], (table1, table1, table2))
    torch.cuda.synchronize()
    for ref, got in zip((*expected, grouped_main1, grouped_main2), (*actual, torch.stack(split_main1), torch.stack(split_main2)), strict=True):
        torch.testing.assert_close(got, ref, rtol=0, atol=0)
