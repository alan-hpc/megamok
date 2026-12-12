"""Reject unsafe split-gradient metadata before workspace setup or kernel launch."""

from types import SimpleNamespace

import pytest
import torch

from megamok import functional
from megamok import warp_specialized as engine


@pytest.mark.parametrize("split,has_main,has_tables", [
    (True, False, False), (True, True, False),
    (False, True, True), (False, False, True),
])
def test_invalid_gradient_storage_contract_fails_before_distributed_setup(monkeypatch, split, has_main, has_tables):
    def reached_distributed_setup(*args, **kwargs):
        raise AssertionError("Unsafe gradient-buffer contract reached distributed setup")

    monkeypatch.setattr(engine.dist.distributed_c10d, "_resolve_process_group", reached_distributed_setup)
    hidden, intermediate, experts = 256, 256, 2
    shared_gate = torch.empty(intermediate, hidden, dtype=torch.bfloat16)
    shared_down = torch.empty(hidden, intermediate, dtype=torch.bfloat16)
    fc1 = torch.empty(experts, 2 * intermediate, hidden, dtype=torch.bfloat16)
    fc2 = torch.empty(experts, hidden, intermediate, dtype=torch.bfloat16)
    if split:
        table1 = torch.tensor([w.data_ptr() for w in fc1], dtype=torch.int64).view(torch.uint8)
        table2 = torch.tensor([w.data_ptr() for w in fc2], dtype=torch.int64).view(torch.uint8)
        routed_fc1 = functional.SplitRoutedWeight(fc1[0], table1)
        routed_fc2 = functional.SplitRoutedWeight(fc2[0], table2)
    else:
        routed_fc1, routed_fc2 = fc1, fc2
    workspace = SimpleNamespace(group_name="unused")
    schedule = SimpleNamespace(tokens_per_expert=torch.zeros(experts, dtype=torch.int32))
    context = SimpleNamespace(routed_row_weights=torch.empty(0))
    x = torch.empty(512, hidden, dtype=torch.bfloat16)
    router = torch.empty(512, 2)
    main_grads = (torch.empty(0),) * 6 if has_main else None
    tables = (torch.empty(0),) * 3 if has_tables else None
    with pytest.raises(ValueError, match="main-grad"):
        engine.backward(functional.MegaMoKConfig(), workspace, schedule, context,
                        x, x, router, shared_gate, shared_gate, shared_down,
                        routed_fc1, routed_fc1, routed_fc2,
                        main_grads=main_grads, main_grad_storage_tables=tables)
