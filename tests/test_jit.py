"""Checks of the JIT-built (warp-specialized) kernels that need the installed package but no GPU."""

import os
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megamok import warp_specialized
from megamok.jit import MoEShape, compiler, moe


def _shape(**overrides):
    fields = dict(num_max_tokens_per_rank=16384, hidden_size=2048, intermediate_size=512, num_experts=256, topk=8,
                  num_ranks=8, num_sms=148, num_max_rows=327680, activation_clamp=10.0, block_m=256,
                  experts_per_wave=1, num_epilogue_threads=256)
    fields.update(overrides)
    return MoEShape(**fields)


def _entry_source(kernel):
    with open(os.path.join(compiler.INCLUDE_DIR, "megamok", "jit_kernels", f"{kernel}.cu")) as f:
        return f.read()


def test_shape_defines_match_kernel_sources():
    defines = _shape().compile_definitions()
    names = {d[2:].split("=")[0] for d in defines}
    # The forward consumes every define; the backward a subset (it has no fast-math variant)
    forward, backward = _entry_source("moe_forward"), _entry_source("moe_backward")
    assert not [name for name in names if name not in forward]
    assert "MEGAMOK_NUM_MAX_ROWS" in backward and "MEGAMOK_BLOCK_M" in backward
    assert "-DMEGAMOK_NUM_MAX_ROWS=327680" in defines
    assert "-DMEGAMOK_BLOCK_M=256" in defines


@pytest.mark.parametrize("overrides,message", [
    (dict(num_experts=250), "divisible by the EP size"),
    (dict(hidden_size=2000), "hidden_size"),
    (dict(block_m=48), "block_m"),
    (dict(num_max_rows=1000), "num_max_rows"),
    (dict(num_sms=147), "even num_sms"),
    (dict(topk=33), "top-k"),
    (dict(experts_per_wave=3), "experts_per_wave"),
    (dict(num_epilogue_threads=192), "num_epilogue_threads"),
])
def test_shape_rejects_invalid(overrides, message):
    with pytest.raises(ValueError, match=message):
        _shape(**overrides)


def test_sources_are_packaged():
    jit_kernels = os.path.join(compiler.INCLUDE_DIR, "megamok", "jit_kernels")
    for name in ("moe_forward.cu", "moe_forward_api.cpp", "moe_backward.cu", "moe_backward_api.cpp"):
        assert os.path.isfile(os.path.join(jit_kernels, name)), name
    for header in ("impls/sm100_bf16_moe_forward.cuh", "impls/sm100_bf16_moe_backward.cuh",
                   "scheduler/moe_forward.cuh", "scheduler/moe_backward.cuh", "layout/moe.cuh"):
        assert os.path.isfile(os.path.join(compiler.INCLUDE_DIR, "megamok", header)), header


def test_source_digest_is_stable():
    assert compiler.source_digest() == compiler.source_digest()


@pytest.mark.parametrize("direction", ["forward", "backward"])
def test_workspace_cache_can_be_bypassed(monkeypatch, direction):
    cache_name = "_WORKSPACES" if direction == "forward" else "_BWD_WORKSPACES"
    monkeypatch.setattr(moe, cache_name, {})
    monkeypatch.setattr(moe.torch.cuda, "current_device", lambda: 0)
    extension = object()
    monkeypatch.setattr(moe, f"load_{direction}", lambda *args: extension)
    constructor = Mock(side_effect=lambda *args: SimpleNamespace(args=args))
    monkeypatch.setattr(moe, f"{direction.title()}Workspace", constructor)
    factory = getattr(moe, f"get_{direction}_workspace")
    shape, group = _shape(), SimpleNamespace(group_name="test-ep")

    shared = factory(shape, group)
    assert factory(shape, group) is shared
    owned_a = factory(shape, group, cache=False)
    owned_b = factory(shape, group, cache=False)
    assert owned_a is not owned_b and owned_a is not shared and owned_b is not shared
    assert factory(shape, group) is shared
    assert constructor.call_count == 3


def test_execution_workspaces_follow_their_owner(monkeypatch):
    forward_factory = Mock(side_effect=lambda *args, **kwargs: object())
    backward_factory = Mock(side_effect=lambda *args, **kwargs: object())
    monkeypatch.setattr(moe, "get_forward_workspace", forward_factory)
    monkeypatch.setattr(moe, "get_backward_workspace", backward_factory)
    owner_a = SimpleNamespace(_warp_specialized_workspaces={})
    owner_b = SimpleNamespace(_warp_specialized_workspaces={})
    shape, group = _shape(), object()
    get = warp_specialized._execution_workspace

    forward = get(owner_a, shape, group, None)
    assert get(owner_a, shape, group, None) is forward
    assert get(owner_b, shape, group, None) is not forward
    backward = get(owner_a, shape, group, None, backward=True)
    assert backward is not forward
    assert get(owner_a, shape, group, None, backward=True) is backward
    assert get(owner_a, _shape(num_max_rows=163840), group, None) is not forward
    assert forward_factory.call_count == 3 and backward_factory.call_count == 1
    assert all(call.kwargs == {"cache": False} for call in forward_factory.call_args_list)
    backward_factory.assert_called_once_with(shape, group, None, cache=False)


def test_workspace_device_limits_allow_sm_partitioning(monkeypatch):
    monkeypatch.setattr(moe.dist, "get_world_size", lambda group: 8)
    monkeypatch.setattr(moe.torch.cuda, "get_device_properties",
                        lambda device: SimpleNamespace(multi_processor_count=148))
    for num_sms in (2, 64, 148):
        moe._validate_workspace_device(_shape(num_sms=num_sms), object(), object())
    with pytest.raises(ValueError, match="device SM count"):
        moe._validate_workspace_device(_shape(num_sms=150), object(), object())
    with pytest.raises(RuntimeError, match="EP group size"):
        moe._validate_workspace_device(_shape(num_ranks=4), object(), object())


def test_fp32_main_grad_views_support_grouped_and_shared_weights():
    combined = torch.zeros(4, 512, 256, dtype=torch.float32)
    assert warp_specialized._fp32_fc1_grad_view(combined, combined) is combined
    # These are valid separate [E,I,H] main grads; backward must use scratch and add into each one.
    gate = torch.zeros(4, 256, 256, dtype=torch.float32)
    up = torch.zeros_like(gate)
    assert warp_specialized._fp32_fc1_grad_view(gate, up) is None
    shared = torch.zeros(512, 256, dtype=torch.float32)
    view = warp_specialized._fp32_fc1_grad_view(shared[:256], shared[256:])
    assert view is not None and view.shape == shared.shape
    view.fill_(3)
    assert torch.equal(shared, torch.full_like(shared, 3))
