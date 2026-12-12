"""Compatibility checks for the public mok interface."""

from dataclasses import FrozenInstanceError, replace
import importlib
import pickle

import pytest

import megamok
from megamok import functional as native

mok = pytest.importorskip("mok")
if getattr(mok, "__implementation__", None) != "megamok":
    pytest.skip("requires the megamok wheel with its mok compatibility interface", allow_module_level=True)

from mok import functional, ops


def test_existing_mcore_config_and_types():
    with pytest.warns(UserWarning, match="legacy scheduling options"):
        config = functional.MoKConfig(minibatch_size=8192, macrobatch_size=163840,
                                      schedule_capacity_multiplier=1.0, fwd_num_comm_sms=56, bwd_num_comm_sms=48)
    assert isinstance(config, native.MegaMoKConfig)
    assert config.rank_dedup >= 1
    assert config.minibatch_size == 8192 and config.macrobatch_size == 163840
    assert functional.SplitRoutedWeight is native.SplitRoutedWeight
    assert functional.MoKWorkspace is native.MegaMoKWorkspace
    assert functional.MoKForwardContext is native.MegaMoKForwardContext
    assert functional.MoKSchedule is native.MegaMoKSchedule
    assert hash(pickle.loads(pickle.dumps(config))) == hash(config)
    with pytest.raises(FrozenInstanceError):
        config.minibatch_size = 256


def test_aliases_share_runtime_and_custom_ops():
    assert importlib.import_module("mok._C") is megamok._C
    assert functional.forward is native.forward and functional.backward is native.backward
    assert functional.get_workspace is native.get_workspace
    assert ops.barrier_all is megamok.ops.barrier_all
    assert ops.make_routed_d_weight_storage_table is megamok.ops.make_routed_d_weight_storage_table


def test_legacy_zero_dedup_keeps_a_supported_backward_path():
    with pytest.warns(UserWarning, match="rank_dedup=0"):
        config = functional.MoKConfig(rank_dedup=0)
    assert config.rank_dedup == 1
    assert replace(config, minibatch_size=256).minibatch_size == 256


@pytest.mark.parametrize("options", [dict(fwd_num_comm_sms=-1), dict(bwd_num_comm_sms="48"),
                                    dict(fused_swiglu=3), dict(rank_dedup=3), dict(forward_impl="unknown"),
                                    dict(interleave_wgrad="yes")])
def test_bad_legacy_options_fail_before_collectives(options):
    with pytest.raises(ValueError):
        functional.MoKConfig(**options)


def test_unknown_options_and_mxfp8_are_explicitly_rejected():
    with pytest.raises(TypeError):
        functional.MoKConfig(unknown_option=True)
    with pytest.raises(NotImplementedError, match="BF16.*MXFP8"):
        ops.make_routed_weight_storage_table_mxfp8([])
