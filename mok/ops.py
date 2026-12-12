"""Reuse MegaMoK's registered operations without registering a second namespace."""

from megamok.ops import (
    all_gather_top_experts,
    barrier_all,
    dedup_schedule,
    make_routed_d_weight_storage_table,
    make_routed_weight_storage_table_bf16,
    schedule,
)


def make_routed_weight_storage_table_mxfp8(*args, **kwargs):
    raise NotImplementedError("MegaMoK's mok compatibility supports BF16 weights; MXFP8 is not supported")
