"""BF16 compatibility layer for callers of the MoK functional API."""

from dataclasses import dataclass
import warnings

from megamok.functional import (
    MegaMoKConfig,
    MegaMoKForwardContext as MoKForwardContext,
    MegaMoKSchedule as MoKSchedule,
    MegaMoKWorkspace as MoKWorkspace,
    SplitRoutedWeight,
    backward,
    build_schedule,
    clear_workspace_cache,
    create_workspace,
    forward,
    get_workspace,
    validate_inputs,
    validate_workspace_args,
)


@dataclass(frozen=True, slots=True)
class MoKConfig(MegaMoKConfig):
    # Legacy rank_dedup=0 maps to the supported deduplicated backward.
    rank_dedup: int = 1
    fwd_num_comm_sms: int | None = None
    bwd_num_comm_sms: int | None = None
    fused_swiglu: int | None = None
    interleave_wgrad: bool | None = None
    forward_impl: str | None = None
    backward_impl: str | None = None

    def __post_init__(self):
        legacy = []
        for name in ("fwd_num_comm_sms", "bwd_num_comm_sms"):
            value = getattr(self, name)
            if value is not None:
                if type(value) is not int or value < 0:
                    raise ValueError(f"{name} must be a nonnegative integer")
                legacy.append(name)
        for name in ("forward_impl", "backward_impl"):
            value = getattr(self, name)
            if value is not None:
                if value not in ("sm_partitioned", "warp_specialized"):
                    raise ValueError(f"unsupported {name}: {value!r}")
                legacy.append(name)
        if self.fused_swiglu is not None:
            if type(self.fused_swiglu) is not int or self.fused_swiglu not in (0, 1, 2):
                raise ValueError("fused_swiglu must be 0, 1 or 2")
            legacy.append("fused_swiglu")
        if self.interleave_wgrad is not None:
            if type(self.interleave_wgrad) is not bool:
                raise ValueError("interleave_wgrad must be a bool")
            legacy.append("interleave_wgrad")
        if type(self.rank_dedup) is not int or self.rank_dedup not in (0, 1, 2):
            raise ValueError("rank_dedup must be 0, 1 or 2")
        if self.rank_dedup == 0:
            object.__setattr__(self, "rank_dedup", 1)
            legacy.append("rank_dedup=0")
        if legacy:
            warnings.warn(
                "MegaMoK's mok compatibility uses warp-specialized fused BF16 kernels; "
                "legacy scheduling options are accepted without selecting the old engine: " + ", ".join(legacy),
                UserWarning,
                stacklevel=2,
            )
