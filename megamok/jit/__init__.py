"""Warp-specialized MoE kernels, JIT-built per ``MoEShape``.

Each launch overlaps NVLink dispatch/combine with tiled GEMMs on every SM.
CUTLASS headers must support the target architecture; import does not compile.
"""

from .compiler import target_arch
from .moe import (
    BackwardWorkspace,
    ForwardWorkspace,
    MoEShape,
    get_backward_workspace,
    get_forward_workspace,
    load_backward,
    load_forward,
)

__all__ = [
    "BackwardWorkspace",
    "ForwardWorkspace",
    "MoEShape",
    "get_backward_workspace",
    "get_forward_workspace",
    "load_backward",
    "load_forward",
    "target_arch",
]
