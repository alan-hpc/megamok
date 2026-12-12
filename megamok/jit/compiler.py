# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""JIT compilation of MegaMoK's warp-specialized kernels.

The kernels (``megamok/include/megamok``, derived from DeepGEMM's SM100 Mega-MoE) are compiled once per
compile-time shape with torch's cpp_extension loader; they need CUTLASS/CuTe headers that support the
target architecture. ``build`` caches nothing itself: torch's loader keys the build directory by name, and
the name carries a digest of the shape, the architecture, the CUTLASS headers and every kernel source.
"""

from __future__ import annotations

import hashlib
import os
import shlex

import torch

# Root of the kernel sources: ``#include <megamok/...>`` resolves against it
INCLUDE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "include")
_JIT_KERNELS_DIR = os.path.join(INCLUDE_DIR, "megamok", "jit_kernels")

# SwiGLU without a clamp: a finite sentinel the kernel treats as "no clamp"
NO_CLAMP = 1.0e30
_SUPPORTED_ARCHS = {(10, 0): "100a", (10, 3): "103a"}


def _cutlass_supports(include: str, arch: str) -> bool:
    """Whether a CUTLASS include dir enables the SM100-family features for ``arch``."""
    with open(os.path.join(include, "cutlass", "arch", "config.h")) as f:
        return f"SM{arch[:-1]}A_ENABLED" in f.read()


def cutlass_include_dirs(cutlass_dir: str | None, arch: str) -> list[str]:
    """Locate CUTLASS/CuTe headers (header-only dependency) that support ``arch``.

    A CUTLASS that predates ``arch`` still compiles the kernel but turns its TMA
    instructions into device-side assertions, so such checkouts are rejected.
    """
    explicit = [cutlass_dir, os.environ.get("MEGAMOK_CUTLASS_DIR")]
    source_root = os.path.dirname(os.path.dirname(INCLUDE_DIR))
    candidates = [INCLUDE_DIR]
    if os.path.isfile(os.path.join(source_root, ".gitmodules")):
        candidates.insert(0, os.path.join(source_root, "3rdparty", "cutlass"))
    candidates.extend(os.environ.get(name) for name in ("CUTLASS_PATH", "CUTLASS_HOME"))
    try:
        import deep_gemm

        # DeepGEMM wheels ship CUTLASS/CuTe headers under deep_gemm/include.
        candidates.append(os.path.join(os.path.dirname(deep_gemm.__file__), "include"))
    except ImportError:
        pass
    # NGC PyTorch images vendor CUTLASS with torchao.
    candidates += ["/opt/cutlass", "/usr/local/cutlass", "/opt/pytorch/ao/third_party/cutlass"]
    for root in explicit + candidates:
        if not root:
            continue
        if root in explicit and not any(
            os.path.isfile(os.path.join(include, "cutlass", "arch", "barrier.h"))
            for include in (os.path.join(root, "include"), root)
        ):
            raise RuntimeError(f"no CUTLASS headers under {root}")
        for include in (os.path.join(root, "include"), root):
            if not os.path.isfile(os.path.join(include, "cutlass", "arch", "barrier.h")):
                continue
            if not _cutlass_supports(include, arch):
                if root in explicit:
                    raise RuntimeError(f"CUTLASS at {root} does not support sm_{arch}")
                continue
            dirs = [include]
            util = os.path.join(root, "tools", "util", "include")
            if os.path.isdir(util):
                dirs.append(util)
            return dirs
    raise RuntimeError(
        f"MegaMoK needs CUTLASS headers supporting sm_{arch}. In a source checkout run "
        "git submodule update --init 3rdparty/cutlass, or pass cutlass_dir "
        "(MegaMoKConfig.ws_cutlass_dir) or set MEGAMOK_CUTLASS_DIR"
    )


def target_arch() -> str:
    """The ``sm_XXXa`` target of the current device, e.g. ``"103a"`` on B300."""
    capability = torch.cuda.get_device_capability()
    arch = _SUPPORTED_ARCHS.get(capability)
    if arch is None:
        raise RuntimeError(
            f"MegaMoK's JIT kernels require an SM100/SM103 GPU, got compute capability {capability}"
        )
    return arch


def build_cutlass_includes(arch: str) -> str:
    """CUTLASS include flags shared by the ahead-of-time extension and JIT kernels."""
    architectures = {"SM100": ("100a",), "SM103": ("103a",), "ALL": ("100a", "103a")}
    if arch not in architectures:
        raise ValueError(f"Unsupported ARCH {arch!r}; expected ALL, SM100 or SM103")
    includes = dict.fromkeys(path for target in architectures[arch]
                             for path in cutlass_include_dirs(None, target))
    return " ".join(f"-I{shlex.quote(path)}" for path in includes)


def source_digest(cutlass_include: str = INCLUDE_DIR) -> str:
    """Hash the MegaMoK sources and selected CUTLASS/CuTe headers for the JIT cache."""
    digest = hashlib.sha1()
    for base, component in ((INCLUDE_DIR, "megamok"), (cutlass_include, "cutlass"), (cutlass_include, "cute")):
        for root, _, files in sorted(os.walk(os.path.join(base, component))):
            for name in sorted(files):
                if name.endswith((".cu", ".cuh", ".h", ".hpp", ".cpp", ".inl")):
                    path = os.path.join(root, name)
                    digest.update(os.path.relpath(path, base).encode() + b"\0")
                    with open(path, "rb") as source:
                        digest.update(source.read())
    return digest.hexdigest()


def build(kernel: str, key, defines: list[str], cutlass_dir: str | None = None, verbose: bool = False):
    """JIT-build ``jit_kernels/<kernel>.cu`` + ``<kernel>_api.cpp`` with ``defines`` and return the module.

    ``key`` identifies the specialization (its repr goes into the build name with the architecture, the
    CUTLASS headers, ``MEGAMOK_EXTRA_DEFINES`` and the source digest)."""
    from torch.utils.cpp_extension import load

    arch = target_arch()
    include_dirs = cutlass_include_dirs(cutlass_dir, arch)
    extra = os.environ.get("MEGAMOK_EXTRA_DEFINES", "")
    digest = hashlib.sha1(repr((kernel, key, arch, include_dirs, extra, source_digest(include_dirs[0]))).encode()).hexdigest()[:16]
    return load(
        name=f"megamok_{kernel}_{digest}",
        sources=[os.path.join(_JIT_KERNELS_DIR, f"{kernel}.cu"), os.path.join(_JIT_KERNELS_DIR, f"{kernel}_api.cpp")],
        extra_cuda_cflags=["-std=c++20", "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo",
                           "-gencode", f"arch=compute_{arch},code=sm_{arch}", *defines, *extra.split()],
        extra_include_paths=list(dict.fromkeys([*include_dirs, INCLUDE_DIR])),
        extra_ldflags=["-lcuda"],
        verbose=verbose,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--cutlass-includes", required=True, choices=("SM100", "SM103", "ALL"))
    print(build_cutlass_includes(parser.parse_args().cutlass_includes))
