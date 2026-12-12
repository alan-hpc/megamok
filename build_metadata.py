"""Source provenance embedded in each MegaMoK wheel."""

import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tomllib


BUILD_INPUTS = (
    ".gitmodules", "build.sh", "build_metadata.py", "Makefile", "MANIFEST.in", "pyproject.toml",
    "setup.py", "README.md", "LICENSE", "licenses", "csrc", "megamok", "mok",
)


def build_info(root: Path) -> dict:
    root = root.resolve()
    commit = os.environ.get("MEGAMOK_BUILD_COMMIT")
    dirty = os.environ.get("MEGAMOK_BUILD_DIRTY")
    if commit is None and dirty is None:
        try:
            commit = subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True, stderr=subprocess.PIPE,
            ).strip()
            status = subprocess.check_output(
                ["git", "status", "--porcelain", "--untracked-files=all", "--", *BUILD_INPUTS, "3rdparty/cutlass"],
                cwd=root, text=True, stderr=subprocess.PIPE,
            )
            dirty = "1" if status else "0"
        except (OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError(
                "Build from a Git checkout, or set MEGAMOK_BUILD_COMMIT and "
                "MEGAMOK_BUILD_DIRTY=0|1 for exported sources."
            ) from error
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit or "") or dirty not in ("0", "1"):
        raise ValueError("Build provenance requires a full Git commit ID and MEGAMOK_BUILD_DIRTY=0|1")

    digest = hashlib.sha256()
    for name in sorted((*BUILD_INPUTS, "3rdparty/cutlass/include", "3rdparty/cutlass/LICENSE.txt")):
        path = root / name
        files = sorted(path.rglob("*")) if path.is_dir() else [path]
        for source in files:
            if not source.is_file() or "__pycache__" in source.parts:
                continue
            if source.suffix in (".pyc", ".so") or source.name == "build_info.json":
                continue
            digest.update(source.relative_to(root).as_posix().encode() + b"\0")
            digest.update(hashlib.sha256(source.read_bytes()).digest())
    version = tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"]
    return dict(version=version, git_commit=commit.lower(), git_dirty=dirty == "1",
                source_sha256=digest.hexdigest(), arch=os.environ.get("MEGAMOK_ARCH", "SM103"))


if __name__ == "__main__":
    print(json.dumps(build_info(Path(__file__).parent), indent=2))
