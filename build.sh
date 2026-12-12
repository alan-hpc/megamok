#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Build only MegaMoK. Override with MEGAMOK_ARCH=SM100 or SM103 for one architecture.
export MEGAMOK_ARCH="${MEGAMOK_ARCH:-ALL}"
# Check provenance before compiling; setup.py embeds it in megamok/build_info.json.
"${PYTHON:-python3}" build_metadata.py
"${PYTHON:-python3}" -m pip wheel \
    --no-build-isolation --no-deps \
    --wheel-dir "${MEGAMOK_WHEEL_DIR:-dist}" . "$@"
