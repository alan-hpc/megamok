"""MCore's ``mok`` API backed by the megamok distribution."""

import sys

from megamok import _C, __version__

from . import functional, ops

# Keep one native extension and one set of torch custom-op registrations.
sys.modules[__name__ + "._C"] = _C
__implementation__ = "megamok"
__all__ = ["functional", "ops", "__version__"]
