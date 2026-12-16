"""Deprecated (F-236; warns DeprecationWarning since F-243): `omxcore.robot.native` is `omxcore.robot._lib`, kept under this
name for one release.

`import omxcore.robot.native` gives the very same module object as `omxcore.robot._lib` (every class, `lib()`, `_check`,
monkeypatching included). New code uses the facade: `robot.open(...)`, `robot.VectorIndex`, `robot.Video`. The package's own
tests and benchmarks moved to `_lib` (D-W236-3), so the warning reaches only outside callers.
"""
import sys
import warnings

from . import _lib

warnings.warn("omxcore.robot.native is deprecated: use omxcore.robot (robot.open, robot.VectorIndex, robot.Video); "
              "the module goes in the next release", DeprecationWarning, stacklevel=2)
sys.modules[__name__] = _lib
