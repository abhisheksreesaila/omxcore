"""Deprecated (F-236): `omxcore.robot.native` is now `omxcore.robot._lib`, kept under this name for one release.

`import omxcore.robot.native` gives the very same module object as `omxcore.robot._lib` (every class, `lib()`, `_check`,
monkeypatching included). New code uses the facade: `robot.open(...)`, `robot.VectorIndex`, `robot.Video`.
The import warns `PendingDeprecationWarning` (hidden by default, `-W default` shows it): the tests and benchmarks that use this
name, and C-boundary checks that require an empty stderr, move to `_lib` with F-243 (D-W236-3).
"""
import sys
import warnings

from . import _lib

warnings.warn("omxcore.robot.native is deprecated: use omxcore.robot (robot.open, robot.VectorIndex, robot.Video); "
              "the module goes in the next release", PendingDeprecationWarning, stacklevel=2)
sys.modules[__name__] = _lib
