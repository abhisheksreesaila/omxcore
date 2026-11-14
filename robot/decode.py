"""Deprecated (F-236): the reference `decode` module now lives in `omxcore.robot._ref.decode` (the oracle the native verbs are tested
against, design docs/design/robot-api.md 1.1); this name stays importable for one release and is the very same module.
New code uses the facade: `robot.open(...)` and the Dataset's verbs.
"""
import sys

from ._ref import decode as _ref_module

sys.modules[__name__] = _ref_module
