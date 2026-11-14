"""Deprecated (F-236): the reference `exporter` module now lives in `omxcore.robot._ref.exporter` (the oracle the native verbs are tested
against, design docs/design/robot-api.md 1.1); this name stays importable for one release and is the very same module.
New code uses the facade: `robot.open(...)` and the Dataset's verbs.
"""
import sys

from ._ref import exporter as _ref_module

sys.modules[__name__] = _ref_module
