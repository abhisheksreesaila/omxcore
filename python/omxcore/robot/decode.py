"""Deprecated (F-243): `omxcore.robot.decode` keeps its old names for one release (`frames`, `frames_at`, `sample_times`), now over the native facade
(robot/_compat.py; each proven equal to the reference, tests/reference/robot_ref/, by its ticket's test). New code: ds.decode(episodes, times) (Frames; .torch() for a tensor).
"""
import warnings

from ._compat import frames, frames_at, sample_times  # noqa: F401

warnings.warn("omxcore.robot.decode is deprecated and goes in the next release: use ds.decode(episodes, times) (Frames; .torch() for a tensor)", DeprecationWarning, stacklevel=2)
