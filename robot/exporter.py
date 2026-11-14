"""Deprecated (F-243): `omxcore.robot.exporter` keeps its old names for one release (`export`), now over the native facade
(robot/_compat.py; each proven equal to the reference, tests/reference/robot_ref/, by its ticket's test). New code: ds.export(out, episodes=...).
"""
import warnings

from ._compat import export  # noqa: F401

warnings.warn("omxcore.robot.exporter is deprecated and goes in the next release: use ds.export(out, episodes=...)", DeprecationWarning, stacklevel=2)
