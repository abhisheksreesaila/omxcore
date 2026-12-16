"""Deprecated (F-243): `omxcore.robot.search` keeps its old names for one release (`Index`, `moments_table`, `embedder_info`, `recorded_embedder`, `DIM`, `EMBEDDER_KEY`, `EmbedderMismatch`, `FormatError`), now over the native facade
(robot/_compat.py; each proven equal to the reference, tests/reference/robot_ref/, by its ticket's test). New code: robot.load_index(path) / ds.use_index(path) and .search(like= | phrase= | vector=).
"""
import warnings

from ._compat import Index, moments_table, embedder_info, recorded_embedder, DIM, EMBEDDER_KEY, EmbedderMismatch, FormatError  # noqa: F401

warnings.warn("omxcore.robot.search is deprecated and goes in the next release: use robot.load_index(path) / ds.use_index(path) and .search(like= | phrase= | vector=)", DeprecationWarning, stacklevel=2)
