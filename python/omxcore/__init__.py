"""omxcore: thin, zero-dependency Python front-end over the native Mojo SQL + GPU engine (`libomxcore`).

Coexistence note (V1-004a -> V1-005b): this package lives under `python/omxcore/` while legacy
repo-root `omxcore` files are being retired. Put `python/` first on `PYTHONPATH` (or install
the wheel built in V1-006) to import this v1.0 front-end without importing numpy, pyarrow, or
legacy modules.
"""
from __future__ import annotations

from ._core import Connection, DeviceTable, Result, Table, connect, device_info, gpu_available, sql
from ._errors import (
    ArgError,
    BudgetError,
    ClosedError,
    EmbedderMismatch,
    FileError,
    FormatError,
    InternalError,
    NoGPUError,
    OmxError,
    PluginError,
    StateError,
    UnsupportedError,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "connect",
    "sql",
    "gpu_available",
    "device_info",
    "Connection",
    "Table",
    "Result",
    "DeviceTable",
    "OmxError",
    "ArgError",
    "ClosedError",
    "StateError",
    "NoGPUError",
    "FileError",
    "FormatError",
    "UnsupportedError",
    "InternalError",
    "BudgetError",
    "EmbedderMismatch",
    "PluginError",
]
