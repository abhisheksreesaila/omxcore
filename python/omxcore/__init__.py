"""omxcore: thin, zero-dependency Python front-end over the native Mojo SQL + Arrow + GPU engine (`libomxcore`)."""
from __future__ import annotations

from ._core import (
    Connection,
    DeviceTable,
    Result,
    Scan,
    Table,
    connect,
    device_info,
    gpu_available,
    read_parquet,
    scan_parquet,
    sql,
    write_parquet,
)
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
    "read_parquet",
    "scan_parquet",
    "write_parquet",
    "gpu_available",
    "device_info",
    "Connection",
    "Table",
    "Result",
    "Scan",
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
