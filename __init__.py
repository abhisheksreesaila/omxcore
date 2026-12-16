"""omxcore: a compute engine (CPU and GPU) with persistence to open Parquet files.

The Python package; the Mojo package (no Python) is `omxcore` too. `import mxframe` still works, as a forwarding
module, for one release (see compat/mxframe/).
"""

__version__ = "0.6.0"

# V1-004b coexistence until V1-005b retires repo-root legacy modules: let `omxcore.robot` resolve from `python/omxcore/robot/`.
import os as _os
_v1_pkg_dir = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "python", "omxcore")
if _os.path.isdir(_v1_pkg_dir) and _v1_pkg_dir not in __path__:
    __path__.append(_v1_pkg_dir)

# Lazy expression layer
from .lazy_expr import Expr, col, lit, when, row_number

# Lazy frame & logical plan
from .lazy_frame import (
    LogicalPlan, Scan, ParquetScan, Filter, Project, Aggregate,
    Sort, Limit, Distinct, Join,
    LazyFrame, LazyGroupBy, GPUFrame,
    DeviceType,
)

# Lazy Parquet source (pyarrow.parquet is imported only when a file is scanned)
from .io_parquet import scan_parquet, read_parquet_table

# Optimizer
from .optimizer import PlanOptimizer, OptimizationResult, optimize_plan

# Plan validation
from .plan_validation import PlanValidationError, validate_plan, validate_plan_or_raise

_RUNTIME_EXPORTS = {"GraphCompiler", "CustomOpsCompiler", "KERNELS_PATH"}


def _runtime_import_error() -> ImportError:
    return ImportError(
        "omxcore computation requires the Modular MAX runtime. "
        "Install with: pip install 'mxframe[runtime]'"
    )


def __getattr__(name: str):
    if name not in _RUNTIME_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        if name == "GraphCompiler":
            from .compiler import GraphCompiler
            return GraphCompiler
        from .custom_ops import CustomOpsCompiler, KERNELS_PATH
        return CustomOpsCompiler if name == "CustomOpsCompiler" else KERNELS_PATH
    except ImportError as exc:
        raise _runtime_import_error() from exc


# CPU worker budget (env MXFRAME_CPU_THREADS, default all cores).  Pure ctypes/numpy import.
from .aot_kernels import get_cpu_threads, set_cpu_threads


def clear_cache() -> None:
    try:
        from .custom_ops import clear_cache as _clear_cache
    except ImportError as exc:
        raise _runtime_import_error() from exc
    _clear_cache()

# SQL frontend (optional; requires `sqlglot`). Imported on first call: sqlglot
# costs ~37 ms at import and most programs never use SQL.
def sql(*args, **kwargs):
    """Run a SQL query over Arrow tables / LazyFrames, e.g. ``mx.sql("SELECT ... FROM t", t=table)``.

    Parsed with sqlglot into the same LogicalPlan the DataFrame API builds.
    """
    try:
        from .sql_frontend import sql as _sql
    except ImportError:
        raise ImportError(
            "omxcore.sql requires the optional `sqlglot` dependency. "
            "Install with: pip install 'mxframe[sql]'"
        ) from None
    return _sql(*args, **kwargs)


def calibrate(full: bool = False, **kwargs):
    """Measure this machine (link bandwidth, GPU init, per-kernel cost fits) and save it
    to ~/.mxframe/calibration.json.  Quick mode takes < 30 s.  See `omxcore.calibration`.

    Imported lazily so `import omxcore` stays fast.
    """
    from .calibration import calibrate as _calibrate
    return _calibrate(full, **kwargs)


def warmup(device: str = "auto") -> float:
    """Pre-initialize MAX runtime and pre-compile a canonical graph for fast first-query.

    Call once at application startup (or at the top of a notebook) to absorb the
    one-time JIT / framework-bootstrap cost before running real workloads.

    Steps performed:
      1. Create and cache the InferenceSession  (GPU context init, kernel library load).
      2. Run a tiny synthetic groupby-sum computation (~1 K rows) through the full
         MAX Graph compile-and-execute pipeline.  This triggers MLIR / LLVM / CUDA JIT
         bootstrapping so the first real query experiences no cold-start penalty.

    Args:
        device: "auto" (default), "cpu", or "gpu".

    Returns:
        Wall-clock seconds consumed by warmup (diagnostic; can be ignored).
    """
    import time as _t
    import pyarrow as _pa
    import numpy as _np

    try:
        from .custom_ops import CustomOpsCompiler
    except ImportError as exc:
        raise _runtime_import_error() from exc

    t0 = _t.perf_counter()

    # Step 1: session init (cached -- effectively free on repeat calls)
    CustomOpsCompiler(device=device)

    # Step 2: synthetic groupby-sum to trigger MAX JIT bootstrap.
    # 1 024-row table, 8 groups, one float32 value column.
    _N = 1024
    _rng = _np.random.default_rng(0)
    _tiny = _pa.table({
        "g": _pa.array((_rng.integers(0, 8, size=_N)).astype(_np.int32)),
        "v": _pa.array(_rng.uniform(0.0, 1.0, size=_N).astype(_np.float32)),
    })
    try:
        (LazyFrame(Scan(_tiny))
         .groupby("g")
         .agg(col("v").sum().alias("s"))
         .compute(device=device))
    except Exception:
        pass  # best-effort; never block user code on warmup failure

    return _t.perf_counter() - t0




# ── I/O & conversion helpers (Phase 7) ─────────────────────── #



def from_arrow(table) -> "LazyFrame":
    return LazyFrame(Scan(table))


def from_pandas(df) -> "LazyFrame":
    import pandas as _pd
    import pyarrow as _pa
    return LazyFrame(Scan(_pa.Table.from_pandas(df, preserve_index=False)))


def from_polars(df) -> "LazyFrame":
    return LazyFrame(Scan(df.to_arrow()))


def read_csv(path: str, **kwargs) -> "LazyFrame":
    import pyarrow.csv as _pa_csv
    return LazyFrame(Scan(_pa_csv.read_csv(path, **kwargs)))


def read_parquet(path: str, **kwargs) -> "LazyFrame":
    import os
    if set(kwargs) <= {"columns"} and os.path.isfile(os.fspath(path)):
        # ParquetFile path: pq.read_table imports pyarrow.dataset, which imports pandas (~150 ms)
        return LazyFrame(Scan(read_parquet_table(path, columns=kwargs.get("columns"), dictionary=False)))
    import pyarrow.parquet as _pq
    return LazyFrame(Scan(_pq.read_table(path, **kwargs)))

__all__ = [
    # lazy_expr
    "Expr", "col", "lit", "when", "row_number",
    # lazy_frame
    "LogicalPlan", "Scan", "ParquetScan", "Filter", "Project", "Aggregate",
    "Sort", "Limit", "Distinct", "Join",
    "LazyFrame", "LazyGroupBy", "GPUFrame", "DeviceType",
    # compiler
    "GraphCompiler",
    # optimizer
    "PlanOptimizer", "OptimizationResult", "optimize_plan",
    # plan validation
    "PlanValidationError", "validate_plan", "validate_plan_or_raise",
    # custom_ops
    "CustomOpsCompiler", "KERNELS_PATH",
    # caching
    "clear_cache", "warmup", "calibrate",
    # I/O
    "from_arrow", "from_pandas", "from_polars", "read_csv", "read_parquet",
    "scan_parquet", "read_parquet_table",
    # SQL
    "sql",
]


# ── background warm-up ─────────────────────────────────────────────────────────
# Loading the CPU kernel libraries (Mojo runtime, dlopen ~45 ms) and the engine
# modules happens on the first query otherwise. Doing it on a background thread
# from import time overlaps it with whatever the program does next (typically
# reading data). CPU only: the GPU is never touched here. MXFRAME_WARM=0 disables.

def _background_warm():
    try:
        from . import custom_ops, pipeline_exec, pipeline_kernels, coproc_fused, auto_mode, arrow_dict  # noqa: F401
        custom_ops._load_aot_kernels()
        pipeline_kernels._load_cpu()
        from . import group_keys
        group_keys._load()
        from . import io_parquet, plan_validation, optimizer, join_engine, np_arrow, lazy_expr, pipeline_program, native_exec  # noqa: F401
        if native_exec.available():
            native_exec._load()
        # pyarrow.compute itself is not preloaded (~25 ms of wrapper docstrings): `_lazy_pc.pc` calls
        # its functions through pyarrow._compute, and the engine avoids Arrow methods that import it
        import pyarrow._compute  # noqa: F401
    except Exception:
        pass


def _start_background_warm():
    import os
    import threading
    if os.environ.get("MXFRAME_WARM", "1") == "0":
        return None
    t = threading.Thread(target=_background_warm, name="mxframe-warm", daemon=True)
    t.start()
    # A fork while the thread holds an import lock or is inside dlopen would leave
    # the child waiting on a lock no thread will release: wait for it first.
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(before=lambda: t.join(30))
    return t


_warm_thread = _start_background_warm()
