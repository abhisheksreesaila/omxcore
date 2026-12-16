"""omxcore._core: thin zero-dependency Python front-end over libomxcore."""
from __future__ import annotations

import contextlib
import ctypes as C
import datetime
import os
import queue
import sys
import threading
from decimal import Decimal
from typing import Any, Iterator, Mapping, Sequence

from ._arrow import (
    _STREAM_NAME,
    capsule_pointer,
    export_array_capsules,
    export_schema_capsule,
    export_stream_capsule,
    wrap_array_as_stream,
)
from ._errors import ArgError, ClosedError, UnsupportedError
from ._lib import (
    OMX_DEVICE_GPU,
    OMX_KIND_BOOL,
    OMX_KIND_DATE,
    OMX_KIND_DECIMAL,
    OMX_KIND_FLOAT,
    OMX_KIND_INT,
    OMX_KIND_TEXT,
    OMX_KIND_TIMESTAMP,
    OMX_KIND_VECTOR,
    check,
    load_lib,
    parse_device,
)

_EPOCH_DATE = datetime.date(1970, 1, 1)
_EPOCH_NAIVE = datetime.datetime(1970, 1, 1)
_EPOCH_UTC = datetime.datetime(1970, 1, 1, tzinfo=datetime.timezone.utc)
_MIN_DATE_DAYS = (datetime.date.min - _EPOCH_DATE).days  # -719162 (0001-01-01)
_MAX_DATE_DAYS = (datetime.date.max - _EPOCH_DATE).days  # 2932896 (9999-12-31)


def _int_to_decimal(v: int, scale: int) -> Decimal:
    """Exact, context-precision-independent Decimal preserving trailing scale zeros."""
    return Decimal(f"{v}E-{scale}") if scale > 0 else Decimal(v)


class _Handle:
    """Thread-safe owned opaque C handle with in-flight tracking, context manager, and safe finalizer.

    `close()` marks the handle closing and frees the underlying C resource immediately when no call
    is in flight, or defers the free to the last in-flight caller exiting `_use()`. This prevents
    double-free and use-after-free when `close()` / `__del__` races with `sql()` or `cancel()`.
    """

    _free_fn_name: str = ""

    def __init__(self, handle: C.c_void_p):
        self._h: C.c_void_p | None = handle
        self._lib = load_lib()
        self._lock = threading.Lock()
        self._inflight = 0
        self._closing = False

    def _free_handle(self, h: C.c_void_p) -> None:
        if h.value and self._free_fn_name:
            getattr(self._lib, self._free_fn_name)(h)

    @contextlib.contextmanager
    def _use(self) -> Iterator[C.c_void_p]:
        with self._lock:
            h = self._h
            if self._closing or h is None or not h.value:
                raise ClosedError(f"this {type(self).__name__} is closed")
            self._inflight += 1
        try:
            yield h
        finally:
            to_free: C.c_void_p | None = None
            with self._lock:
                self._inflight -= 1
                if self._closing and self._inflight == 0 and self._h is not None:
                    to_free = self._h
                    self._h = None
            if to_free is not None:
                self._free_handle(to_free)

    @property
    def closed(self) -> bool:
        with self._lock:
            return self._closing or self._h is None or not self._h.value

    def close(self) -> None:
        to_free: C.c_void_p | None = None
        with self._lock:
            self._closing = True
            if self._inflight == 0 and self._h is not None:
                to_free = self._h
                self._h = None
        if to_free is not None:
            self._free_handle(to_free)

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self, _finalizing=sys.is_finalizing) -> None:
        if _finalizing():
            return
        try:
            self.close()
        except Exception:
            pass


class DeviceTable(_Handle):
    """A table or Parquet scan resident on the GPU (VRAM on CUDA, zero-copy unified memory on Apple Metal)."""

    _free_fn_name = "omx_device_table_free"

    @classmethod
    def _from_handle(cls, handle: C.c_void_p) -> DeviceTable:
        obj = cls.__new__(cls)
        _Handle.__init__(obj, handle)
        return obj

    def __init__(self, source: Table):
        if not isinstance(source, Table):
            raise ArgError(f"DeviceTable expects an omxcore.Table, got {type(source).__name__}")
        lib = load_lib()
        out = C.c_void_p()
        with source._use() as sh:
            check(lib, lib.omx_device_table_from_result(sh, C.byref(out)))
        super().__init__(out)

    @property
    def rows(self) -> int:
        with self._use() as h:
            return int(self._lib.omx_device_table_rows(h))

    @property
    def bytes(self) -> int:
        with self._use() as h:
            return int(self._lib.omx_device_table_bytes(h))

    @property
    def is_resident(self) -> bool:
        with self._use() as h:
            return bool(self._lib.omx_device_table_is_resident(h))

    def __len__(self) -> int:
        return self.rows

    def __repr__(self) -> str:
        if self.closed:
            return "<DeviceTable closed>"
        return f"<DeviceTable rows={self.rows} bytes={self.bytes} resident={self.is_resident}>"


class Table(_Handle):
    """An immutable columnar table or SQL query result backed by omxcore's native SharedTable."""

    _free_fn_name = "omx_result_free"

    @classmethod
    def _from_handle(cls, handle: C.c_void_p) -> Table:
        obj = cls.__new__(cls)
        _Handle.__init__(obj, handle)
        return obj

    @property
    def rows(self) -> int:
        with self._use() as h:
            return int(self._lib.omx_result_rows(h))

    @property
    def columns(self) -> list[str]:
        lib = self._lib
        with self._use() as h:
            ncols = int(lib.omx_result_columns(h))
            names: list[str] = []
            for c in range(ncols):
                need = int(lib.omx_result_column_name(h, c, None, 0))
                if need < 0:
                    check(lib, need)
                buf = C.create_string_buffer(need)
                got = int(lib.omx_result_column_name(h, c, buf, need))
                if got < 0:
                    check(lib, got)
                names.append(buf.value.decode("utf-8"))
            return names

    @property
    def shape(self) -> tuple[int, int]:
        with self._use() as h:
            return (int(self._lib.omx_result_rows(h)), int(self._lib.omx_result_columns(h)))

    @property
    def device(self) -> str:
        with self._use() as h:
            dev = int(self._lib.omx_result_device(h))
        if dev < 0:
            check(self._lib, dev)
        return "gpu" if dev == OMX_DEVICE_GPU else "cpu"

    @property
    def notes(self) -> str:
        lib = self._lib
        with self._use() as h:
            need = int(lib.omx_result_notes(h, None, 0))
            if need < 0:
                check(lib, need)
            buf = C.create_string_buffer(need)
            got = int(lib.omx_result_notes(h, buf, need))
            if got < 0:
                check(lib, got)
            return buf.value.decode("utf-8")

    def pin(self) -> DeviceTable:
        """Pin this table onto the GPU and return its `DeviceTable` handle."""
        return DeviceTable(self)

    # ---- Arrow PyCapsule Interface (zero external dependencies) ------------------------------------------------

    def __arrow_c_schema__(self) -> object:
        with self._use() as h:
            return export_schema_capsule(h)

    def __arrow_c_array__(self, requested_schema=None) -> tuple[object, object]:
        # Per the Arrow PyCapsule spec, producers that do not convert to `requested_schema` may ignore it.
        del requested_schema
        with self._use() as h:
            return export_array_capsules(h)

    def __arrow_c_stream__(self, requested_schema=None) -> object:
        # Per the Arrow PyCapsule spec, producers that do not convert to `requested_schema` may ignore it.
        del requested_schema
        with self._use() as h:
            return export_stream_capsule(h, chunk_rows=0)

    # ---- Optional ecosystem conversions (lazy imports) ---------------------------------------------------------

    def to_arrow(self) -> Any:
        try:
            import pyarrow as pa
        except ImportError as exc:
            raise ImportError("to_arrow() requires pyarrow (install pyarrow)") from exc
        return pa.table(self)

    def to_polars(self) -> Any:
        try:
            import polars as pl
        except ImportError as exc:
            raise ImportError("to_polars() requires polars (install polars)") from exc
        return pl.from_arrow(self)

    def to_pandas(self) -> Any:
        return self.to_arrow().to_pandas()

    # ---- Pure-Python zero-dependency row / column materialization ----------------------------------------------

    def _read_column_locked(self, h: C.c_void_p, c: int, n: int) -> list[Any]:
        lib = self._lib
        if n == 0:
            return []
        kind = int(lib.omx_result_column_kind(h, c))
        if kind < 0:
            check(lib, kind)
        valid = (C.c_uint8 * n)()
        check(lib, lib.omx_result_valid(h, c, valid, n))

        if kind == OMX_KIND_INT:
            wide = int(lib.omx_result_column_is_wide(h, c))
            if wide < 0:
                check(lib, wide)
            if wide:
                lo = (C.c_int64 * n)()
                hi = (C.c_int64 * n)()
                check(lib, lib.omx_result_wide_int128(h, c, lo, hi, n))
                return [
                    ((int(hi[i]) << 64) | (int(lo[i]) & 0xFFFFFFFFFFFFFFFF)) if valid[i] else None
                    for i in range(n)
                ]
            vals = (C.c_int64 * n)()
            check(lib, lib.omx_result_int64(h, c, vals, n))
            return [int(vals[i]) if valid[i] else None for i in range(n)]

        if kind == OMX_KIND_DECIMAL:
            scale = int(lib.omx_result_column_scale(h, c))
            if scale < 0:
                check(lib, scale)
            wide = int(lib.omx_result_column_is_wide(h, c))
            if wide < 0:
                check(lib, wide)
            if wide:
                lo = (C.c_int64 * n)()
                hi = (C.c_int64 * n)()
                check(lib, lib.omx_result_wide_int128(h, c, lo, hi, n))
                return [
                    _int_to_decimal((int(hi[i]) << 64) | (int(lo[i]) & 0xFFFFFFFFFFFFFFFF), scale)
                    if valid[i]
                    else None
                    for i in range(n)
                ]
            vals = (C.c_int64 * n)()
            check(lib, lib.omx_result_int64(h, c, vals, n))
            return [_int_to_decimal(int(vals[i]), scale) if valid[i] else None for i in range(n)]

        if kind == OMX_KIND_TEXT:
            vals = (C.c_int64 * n)()
            check(lib, lib.omx_result_int64(h, c, vals, n))
            nw = int(lib.omx_result_word_count(h, c))
            if nw < 0:
                check(lib, nw)
            words = [lib.omx_result_word(h, c, w).decode("utf-8") for w in range(nw)]
            return [words[int(vals[i])] if valid[i] else None for i in range(n)]

        if kind == OMX_KIND_DATE:
            vals = (C.c_int64 * n)()
            check(lib, lib.omx_result_int64(h, c, vals, n))
            out_dates: list[datetime.date | None] = []
            for i in range(n):
                if not valid[i]:
                    out_dates.append(None)
                else:
                    days = int(vals[i])
                    if days < _MIN_DATE_DAYS or days > _MAX_DATE_DAYS:
                        raise OverflowError(
                            f"date32 value {days} days is outside Python datetime.date range "
                            f"(0001-01-01..9999-12-31); use to_arrow() instead"
                        )
                    out_dates.append(_EPOCH_DATE + datetime.timedelta(days=days))
            return out_dates

        if kind == OMX_KIND_BOOL:
            vals = (C.c_int64 * n)()
            check(lib, lib.omx_result_int64(h, c, vals, n))
            return [bool(vals[i]) if valid[i] else None for i in range(n)]

        if kind == OMX_KIND_FLOAT:
            vals = (C.c_double * n)()
            check(lib, lib.omx_result_float64(h, c, vals, n))
            return [float(vals[i]) if valid[i] else None for i in range(n)]

        if kind == OMX_KIND_TIMESTAMP:
            scale = int(lib.omx_result_column_scale(h, c))
            epoch = _EPOCH_UTC if scale == 1 else _EPOCH_NAIVE
            vals = (C.c_int64 * n)()
            check(lib, lib.omx_result_int64(h, c, vals, n))
            out_ts: list[Any] = []
            for i in range(n):
                if not valid[i]:
                    out_ts.append(None)
                else:
                    sec, rem_ns = divmod(int(vals[i]), 1_000_000_000)
                    out_ts.append(epoch + datetime.timedelta(seconds=sec, microseconds=rem_ns // 1000))
            return out_ts

        if kind == OMX_KIND_VECTOR:
            dim = int(lib.omx_result_column_dim(h, c))
            if dim < 0:
                check(lib, dim)
            total = n * dim
            vals = (C.c_float * max(total, 1))()
            check(lib, lib.omx_result_vectors(h, c, vals, total))
            return [
                [float(vals[i * dim + j]) for j in range(dim)] if valid[i] else None
                for i in range(n)
            ]

        raise UnsupportedError(f"unsupported column kind {kind}")

    def to_pydict(self) -> dict[str, list[Any]]:
        lib = self._lib
        with self._use() as h:
            n = int(lib.omx_result_rows(h))
            ncols = int(lib.omx_result_columns(h))
            out: dict[str, list[Any]] = {}
            for c in range(ncols):
                need = int(lib.omx_result_column_name(h, c, None, 0))
                if need < 0:
                    check(lib, need)
                buf = C.create_string_buffer(need)
                got = int(lib.omx_result_column_name(h, c, buf, need))
                if got < 0:
                    check(lib, got)
                out[buf.value.decode("utf-8")] = self._read_column_locked(h, c, n)
            return out

    def fetchall(self) -> list[tuple[Any, ...]]:
        lib = self._lib
        with self._use() as h:
            n = int(lib.omx_result_rows(h))
            ncols = int(lib.omx_result_columns(h))
            if n == 0 or ncols == 0:
                return []
            cols = [self._read_column_locked(h, c, n) for c in range(ncols)]
            return list(zip(*cols))

    def fetchone(self) -> tuple[Any, ...] | None:
        rows = self.fetchall()
        return rows[0] if rows else None

    def __len__(self) -> int:
        return self.rows

    def __repr__(self) -> str:
        if self.closed:
            return "<Table closed>"
        return f"<Table rows={self.rows} columns={self.columns!r} device={self.device!r}>"


Result = Table


def _encode_params(params: Sequence[Sequence[float]] | None):
    if not params:
        return None, None, 0
    flat: list[float] = []
    lens: list[int] = []
    for vec in params:
        v = [float(x) for x in vec]
        lens.append(len(v))
        flat.extend(v)
    c_vals = (C.c_float * max(len(flat), 1))(*flat)
    c_lens = (C.c_int64 * len(lens))(*lens)
    return c_vals, c_lens, len(lens)


class _SqlWorker:
    """Reusable daemon thread per Connection so main-thread `sql()` remains SIGINT-interruptible
    without per-query thread spawn overhead or mutating process-wide signal handlers."""

    def __init__(self, lib: C.CDLL):
        self._lib = lib
        self._q: queue.SimpleQueue[tuple | None] = queue.SimpleQueue()
        self._thread = threading.Thread(target=self._run, name="omxcore-sql", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        lib = self._lib
        while True:
            item = self._q.get()
            if item is None:
                return
            h, q_b, c_vals, c_lens, n_params, dev, out, box, done = item
            try:
                if n_params > 0:
                    rc = lib.omx_conn_sql_params(h, q_b, c_vals, c_lens, n_params, dev, C.byref(out))
                else:
                    rc = lib.omx_conn_sql(h, q_b, dev, C.byref(out))
                # Capture thread-local omx_last_error on THIS worker thread (the thread that ran the C call).
                check(lib, rc)
            except BaseException as exc:
                box[0] = exc
            finally:
                done.set()

    def run_interruptible(
        self,
        h: C.c_void_p,
        q_b: bytes,
        c_vals: Any,
        c_lens: Any,
        n_params: int,
        dev: int,
    ) -> C.c_void_p:
        out = C.c_void_p()
        box: list[BaseException | None] = [None]
        done = threading.Event()
        self._q.put((h, q_b, c_vals, c_lens, n_params, dev, out, box, done))
        try:
            while not done.wait(0.05):
                pass
        except KeyboardInterrupt:
            self._lib.omx_conn_cancel(h)
            done.wait()
            if out.value:
                self._lib.omx_result_free(out)
            raise
        if box[0] is not None:
            if out.value:
                self._lib.omx_result_free(out)
            raise box[0]
        return out

    def stop(self) -> None:
        self._q.put(None)
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


class Connection(_Handle):
    """A persistent thread-safe SQL catalog connection with optional GPU table pinning."""

    _free_fn_name = "omx_close"

    def __init__(self):
        lib = load_lib()
        out = C.c_void_p()
        check(lib, lib.omx_connect(C.byref(out)))
        super().__init__(out)
        self._worker: _SqlWorker | None = None

    def _get_worker(self) -> _SqlWorker:
        with self._lock:
            if self._worker is None:
                self._worker = _SqlWorker(self._lib)
            return self._worker

    def _free_handle(self, h: C.c_void_p) -> None:
        worker = self._worker
        self._worker = None
        if worker is not None:
            worker.stop()
        super()._free_handle(h)

    def register(self, name: str, obj: Any, *, pin: bool = False) -> Connection:
        if not isinstance(name, str) or not name:
            raise ArgError("register(): table name must be a non-empty string")
        lib = self._lib
        name_b = name.encode("utf-8")
        pin_flag = 1 if pin else 0

        if isinstance(obj, Table):
            with self._use() as h, obj._use() as th:
                check(lib, lib.omx_conn_register_result(h, name_b, th, pin_flag))
            return self

        if isinstance(obj, DeviceTable):
            with self._use() as h, obj._use() as dth:
                check(lib, lib.omx_conn_register_device_table(h, name_b, dth))
            return self

        if isinstance(obj, (str, os.PathLike)):
            with self._use() as h:
                check(lib, lib.omx_conn_register_parquet(h, name_b, os.fsencode(os.fspath(obj)), pin_flag))
            return self

        if hasattr(obj, "__arrow_c_stream__"):
            with self._use() as h:
                cap = obj.__arrow_c_stream__()
                ptr = capsule_pointer(cap, _STREAM_NAME)
                rc = lib.omx_conn_register_arrow_stream(h, name_b, ptr, pin_flag)
                check(lib, rc)
            return self

        if hasattr(obj, "__arrow_c_array__"):
            with self._use() as h:
                s_cap, a_cap = obj.__arrow_c_array__()
                cap = wrap_array_as_stream(s_cap, a_cap)
                ptr = capsule_pointer(cap, _STREAM_NAME)
                rc = lib.omx_conn_register_arrow_stream(h, name_b, ptr, pin_flag)
                check(lib, rc)
            return self

        if type(obj).__module__.startswith("pandas"):
            try:
                import pyarrow as pa
            except ImportError as exc:
                raise UnsupportedError("registering a pandas.DataFrame requires pyarrow (install pyarrow)") from exc
            return self.register(name, pa.Table.from_pandas(obj, preserve_index=False), pin=pin)

        raise ArgError(
            f"cannot register object of type {type(obj).__name__}: expected omxcore.Table, "
            f"DeviceTable, Parquet path, or Arrow PyCapsule object (__arrow_c_stream__ / __arrow_c_array__)"
        )

    def pin(self, name: str) -> Connection:
        if not isinstance(name, str) or not name:
            raise ArgError("pin(): table name must be a non-empty string")
        with self._use() as h:
            check(self._lib, self._lib.omx_conn_pin(h, name.encode("utf-8")))
        return self

    def unpin(self, name: str) -> Connection:
        if not isinstance(name, str) or not name:
            raise ArgError("unpin(): table name must be a non-empty string")
        with self._use() as h:
            check(self._lib, self._lib.omx_conn_unpin(h, name.encode("utf-8")))
        return self

    def is_pinned(self, name: str) -> bool:
        if not isinstance(name, str) or not name:
            raise ArgError("is_pinned(): table name must be a non-empty string")
        with self._use() as h:
            rc = int(self._lib.omx_conn_is_pinned(h, name.encode("utf-8")))
        if rc < 0:
            check(self._lib, rc)
        return rc == 1

    def unregister(self, name: str) -> Connection:
        if not isinstance(name, str) or not name:
            raise ArgError("unregister(): table name must be a non-empty string")
        with self._use() as h:
            check(self._lib, self._lib.omx_conn_unregister(h, name.encode("utf-8")))
        return self

    def cancel(self) -> None:
        """Signal cancellation of an in-flight SQL query on this connection (lock-free, safe from another thread)."""
        try:
            with self._use() as h:
                self._lib.omx_conn_cancel(h)
        except ClosedError:
            pass

    def sql(
        self,
        query: str,
        *,
        device: str = "auto",
        params: Sequence[Sequence[float]] | None = None,
    ) -> Result:
        if not isinstance(query, str):
            raise ArgError("sql(): query must be a string")
        lib = self._lib
        dev = parse_device(device)
        q_b = query.encode("utf-8")
        c_vals, c_lens, n_params = _encode_params(params)

        with self._use() as h:
            if threading.current_thread() is threading.main_thread():
                out = self._get_worker().run_interruptible(h, q_b, c_vals, c_lens, n_params, dev)
            else:
                out = C.c_void_p()
                if n_params > 0:
                    rc = lib.omx_conn_sql_params(h, q_b, c_vals, c_lens, n_params, dev, C.byref(out))
                else:
                    rc = lib.omx_conn_sql(h, q_b, dev, C.byref(out))
                check(lib, rc)
        return Table._from_handle(out)

    def __repr__(self) -> str:
        return "<Connection closed>" if self.closed else "<Connection open>"


def connect() -> Connection:
    """Create a new persistent thread-safe omxcore SQL connection."""
    return Connection()


def sql(
    query: str,
    *,
    tables: Mapping[str, Any] | None = None,
    device: str = "auto",
    params: Sequence[Sequence[float]] | None = None,
) -> Result:
    """Run a one-shot SQL query, optionally registering `tables` for this query."""
    if not isinstance(query, str):
        raise ArgError("sql(): query must be a string")
    if tables:
        with connect() as conn:
            for name, obj in tables.items():
                conn.register(name, obj)
            return conn.sql(query, device=device, params=params)
    lib = load_lib()
    dev = parse_device(device)
    c_vals, c_lens, n_params = _encode_params(params)
    out = C.c_void_p()
    rc = lib.omx_sql_device(
        query.encode("utf-8"),
        None,
        None,
        0,
        c_vals,
        c_lens,
        n_params,
        dev,
        C.byref(out),
    )
    check(lib, rc)
    return Table._from_handle(out)


def gpu_available() -> bool:
    """Return True if omxcore can use a GPU (NVIDIA CUDA or Apple Silicon Metal) on this machine."""
    return bool(load_lib().omx_gpu_available())


def device_info() -> str:
    """Return GPU description ('<name> · <api>'), or '' when no GPU is available."""
    lib = load_lib()
    need = int(lib.omx_device_info(None, 0))
    if need <= 1:
        return ""
    buf = C.create_string_buffer(need)
    got = int(lib.omx_device_info(buf, need))
    if got < 0:
        check(lib, got)
    return buf.value.decode("utf-8")
