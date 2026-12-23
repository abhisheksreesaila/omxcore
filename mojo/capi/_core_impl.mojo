"""V1-002: core C-ABI implementation helpers (non-export module imported by `mojo/capi/libomxcore.mojo`).

Every `@export` symbol stays in `mojo/capi/libomxcore.mojo` (Mojo 1.1 drops uncalled imported `@export`s).
This module holds the core handle structs (`_Result`, `_Scan`, `_DeviceTable`, `_Conn`) and their
implementations: persistent `Catalog` connections with per-connection pthread locking, GPU pinning
(`PlannerOptions.device_tables`), lock-free query cancellation (`JobCtl`), Parquet read/write/scan,
device info, and 128-bit wide integer accessors.
"""
from std.atomic import Atomic
from std.ffi import external_call
from std.memory import Pointer, UnsafePointer
from omxcore.gpu_turn import gpu_turn_down
from omxcore.arrowc import (
    import_stream as _arrow_import,
    release_stream as _arrow_release_stream,
    IMPORT_UNSUPPORTED as _IMPORT_UNSUPPORTED,
    IMPORT_PRODUCER as _IMPORT_PRODUCER,
)
from omxcore.bind import Catalog, SRC_SCAN
from omxcore.csv import read_csv, CsvOptions
from omxcore.gpu import DeviceTable, gpu_available, gpu_device
from omxcore.job import JobCtl, W_CANCEL, CANCEL_NONE, CANCEL_ASKED, WORDS as _JOB_WORDS
from omxcore.parquet import read_parquet, scan_parquet, write_parquet, ParquetScan, physical_memory
from omxcore.planner import PlannerOptions
from omxcore.query import CPU, GPU, AUTO
from omxcore.robot.errors import (
    OMX_OK,
    OMX_E_ARG,
    OMX_E_HANDLE,
    OMX_E_STATE,
    OMX_E_NO_GPU,
    OMX_E_IO,
    OMX_E_FORMAT,
    OMX_E_UNSUPPORTED,
    OMX_E_FAILED,
    OMX_E_PLUGIN,
    sql_failure,
)
from omxcore.sql import parse_query, query_files, lower_ascii
from omxcore.sqlquery import sql, sql_params
from omxcore.table import SharedTable, INT, DECIMAL, TEXT, FLOAT, VECTOR
from _handles import (
    _I64,
    _U8,
    _owned,
    _c_string,
    _c_text,
    _set_error,
    _fail,
    _runtime,
    _put_box,
    _free_box,
    _copy_c_buf,
    _readable,
    _mutex_new,
    _mutex_free,
    _mutex_lock,
    _mutex_unlock,
)

comptime _F32 = Pointer[Float32, MutUntrackedOrigin]
comptime _F64 = Pointer[Float64, MutUntrackedOrigin]


# ---- result table handle -------------------------------------------------------------------------------------------


struct _Result(Movable):
    var t: SharedTable
    var words: List[List[Int]]      # per column: C copies of its dictionary's words, made on first use (freed with the handle)
    var device: Int32               # OMX_DEVICE_CPU (0) or OMX_DEVICE_GPU (1)
    var notes: String               # newline-joined planner/execution notes

    def __init__(out self, t: SharedTable, device: Int32 = 0, var notes: String = String()):
        self.t = t
        self.words = List[List[Int]]()
        for _ in range(t.columns()):
            self.words.append(List[Int]())
        self.device = device
        self.notes = notes^

    def word(mut self, c: Int, code: Int) -> Int:
        if len(self.words[c]) == 0:
            var d = self.t.dictionary(c)
            for k in range(len(d)):
                self.words[c].append(_c_string(d[k]))
        return self.words[c][code]

    def __del__(deinit self):
        for c in range(len(self.words)):
            for p in self.words[c]:
                if _owned(p):
                    external_call["free", NoneType](p)


comptime _ResP = UnsafePointer[_Result, MutAnyOrigin]


def _new_result(t: SharedTable, out_handle: Int, device: Int32 = 0, var notes: String = String()):
    _put_box(_Result(t, device, notes^), out_handle)


def _join_notes(notes: List[String]) -> String:
    var s = String()
    for i in range(len(notes)):
        if i > 0:
            s += "\n"
        s += notes[i]
    return s^


def _map_c_device(c_dev: Int, what: String, mut out_dev: Int) -> Int32:
    """Maps C `OMX_DEVICE_AUTO` (-1), `OMX_DEVICE_CPU` (0), `OMX_DEVICE_GPU` (1) to engine `AUTO`/`CPU`/`GPU`."""
    if c_dev == -1:
        out_dev = AUTO
        return OMX_OK
    if c_dev == 0:
        out_dev = CPU
        return OMX_OK
    if c_dev == 1:
        if not gpu_available():
            return _set_error(OMX_E_NO_GPU, what + ": OMX_DEVICE_GPU requested, and no GPU is available")
        out_dev = GPU
        return OMX_OK
    return _set_error(OMX_E_ARG, what + ": device must be OMX_DEVICE_AUTO (-1), OMX_DEVICE_CPU (0) or OMX_DEVICE_GPU (1), not " + String(c_dev))


def _col(r: Int, c: Int, what: String) -> Int32:
    if r == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    var n = _ResP(unsafe_from_address=r)[].t.columns()
    if c < 0 or c >= n:
        return _set_error(OMX_E_ARG, what + ": column " + String(c) + " of " + String(n))
    return OMX_OK


def _rows_fit(r: Int, c: Int, n: Int, per_row: Int, what: String) -> Int32:
    var rc = _col(r, c, what)
    if rc != OMX_OK:
        return rc
    var rows = _ResP(unsafe_from_address=r)[].t.rows()
    if n < rows * per_row:
        return _set_error(OMX_E_ARG, what + ": the buffer holds " + String(n) + " values, " + String(rows * per_row) + " needed")
    return OMX_OK


def _load_query_files(mut cat: Catalog, text: String, what: String, job: JobCtl = JobCtl()) -> Int32:
    """Loads any unregistered Parquet/CSV/TSV file paths referenced in `FROM`/`JOIN` into `cat`."""
    var files = List[String]()
    try:
        files = query_files(parse_query(text))
    except:
        pass
    for f in files:
        if job.cancelled():
            return _set_error(OMX_E_FAILED, what + ": cancelled")
        if cat.find(f) >= 0:
            continue
        if not _readable(f):
            return _set_error(OMX_E_IO, what + ": `" + f + "` cannot be opened for reading (missing, not a regular file, or no permission)")
        var dot = f.rfind(".")
        var ext = lower_ascii(String(f[byte=dot + 1:])) if dot >= 0 else String()
        if ext == "parquet" or ext == "pq":
            try:
                var scan_or: Optional[ParquetScan] = None
                try:
                    scan_or = scan_parquet(f)
                except:
                    scan_or = None
                if scan_or:
                    var scan = scan_or.take()
                    var mem = physical_memory()
                    if mem > 0 and scan.file_bytes() * 4 > mem:
                        cat.add_scan(f, scan)
                    else:
                        var rp = read_parquet(f, job)
                        cat.add_table(f, rp.take_table().share())
                else:
                    var rv = read_parquet(f, job)
                    cat.add_table(f, rv.take_table().share())
            except e:
                if job.cancelled():
                    return _set_error(OMX_E_FAILED, what + ": cancelled")
                return _fail(e, OMX_E_FORMAT, what)
        elif ext == "csv" or ext == "tsv" or ext == "tab" or ext == "txt":
            try:
                var rc = read_csv(f, CsvOptions(), job)
                cat.add_table(f, rc.take_table().share())
            except e:
                if job.cancelled():
                    return _set_error(OMX_E_FAILED, what + ": cancelled")
                return _fail(e, OMX_E_FORMAT, what)
        else:
            return _set_error(OMX_E_FORMAT, what + ": cannot tell the format of `" + f + "`: use a .parquet, .csv or .tsv file")
    return OMX_OK


# ---- device discovery & wide-int result readers --------------------------------------------------------------------


def _device_info_impl(dst: Int, dst_bytes: Int) -> Int:
    _runtime()
    return _copy_c_buf(gpu_device(), dst, dst_bytes)


def _result_column_is_wide_impl(r: Int, c: Int) -> Int32:
    var rc = _col(r, c, "omx_result_column_is_wide")
    if rc != OMX_OK:
        return rc
    return 1 if _ResP(unsafe_from_address=r)[].t.is_wide(c) else 0


def _result_int64_impl(r: Int, c: Int, dst: Int, n: Int) -> Int32:
    var rc = _rows_fit(r, c, n, 1, "omx_result_int64")
    if rc != OMX_OK:
        return rc
    ref t = _ResP(unsafe_from_address=r)[].t
    var k = t.kind(c)
    if k == FLOAT or k == VECTOR:
        return _set_error(OMX_E_ARG, "omx_result_int64: column `" + t.name(c) + "` is " + String(k) + " (omx_result_float64 / omx_result_vectors)")
    if t.is_wide(c):
        return _set_error(
            OMX_E_UNSUPPORTED,
            "omx_result_int64: column `" + t.name(c) + "` holds 128-bit values that exceed int64",
            "use omx_result_wide_int128 or omx_result_arrow",
        )
    if dst == 0 and t.rows() > 0:
        return _set_error(OMX_E_ARG, "omx_result_int64: dst is NULL")
    var o = _I64(unsafe_from_address=dst)
    for i in range(t.rows()):
        o[i] = 0 if t.is_null(c, i) else t.get(c, i)
    return OMX_OK


def _result_wide_int128_impl(r: Int, c: Int, dst_lo: Int, dst_hi: Int, n: Int) -> Int32:
    var rc = _rows_fit(r, c, n, 1, "omx_result_wide_int128")
    if rc != OMX_OK:
        return rc
    ref t = _ResP(unsafe_from_address=r)[].t
    var k = t.kind(c)
    if k != INT and k != DECIMAL:
        return _set_error(OMX_E_ARG, "omx_result_wide_int128: column `" + t.name(c) + "` is " + String(k) + ", not INT or DECIMAL")
    if (dst_lo == 0 or dst_hi == 0) and t.rows() > 0:
        return _set_error(OMX_E_ARG, "omx_result_wide_int128: dst_lo and dst_hi must not be NULL")
    var o_lo = _I64(unsafe_from_address=dst_lo)
    var o_hi = _I64(unsafe_from_address=dst_hi)
    for i in range(t.rows()):
        if t.is_null(c, i):
            o_lo[i] = 0
            o_hi[i] = 0
        else:
            o_lo[i] = t.get(c, i)
            o_hi[i] = t.get_high(c, i)
    return OMX_OK


# ---- Parquet read / write / scan handles ---------------------------------------------------------------------------


struct _Scan(Movable):
    var scan: ParquetScan

    def __init__(out self, var scan: ParquetScan):
        self.scan = scan^


comptime _ScanP = UnsafePointer[_Scan, MutAnyOrigin]


def _read_parquet_impl(path: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_read_parquet: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_read_parquet: path is NULL")
    var p = _c_text(path)
    if p.byte_length() == 0:
        return _set_error(OMX_E_ARG, "omx_read_parquet: path is empty")
    if not _readable(p):
        return _set_error(OMX_E_IO, "omx_read_parquet: `" + p + "` cannot be opened for reading (missing, not a regular file, or no permission)")
    _runtime()
    try:
        var r = read_parquet(p)
        _new_result(r.take_table().share(), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT, "omx_read_parquet")


def _write_parquet_impl(r: Int, path: Int) -> Int32:
    if r == 0:
        return _set_error(OMX_E_HANDLE, "omx_write_parquet: NULL handle")
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_write_parquet: path is NULL")
    var p = _c_text(path)
    if p.byte_length() == 0:
        return _set_error(OMX_E_ARG, "omx_write_parquet: path is empty")
    _runtime()
    try:
        write_parquet(p, _ResP(unsafe_from_address=r)[].t)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_IO, "omx_write_parquet")


def _scan_parquet_impl(path: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_scan_parquet: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_scan_parquet: path is NULL")
    var p = _c_text(path)
    if p.byte_length() == 0:
        return _set_error(OMX_E_ARG, "omx_scan_parquet: path is empty")
    if not _readable(p):
        return _set_error(OMX_E_IO, "omx_scan_parquet: `" + p + "` cannot be opened for reading (missing, not a regular file, or no permission)")
    _runtime()
    try:
        var sc = scan_parquet(p)
        _put_box(_Scan(sc^), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT, "omx_scan_parquet")


def _scan_free_impl(s: Int):
    _free_box[_Scan](s)


def _scan_rows_impl(s: Int) -> Int:
    if s == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_scan_rows: NULL handle"))
    return _ScanP(unsafe_from_address=s)[].scan.rows()


def _scan_columns_impl(s: Int) -> Int:
    if s == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_scan_columns: NULL handle"))
    return _ScanP(unsafe_from_address=s)[].scan.schema.columns()


# ---- DeviceTable handle --------------------------------------------------------------------------------------------


struct _DeviceTable(Movable):
    var dt: DeviceTable

    def __init__(out self, dt: DeviceTable):
        self.dt = dt


comptime _DevTableP = UnsafePointer[_DeviceTable, MutAnyOrigin]


def _device_table_from_result_impl(r: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_device_table_from_result: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if r == 0:
        return _set_error(OMX_E_HANDLE, "omx_device_table_from_result: NULL handle")
    _runtime()
    if not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_device_table_from_result: no GPU is available")
    try:
        var dt = DeviceTable(_ResP(unsafe_from_address=r)[].t)
        _put_box(_DeviceTable(dt), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_device_table_from_result")


def _device_table_from_scan_impl(s: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_device_table_from_scan: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if s == 0:
        return _set_error(OMX_E_HANDLE, "omx_device_table_from_scan: NULL handle")
    _runtime()
    if not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_device_table_from_scan: no GPU is available")
    try:
        var dt = DeviceTable(_ScanP(unsafe_from_address=s)[].scan)
        _put_box(_DeviceTable(dt), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_device_table_from_scan")


def _device_table_free_impl(dt: Int):
    _free_box[_DeviceTable](dt)


def _device_table_rows_impl(dt: Int) -> Int:
    if dt == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_device_table_rows: NULL handle"))
    return _DevTableP(unsafe_from_address=dt)[].dt.rows()


def _device_table_bytes_impl(dt: Int) -> Int:
    if dt == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_device_table_bytes: NULL handle"))
    return _DevTableP(unsafe_from_address=dt)[].dt.bytes()


def _device_table_is_resident_impl(dt: Int) -> Int32:
    if dt == 0:
        return _set_error(OMX_E_HANDLE, "omx_device_table_is_resident: NULL handle")
    return 1 if _DevTableP(unsafe_from_address=dt)[].dt.is_resident() else 0


# ---- Connection / Catalog / Pinning / Thread-Safe SQL / Cancel -----------------------------------------------------


struct _Conn(Movable):
    var mu: Int                       # immutable heap-allocated pthread_mutex_t (64 bytes)
    var cancel_words: Int             # immutable heap-allocated JobCtl block (8 x Int64 = 64 bytes)
    var cat: Catalog
    var pin_keys: List[String]        # lower_ascii(name) of each pinned table
    var pin_tables: List[DeviceTable] # parallel to pin_keys; ArcPointer keeps SharedTable/Scan & GPU buffers alive

    def __init__(out self) raises:
        var mu = _mutex_new()
        var cw = external_call["calloc", Int](_JOB_WORDS, 8)
        if cw == 0:
            _mutex_free(mu)
            raise Error("out of memory allocating connection cancel block")
        self.mu = mu
        self.cancel_words = cw
        self.cat = Catalog()
        self.pin_keys = List[String]()
        self.pin_tables = List[DeviceTable]()

    def _find_pin(self, key: String) -> Int:
        for i in range(len(self.pin_keys)):
            if self.pin_keys[i] == key:
                return i
        return -1

    def _drop_pin(mut self, key: String):
        var idx = self._find_pin(key)
        if idx < 0:
            return
        var nk = List[String](capacity=len(self.pin_keys) - 1)
        var nt = List[DeviceTable](capacity=len(self.pin_tables) - 1)
        for i in range(len(self.pin_keys)):
            if i != idx:
                nk.append(self.pin_keys[i])
                nt.append(self.pin_tables[i])
        self.pin_keys = nk^
        self.pin_tables = nt^

    def _set_pin(mut self, key: String, dt: DeviceTable):
        var idx = self._find_pin(key)
        if idx >= 0:
            self.pin_tables[idx] = dt
            return
        self.pin_keys.append(key)
        self.pin_tables.append(dt)

    def __del__(deinit self):
        self.pin_tables = List[DeviceTable]()
        self.pin_keys = List[String]()
        if self.cancel_words != 0:
            external_call["free", NoneType](self.cancel_words)
            self.cancel_words = 0
        if self.mu != 0:
            _mutex_free(self.mu)
            self.mu = 0


comptime _ConnP = UnsafePointer[_Conn, MutAnyOrigin]


def _check_conn_name(c: Int, name: Int, what: String, mut out_name: String) -> Int32:
    if c == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL connection handle")
    if name == 0:
        return _set_error(OMX_E_ARG, what + ": name is NULL")
    out_name = _c_text(name)
    if out_name.byte_length() == 0:
        return _set_error(OMX_E_ARG, what + ": name is empty")
    return OMX_OK


def _connect_impl(out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_connect: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    _runtime()
    try:
        var conn = _Conn()
        _put_box(conn^, out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_connect")


def _close_impl(c: Int):
    _free_box[_Conn](c)


def _conn_register_result_impl(c: Int, name: Int, r: Int, pin: Int32) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_register_result", nm)
    if rc != OMX_OK:
        return rc
    if r == 0:
        return _set_error(OMX_E_HANDLE, "omx_conn_register_result: NULL result handle")
    var tbl = _ResP(unsafe_from_address=r)[].t
    var opt_dt: Optional[DeviceTable] = None
    if pin != 0:
        _runtime()
        if not gpu_available():
            return _set_error(OMX_E_NO_GPU, "omx_conn_register_result: pin requested, and no GPU is available")
        try:
            opt_dt = DeviceTable(tbl)
        except e:
            return _fail(e, OMX_E_FAILED, "omx_conn_register_result")
    var key = lower_ascii(nm)
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var conn = _ConnP(unsafe_from_address=c)
    conn[].cat.add_table(nm, tbl)
    if opt_dt:
        conn[]._set_pin(key, opt_dt.take())
    else:
        conn[]._drop_pin(key)
    _mutex_unlock(mu)
    return OMX_OK


def _conn_register_scan_impl(c: Int, name: Int, s: Int, pin: Int32) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_register_scan", nm)
    if rc != OMX_OK:
        return rc
    if s == 0:
        return _set_error(OMX_E_HANDLE, "omx_conn_register_scan: NULL scan handle")
    var sc = _ScanP(unsafe_from_address=s)[].scan.copy()
    var opt_dt: Optional[DeviceTable] = None
    if pin != 0:
        _runtime()
        if not gpu_available():
            return _set_error(OMX_E_NO_GPU, "omx_conn_register_scan: pin requested, and no GPU is available")
        try:
            opt_dt = DeviceTable(sc)
        except e:
            return _fail(e, OMX_E_FAILED, "omx_conn_register_scan")
    var key = lower_ascii(nm)
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var conn = _ConnP(unsafe_from_address=c)
    conn[].cat.add_scan(nm, sc)
    if opt_dt:
        conn[]._set_pin(key, opt_dt.take())
    else:
        conn[]._drop_pin(key)
    _mutex_unlock(mu)
    return OMX_OK


def _conn_register_device_table_impl(c: Int, name: Int, dt_h: Int) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_register_device_table", nm)
    if rc != OMX_OK:
        return rc
    if dt_h == 0:
        return _set_error(OMX_E_HANDLE, "omx_conn_register_device_table: NULL device table handle")
    var dt = _DevTableP(unsafe_from_address=dt_h)[].dt
    if not dt.is_live():
        return _set_error(OMX_E_STATE, "omx_conn_register_device_table: device table has been released")
    var key = lower_ascii(nm)
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var conn = _ConnP(unsafe_from_address=c)
    var sc_opt = dt.parquet_scan()
    if dt.is_scan() and Bool(sc_opt):
        conn[].cat.add_scan(nm, sc_opt.take())
    else:
        conn[].cat.add_table(nm, dt.shared_table())
    conn[]._set_pin(key, dt)
    _mutex_unlock(mu)
    return OMX_OK


def _conn_register_parquet_impl(c: Int, name: Int, path: Int, pin: Int32) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_register_parquet", nm)
    if rc != OMX_OK:
        return rc
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_conn_register_parquet: path is NULL")
    var p = _c_text(path)
    if p.byte_length() == 0:
        return _set_error(OMX_E_ARG, "omx_conn_register_parquet: path is empty")
    if not _readable(p):
        return _set_error(OMX_E_IO, "omx_conn_register_parquet: `" + p + "` cannot be opened for reading (missing, not a regular file, or no permission)")
    _runtime()
    if pin != 0 and not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_conn_register_parquet: pin requested, and no GPU is available")
    var use_scan = False
    var scan_opt: Optional[ParquetScan] = None
    var tbl_opt: Optional[SharedTable] = None
    var dt_opt: Optional[DeviceTable] = None
    try:
        try:
            scan_opt = scan_parquet(p)
        except:
            scan_opt = None
        if scan_opt:
            var mem = physical_memory()
            if mem > 0 and scan_opt.value().file_bytes() * 4 > mem:
                use_scan = True
        if not use_scan:
            var rp = read_parquet(p)
            tbl_opt = rp.take_table().share()
    except e:
        return _fail(e, OMX_E_FORMAT, "omx_conn_register_parquet")
    if pin != 0:
        try:
            if use_scan:
                dt_opt = DeviceTable(scan_opt.value())
            else:
                dt_opt = DeviceTable(tbl_opt.value())
        except e:
            return _fail(e, OMX_E_FAILED, "omx_conn_register_parquet")
    var key = lower_ascii(nm)
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var conn = _ConnP(unsafe_from_address=c)
    if use_scan:
        conn[].cat.add_scan(nm, scan_opt.take())
    else:
        conn[].cat.add_table(nm, tbl_opt.take())
    if dt_opt:
        conn[]._set_pin(key, dt_opt.take())
    else:
        conn[]._drop_pin(key)
    _mutex_unlock(mu)
    return OMX_OK


def _conn_register_arrow_stream_impl(c: Int, name: Int, stream: Int, pin: Int32) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_register_arrow_stream", nm)
    if rc != OMX_OK:
        if stream != 0:
            with gpu_turn_down():                         # the caller's callback (F-280)
                _arrow_release_stream(stream)
        return rc
    if stream == 0:
        return _set_error(OMX_E_ARG, "omx_conn_register_arrow_stream: stream is NULL")
    _runtime()
    if pin != 0 and not gpu_available():
        with gpu_turn_down():                         # the caller's callback (F-280)
            _arrow_release_stream(stream)
        return _set_error(OMX_E_NO_GPU, "omx_conn_register_arrow_stream: pin requested, and no GPU is available")
    var why = 0
    var tbl_opt: Optional[SharedTable] = None
    try:
        with gpu_turn_down():                             # the caller's stream callbacks run (F-280)
            var t = _arrow_import(stream, why)
            tbl_opt = t^.share()
    except e:
        var code = OMX_E_FORMAT
        if why == _IMPORT_UNSUPPORTED:
            code = OMX_E_UNSUPPORTED
        elif why == _IMPORT_PRODUCER:
            code = OMX_E_PLUGIN
        elif why == 0:
            code = OMX_E_FAILED
        return _set_error(code, "omx_conn_register_arrow_stream: " + String(e))
    var tbl = tbl_opt.take()
    var opt_dt: Optional[DeviceTable] = None
    if pin != 0:
        try:
            opt_dt = DeviceTable(tbl)
        except e:
            return _fail(e, OMX_E_FAILED, "omx_conn_register_arrow_stream")
    var key = lower_ascii(nm)
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var conn = _ConnP(unsafe_from_address=c)
    conn[].cat.add_table(nm, tbl)
    if opt_dt:
        conn[]._set_pin(key, opt_dt.take())
    else:
        conn[]._drop_pin(key)
    _mutex_unlock(mu)
    return OMX_OK


def _conn_unregister_locked(c: Int, nm: String) -> Int32:
    var conn = _ConnP(unsafe_from_address=c)
    var key = lower_ascii(nm)
    if not conn[].cat.remove(nm):
        return _set_error(OMX_E_ARG, "omx_conn_unregister: no table `" + nm + "` is registered")
    conn[]._drop_pin(key)
    return OMX_OK


def _conn_unregister_impl(c: Int, name: Int) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_unregister", nm)
    if rc != OMX_OK:
        return rc
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var out = _conn_unregister_locked(c, nm)
    _mutex_unlock(mu)
    return out


def _conn_pin_locked(c: Int, nm: String) -> Int32:
    var conn = _ConnP(unsafe_from_address=c)
    var idx = conn[].cat.find(nm)
    if idx < 0:
        return _set_error(OMX_E_ARG, "omx_conn_pin: no table `" + nm + "` is registered")
    if not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_conn_pin: no GPU is available")
    var key = lower_ascii(nm)
    var pi = conn[]._find_pin(key)
    if pi >= 0 and conn[].pin_tables[pi].is_live() and conn[].pin_tables[pi].scan_unchanged():
        return OMX_OK
    var src = conn[].cat.sources[idx].copy()
    try:
        if src.kind == SRC_SCAN and Bool(src.scan):
            var dt = DeviceTable(src.scan.value())
            conn[]._set_pin(key, dt)
        else:
            var dt = DeviceTable(src.table)
            conn[]._set_pin(key, dt)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_conn_pin")


def _conn_pin_impl(c: Int, name: Int) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_pin", nm)
    if rc != OMX_OK:
        return rc
    _runtime()
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var out = _conn_pin_locked(c, nm)
    _mutex_unlock(mu)
    return out


def _conn_unpin_locked(c: Int, nm: String) -> Int32:
    var conn = _ConnP(unsafe_from_address=c)
    if conn[].cat.find(nm) < 0:
        return _set_error(OMX_E_ARG, "omx_conn_unpin: no table `" + nm + "` is registered")
    conn[]._drop_pin(lower_ascii(nm))
    return OMX_OK


def _conn_unpin_impl(c: Int, name: Int) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_unpin", nm)
    if rc != OMX_OK:
        return rc
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var out = _conn_unpin_locked(c, nm)
    _mutex_unlock(mu)
    return out


def _conn_is_pinned_impl(c: Int, name: Int) -> Int32:
    var nm = String()
    var rc = _check_conn_name(c, name, "omx_conn_is_pinned", nm)
    if rc != OMX_OK:
        return rc
    var key = lower_ascii(nm)
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var conn = _ConnP(unsafe_from_address=c)
    var pi = conn[]._find_pin(key)
    var pinned: Int32 = 1 if (pi >= 0 and conn[].pin_tables[pi].is_live()) else 0
    _mutex_unlock(mu)
    return pinned


def _conn_sql_locked(c: Int, text: String, ps: List[List[Float32]], eng_dev: Int, out_handle: Int, what: String) -> Int32:
    var conn = _ConnP(unsafe_from_address=c)
    var cw = conn[].cancel_words
    var base = _I64(unsafe_from_address=cw)
    for i in range(_JOB_WORDS):
        Atomic[Scalar[DType.int64]].store(base + i, Int64(0))
    var job = JobCtl(cw)
    var cat = conn[].cat.copy()
    var frc = _load_query_files(cat, text, what, job)
    if frc != OMX_OK:
        Atomic[Scalar[DType.int64]].store(base + W_CANCEL, Int64(CANCEL_NONE))
        return frc
    var opts = PlannerOptions()
    opts.device = eng_dev
    opts.job = job
    for i in range(len(conn[].pin_tables)):
        if conn[].pin_tables[i].is_live():
            opts.device_tables.append(conn[].pin_tables[i])
    try:
        var r = sql_params(cat, text, ps, opts) if len(ps) > 0 else sql(cat, text, opts)
        Atomic[Scalar[DType.int64]].store(base + W_CANCEL, Int64(CANCEL_NONE))
        var dev_c: Int32 = 1 if r.device == GPU else 0
        var notes_s = _join_notes(r.notes)
        _new_result(r.take_table().share(), out_handle, dev_c, notes_s^)
        return OMX_OK
    except e:
        Atomic[Scalar[DType.int64]].store(base + W_CANCEL, Int64(CANCEL_NONE))
        return _fail(sql_failure(e), OMX_E_FAILED)


def _conn_sql_impl(c: Int, query: Int, params: Int, param_lens: Int, n_params: Int, c_dev: Int, out_handle: Int, what: String) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, what + ": out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if c == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL connection handle")
    if query == 0:
        return _set_error(OMX_E_ARG, what + ": query is NULL")
    if n_params < 0 or n_params > 64 or (n_params > 0 and (params == 0 or param_lens == 0)):
        return _set_error(OMX_E_ARG, what + ": 0 .. 64 parameters, with their values and lengths, not " + String(n_params))
    var eng_dev = AUTO
    var drc = _map_c_device(c_dev, what, eng_dev)
    if drc != OMX_OK:
        return drc
    var ps = List[List[Float32]]()
    var at = 0
    var lens = _I64(unsafe_from_address=param_lens)
    var vals = _F32(unsafe_from_address=params)
    for i in range(n_params):
        var ln = Int(lens[i])
        if ln < 1 or ln > 65536:
            return _set_error(OMX_E_ARG, what + ": parameter " + String(i) + " has " + String(ln) + " values (1 .. 65,536)")
        var v = List[Float32](capacity=ln)
        for k in range(ln):
            v.append(vals[at + k])
        at += ln
        ps.append(v^)
    var text = _c_text(query)
    _runtime()
    var mu = _ConnP(unsafe_from_address=c)[].mu
    _mutex_lock(mu)
    var rc = _conn_sql_locked(c, text, ps, eng_dev, out_handle, what)
    _mutex_unlock(mu)
    return rc


def _conn_cancel_impl(c: Int):
    """Lock-free atomic cancel signal for an in-flight `omx_conn_sql` / `omx_conn_sql_params` call on `c`."""
    if c == 0:
        return
    var cw = _ConnP(unsafe_from_address=c)[].cancel_words
    if cw != 0:
        Atomic[Scalar[DType.int64]].store(_I64(unsafe_from_address=cw) + W_CANCEL, Int64(CANCEL_ASKED))
