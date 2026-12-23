"""F-230: the robot-data primitives as a stable C interface (`libomxcore_robot.so`, header `include/omxcore_robot.h`).

The engine stands alone: a C, C++, Rust, Go or Python program (omxplorer is one) links this library and calls plain C
functions over opaque handles. No Python is linked. The header is the contract; this file only boxes the engine's own
types behind handles and turns every raised error into a status code plus a message:

    omx_vec    a `VectorIndex` (vector.mojo) and the embedder metadata recorded with it (model id, normalisation)
    omx_video  a `FrameDecoder` (robot/video/decoder.mojo: NVDEC, or a decoder plugin, F-240) on its own `DeviceContext`
    omx_frames decoded frames kept in device memory (`omx_video_frames_device`), for zero-copy consumers
    omx_dataset a `Dataset` (robot/dataset.mojo, filled by robot/readers/lerobot.mojo, F-227) with a Catalog over its tables, and omx_result a result table

Where it lives and how it is built: the kernels_aot/ libraries compile flat sources with `-I kernels_aot`; this one
needs the package (`build/omxcore.mojoc`), so it sits in mojo/capi/libomxcore.mojo and is built by
`scripts/build_capi.sh` into build/libomxcore.{so,dylib} (with `scripts/build_robot_capi.sh` symlinking
build/libomxcore_robot.{so,dylib} for compatibility).
Every `@export` function is defined in this file: a shared library that only re-imports @export functions exports
nothing (docs/lessons.md).

Errors (F-234, docs/design/robot-api.md 1.4): every call that fails returns a negative `OMX_E_*` status and sets the calling
thread's last error (`omx_last_error()` the message, `omx_last_error_hint()` the fix when it is obvious, a budget refusal's
numbers by `omx_last_error_budget`; a pthread key: per thread, never shared); a call that succeeds leaves it unchanged.
Arguments are checked here before the engine sees them, so each status names its cause. The robot code raises through
`robot/errors.mojo` `fail(code, message, hint)`, so an error it raises is mapped here by its code prefix (`_fail`), never by
its words; an error of the shared engine below robot/ (no prefix) gets the code the call names for it (OMX_E_FAILED past
the checks, OMX_E_FORMAT while opening a file), and a query's errors are coded by `sql_failure`.
"""
from std.ffi import external_call
from std.math import ceildiv
from std.memory import Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.vector import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, check_query, check_device_vectors
from omxcore.robot.video.nvdec import nvdec_available, NO_NVDEC_MESSAGE
from omxcore.gpu_turn import gpu_turn
from omxcore.robot.video.decoder import FrameDecoder, engine_context, on_gpu, host_context, check_decoder_name, decoder_possible, CPU_DECODER_HINT
from omxcore.gpu import gpu_available, gpu_budget_override, human_bytes, GPU_USABLE_PERCENT
from std.os.path import isfile, isdir
from std.sys import CompilationTarget
from omxcore.robot.dataset import Dataset, frames_of_files, _peak_of, windows as _ds_windows
from omxcore.robot.readers.lerobot import open_lerobot
from omxcore.robot.readers import open_dataset, read_mcap_topic
from omxcore.bind import Catalog
from omxcore.planner import PlannerOptions
from omxcore.query import CPU, GPU, AUTO
from omxcore.asof import asof_windows
from omxcore.sqlquery import sql, sql_params
from omxcore.table import SharedTable, TEXT, FLOAT, VECTOR
from omxcore.robot.dataset import frames_that_fit
from omxcore.robot.errors import (OMX_OK, OMX_E_ARG, OMX_E_HANDLE, OMX_E_STATE, OMX_E_NO_GPU, OMX_E_IO, OMX_E_FORMAT,
                                  OMX_E_UNSUPPORTED, OMX_E_FAILED, OMX_E_BUDGET, OMX_E_MISMATCH, OMX_E_PLUGIN,
                                  sql_failure, budget_hint)
from _handles import (_I64, _U8, _owned, _c_string, _set_error, _fail, _runtime, _c_text,
                      _put_box, _free_box, _set_failure, _record, _status_name, _HDR, _copy_c_buf, _readable)
from _core_impl import (
    _Result,
    _ResP,
    _new_result,
    _join_notes,
    _map_c_device,
    _col,
    _rows_fit,
    _load_query_files,
    _device_info_impl,
    _result_column_is_wide_impl,
    _result_int64_impl,
    _result_wide_int128_impl,
    _read_parquet_impl,
    _write_parquet_impl,
    _scan_parquet_impl,
    _scan_free_impl,
    _scan_rows_impl,
    _scan_columns_impl,
    _device_table_from_result_impl,
    _device_table_from_scan_impl,
    _device_table_free_impl,
    _device_table_rows_impl,
    _device_table_bytes_impl,
    _device_table_is_resident_impl,
    _connect_impl,
    _close_impl,
    _conn_register_result_impl,
    _conn_register_scan_impl,
    _conn_register_device_table_impl,
    _conn_register_parquet_impl,
    _conn_register_arrow_stream_impl,
    _conn_unregister_impl,
    _conn_pin_impl,
    _conn_unpin_impl,
    _conn_is_pinned_impl,
    _conn_sql_impl,
    _conn_cancel_impl,
)
from omxcore.robot.plugins import (plugin_register, plugin_load, plugin_count, plugin_at, plugin_find, plugin_info_json,
                                   plugin_registry_json)   # F-238

comptime CORE_ABI_VERSION: Int32 = 1    # V1-002: unified core C-ABI version (`omx_abi_version`)
comptime ABI_VERSION: Int32 = 2         # 2 (F-234): OMX_E_BUDGET / _MISMATCH / _PLUGIN, omx_status_name, omx_last_error_hint / _budget
# the status codes (OMX_OK, OMX_E_*) are robot/errors.mojo's, imported above: one list for the engine and the header

comptime _NVDEC_HINT = "decode needs an NVIDIA GPU and its driver (libnvcuvid.so.1); ask omx_nvdec_available() first"

comptime _MAX_ID = 1 << 31              # row and group ids are int32 inside the GPU kernels

comptime _F32 = Pointer[Float32, MutUntrackedOrigin]
comptime _F64 = Pointer[Float64, MutUntrackedOrigin]
comptime _I32 = Pointer[Int32, MutUntrackedOrigin]


@export
def omx_abi_version() abi("C") -> Int32:
    return CORE_ABI_VERSION


@export
def omx_robot_abi_version() abi("C") -> Int32:
    return ABI_VERSION


@export
def omx_last_error() abi("C") -> Int:
    """The calling thread's last error message (UTF-8, NUL-terminated), or "" when no call on this thread has failed.
    Never NULL: it allocates nothing."""
    return _record() + _HDR


@export
def omx_last_error_hint() abi("C") -> Int:
    """The fix for the calling thread's last error when it is obvious, else "" (never NULL; valid as omx_last_error's)."""
    var p = _record() + _HDR
    return p + external_call["strlen", Int](p) + 1


@export
def omx_last_error_budget(out3: Int) abi("C") -> Int32:
    """1 when the thread's last error is a budget refusal (OMX_E_BUDGET): out3 = bytes needed, bytes usable, frames that fit;
    else 0 and out3 = -1, -1, -1. Sets no error."""
    var h = _I64(unsafe_from_address=_record())
    if out3 != 0:
        var o = _I64(unsafe_from_address=out3)
        for i in range(3):
            o[i] = h[i]
    return 1 if h[] >= 0 else 0


@export
def omx_status_name(status: Int32) abi("C") -> Int:
    """The status's name ("OMX_E_FORMAT"), a static string; "OMX_E_UNKNOWN" for a value that is no status."""
    return _status_name(status)


@export
def omx_gpu_available() abi("C") -> Int32:
    with gpu_turn():
        return _omx_gpu_available()


def _omx_gpu_available() -> Int32:
    return 1 if gpu_available() else 0


@export
def omx_device_info(dst: Int, dst_bytes: Int) abi("C") -> Int:
    with gpu_turn():
        return _omx_device_info(dst, dst_bytes)


def _omx_device_info(dst: Int, dst_bytes: Int) -> Int:
    """Copies GPU description ("<name> · <api>", or "" when no GPU) into dst; returns bytes needed including NUL."""
    return _device_info_impl(dst, dst_bytes)


@export
def omx_nvdec_available() abi("C") -> Int32:
    return 1 if nvdec_available() else 0


# ---- unified core: connections, catalog, pinning, Parquet & DeviceTable (V1-002) -----------------------------------


@export
def omx_read_parquet(path: Int, out_handle: Int) abi("C") -> Int32:
    return _read_parquet_impl(path, out_handle)


@export
def omx_write_parquet(r: Int, path: Int) abi("C") -> Int32:
    return _write_parquet_impl(r, path)


@export
def omx_scan_parquet(path: Int, out_handle: Int) abi("C") -> Int32:
    return _scan_parquet_impl(path, out_handle)


@export
def omx_scan_free(s: Int) abi("C"):
    _scan_free_impl(s)


@export
def omx_scan_rows(s: Int) abi("C") -> Int:
    return _scan_rows_impl(s)


@export
def omx_scan_columns(s: Int) abi("C") -> Int:
    return _scan_columns_impl(s)


@export
def omx_device_table_from_result(r: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_device_table_from_result(r, out_handle)


def _omx_device_table_from_result(r: Int, out_handle: Int) -> Int32:
    return _device_table_from_result_impl(r, out_handle)


@export
def omx_device_table_from_scan(s: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_device_table_from_scan(s, out_handle)


def _omx_device_table_from_scan(s: Int, out_handle: Int) -> Int32:
    return _device_table_from_scan_impl(s, out_handle)


@export
def omx_device_table_free(dt: Int) abi("C"):
    with gpu_turn():
        _omx_device_table_free(dt)


def _omx_device_table_free(dt: Int):
    _device_table_free_impl(dt)


@export
def omx_device_table_rows(dt: Int) abi("C") -> Int:
    return _device_table_rows_impl(dt)


@export
def omx_device_table_bytes(dt: Int) abi("C") -> Int:
    return _device_table_bytes_impl(dt)


@export
def omx_device_table_is_resident(dt: Int) abi("C") -> Int32:
    return _device_table_is_resident_impl(dt)


@export
def omx_connect(out_handle: Int) abi("C") -> Int32:
    return _connect_impl(out_handle)


@export
def omx_close(c: Int) abi("C"):
    with gpu_turn():
        _omx_close(c)


def _omx_close(c: Int):
    _close_impl(c)


@export
def omx_conn_register_result(c: Int, name: Int, r: Int, pin: Int32) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_register_result(c, name, r, pin)


def _omx_conn_register_result(c: Int, name: Int, r: Int, pin: Int32) -> Int32:
    return _conn_register_result_impl(c, name, r, pin)


@export
def omx_conn_register_scan(c: Int, name: Int, s: Int, pin: Int32) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_register_scan(c, name, s, pin)


def _omx_conn_register_scan(c: Int, name: Int, s: Int, pin: Int32) -> Int32:
    return _conn_register_scan_impl(c, name, s, pin)


@export
def omx_conn_register_device_table(c: Int, name: Int, dt: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_register_device_table(c, name, dt)


def _omx_conn_register_device_table(c: Int, name: Int, dt: Int) -> Int32:
    return _conn_register_device_table_impl(c, name, dt)


@export
def omx_conn_register_parquet(c: Int, name: Int, path: Int, pin: Int32) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_register_parquet(c, name, path, pin)


def _omx_conn_register_parquet(c: Int, name: Int, path: Int, pin: Int32) -> Int32:
    return _conn_register_parquet_impl(c, name, path, pin)


@export
def omx_conn_register_arrow_stream(c: Int, name: Int, stream: Int, pin: Int32) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_register_arrow_stream(c, name, stream, pin)


def _omx_conn_register_arrow_stream(c: Int, name: Int, stream: Int, pin: Int32) -> Int32:
    return _conn_register_arrow_stream_impl(c, name, stream, pin)


@export
def omx_conn_unregister(c: Int, name: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_unregister(c, name)


def _omx_conn_unregister(c: Int, name: Int) -> Int32:
    return _conn_unregister_impl(c, name)


@export
def omx_conn_pin(c: Int, name: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_pin(c, name)


def _omx_conn_pin(c: Int, name: Int) -> Int32:
    return _conn_pin_impl(c, name)


@export
def omx_conn_unpin(c: Int, name: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_conn_unpin(c, name)


def _omx_conn_unpin(c: Int, name: Int) -> Int32:
    return _conn_unpin_impl(c, name)


@export
def omx_conn_is_pinned(c: Int, name: Int) abi("C") -> Int32:
    return _conn_is_pinned_impl(c, name)


@export
def omx_conn_sql(c: Int, query: Int, device: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn(device != 0):
        return _omx_conn_sql(c, query, device, out_handle)


def _omx_conn_sql(c: Int, query: Int, device: Int, out_handle: Int) -> Int32:
    return _conn_sql_impl(c, query, 0, 0, 0, device, out_handle, "omx_conn_sql")


@export
def omx_conn_sql_params(c: Int, query: Int, params: Int, param_lens: Int, n_params: Int, device: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn(device != 0):
        return _omx_conn_sql_params(c, query, params, param_lens, n_params, device, out_handle)


def _omx_conn_sql_params(c: Int, query: Int, params: Int, param_lens: Int, n_params: Int, device: Int, out_handle: Int) -> Int32:
    return _conn_sql_impl(c, query, params, param_lens, n_params, device, out_handle, "omx_conn_sql_params")


@export
def omx_conn_cancel(c: Int) abi("C"):
    _conn_cancel_impl(c)


# ---- vector index ------------------------------------------------------------------------------------------------

struct _Vec(Movable):
    var idx: VectorIndex
    var model: String              # the embedder's model id ("" until omx_vec_set_embedder)
    var normalized: Bool           # rows are checked to have unit length in add_rows
    var dim: Int

    def __init__(out self, dim: Int) raises:
        self.idx = VectorIndex(dim)
        self.model = String()
        self.normalized = False
        self.dim = dim


comptime _VecP = UnsafePointer[_Vec, MutAnyOrigin]


@export
def omx_vec_create(dim: Int, out_handle: Int) abi("C") -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_vec_create: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if dim < 1 or dim > 65536:
        return _set_error(OMX_E_ARG, "omx_vec_create: dim must be 1 .. 65536, not " + String(dim))
    _runtime()
    try:
        var mem = unsafe_alloc[_Vec](1)
        mem.unsafe_write(_Vec(dim))
        _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_vec_free(h: Int) abi("C"):
    with gpu_turn():
        _omx_vec_free(h)


def _omx_vec_free(h: Int):
    if h == 0:
        return
    var p = _VecP(unsafe_from_address=h)
    _ = p.take_pointee()
    p.free()


@export
def omx_vec_set_embedder(h: Int, model_id: Int, dim: Int, normalized: Int) abi("C") -> Int32:
    """Record which model made the rows (plugin contract): its id, its dimension (must equal the index's) and whether
    its rows have unit length (then add_rows refuses a row whose length is off by more than 1e-3)."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_set_embedder: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    if model_id == 0:
        return _set_error(OMX_E_ARG, "omx_vec_set_embedder: model_id is NULL")
    if dim != v[].dim:
        return _set_error(OMX_E_MISMATCH, "omx_vec_set_embedder: the model makes " + String(dim) + "-wide vectors, the index holds " + String(v[].dim),
                          "create the index with the model's width: omx_vec_create(" + String(dim) + ", &h)")
    if normalized != 0 and normalized != 1:
        return _set_error(OMX_E_ARG, "omx_vec_set_embedder: normalized is 0 or 1")
    if v[].idx.rows() > 0:
        return _set_error(OMX_E_STATE, "omx_vec_set_embedder: the index already holds " + String(v[].idx.rows()) +
                          " rows; record the embedder on an empty index, before omx_vec_add_rows")
    var s = String(unsafe_from_utf8_ptr=UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=model_id))
    if s.byte_length() == 0 or s.byte_length() > 4096:
        return _set_error(OMX_E_ARG, "omx_vec_set_embedder: model_id must be 1 .. 4096 bytes")
    v[].model = s^
    v[].normalized = normalized == 1
    return OMX_OK


@export
def omx_vec_model_id(h: Int) abi("C") -> Int:
    """The recorded model id, NUL-terminated, owned by the handle (valid until the next omx_vec_set_embedder or free); "" when none."""
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_vec_model_id: NULL handle")
        return 0
    var v = _VecP(unsafe_from_address=h)
    return Int(v[].model.as_c_string_slice().unsafe_ptr())


@export
def omx_vec_normalized(h: Int) abi("C") -> Int32:
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_vec_normalized: NULL handle")
        return 0                                   # a flag getter answers 0 for NULL (the header's getter rule)
    return 1 if _VecP(unsafe_from_address=h)[].normalized else 0


@export
def omx_vec_dim(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_vec_dim: NULL handle"))
    return _VecP(unsafe_from_address=h)[].dim


@export
def omx_vec_rows(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_vec_rows: NULL handle"))
    return _VecP(unsafe_from_address=h)[].idx.rows()


@export
def omx_vec_groups(h: Int) abi("C") -> Int:
    """Groups after build (max group id + 1); 0 when the index has none or is not built."""
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_vec_groups: NULL handle"))
    var v = _VecP(unsafe_from_address=h)
    return v[].idx.n_groups if v[].idx.built else 0


@export
def omx_vec_on_gpu(h: Int) abi("C") -> Int32:
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_vec_on_gpu: NULL handle")
        return 0
    return 1 if _VecP(unsafe_from_address=h)[].idx.on_gpu() else 0


@export
def omx_vec_add_rows(h: Int, vectors: Int, n: Int, groups: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_vec_add_rows(h, vectors, n, groups)


def _omx_vec_add_rows(h: Int, vectors: Int, n: Int, groups: Int) -> Int32:
    """Copy n rows of dim float32 (row-major) and, when `groups` is not NULL, n int64 group ids."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_add_rows: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    var dim = v[].dim
    if n < 0 or v[].idx.rows() + n >= _MAX_ID:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows: n must be 0 .. 2^31 - 1 rows in all, not " + String(n))
    if n > 0 and vectors == 0:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows: vectors is NULL")
    var have = len(v[].idx.group) > 0
    if v[].idx.rows() > 0 and have != (groups != 0) and n > 0:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows: every row has a group id, or none does (the index " +
                          ("has" if have else "has no") + " group ids)")
    var src = _F32(unsafe_from_address=vectors)
    if v[].normalized:
        for r in range(n):
            var s = Float64(0)
            for d in range(dim):
                var x = Float64(src[r * dim + d])
                s += x * x
            if not (abs(s - 1.0) <= 2e-3):
                return _set_error(OMX_E_ARG, "omx_vec_add_rows: row " + String(r) + " has length^2 " + String(s) +
                                  "; the embedder `" + v[].model + "` was recorded as normalised")
    var gs = List[Int]()
    if groups != 0 and n > 0:
        var g = _I64(unsafe_from_address=groups)
        gs = List[Int](length=n, fill=0)
        for r in range(n):
            if g[r] < 0 or g[r] >= Int64(_MAX_ID):
                return _set_error(OMX_E_ARG, "omx_vec_add_rows: group id " + String(g[r]) + " at row " + String(r) + " is not 0 .. 2^31 - 1")
            gs[r] = Int(g[r])
    try:
        # one copy, from the caller's memory straight into the index
        v[].idx.add_rows_from(UnsafePointer[Float32, ImmutAnyOrigin](unsafe_from_address=vectors), n, gs)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_vec_add_rows_device(h: Int, vectors_device: Int, device_id: Int, n: Int, groups: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_vec_add_rows_device(h, vectors_device, device_id, n, groups)


def _omx_vec_add_rows_device(h: Int, vectors_device: Int, device_id: Int, n: Int, groups: Int) -> Int32:
    """F-245: copy n rows of dim float32 directly from GPU memory (`vectors_device` on `device_id` 0) with no host round trip."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_add_rows_device: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    var dim = v[].dim
    if n < 0 or v[].idx.rows() + n >= _MAX_ID:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows_device: n must be 0 .. 2^31 - 1 rows in all, not " + String(n))
    if n > 0 and vectors_device == 0:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows_device: vectors_device is NULL")
    var have = len(v[].idx.group) > 0
    if v[].idx.rows() > 0 and have != (groups != 0) and n > 0:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows_device: every row has a group id, or none does (the index " +
                          ("has" if have else "has no") + " group ids)")
    var gs = List[Int]()
    if groups != 0 and n > 0:
        var g = _I64(unsafe_from_address=groups)
        gs = List[Int](length=n, fill=0)
        for r in range(n):
            if g[r] < 0 or g[r] >= Int64(_MAX_ID):
                return _set_error(OMX_E_ARG, "omx_vec_add_rows_device: group id " + String(g[r]) + " at row " + String(r) + " is not 0 .. 2^31 - 1")
            gs[r] = Int(g[r])
    if not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_vec_add_rows_device: no GPU on this machine or build")
    if device_id != 0:
        return _set_error(OMX_E_ARG, "omx_vec_add_rows_device: device_id must be 0 (the engine's GPU context), got " + String(device_id))
    _runtime()
    if v[].normalized and n > 0:
        try:
            check_device_vectors(vectors_device, device_id, n, dim, True, 2e-3, v[].model, "omx_vec_add_rows_device")
        except e:
            return _fail(e, OMX_E_FAILED)
    try:
        v[].idx.add_rows_device(vectors_device, device_id, n, gs, caller="omx_vec_add_rows_device")
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_vec_build(h: Int, use_gpu: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_vec_build(h, use_gpu)


def _omx_vec_build(h: Int, use_gpu: Int) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_build: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    _runtime()
    try:
        v[].idx.build(use_gpu != 0)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_vec_group_vector(h: Int, groups: Int, n: Int, out_q: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_vec_group_vector(h, groups, n, out_q)


def _omx_vec_group_vector(h: Int, groups: Int, n: Int, out_q: Int) -> Int32:
    """The query for "like these groups": the mean of their mean vectors, normalised, into out_q[dim]."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_group_vector: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    if not v[].idx.built:
        return _set_error(OMX_E_STATE, "omx_vec_group_vector: build the index after adding rows (omx_vec_build)")
    if n < 1 or groups == 0 or out_q == 0:
        return _set_error(OMX_E_ARG, "omx_vec_group_vector: needs at least one group id and an output buffer")
    var g = _I64(unsafe_from_address=groups)
    var gs = List[Int](length=n, fill=0)
    for i in range(n):
        if g[i] < 0 or g[i] >= Int64(v[].idx.n_groups):
            return _set_error(OMX_E_ARG, "omx_vec_group_vector: no group " + String(g[i]) + " (the index has " + String(v[].idx.n_groups) + ")")
        gs[i] = Int(g[i])
    try:
        var q = v[].idx.group_vector(gs)
        var o = _F32(unsafe_from_address=out_q)
        for d in range(len(q)):
            o[d] = q[d]
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_vec_search(h: Int, q: Int, q_len: Int, k: Int, unit: Int, keep: Int, keep_bytes: Int, exclude: Int, n_exclude: Int,
                   device: Int, out_ids: Int, out_scores: Int, out_count: Int) abi("C") -> Int32:
    with gpu_turn():                                   # a CPU search too: it may fetch rows added on the GPU
        return _omx_vec_search(h, q, q_len, k, unit, keep, keep_bytes, exclude, n_exclude, device, out_ids, out_scores, out_count)


def _omx_vec_search(h: Int, q: Int, q_len: Int, k: Int, unit: Int, keep: Int, keep_bytes: Int, exclude: Int, n_exclude: Int,
                   device: Int, out_ids: Int, out_scores: Int, out_count: Int) -> Int32:
    """The top k, best first: ids (rows for OMX_VEC_ROWS, groups otherwise) into out_ids[k], scores into out_scores[k],
    how many into *out_count (fewer than k when fewer pass the filters)."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_search: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    if out_count != 0:
        _I64(unsafe_from_address=out_count)[] = 0
    if not v[].idx.built:
        return _set_error(OMX_E_STATE, "omx_vec_search: build the index after adding rows (omx_vec_build)")
    if q == 0 or out_ids == 0 or out_scores == 0 or out_count == 0:
        return _set_error(OMX_E_ARG, "omx_vec_search: q, out_ids, out_scores and out_count must not be NULL")
    if q_len != v[].dim:
        return _set_error(OMX_E_ARG, "omx_vec_search: the query has " + String(q_len) + " values, the index " + String(v[].dim))
    if k < 1 or k > VEC_MAX_K:
        return _set_error(OMX_E_ARG, "omx_vec_search: k is 1 .. " + String(VEC_MAX_K) + ", not " + String(k))
    if unit != VEC_ROWS and unit != VEC_GROUP_MAX and unit != VEC_GROUP_MEAN:
        return _set_error(OMX_E_ARG, "omx_vec_search: unknown unit " + String(unit) + " (0 rows, 1 group max, 2 group mean)")
    if unit != VEC_ROWS and v[].idx.n_groups == 0:
        return _set_error(OMX_E_ARG, "omx_vec_search: the index has no groups (add rows with group ids)")
    if device < -1 or device > 1:
        return _set_error(OMX_E_ARG, "omx_vec_search: device is -1 (auto), 0 (CPU) or 1 (GPU), not " + String(device))
    if device == 1 and not v[].idx.on_gpu():
        if not gpu_available():
            return _set_error(OMX_E_NO_GPU, "omx_vec_search: no GPU on this machine or build", "search on the CPU: OMX_DEVICE_CPU or OMX_DEVICE_AUTO")
        return _set_error(OMX_E_STATE, "omx_vec_search: the index is not on the GPU (omx_vec_build(h, 1))",
                          "build it on the GPU (omx_vec_build(h, 1)) or search with OMX_DEVICE_CPU")
    var ids = v[].idx.rows() if unit != VEC_GROUP_MEAN else v[].idx.n_groups
    var kp = List[UInt8]()
    if keep != 0:
        if keep_bytes < ceildiv(ids, 8):
            return _set_error(OMX_E_ARG, "omx_vec_search: the keep bitmap has " + String(keep_bytes) + " bytes, " +
                              String(ceildiv(ids, 8)) + " needed for " + String(ids) + " ids")
        kp = List[UInt8](length=ceildiv(ids, 8), fill=0)
        var kb = _U8(unsafe_from_address=keep)
        for i in range(len(kp)):
            kp[i] = kb[i]
    var ex = List[Int]()
    if n_exclude < 0 or (n_exclude > 0 and exclude == 0):
        return _set_error(OMX_E_ARG, "omx_vec_search: exclude is NULL or n_exclude negative")
    if n_exclude > 0:
        if v[].idx.n_groups == 0:
            return _set_error(OMX_E_ARG, "omx_vec_search: exclude names groups, the index has none")
        var e = _I64(unsafe_from_address=exclude)
        for i in range(n_exclude):
            if e[i] < 0 or e[i] >= Int64(v[].idx.n_groups):
                return _set_error(OMX_E_ARG, "omx_vec_search: exclude: no group " + String(e[i]))
            ex.append(Int(e[i]))
    var qv = List[Float32](length=q_len, fill=0)
    var qs = _F32(unsafe_from_address=q)
    for i in range(q_len):
        qv[i] = qs[i]
    try:
        check_query(qv)                  # NaN / infinity in the query: the caller's argument, not an engine failure
    except e:
        return _fail(e, OMX_E_ARG, "omx_vec_search")
    try:
        var hits = v[].idx.search(qv, k, unit, kp, ex, device)
        var oi = _I64(unsafe_from_address=out_ids)
        var os = _F32(unsafe_from_address=out_scores)
        for i in range(len(hits)):
            oi[i] = Int64(hits[i].id)
            os[i] = hits[i].score
        _I64(unsafe_from_address=out_count)[] = Int64(len(hits))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


# ---- video -------------------------------------------------------------------------------------------------------

comptime _DecP = UnsafePointer[FrameDecoder, MutAnyOrigin]


@export
def omx_video_open(path: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_video_open(path, out_handle)


def _omx_video_open(path: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_video_open: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_video_open: path is NULL")
    var p = String(unsafe_from_utf8_ptr=UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=path))
    if not _readable(p):
        return _set_error(OMX_E_IO, "omx_video_open: `" + p + "` cannot be opened for reading (missing, not a regular file, or no permission)")
    if not nvdec_available():
        return _set_error(OMX_E_NO_GPU, NO_NVDEC_MESSAGE, _NVDEC_HINT)
    _runtime()
    try:
        var ctx = DeviceContext()                     # the GPU / driver failing is no fault of the file: OMX_E_FAILED
        var mem = unsafe_alloc[FrameDecoder](1)
        try:
            mem.unsafe_write(FrameDecoder(p, ctx, "nvdec"))
        except e:
            mem.free()
            return _fail(e, OMX_E_FORMAT)             # robot code raises with its code (NO_GPU, UNSUPPORTED, IO); the rest: the file
        _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_video_free(h: Int) abi("C"):
    with gpu_turn():
        _omx_video_free(h)


def _omx_video_free(h: Int):
    if h == 0:
        return
    var p = _DecP(unsafe_from_address=h)
    _ = p.take_pointee()
    p.free()


@export
def omx_video_width(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_video_width: NULL handle"))
    return _DecP(unsafe_from_address=h)[].width()


@export
def omx_video_height(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_video_height: NULL handle"))
    return _DecP(unsafe_from_address=h)[].height()


@export
def omx_video_frame_count(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_video_frame_count: NULL handle"))
    return _DecP(unsafe_from_address=h)[].samples()


@export
def omx_video_duration(h: Int) abi("C") -> Float64:
    """Seconds until the last frame's interval ends (the latest time omx_video_frames accepts); -1 for a NULL handle."""
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_video_duration: NULL handle")
        return -1.0
    return _DecP(unsafe_from_address=h)[].duration()


def _times(h: Int, times: Int, n: Int, what: String, mut ts: List[Float64]) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    if n < 1 or n > 1 << 20 or times == 0:
        return _set_error(OMX_E_ARG, what + ": needs 1 .. 1,048,576 times, not " + String(n))
    var t = _F64(unsafe_from_address=times)
    var d = _DecP(unsafe_from_address=h)
    ts = List[Float64](length=n, fill=0)
    for i in range(n):
        ts[i] = t[i]
        try:
            _ = d[].played_at(t[i])
        except e:
            return _fail(e, OMX_E_ARG, what + ": time " + String(i))
    return OMX_OK


comptime UNKNOWN_GPU_FREE = 1 << 30   # what counts as free when the runtime cannot say (1 GiB: refuse rather than guess)


def _device_budget(d: _DecP) -> Int:
    """What one call's output may take on the device: GPU_USABLE_PERCENT (90%) of the memory the runtime reports
    free, capped by MXFRAME_GPU_MEM_BUDGET (tests). When the runtime cannot report it, free counts as
    UNKNOWN_GPU_FREE, so the check still protects (the engine's `gpu_budget` would count that as unlimited); a
    malformed MXFRAME_GPU_MEM_BUDGET counts as 0 (every call refused, the message names the budget)."""
    var free = UNKNOWN_GPU_FREE
    try:
        free = Int(d[].ctx.get_memory_info()[0])
    except:
        pass
    var o = -1
    try:
        o = gpu_budget_override(Int(d[].ctx.id()))
    except:
        o = 0
    if o >= 0:
        free = min(free, o)
    return free // 100 * GPU_USABLE_PERCENT


def _fits_device(d: _DecP, n: Int, what: String) -> Int32:
    """The output of n frames, at the size the decoder gives now, must fit the device before anything is allocated:
    a request past the free memory would make MAX's allocator fail (and print its out-of-memory report to stderr).
    Run again whenever the size changes (`_resized`)."""
    var frame = 3 * d[].height() * d[].width()
    var need = n * frame
    var budget = _device_budget(d)
    if need > budget:
        var fit = budget // frame if frame > 0 else 0
        return _set_failure(OMX_E_BUDGET, what + ": " + String(n) + " frames of 3 x " + String(d[].height()) + " x " +
                            String(d[].width()) + " need " + human_bytes(need) + " of device memory, " +
                            human_bytes(budget) + " can be used on this GPU now; ask for fewer frames a call",
                            budget_hint(fit), need, budget, fit)
    return OMX_OK


def _host_size(d: _DecP, n: Int, dst_bytes: Int) -> Int32:
    var need = n * 3 * d[].height() * d[].width()
    if dst_bytes < need:
        return _set_error(OMX_E_ARG, "omx_video_frames: the buffer has " + String(dst_bytes) + " bytes, " + String(need) +
                          " needed (" + String(n) + " x 3 x " + String(d[].height()) + " x " + String(d[].width()) + ")")
    return OMX_OK


def _size_changed(d: _DecP, h0: Int, w0: Int) -> Int32:
    return _set_error(OMX_E_ARG, "omx_video_frames: picture size changed: re-read width/height and retry (the file "
                      "states " + String(w0) + "x" + String(h0) + ", its pictures are " + String(d[].width()) + "x" +
                      String(d[].height()) + ")")


@export
def omx_video_frames(h: Int, times: Int, n: Int, dst: Int, dst_bytes: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_video_frames(h, times, n, dst, dst_bytes)


def _omx_video_frames(h: Int, times: Int, n: Int, dst: Int, dst_bytes: Int) -> Int32:
    """The frame played at each time (seconds in the file), as uint8 (n, 3, H, W) planar RGB copied into the caller's
    host buffer of dst_bytes (at least n * 3 * height * width at the size read before the call). When the call learns
    that the pictures are another size than the file states, nothing is copied and it is OMX_E_ARG ("picture size
    changed"): the caller's layout is wrong whatever its buffer's size, so it re-reads the size and asks again."""
    var ts = List[Float64]()
    var rc = _times(h, times, n, "omx_video_frames", ts)
    if rc != OMX_OK:
        return rc
    if dst == 0:
        return _set_error(OMX_E_ARG, "omx_video_frames: dst is NULL")
    var d = _DecP(unsafe_from_address=h)
    rc = _host_size(d, n, dst_bytes)                # before decoding, at the size known now
    if rc != OMX_OK:
        return rc
    rc = _fits_device(d, n, "omx_video_frames")
    if rc != OMX_OK:
        return rc
    var h0 = d[].height()
    var w0 = d[].width()
    try:
        var buf = d[].frames(ts)
        if d[].height() != h0 or d[].width() != w0:   # the same bytes a frame, another shape: never hand it out
            return _size_changed(d, h0, w0)
        d[].ctx.enqueue_copy(dst_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=dst), src_buf=buf)
        d[].ctx.synchronize()
        _ = buf^                                # the device buffer lives until the copy has finished
        return OMX_OK
    except e:
        if d[].resized():
            return _size_changed(d, h0, w0)
        return _fail(e, OMX_E_FAILED)


struct _Frames(Movable):
    var buf: DeviceBuffer[DType.uint8]
    var n: Int
    var h: Int
    var w: Int

    def __init__(out self, var buf: DeviceBuffer[DType.uint8], n: Int, h: Int, w: Int):
        self.buf = buf^
        self.n = n
        self.h = h
        self.w = w


comptime _FramesP = UnsafePointer[_Frames, MutAnyOrigin]


def _device_frames(d: _DecP, var buf: DeviceBuffer[DType.uint8], n: Int, out_handle: Int) raises:
    d[].ctx.synchronize()                      # the frames are complete when the call returns, on any stream
    var mem = unsafe_alloc[_Frames](1)
    mem.unsafe_write(_Frames(buf^, n, d[].height(), d[].width()))
    _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))


@export
def omx_video_frames_device(h: Int, times: Int, n: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_video_frames_device(h, times, n, out_handle)


def _omx_video_frames_device(h: Int, times: Int, n: Int, out_handle: Int) -> Int32:
    """As omx_video_frames, the frames left in device memory: *out gets an omx_frames handle (free with omx_frames_free).
    The shape is the handle's own, so a file whose pictures are another size than it states needs no retry by the
    caller: the call learns the real size, checks the output still fits the device, and asks once more."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_video_frames_device: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    var ts = List[Float64]()
    var rc = _times(h, times, n, "omx_video_frames_device", ts)
    if rc != OMX_OK:
        return rc
    var d = _DecP(unsafe_from_address=h)
    if not on_gpu(d[].ctx):
        return _set_error(OMX_E_NO_GPU, "omx_video_frames_device: frames in device memory need a GPU; this video decodes on the CPU "
                          "(decoder `" + d[].name + "`)", "use omx_video_frames (host memory)")
    rc = _fits_device(d, n, "omx_video_frames_device")
    if rc != OMX_OK:
        return rc
    try:
        _device_frames(d, d[].frames(ts), n, out_handle)
        return OMX_OK
    except e:
        if not d[].resized():
            return _fail(e, OMX_E_FAILED)
    # the first pictures showed the decoder's real size: the budget again at it, then once more (no retry in frames)
    rc = _fits_device(d, n, "omx_video_frames_device")
    if rc != OMX_OK:
        return rc
    try:
        _device_frames(d, d[].frames(ts), n, out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_frames_device_ptr(f: Int) abi("C") -> Int:
    if f == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_frames_device_ptr: NULL handle")
        return 0
    return Int(_FramesP(unsafe_from_address=f)[].buf.unsafe_ptr())


@export
def omx_frames_shape(f: Int, out4: Int) abi("C") -> Int32:
    """out4[4] = n, 3, height, width (the buffer is n * 3 * height * width bytes, C order)."""
    if f == 0:
        return _set_error(OMX_E_HANDLE, "omx_frames_shape: NULL handle")
    if out4 == 0:
        return _set_error(OMX_E_ARG, "omx_frames_shape: out is NULL")
    var fr = _FramesP(unsafe_from_address=f)
    var o = _I64(unsafe_from_address=out4)
    o[0] = Int64(fr[].n)
    o[1] = 3
    o[2] = Int64(fr[].h)
    o[3] = Int64(fr[].w)
    return OMX_OK


@export
def omx_frames_device_id(f: Int) abi("C") -> Int:
    with gpu_turn():
        return _omx_frames_device_id(f)


def _omx_frames_device_id(f: Int) -> Int:
    """The CUDA device ordinal the frames live on (their context is that device's primary context)."""
    if f == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_frames_device_id: NULL handle"))
    try:
        return Int(_FramesP(unsafe_from_address=f)[].buf.context().id())
    except e:
        return Int(_fail(e, OMX_E_FAILED))


@export
def omx_frames_copy_to_host(f: Int, dst: Int, dst_bytes: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_frames_copy_to_host(f, dst, dst_bytes)


def _omx_frames_copy_to_host(f: Int, dst: Int, dst_bytes: Int) -> Int32:
    if f == 0:
        return _set_error(OMX_E_HANDLE, "omx_frames_copy_to_host: NULL handle")
    var fr = _FramesP(unsafe_from_address=f)
    var need = fr[].n * 3 * fr[].h * fr[].w
    if dst == 0 or dst_bytes < need:
        return _set_error(OMX_E_ARG, "omx_frames_copy_to_host: the buffer has " + String(dst_bytes) + " bytes, " + String(need) + " needed")
    try:
        var ctx = fr[].buf.context()
        ctx.enqueue_copy(dst_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=dst), src_buf=fr[].buf)
        ctx.synchronize()
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_frames_free(f: Int) abi("C"):
    with gpu_turn():
        _omx_frames_free(f)


def _omx_frames_free(f: Int):
    if f == 0:
        return
    var p = _FramesP(unsafe_from_address=f)
    _ = p.take_pointee()
    p.free()


# ---- LeRobot datasets and SQL results (F-227) ----------------------------------------------------------------------
#
# omx_dataset  a `Dataset` (robot/dataset.mojo, filled by robot/readers/lerobot.mojo): its tables, a Catalog over them, the decoders it keeps (one per MP4, at most
#              MAX_DECODERS at once), a DeviceContext made on the first frames call, and one C copy of each of its strings, made on
#              first use (freed with the handle)
# omx_result   a result table (SQL, or one of the dataset's tables, shared): typed column getters, nothing to parse

struct _Dataset(Movable):
    var ds: Dataset
    var moments: SharedTable        # attached moments rows (when has_moments is True)
    var has_moments: Bool
    var ctx: Int                    # a heap DeviceContext, 0 until the first frames call
    var host: Int                   # the same for frames that go to host memory (`host_context`)
    var strings: List[Int]          # the C strings handed out: [0] robot, [1 + i] camera i; 0 until first asked (freed with the handle)

    def __init__(out self, var ds: Dataset):
        self.moments = _ArrowTable().share()
        self.has_moments = False
        self.strings = List[Int](length=3 + len(ds.cameras), fill=0)   # F-241: [1 + cameras] reader, [2 + cameras] info JSON
        self.ds = ds^
        self.ctx = 0
        self.host = 0

    def catalog_for(self, query: String) raises -> Catalog:
        var cat = self.ds.catalog_for_sql(query)
        if self.has_moments:
            cat.add_table(MOMENTS_TABLE, self.moments)
        return cat^

    def c_string(mut self, slot: Int, s: String) -> Int:
        """One C copy of `s` per slot, made on the first call and handed out again after (valid until the handle is freed)."""
        if self.strings[slot] != 0:
            return self.strings[slot]
        var p = _c_string(s)
        if _owned(p):
            self.strings[slot] = p
        return p

    def device(mut self) raises -> _CtxP:
        if self.ctx == 0:
            var made = engine_context()                 # the GPU, or MAX's CPU context when this process has none (F-240)
            var mem = unsafe_alloc[DeviceContext](1)
            mem.unsafe_write(made^)
            self.ctx = Int(mem)
        return _CtxP(unsafe_from_address=self.ctx)

    def host_device(mut self) raises -> _CtxP:
        """Where frames for host memory are made: `host_context`, a context of its own only on a Mac. Elsewhere it is `device()`: a second
        context on the same GPU is a second stream, and the kept decoders would work on one while the call waits for the other."""
        comptime if not CompilationTarget.is_macos():
            return self.device()
        if self.host == 0:
            var made = host_context()
            var mem = unsafe_alloc[DeviceContext](1)
            mem.unsafe_write(made^)
            self.host = Int(mem)
        return _CtxP(unsafe_from_address=self.host)

    def __del__(deinit self):
        for p in self.strings:
            if p != 0:
                external_call["free", NoneType](p)
        for a in [self.ctx, self.host]:
            if a != 0:
                var c = _CtxP(unsafe_from_address=a)
                _ = c.take_pointee()
                c.free()


comptime _CtxP = UnsafePointer[DeviceContext, MutAnyOrigin]
comptime _DsP = UnsafePointer[_Dataset, MutAnyOrigin]


@export
def omx_dataset_open(path: Int, out_handle: Int) abi("C") -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_open: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_open: path is NULL")
    var p = _c_text(path)
    if not isdir(p):
        return _set_error(OMX_E_IO, "omx_dataset_open: `" + p + "` is not a folder this process can read")
    _runtime()
    try:
        var ds = open_dataset(p, "auto")                # F-241: the reader that claims the folder (LeRobot built in, first)
        _put_box(_Dataset(ds^), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT)                 # coded by the reader (UNSUPPORTED for another LeRobot version, IO); the rest: the files


@export
def omx_dataset_free(h: Int) abi("C"):
    with gpu_turn():
        _omx_dataset_free(h)


def _omx_dataset_free(h: Int):
    _free_box[_Dataset](h)


@export
def omx_dataset_episodes(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_episodes: NULL handle"))
    return _DsP(unsafe_from_address=h)[].ds.episodes_meta().rows()


@export
def omx_dataset_frame_count(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_frame_count: NULL handle"))
    return _DsP(unsafe_from_address=h)[].ds.frame_count()


@export
def omx_dataset_fps(h: Int) abi("C") -> Float64:
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_dataset_fps: NULL handle")
        return -1.0
    return _DsP(unsafe_from_address=h)[].ds.fps


@export
def omx_dataset_robot(h: Int) abi("C") -> Int:
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_dataset_robot: NULL handle")
        return 0
    var d = _DsP(unsafe_from_address=h)
    return d[].c_string(0, d[].ds.robot)


@export
def omx_dataset_camera_count(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_camera_count: NULL handle"))
    return len(_DsP(unsafe_from_address=h)[].ds.cameras)


@export
def omx_dataset_camera(h: Int, i: Int) abi("C") -> Int:
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_dataset_camera: NULL handle")
        return 0
    var d = _DsP(unsafe_from_address=h)
    if i < 0 or i >= len(d[].ds.cameras):
        _ = _set_error(OMX_E_ARG, "omx_dataset_camera: camera " + String(i) + " of " + String(len(d[].ds.cameras)))
        return 0
    return d[].c_string(1 + i, d[].ds.cameras[i])


@export
def omx_dataset_decoders_open(h: Int) abi("C") -> Int:
    """The video decoders the dataset holds open now (0 .. MAX_DECODERS)."""
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_decoders_open: NULL handle"))
    return _DsP(unsafe_from_address=h)[].ds.decoders_open()


@export
def omx_dataset_decoders_made(h: Int) abi("C") -> Int:
    """The hardware video decoders created since the dataset was opened (F-263)."""
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_decoders_made: NULL handle"))
    return _DsP(unsafe_from_address=h)[].ds.decoders_made()


@export
def omx_dataset_table(h: Int, name: Int, out_handle: Int) abi("C") -> Int32:
    """One of the dataset's tables ("episodes", "frames", "tasks") as a result, shared (no copy; it outlives the dataset)."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_table: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_table: NULL handle")
    if name == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_table: name is NULL")
    var d = _DsP(unsafe_from_address=h)
    var n = _c_text(name)
    _runtime()
    try:
        if n == "episodes":
            _new_result(d[].ds.episodes_table(), out_handle)
        elif n == "frames":
            _new_result(d[].ds.frames_table(), out_handle)
        elif n == "tasks":
            _new_result(d[].ds.tasks, out_handle)
        else:
            return _set_error(OMX_E_ARG, "omx_dataset_table: no table `" + n + "` (episodes, frames, tasks)")
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT)


def _dataset_sql_impl(h: Int, query: Int, params: Int, param_lens: Int, n_params: Int, c_dev: Int, out_handle: Int, what: String) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, what + ": out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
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
    var d = _DsP(unsafe_from_address=h)
    var text = _c_text(query)
    _runtime()
    var cat: Catalog
    try:
        cat = d[].catalog_for(text)
    except e:
        return _fail(e, OMX_E_FORMAT)
    var opts = PlannerOptions()
    opts.device = eng_dev
    try:
        var r = sql_params(cat, text, ps, opts) if n_params > 0 else sql(cat, text, opts)
        var dev_c: Int32 = 1 if r.device == GPU else 0
        var notes_s = _join_notes(r.notes)
        _new_result(r.take_table().share(), out_handle, dev_c, notes_s^)
        return OMX_OK
    except e:
        return _fail(sql_failure(e), OMX_E_FAILED)


@export
def omx_dataset_sql(h: Int, query: Int, params: Int, param_lens: Int, n_params: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_sql(h, query, params, param_lens, n_params, out_handle)


def _omx_dataset_sql(h: Int, query: Int, params: Int, param_lens: Int, n_params: Int, out_handle: Int) -> Int32:
    """Runs one SQL query over the dataset's tables. `params`: the `?` vectors, float32, one after the other; `param_lens[i]` floats each."""
    return _dataset_sql_impl(h, query, params, param_lens, n_params, -1, out_handle, "omx_dataset_sql")


@export
def omx_dataset_sql_device(h: Int, query: Int, params: Int, param_lens: Int, n_params: Int, device: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn(device != 0):
        return _omx_dataset_sql_device(h, query, params, param_lens, n_params, device, out_handle)


def _omx_dataset_sql_device(h: Int, query: Int, params: Int, param_lens: Int, n_params: Int, device: Int, out_handle: Int) -> Int32:
    """F-249: `omx_dataset_sql` with explicit `device` (`OMX_DEVICE_AUTO` / `_CPU` / `_GPU`)."""
    return _dataset_sql_impl(h, query, params, param_lens, n_params, device, out_handle, "omx_dataset_sql_device")


def _sql_impl(query: Int, table_names: Int, tables: Int, n_tables: Int, params: Int, param_lens: Int, n_params: Int,
              c_dev: Int, out_handle: Int, what: String) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, what + ": out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if query == 0:
        return _set_error(OMX_E_ARG, what + ": query is NULL")
    if n_tables < 0 or n_tables > 4096 or (n_tables > 0 and (table_names == 0 or tables == 0)):
        return _set_error(OMX_E_ARG, what + ": 0 .. 4096 tables, with their names and handles, not " + String(n_tables))
    if n_params < 0 or n_params > 64 or (n_params > 0 and (params == 0 or param_lens == 0)):
        return _set_error(OMX_E_ARG, what + ": 0 .. 64 parameters, with their values and lengths, not " + String(n_params))
    var eng_dev = AUTO
    var drc = _map_c_device(c_dev, what, eng_dev)
    if drc != OMX_OK:
        return drc
    var cat = Catalog()
    if n_tables > 0:
        var tnames = _I64(unsafe_from_address=table_names)
        var thandles = _I64(unsafe_from_address=tables)
        for i in range(n_tables):
            if thandles[i] == 0:
                return _set_error(OMX_E_HANDLE, what + ": table " + String(i) + " handle is NULL")
            if tnames[i] == 0:
                return _set_error(OMX_E_ARG, what + ": table " + String(i) + " name is NULL")
            var nm = _c_text(Int(tnames[i]))
            if nm.byte_length() == 0:
                return _set_error(OMX_E_ARG, what + ": table " + String(i) + " name is empty")
            if cat.has(nm):
                return _set_error(OMX_E_ARG, what + ": duplicate table name `" + nm + "`")
            cat.add_table(nm, _ResP(unsafe_from_address=Int(thandles[i]))[].t)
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
    var frc = _load_query_files(cat, text, what)
    if frc != OMX_OK:
        return frc
    var opts = PlannerOptions()
    opts.device = eng_dev
    try:
        var r = sql_params(cat, text, ps, opts) if n_params > 0 else sql(cat, text, opts)
        var dev_c: Int32 = 1 if r.device == GPU else 0
        var notes_s = _join_notes(r.notes)
        _new_result(r.take_table().share(), out_handle, dev_c, notes_s^)
        return OMX_OK
    except e:
        return _fail(sql_failure(e), OMX_E_FAILED)


@export
def omx_sql(query: Int, table_names: Int, tables: Int, n_tables: Int, params: Int, param_lens: Int, n_params: Int,
            out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_sql(query, table_names, tables, n_tables, params, param_lens, n_params, out_handle)


def _omx_sql(query: Int, table_names: Int, tables: Int, n_tables: Int, params: Int, param_lens: Int, n_params: Int,
            out_handle: Int) -> Int32:
    """F-245: runs one SQL query over `n_tables` named result tables and/or Parquet / CSV / TSV files named in FROM / JOIN."""
    return _sql_impl(query, table_names, tables, n_tables, params, param_lens, n_params, -1, out_handle, "omx_sql")


@export
def omx_sql_device(query: Int, table_names: Int, tables: Int, n_tables: Int, params: Int, param_lens: Int, n_params: Int,
                   device: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn(device != 0):
        return _omx_sql_device(query, table_names, tables, n_tables, params, param_lens, n_params, device, out_handle)


def _omx_sql_device(query: Int, table_names: Int, tables: Int, n_tables: Int, params: Int, param_lens: Int, n_params: Int,
                   device: Int, out_handle: Int) -> Int32:
    """F-249: `omx_sql` with explicit `device` (`OMX_DEVICE_AUTO` / `_CPU` / `_GPU`)."""
    return _sql_impl(query, table_names, tables, n_tables, params, param_lens, n_params, device, out_handle, "omx_sql_device")


def _read_c_deltas_and_cols(deltas_sec: Int, n_deltas: Int, columns: Int, n_columns: Int, tolerance_sec: Float64,
                            direction: Int, c_dev: Int, what: String,
                            mut ds_out: List[Float64], mut cols_out: List[String],
                            mut has_tol: Bool, mut tol_s: Float64, mut eng_dev: Int) -> Int32:
    if n_deltas < 1 or n_deltas > 4096 or deltas_sec == 0:
        return _set_error(OMX_E_ARG, what + ": needs 1 .. 4096 delta_timestamps offsets, not " + String(n_deltas))
    if n_columns < 0 or n_columns > 65536 or (n_columns > 0 and columns == 0):
        return _set_error(OMX_E_ARG, what + ": invalid column count " + String(n_columns))
    if direction < 0 or direction > 2:
        return _set_error(OMX_E_ARG, what + ": direction must be OMX_ASOF_BACKWARD (0), OMX_ASOF_FORWARD (1) or OMX_ASOF_NEAREST (2), not " + String(direction))
    if tolerance_sec != tolerance_sec or (tolerance_sec - tolerance_sec != 0.0):
        return _set_error(OMX_E_ARG, what + ": tolerance_sec must be finite (or negative to disable)")
    var drc = _map_c_device(c_dev, what, eng_dev)
    if drc != OMX_OK:
        return drc
    var dp = _F64(unsafe_from_address=deltas_sec)
    ds_out = List[Float64](capacity=n_deltas)
    for i in range(n_deltas):
        var v = dp[i]
        if v != v or (v - v != 0.0):
            return _set_error(OMX_E_ARG, what + ": deltas_sec[" + String(i) + "] is not finite")
        ds_out.append(v)
    cols_out = List[String](capacity=n_columns)
    if n_columns > 0:
        var cp = _I64(unsafe_from_address=columns)
        for i in range(n_columns):
            if cp[i] == 0:
                return _set_error(OMX_E_ARG, what + ": column name " + String(i) + " is NULL")
            cols_out.append(_c_text(Int(cp[i])))
    has_tol = tolerance_sec >= 0.0
    tol_s = tolerance_sec if has_tol else 0.0
    return OMX_OK


@export
def omx_dataset_windows(h: Int, deltas_sec: Int, n_deltas: Int, columns: Int, n_columns: Int, anchors: Int,
                        by_col: Int, time_col: Int, tolerance_sec: Float64, direction: Int, device: Int,
                        out_handle: Int) abi("C") -> Int32:
    with gpu_turn(device != 0):
        return _omx_dataset_windows(h, deltas_sec, n_deltas, columns, n_columns, anchors, by_col, time_col, tolerance_sec, direction, device, out_handle)


def _omx_dataset_windows(h: Int, deltas_sec: Int, n_deltas: Int, columns: Int, n_columns: Int, anchors: Int,
                        by_col: Int, time_col: Int, tolerance_sec: Float64, direction: Int, device: Int,
                        out_handle: Int) -> Int32:
    """F-249: episode-clamped `delta_timestamps` horizon gather over `d`'s `frames` table."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_windows: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_windows: NULL handle")
    var ds_vec = List[Float64]()
    var cols_vec = List[String]()
    var has_tol = False
    var tol_s = 0.0
    var eng_dev = AUTO
    var rc = _read_c_deltas_and_cols(deltas_sec, n_deltas, columns, n_columns, tolerance_sec, direction, device,
                                     "omx_dataset_windows", ds_vec, cols_vec, has_tol, tol_s, eng_dev)
    if rc != OMX_OK:
        return rc
    var by_nm = _c_text(by_col) if by_col != 0 else String("episode_index")
    var tm_nm = _c_text(time_col) if time_col != 0 else String("timestamp")
    var anc_opt: Optional[SharedTable] = None
    if anchors != 0:
        anc_opt = _ResP(unsafe_from_address=anchors)[].t
    _runtime()
    try:
        var t = _ds_windows(_DsP(unsafe_from_address=h)[].ds, ds_vec, columns=cols_vec, anchors=anc_opt,
                            by_col=by_nm, time_col=tm_nm, direction=direction, has_tol=has_tol, tol_s=tol_s,
                            device=eng_dev)
        _new_result(t^.share(), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_dataset_windows")


@export
def omx_asof_windows(source: Int, anchors: Int, deltas_sec: Int, n_deltas: Int, by_col: Int, time_col: Int,
                     columns: Int, n_columns: Int, tolerance_sec: Float64, direction: Int, device: Int,
                     out_handle: Int) abi("C") -> Int32:
    with gpu_turn(device != 0):
        return _omx_asof_windows(source, anchors, deltas_sec, n_deltas, by_col, time_col, columns, n_columns, tolerance_sec, direction, device, out_handle)


def _omx_asof_windows(source: Int, anchors: Int, deltas_sec: Int, n_deltas: Int, by_col: Int, time_col: Int,
                     columns: Int, n_columns: Int, tolerance_sec: Float64, direction: Int, device: Int,
                     out_handle: Int) -> Int32:
    """F-249: episode-clamped `delta_timestamps` horizon gather over arbitrary `omx_result` tables."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_asof_windows: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if source == 0:
        return _set_error(OMX_E_HANDLE, "omx_asof_windows: source is NULL")
    var ds_vec = List[Float64]()
    var cols_vec = List[String]()
    var has_tol = False
    var tol_s = 0.0
    var eng_dev = AUTO
    var rc = _read_c_deltas_and_cols(deltas_sec, n_deltas, columns, n_columns, tolerance_sec, direction, device,
                                     "omx_asof_windows", ds_vec, cols_vec, has_tol, tol_s, eng_dev)
    if rc != OMX_OK:
        return rc
    var src_t = _ResP(unsafe_from_address=source)[].t
    var anc_t = _ResP(unsafe_from_address=anchors)[].t if anchors != 0 else src_t
    var by_nm = _c_text(by_col) if by_col != 0 else String()
    var tm_nm = _c_text(time_col) if time_col != 0 else String("timestamp")
    var r_time = src_t.index(tm_nm)
    if r_time < 0:
        return _set_error(OMX_E_ARG, "omx_asof_windows: source has no `" + tm_nm + "` column")
    var l_time = anc_t.index(tm_nm)
    if l_time < 0:
        return _set_error(OMX_E_ARG, "omx_asof_windows: anchors has no `" + tm_nm + "` column")
    var l_by = List[Int]()
    var r_by = List[Int]()
    if by_nm.byte_length() > 0:
        for part in by_nm.split(","):
            var p = String(part.strip())
            if p.byte_length() == 0:
                continue
            var rb = src_t.index(p)
            if rb < 0:
                return _set_error(OMX_E_ARG, "omx_asof_windows: source has no `" + p + "` column")
            var lb = anc_t.index(p)
            if lb < 0:
                return _set_error(OMX_E_ARG, "omx_asof_windows: anchors has no `" + p + "` column")
            l_by.append(lb)
            r_by.append(rb)
    var r_cols = List[Int]()
    for nm in cols_vec:
        var c = src_t.index(nm)
        if c < 0:
            return _set_error(OMX_E_ARG, "omx_asof_windows: source has no `" + nm + "` column")
        r_cols.append(c)
    if eng_dev == GPU and not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_asof_windows: no GPU on this machine or build")
    _runtime()
    try:
        var t = asof_windows(anc_t, src_t, ds_vec, l_time, r_time, l_by^, r_by^, r_cols^,
                             direction=direction, has_tol=has_tol, tol_s=tol_s, device=eng_dev)
        _new_result(t^.share(), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_ARG, "omx_asof_windows")


@export
def omx_dataset_frames(h: Int, camera: Int, episodes: Int, times: Int, n: Int, dst: Int, dst_bytes: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_frames(h, camera, episodes, times, n, dst, dst_bytes)


def _omx_dataset_frames(h: Int, camera: Int, episodes: Int, times: Int, n: Int, dst: Int, dst_bytes: Int) -> Int32:
    """Frames for n (episode, seconds) rows from one camera, uint8 (n, 3, H, W) into the caller's host buffer."""
    return _dataset_frames(h, camera, episodes, times, n, dst, dst_bytes, 0, "omx_dataset_frames")


@export
def omx_dataset_frames_device(h: Int, camera: Int, episodes: Int, times: Int, n: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_frames_device(h, camera, episodes, times, n, out_handle)


def _omx_dataset_frames_device(h: Int, camera: Int, episodes: Int, times: Int, n: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_frames_device: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    return _dataset_frames(h, camera, episodes, times, n, 0, 0, out_handle, "omx_dataset_frames_device")


@export
def omx_dataset_frame_size(h: Int, camera: Int, episode: Int, out2: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_frame_size(h, camera, episode, out2)


def _omx_dataset_frame_size(h: Int, camera: Int, episode: Int, out2: Int) -> Int32:
    """out2[2] = height, width of `camera`'s frames of `episode` (opens, and keeps, that episode's decoder)."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_frame_size: NULL handle")
    if camera == 0 or out2 == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_frame_size: camera or out is NULL")
    var d = _DsP(unsafe_from_address=h)
    var cam = _c_text(camera)
    if d[].ds.own_frames():
        return _own_frame_size(d, cam, episode, out2)     # F-241: the reader plugin's frame_size
    var path = String()
    try:
        _ = d[].ds.camera_index(cam)
        path = d[].ds.video_file(cam, episode)
    except e:
        return _fail(e, OMX_E_ARG, "omx_dataset_frame_size")
    try:
        d[].ds.check_inside(path)
    except e:
        return _fail(e, OMX_E_FORMAT, "omx_dataset_frame_size")
    if not _readable(path):
        return _set_error(OMX_E_IO, "omx_dataset_frame_size: `" + path + "` cannot be opened for reading")
    _runtime()
    try:
        decoder_possible(d[].ds.decoder, d[].host_device()[])
    except e:
        return _fail(e, OMX_E_NO_GPU, "omx_dataset_frame_size")
    try:
        var hw = d[].ds.frame_size(cam, episode, d[].host_device()[])
        var o = _I64(unsafe_from_address=out2)
        o[0] = Int64(hw[0])
        o[1] = Int64(hw[1])
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)




def _dataset_frames(h: Int, camera: Int, episodes: Int, times: Int, n: Int, dst: Int, dst_bytes: Int, out_handle: Int, what: String) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    if camera == 0:
        return _set_error(OMX_E_ARG, what + ": camera is NULL")
    if n < 1 or n > 1 << 20 or times == 0 or episodes == 0:
        return _set_error(OMX_E_ARG, what + ": needs 1 .. 1,048,576 (episode, time) rows, not " + String(n))
    if out_handle == 0 and dst == 0:
        return _set_error(OMX_E_ARG, what + ": dst is NULL")
    var d = _DsP(unsafe_from_address=h)
    var cam = _c_text(camera)
    var eps = List[Int](capacity=n)
    var ts = List[Float64](capacity=n)
    var e_in = _I64(unsafe_from_address=episodes)
    var t_in = _F64(unsafe_from_address=times)
    if d[].ds.own_frames():
        return _own_dataset_frames(d, cam, episodes, times, n, dst, dst_bytes, out_handle, what)   # F-241: the reader plugin decodes
    var files = Tuple[List[String], List[Int]](List[String](), List[Int]())
    try:
        _ = d[].ds.camera_index(cam)
        for i in range(n):
            var t = t_in[i]
            if t != t:
                return _set_error(OMX_E_ARG, what + ": time " + String(i) + " is NaN")
            eps.append(Int(e_in[i]))
            ts.append(t)
        files = d[].ds._files_of(eps, cam)                     # each row's file, found once for the checks and the decode
    except e:
        return _fail(e, OMX_E_ARG, what)
    for f in files[0]:
        try:
            d[].ds.check_inside(f)
        except e:
            return _fail(e, OMX_E_FORMAT, what)
        if not _readable(f):
            return _set_error(OMX_E_IO, what + ": `" + f + "` cannot be opened for reading")
    _runtime()
    try:
        decoder_possible(d[].ds.decoder, (d[].host_device() if out_handle == 0 else d[].device())[])      # a decoder can run here (NVDEC, or a CPU plugin), before any file opens
    except e:
        return _fail(e, OMX_E_NO_GPU, what)
    try:
        var ctx = (d[].host_device() if out_handle == 0 else d[].device())[]
        var budget: Int
        if out_handle == 0 and not on_gpu(ctx):                  # nothing but the caller's own memory is written: only a budget set by hand counts
            var o = 0                                            # (as `_ctx_budget`: a budget that cannot be read is none at all)
            try:
                o = gpu_budget_override(0)
            except:
                pass
            budget = o // 100 * GPU_USABLE_PERCENT if o >= 0 else Int.MAX
        else:
            budget = _ctx_budget(ctx)
        if out_handle != 0 and not on_gpu(ctx):
            return _set_error(OMX_E_NO_GPU, what + ": frames in device memory need a GPU; this process has none (the frames decode on "
                              "the CPU)", "use omx_dataset_frames (host memory)")
        var hw = d[].ds._size_of(files, cam, ctx)              # info.json's size (or the first file's decoder's); checked per file when decoded
        var need = n * 3 * hw[0] * hw[1]
        if out_handle == 0 and dst_bytes < need:
            return _set_error(OMX_E_ARG, what + ": the buffer has " + String(dst_bytes) + " bytes, " + String(need) + " needed (" + String(n) +
                              " x 3 x " + String(hw[0]) + " x " + String(hw[1]) + ")")
        var peak = _peak_of(files, hw) if on_gpu(ctx) else need
        if peak > budget:
            var fit = frames_that_fit(files, hw, budget)
            return _set_failure(OMX_E_BUDGET, what + ": " + String(n) + " frames of 3 x " + String(hw[0]) + " x " + String(hw[1]) + " need " +
                                human_bytes(peak) + " of device memory, " + human_bytes(budget) + " can be used on this GPU now; ask for fewer frames a call",
                                budget_hint(fit), peak, budget, fit)
        if out_handle == 0 and not on_gpu(ctx):
            _ = frames_of_files(d[].ds, files, eps, ts, cam, ctx, budget, dst)
            return OMX_OK
        var buf = frames_of_files(d[].ds, files, eps, ts, cam, ctx, budget)
        if out_handle != 0:
            ctx.synchronize()
            var mem = unsafe_alloc[_Frames](1)
            mem.unsafe_write(_Frames(buf^, n, hw[0], hw[1]))
            _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
            return OMX_OK
        ctx.enqueue_copy(dst_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=dst), src_buf=buf)
        ctx.synchronize()
        _ = buf^
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


def _ctx_budget(ctx: DeviceContext) -> Int:
    """As `_device_budget` for a video handle: 90% of the free memory the runtime reports (UNKNOWN_GPU_FREE when it cannot say),
    capped by MXFRAME_GPU_MEM_BUDGET."""
    var free = UNKNOWN_GPU_FREE
    try:
        free = Int(ctx.get_memory_info()[0])
    except:
        pass
    var o = -1
    try:
        o = gpu_budget_override(Int(ctx.id()))
    except:
        o = 0
    if o >= 0:
        free = min(free, o)
    return free // 100 * GPU_USABLE_PERCENT


# ---- results ---------------------------------------------------------------------------------------------------------

@export
def omx_result_free(r: Int) abi("C"):
    _free_box[_Result](r)


@export
def omx_result_rows(r: Int) abi("C") -> Int:
    if r == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_result_rows: NULL handle"))
    return _ResP(unsafe_from_address=r)[].t.rows()


@export
def omx_result_columns(r: Int) abi("C") -> Int:
    if r == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_result_columns: NULL handle"))
    return _ResP(unsafe_from_address=r)[].t.columns()


@export
def omx_result_device(r: Int) abi("C") -> Int32:
    """Returns OMX_DEVICE_CPU (0) or OMX_DEVICE_GPU (1), or a negative status on invalid handle."""
    if r == 0:
        return _set_error(OMX_E_HANDLE, "omx_result_device: NULL handle")
    return _ResP(unsafe_from_address=r)[].device


@export
def omx_result_notes(r: Int, dst: Int, dst_bytes: Int) abi("C") -> Int:
    """Copies the result's newline-joined execution notes (UTF-8, NUL-terminated) into dst; returns bytes needed with NUL."""
    if r == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_result_notes: NULL handle"))
    return _copy_c_buf(_ResP(unsafe_from_address=r)[].notes, dst, dst_bytes)


@export
def omx_result_column_name(r: Int, c: Int, dst: Int, dst_bytes: Int) abi("C") -> Int:
    """Copies column c's name (UTF-8, NUL-terminated) into dst; returns the bytes the name needs with its NUL (call with dst_bytes 0 to ask)."""
    var rc = _col(r, c, "omx_result_column_name")
    if rc != OMX_OK:
        return Int(rc)
    return _copy_c_buf(_ResP(unsafe_from_address=r)[].t.name(c), dst, dst_bytes)


@export
def omx_result_column_kind(r: Int, c: Int) abi("C") -> Int:
    var rc = _col(r, c, "omx_result_column_kind")
    if rc != OMX_OK:
        return Int(rc)
    return _ResP(unsafe_from_address=r)[].t.kind(c).value


@export
def omx_result_column_scale(r: Int, c: Int) abi("C") -> Int:
    var rc = _col(r, c, "omx_result_column_scale")
    if rc != OMX_OK:
        return Int(rc)
    return _ResP(unsafe_from_address=r)[].t.scale(c)


@export
def omx_result_column_dim(r: Int, c: Int) abi("C") -> Int:
    var rc = _col(r, c, "omx_result_column_dim")
    if rc != OMX_OK:
        return Int(rc)
    return _ResP(unsafe_from_address=r)[].t.dim(c)


@export
def omx_result_column_is_wide(r: Int, c: Int) abi("C") -> Int32:
    """1 when column c holds 128-bit values that exceed int64 (wide SUM/DECIMAL), 0 otherwise, or negative status on error."""
    return _result_column_is_wide_impl(r, c)


@export
def omx_result_valid(r: Int, c: Int, dst: Int, n: Int) abi("C") -> Int32:
    """dst[row] = 1 for a value, 0 for NULL (n >= rows bytes)."""
    var rc = _rows_fit(r, c, n, 1, "omx_result_valid")
    if rc != OMX_OK:
        return rc
    if dst == 0 and n > 0:
        return _set_error(OMX_E_ARG, "omx_result_valid: dst is NULL")
    ref t = _ResP(unsafe_from_address=r)[].t
    var o = _U8(unsafe_from_address=dst)
    for i in range(t.rows()):
        o[i] = 0 if t.is_null(c, i) else 1
    return OMX_OK


@export
def omx_result_int64(r: Int, c: Int, dst: Int, n: Int) abi("C") -> Int32:
    """The stored integers of an INT, DECIMAL (the scaled integer), DATE (days since 1970), BOOL (0 / 1), TEXT (dictionary codes)
    or TIMESTAMP column; refuses 128-bit wide columns with OMX_E_UNSUPPORTED (use omx_result_wide_int128 or Arrow)."""
    return _result_int64_impl(r, c, dst, n)


@export
def omx_result_wide_int128(r: Int, c: Int, dst_lo: Int, dst_hi: Int, n: Int) abi("C") -> Int32:
    """The signed 128-bit two's complement values of an INT or DECIMAL column: dst_lo[i] (low 64 bits) and dst_hi[i] (high 64 bits);
    (0, 0) in a NULL row. Works for both wide and narrow INT/DECIMAL columns."""
    return _result_wide_int128_impl(r, c, dst_lo, dst_hi, n)


@export
def omx_result_float64(r: Int, c: Int, dst: Int, n: Int) abi("C") -> Int32:
    """A FLOAT column's values; NaN-free 0.0 in a NULL row (read omx_result_valid) (n >= rows values)."""
    var rc = _rows_fit(r, c, n, 1, "omx_result_float64")
    if rc != OMX_OK:
        return rc
    ref t = _ResP(unsafe_from_address=r)[].t
    if t.kind(c) != FLOAT:
        return _set_error(OMX_E_ARG, "omx_result_float64: column `" + t.name(c) + "` is " + String(t.kind(c)) + ", not FLOAT")
    if dst == 0 and t.rows() > 0:
        return _set_error(OMX_E_ARG, "omx_result_float64: dst is NULL")
    var o = _F64(unsafe_from_address=dst)
    for i in range(t.rows()):
        o[i] = 0.0 if t.is_null(c, i) else t.get_float(c, i)
    return OMX_OK


@export
def omx_result_vectors(r: Int, c: Int, dst: Int, n: Int) abi("C") -> Int32:
    """A VECTOR column's rows, row-major float32 (n >= rows * dim values; a NULL row holds zeros)."""
    var rc = _col(r, c, "omx_result_vectors")
    if rc != OMX_OK:
        return rc
    ref t = _ResP(unsafe_from_address=r)[].t
    if t.kind(c) != VECTOR:
        return _set_error(OMX_E_ARG, "omx_result_vectors: column `" + t.name(c) + "` is " + String(t.kind(c)) + ", not VECTOR")
    rc = _rows_fit(r, c, n, t.dim(c), "omx_result_vectors")
    if rc != OMX_OK:
        return rc
    if dst == 0 and t.rows() > 0:
        return _set_error(OMX_E_ARG, "omx_result_vectors: dst is NULL")
    var src = t.vectors(c)
    var o = _F32(unsafe_from_address=dst)
    for i in range(len(src)):
        o[i] = src[i]
    return OMX_OK


@export
def omx_result_word_count(r: Int, c: Int) abi("C") -> Int:
    var rc = _col(r, c, "omx_result_word_count")
    if rc != OMX_OK:
        return Int(rc)
    ref t = _ResP(unsafe_from_address=r)[].t
    if t.kind(c) != TEXT:
        return Int(_set_error(OMX_E_ARG, "omx_result_word_count: column `" + t.name(c) + "` is " + String(t.kind(c)) + ", not TEXT"))
    return len(t.dictionary(c))


@export
def omx_result_word(r: Int, c: Int, code: Int) abi("C") -> Int:
    """A TEXT column's dictionary word `code` (UTF-8, NUL-terminated), valid until omx_result_free; NULL on an error."""
    var rc = _col(r, c, "omx_result_word")
    if rc != OMX_OK:
        return 0
    var res = _ResP(unsafe_from_address=r)
    if res[].t.kind(c) != TEXT:
        _ = _set_error(OMX_E_ARG, "omx_result_word: column `" + res[].t.name(c) + "` is not TEXT")
        return 0
    var nw = len(res[].t.dictionary(c))
    if code < 0 or code >= nw:
        _ = _set_error(OMX_E_ARG, "omx_result_word: code " + String(code) + " of " + String(nw))
        return 0
    return res[].word(c, code)


# ---- export (F-229): kept in its own block at the end of the file (F-233b moves the handle helpers above; this block only uses them) ----

from omxcore.robot.export import export as _export_episodes, export_moments as _export_ranges

comptime _EXPORT_MAX = 1 << 24          # episodes or ranges one export call takes


def _export_error(e: Error) -> Int32:
    """What export raised, as a status: by the code export puts in front (robot/errors.mojo `fail`: OMX_E_IO for a file that could not be read
    or written, OMX_E_FORMAT for a dataset that cannot be exported or a file outside its folder, OMX_E_ARG for a refused argument or output
    folder), never by the words; OMX_E_FAILED for anything else (F-234)."""
    return _fail(e, OMX_E_FAILED)


def _export_args(h: Int, n: Int, out_dir: Int, what: String) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    if out_dir == 0:
        return _set_error(OMX_E_ARG, what + ": out_dir is NULL")
    if n < 1 or n > _EXPORT_MAX:
        return _set_error(OMX_E_ARG, what + ": n is " + String(n) + " (1 .. " + String(_EXPORT_MAX) + ")")
    return OMX_OK


@export
def omx_dataset_export(h: Int, episodes: Int, n: Int, out_dir: Int) abi("C") -> Int32:
    """Writes n whole episodes (int64 episode_index values, in the order given, renumbered 0..n-1) as a LeRobot v3 dataset in folder out_dir."""
    var rc = _export_args(h, n, out_dir, "omx_dataset_export")
    if rc != OMX_OK:
        return rc
    if episodes == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_export: episodes is NULL")
    var e = _I64(unsafe_from_address=episodes)
    var eps = List[Int](capacity=n)
    for i in range(n):
        eps.append(Int(e[i]))
    var d = _DsP(unsafe_from_address=h)
    _runtime()
    try:
        _ = _export_episodes(d[].ds, eps, _c_text(out_dir))
        return OMX_OK
    except err:
        return _export_error(err)


@export
def omx_dataset_export_moments(h: Int, episodes: Int, t0: Int, t1: Int, n: Int, out_dir: Int) abi("C") -> Int32:
    """Writes n ranges (episodes[i], t0[i], t1[i]: the rows with t0 <= timestamp < t1, seconds from the episode's start) as new episodes
    0..n-1, re-based, the video still referenced at the source's offsets."""
    var rc = _export_args(h, n, out_dir, "omx_dataset_export_moments")
    if rc != OMX_OK:
        return rc
    if episodes == 0 or t0 == 0 or t1 == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_export_moments: episodes, t0 and t1 must not be NULL")
    var e = _I64(unsafe_from_address=episodes)
    var a = _F64(unsafe_from_address=t0)
    var b = _F64(unsafe_from_address=t1)
    var eps = List[Int](capacity=n)
    var aa = List[Float64](capacity=n)
    var bb = List[Float64](capacity=n)
    for i in range(n):
        eps.append(Int(e[i]))
        aa.append(a[i])
        bb.append(b[i])
    var d = _DsP(unsafe_from_address=h)
    _runtime()
    try:
        _ = _export_ranges(d[].ds, eps, aa, bb, _c_text(out_dir))
        return OMX_OK
    except err:
        return _export_error(err)


# ---- the Arrow C Data Interface (F-235): its own block (omxcore/arrowc.mojo does the work; this block checks and codes) ----
#
# A result or a dataset table goes out as ArrowSchema + ArrowArray (a struct array of the columns) or as an ArrowArrayStream of
# batches; the buffers of INT, FLOAT, TEXT codes and VECTOR rows are the engine's own, kept alive by the exported structs until
# the consumer releases them, so the result and the dataset may be freed first (docs/c-api.md, "Arrow").

from omxcore.arrowc import (export_schema as _arrow_schema, export_array as _arrow_array, export_stream as _arrow_stream,
                            release_schema as _arrow_release_schema, mark_schema_released as _arrow_mark_schema,
                            mark_array_released as _arrow_mark_array, mark_stream_released as _arrow_mark_stream,
                            column_data as _arrow_column_data)
from omxcore.table import Table as _ArrowTable


def _arrow_table(t: SharedTable, schema: Int, array: Int, what: String) -> Int32:
    try:
        if schema != 0:
            _arrow_schema(t, schema)
        if array != 0:
            try:
                _arrow_array(t, array, 0, t.rows())
            except e:
                if schema != 0:
                    _arrow_release_schema(schema)
                raise e^
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, what)


def _arrow_dataset_table(h: Int, name: Int, what: String, mut into: SharedTable) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    if name == 0:
        return _set_error(OMX_E_ARG, what + ": name is NULL")
    var d = _DsP(unsafe_from_address=h)
    var n = _c_text(name)
    _runtime()
    try:
        if n == "episodes":
            into = d[].ds.episodes_table()
        elif n == "frames":
            into = d[].ds.frames_table()
        elif n == "tasks":
            into = d[].ds.tasks
        else:
            return _set_error(OMX_E_ARG, what + ": no table `" + n + "` (episodes, frames, tasks)")
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT, what)


@export
def omx_result_arrow(r: Int, schema: Int, array: Int) abi("C") -> Int32:
    """The result as an Arrow struct array of its columns: its schema into *schema, its data into *array (either may be NULL, not both)."""
    _arrow_mark_schema(schema)
    _arrow_mark_array(array)
    if schema == 0 and array == 0:
        return _set_error(OMX_E_ARG, "omx_result_arrow: schema and array are both NULL")
    if r == 0:
        return _set_error(OMX_E_HANDLE, "omx_result_arrow: NULL handle")
    return _arrow_table(_ResP(unsafe_from_address=r)[].t, schema, array, "omx_result_arrow")


@export
def omx_result_arrow_stream(r: Int, chunk_rows: Int, dst: Int) abi("C") -> Int32:
    """The result as an ArrowArrayStream of batches of chunk_rows rows (0: one batch of every row)."""
    _arrow_mark_stream(dst)
    if dst == 0:
        return _set_error(OMX_E_ARG, "omx_result_arrow_stream: out is NULL")
    if r == 0:
        return _set_error(OMX_E_HANDLE, "omx_result_arrow_stream: NULL handle")
    if chunk_rows < 0:
        return _set_error(OMX_E_ARG, "omx_result_arrow_stream: chunk_rows is " + String(chunk_rows) + " (0: one batch, or rows a batch)")
    _arrow_stream(_ResP(unsafe_from_address=r)[].t, chunk_rows, dst)
    return OMX_OK


@export
def omx_dataset_table_arrow(h: Int, name: Int, schema: Int, array: Int) abi("C") -> Int32:
    """omx_result_arrow of the dataset's table `name` ("episodes", "frames", "tasks"), without a result handle."""
    _arrow_mark_schema(schema)
    _arrow_mark_array(array)
    if schema == 0 and array == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_table_arrow: schema and array are both NULL")
    var t = _ArrowTable().share()
    var rc = _arrow_dataset_table(h, name, "omx_dataset_table_arrow", t)
    if rc != OMX_OK:
        return rc
    return _arrow_table(t, schema, array, "omx_dataset_table_arrow")


@export
def omx_dataset_table_arrow_stream(h: Int, name: Int, chunk_rows: Int, dst: Int) abi("C") -> Int32:
    """omx_result_arrow_stream of the dataset's table `name`, without a result handle."""
    _arrow_mark_stream(dst)
    if dst == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_table_arrow_stream: out is NULL")
    if chunk_rows < 0:
        return _set_error(OMX_E_ARG, "omx_dataset_table_arrow_stream: chunk_rows is " + String(chunk_rows) + " (0: one batch, or rows a batch)")
    var t = _ArrowTable().share()
    var rc = _arrow_dataset_table(h, name, "omx_dataset_table_arrow_stream", t)
    if rc != OMX_OK:
        return rc
    _arrow_stream(t, chunk_rows, dst)
    return OMX_OK


@export
def omx_result_column_data(r: Int, c: Int) abi("C") -> Int:
    """The engine's own storage of column c (int64 slots, or a VECTOR's float32 rows); NULL on an error or for an empty column."""
    var rc = _col(r, c, "omx_result_column_data")
    if rc != OMX_OK:
        return 0
    ref t = _ResP(unsafe_from_address=r)[].t
    # F-286: Parquet columns of small values are kept in 1 or 4 bytes; the caller reads int64 slots, so say no rather than hand those out
    if t.kind(c) != VECTOR and t.rows() > 0 and t.col_elem_bytes(c) != 8:
        _ = _set_error(
            OMX_E_UNSUPPORTED,
            "omx_result_column_data: column `" + t.name(c) + "` is stored in " + String(t.col_elem_bytes(c)) + "-byte values, not int64 slots",
            "use omx_result_int64, or omx_result_arrow for the buffer with its type",
        )
        return 0
    if t.is_wide(c):                                   # its int64 slots are only the lower half of each value
        _ = _set_error(
            OMX_E_UNSUPPORTED,
            "omx_result_column_data: column `" + t.name(c) + "` holds 128-bit values, not int64 slots",
            "use omx_result_wide_int128 or omx_result_arrow",
        )
        return 0
    return _arrow_column_data(t, c)


# ---- the moments index (F-237): its own block (omxcore/robot/index.mojo does the work; this block checks and codes) ----
#
# omx_index  a `MomentIndex`: the moments table (dataset, robot, episode, t, task, seconds, vector), the embedder it records and the
#            VectorIndex that ranks it (built on the first search), plus one C copy of each embedder string, made on first use.
#            One handle is not for two threads at once (a search may build the ranking); two handles are independent.

from omxcore.robot.index import (MomentIndex, EmbedderInfo, SearchQuery, MOMENTS_TABLE, QUERY_VECTOR, QUERY_LIKE, UNIT_EPISODE,
                                 UNIT_MOMENT)

comptime _QUERY_BYTES = 112             # sizeof(omx_search_query) in ABI 2 (the header's layout; tests/c checks offsetof)
comptime _INDEX_ADD_MAX = 1 << 31       # moments one omx_index_add takes (row ids are int32 in the kernels)
comptime _LIKE_MAX = 1 << 16            # examples one search takes


struct _Index(Movable):
    var idx: MomentIndex
    var strings: List[Int]              # C copies: [0] model_id, [1] plugin, [2] plugin_version, [3] the embedder JSON (0 until asked)

    def __init__(out self, var idx: MomentIndex):
        self.idx = idx^
        self.strings = List[Int](length=4, fill=0)

    def c_string(mut self, slot: Int, s: String) -> Int:
        if self.strings[slot] != 0:
            return self.strings[slot]
        var p = _c_string(s)
        if _owned(p):
            self.strings[slot] = p
        return p

    def __del__(deinit self):
        for p in self.strings:
            if p != 0:
                external_call["free", NoneType](p)


comptime _IdxP = UnsafePointer[_Index, MutAnyOrigin]


def _info_from_c(info: Int, what: String, mut out: EmbedderInfo) -> Int32:
    """An omx_embedder_info (model_id, dim, normalized, plugin, plugin_version) read into `out`; a NULL or empty model_id records none."""
    if info == 0:
        return _set_error(OMX_E_ARG, what + ": info is NULL")
    var w = _I64(unsafe_from_address=info)
    var model = Int(w[0])
    var dim = Int(_I64(unsafe_from_address=info + 8)[])
    var nz = Int(_I64(unsafe_from_address=info + 16)[])
    var plugin = Int(_I64(unsafe_from_address=info + 24)[])
    var pver = Int(_I64(unsafe_from_address=info + 32)[])
    if dim < 1 or dim > 65536:
        return _set_error(OMX_E_ARG, what + ": dim must be 1 .. 65536, not " + String(dim))
    if nz != 0 and nz != 1:
        return _set_error(OMX_E_ARG, what + ": normalized is 0 or 1, not " + String(nz))
    var m = _c_text(model) if model != 0 else String()
    if m.byte_length() > 4096:
        return _set_error(OMX_E_ARG, what + ": model_id is " + String(m.byte_length()) + " bytes (at most 4096)")
    if m.byte_length() == 0:
        out = EmbedderInfo(dim)
        return OMX_OK
    out = EmbedderInfo(m, dim, nz == 1, _c_text(plugin) if plugin != 0 else String(), _c_text(pver) if pver != 0 else String())
    return OMX_OK


@export
def omx_index_create(info: Int, out_handle: Int) abi("C") -> Int32:
    """An empty index for vectors of info->dim, recording info's embedder (none when model_id is NULL or "")."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_index_create: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    var e = EmbedderInfo(1)
    var rc = _info_from_c(info, "omx_index_create", e)
    if rc != OMX_OK:
        return rc
    _runtime()
    try:
        _put_box(_Index(MomentIndex(e)), out_handle)
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FAILED, "omx_index_create")


@export
def omx_index_open(path: Int, out_handle: Int) abi("C") -> Int32:
    """A saved pool (Parquet: dataset, robot, episode, t, task, seconds, vector; the embedder under `omxcore.embedder`)."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_index_open: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_index_open: path is NULL")
    _runtime()
    try:
        _put_box(_Index(MomentIndex.open(_c_text(path))), out_handle)
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FORMAT, "omx_index_open")


@export
def omx_index_free(h: Int) abi("C"):
    with gpu_turn():
        _omx_index_free(h)


def _omx_index_free(h: Int):
    _free_box[_Index](h)


@export
def omx_index_save(h: Int, path: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_index_save(h, path)


def _omx_index_save(h: Int, path: Int) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_save: NULL handle")
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_index_save: path is NULL")
    _runtime()
    try:
        _IdxP(unsafe_from_address=h)[].idx.save(_c_text(path))
        return OMX_OK
    except err:
        return _fail(err, OMX_E_IO, "omx_index_save")


@export
def omx_index_rows(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_index_rows: NULL handle"))
    return _IdxP(unsafe_from_address=h)[].idx.rows()


@export
def omx_index_episodes(h: Int) abi("C") -> Int:
    """The episodes (dataset, episode pairs) the moments name: the ids of an episode search's `row`."""
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_index_episodes: NULL handle"))
    return _IdxP(unsafe_from_address=h)[].idx.episodes()


@export
def omx_index_dim(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_index_dim: NULL handle"))
    return _IdxP(unsafe_from_address=h)[].idx.dim


@export
def omx_index_embedder(h: Int, out_info: Int) abi("C") -> Int32:
    """The recorded embedder into *out (strings owned by the handle); model_id "" (and plugin, plugin_version "") when none is recorded,
    dim the vectors' width either way."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_embedder: NULL handle")
    if out_info == 0:
        return _set_error(OMX_E_ARG, "omx_index_embedder: out is NULL")
    var x = _IdxP(unsafe_from_address=h)
    ref info = x[].idx.info
    var model = info.model_id if info.recorded else String()
    var plugin = info.plugin if info.recorded else String()
    var pver = info.plugin_version if info.recorded else String()
    _I64(unsafe_from_address=out_info)[] = Int64(x[].c_string(0, model))
    _I64(unsafe_from_address=out_info + 8)[] = Int64(x[].idx.dim)
    _I64(unsafe_from_address=out_info + 16)[] = Int64(1 if (info.recorded and info.normalized) else 0)
    _I64(unsafe_from_address=out_info + 24)[] = Int64(x[].c_string(1, plugin))
    _I64(unsafe_from_address=out_info + 32)[] = Int64(x[].c_string(2, pver))
    return OMX_OK


@export
def omx_index_embedder_json(h: Int) abi("C") -> Int:
    """The `omxcore.embedder` JSON the index records (as the file held it), "" when none; owned by the handle. NULL for NULL."""
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_index_embedder_json: NULL handle")
        return 0
    var x = _IdxP(unsafe_from_address=h)
    return x[].c_string(3, x[].idx.info.json() if x[].idx.info.recorded else String())


@export
def omx_index_check_embedder(h: Int, info: Int) abi("C") -> Int32:
    """OMX_OK when vectors of `info`'s embedder can search this index; OMX_E_MISMATCH for another model (when one is recorded) or width."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_check_embedder: NULL handle")
    var e = EmbedderInfo(1)
    var rc = _info_from_c(info, "omx_index_check_embedder", e)
    if rc != OMX_OK:
        return rc
    if not e.recorded:
        return _set_error(OMX_E_ARG, "omx_index_check_embedder: info names no model (model_id NULL or \"\")")
    try:
        _IdxP(unsafe_from_address=h)[].idx.check_embedder(e)
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FAILED)


@export
def omx_index_add(h: Int, d: Int, dataset: Int, episodes: Int, t: Int, n: Int, vectors: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_index_add(h, d, dataset, episodes, t, n, vectors)


def _omx_index_add(h: Int, d: Int, dataset: Int, episodes: Int, t: Int, n: Int, vectors: Int) -> Int32:
    """Appends n moments of dataset d (named `dataset`, NULL: the dataset's folder name): episodes[i] at t[i] seconds, vector i
    (dim float32, row-major; all copied)."""
    if h == 0 or d == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_add: NULL handle")
    var x = _IdxP(unsafe_from_address=h)
    if n < 0 or x[].idx.rows() + n >= _INDEX_ADD_MAX:
        return _set_error(OMX_E_ARG, "omx_index_add: n must be 0 .. 2^31 - 1 moments in all, not " + String(n))
    if n > 0 and (episodes == 0 or t == 0 or vectors == 0):
        return _set_error(OMX_E_ARG, "omx_index_add: episodes, t and vectors must not be NULL")
    var ds = _DsP(unsafe_from_address=d)
    var name = _c_text(dataset) if dataset != 0 else ds[].ds.repo
    var e = _I64(unsafe_from_address=episodes)
    var tt = _F64(unsafe_from_address=t)
    var eps = List[Int](capacity=n)
    var ts = List[Float64](capacity=n)
    for i in range(n):
        eps.append(Int(e[i]))
        ts.append(tt[i])
    _runtime()
    try:
        x[].idx.add(ds[].ds, name, eps, ts, UnsafePointer[Float32, ImmutAnyOrigin](unsafe_from_address=vectors))
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FAILED, "omx_index_add")


@export
def omx_index_add_device(h: Int, d: Int, dataset: Int, episodes: Int, t: Int, n: Int, vectors_device: Int,
                         device_id: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_index_add_device(h, d, dataset, episodes, t, n, vectors_device, device_id)


def _omx_index_add_device(h: Int, d: Int, dataset: Int, episodes: Int, t: Int, n: Int, vectors_device: Int,
                         device_id: Int) -> Int32:
    """F-245: appends n moments of dataset d whose vectors already sit on the GPU (`vectors_device` on `device_id` 0), keeping them
    on the GPU with no host round trip."""
    if h == 0 or d == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_add_device: NULL handle")
    var x = _IdxP(unsafe_from_address=h)
    if n < 0 or x[].idx.rows() + n >= _INDEX_ADD_MAX:
        return _set_error(OMX_E_ARG, "omx_index_add_device: n must be 0 .. 2^31 - 1 moments in all, not " + String(n))
    if n > 0 and (episodes == 0 or t == 0 or vectors_device == 0):
        return _set_error(OMX_E_ARG, "omx_index_add_device: episodes, t and vectors_device must not be NULL")
    if not gpu_available():
        return _set_error(OMX_E_NO_GPU, "omx_index_add_device: no GPU on this machine or build",
                          "pass host vectors to omx_index_add instead")
    if device_id != 0:
        return _set_error(OMX_E_ARG, "omx_index_add_device: device_id must be 0 (the engine's GPU context), got " + String(device_id))
    var ds = _DsP(unsafe_from_address=d)
    var name = _c_text(dataset) if dataset != 0 else ds[].ds.repo
    var eps = List[Int](capacity=n)
    var ts = List[Float64](capacity=n)
    if n > 0:
        var e = _I64(unsafe_from_address=episodes)
        var tt = _F64(unsafe_from_address=t)
        for i in range(n):
            eps.append(Int(e[i]))
            ts.append(tt[i])
    _runtime()
    try:
        x[].idx.add_device(ds[].ds, name, eps, ts, vectors_device, device_id)
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FAILED, "omx_index_add_device")


@export
def omx_index_table(h: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_index_table(h, out_handle)


def _omx_index_table(h: Int, out_handle: Int) -> Int32:
    """The moments table as a result (shared, no copy; it outlives the index)."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_index_table: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_table: NULL handle")
    _runtime()
    try:
        _new_result(_IdxP(unsafe_from_address=h)[].idx.materialize_table(), out_handle)
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FAILED, "omx_index_table")


@export
def omx_index_search(h: Int, query: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_index_search(h, query, out_handle)


def _omx_index_search(h: Int, query: Int, out_handle: Int) -> Int32:
    """The top k as a result: dataset, episode, task, robot, score, row (+ t for OMX_UNIT_MOMENT), best first."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_index_search: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_index_search: NULL handle")
    if query == 0:
        return _set_error(OMX_E_ARG, "omx_index_search: query is NULL")
    var w = _I64(unsafe_from_address=query)
    if Int(w[0]) < _QUERY_BYTES:
        return _set_error(OMX_E_ARG, "omx_index_search: query->size is " + String(w[0]) + "; set it to sizeof(omx_search_query) (" +
                          String(_QUERY_BYTES) + " or more)")
    var f = List[Int](length=14, fill=0)
    for i in range(14):
        f[i] = Int(_I64(unsafe_from_address=query + 8 * i)[])
    var x = _IdxP(unsafe_from_address=h)
    var q = SearchQuery()
    q.kind = f[1]
    q.k = f[10]
    q.unit = f[11]
    q.exclude_examples = f[12] != 0
    q.device = f[13]
    if q.kind == QUERY_VECTOR:
        var dim = f[3]
        if f[2] == 0 or dim < 1 or dim > 65536:
            return _set_error(OMX_E_ARG, "omx_index_search: a vector query needs vector and dim 1 .. 65536 (dim " + String(dim) + ")")
        var src = _F32(unsafe_from_address=f[2])
        q.vector = List[Float32](capacity=dim)
        for i in range(dim):
            q.vector.append(src[i])
    elif q.kind == QUERY_LIKE:
        var nl = f[4]
        if nl < 1 or nl > _LIKE_MAX or f[5] == 0 or f[6] == 0:
            return _set_error(OMX_E_ARG, "omx_index_search: a like query needs 1 .. " + String(_LIKE_MAX) + " examples (like_datasets, " +
                              "like_episodes), not " + String(nl))
        var names = _I64(unsafe_from_address=f[5])
        var eps = _I64(unsafe_from_address=f[6])
        for i in range(nl):
            if names[i] == 0:
                return _set_error(OMX_E_ARG, "omx_index_search: like_datasets[" + String(i) + "] is NULL")
            q.like_datasets.append(_c_text(Int(names[i])))
            q.like_episodes.append(Int(eps[i]))
    else:
        return _set_error(OMX_E_ARG, "omx_index_search: kind is OMX_QUERY_VECTOR (0) or OMX_QUERY_LIKE (1), not " + String(q.kind))
    if f[7] != 0:
        q.where = _c_text(f[7])
        q.has_where = True
    if f[8] != 0:
        var nb = f[9]
        var need = ceildiv(x[].idx.rows(), 8)
        if nb < need:
            return _set_error(OMX_E_ARG, "omx_index_search: the keep bitmap has " + String(nb) + " bytes, " + String(need) +
                              " needed for " + String(x[].idx.rows()) + " moments")
        var kb = _U8(unsafe_from_address=f[8])
        q.keep = List[UInt8](length=max(need, 1), fill=0)
        for i in range(need):
            q.keep[i] = kb[i]
        if need == 0:
            q.keep = List[UInt8]()
    _runtime()
    try:
        var r = x[].idx.search(q)
        _new_result(r, out_handle)
        return OMX_OK
    except err:
        return _fail(sql_failure(err), OMX_E_FAILED, "omx_index_search")


@export
def omx_dataset_attach_index(d: Int, h: Int, dataset: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_attach_index(d, h, dataset)


def _omx_dataset_attach_index(d: Int, h: Int, dataset: Int) -> Int32:
    """Registers the index's moments of this dataset (named `dataset` in the index; NULL: the dataset's folder name) as SQL table
    `moments` of d (a copy of those rows: the index may be freed after). h NULL detaches (drops the table)."""
    if d == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_attach_index: NULL dataset")
    var ds = _DsP(unsafe_from_address=d)
    if h == 0:
        ds[].moments = _ArrowTable().share()
        ds[].has_moments = False
        return OMX_OK
    var name = _c_text(dataset) if dataset != 0 else ds[].ds.repo
    _runtime()
    try:
        ds[].moments = _IdxP(unsafe_from_address=h)[].idx.rows_of(name)
        ds[].has_moments = True
        return OMX_OK
    except err:
        return _fail(err, OMX_E_FAILED, "omx_dataset_attach_index")
# ---- plugins (F-238) --------------------------------------------------------------------------------------------------
# The one registry for embedders, readers and decoders (robot/plugins.mojo; header section "plugins"). Thin: arguments checked,
# the registry's raised error mapped by its code (OMX_E_PLUGIN for a plugin that breaks the contract, OMX_E_IO for a missing
# library, OMX_E_ARG for a bad kind or index).

@export
def omx_plugin_register(p: Int) abi("C") -> Int32:
    if p == 0:
        return _set_error(OMX_E_ARG, "omx_plugin_register: the descriptor is NULL")
    try:
        plugin_register(p)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_PLUGIN, "omx_plugin_register")


@export
def omx_plugin_load(path: Int) abi("C") -> Int32:
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_plugin_load: path is NULL")
    try:
        plugin_load(_c_text(path))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_PLUGIN, "omx_plugin_load")


@export
def omx_plugin_count(kind: Int32) abi("C") -> Int:
    try:
        return plugin_count(kind)
    except e:
        return Int(_fail(e, OMX_E_PLUGIN, "omx_plugin_count"))


@export
def omx_plugin_at(kind: Int32, i: Int) abi("C") -> Int:
    if i < 0:
        _ = _set_error(OMX_E_ARG, "omx_plugin_at: index " + String(i) + " is negative")
        return 0
    try:
        return plugin_at(kind, i)
    except e:
        _ = _fail(e, OMX_E_PLUGIN, "omx_plugin_at")
        return 0


@export
def omx_plugin_find(kind: Int32, name: Int) abi("C") -> Int:
    if name == 0:
        _ = _set_error(OMX_E_ARG, "omx_plugin_find: name is NULL")
        return 0
    try:
        return plugin_find(kind, _c_text(name))
    except e:
        _ = _fail(e, OMX_E_PLUGIN, "omx_plugin_find")
        return 0


@export
def omx_plugin_info_json(p: Int) abi("C") -> Int:
    if p == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_plugin_info_json: the plugin is NULL")
        return 0
    try:
        return plugin_info_json(p)
    except e:
        _ = _fail(e, OMX_E_PLUGIN, "omx_plugin_info_json")
        return 0


@export
def omx_plugin_registry_json() abi("C") -> Int:
    try:
        return plugin_registry_json()
    except e:
        _ = _fail(e, OMX_E_PLUGIN, "omx_plugin_registry_json")
        return 0



# ---- decoders (F-240): its own block (robot/video/decoder.mojo does the work; this block checks and codes) -------------
# omx_dataset_set_decoder picks the decoder a dataset's frames calls use ("auto", "nvdec", or a decoder plugin's name);
# omx_video_open_with opens one file with a chosen decoder; omx_video_decoder names the decoder a video handle runs.

@export
def omx_dataset_set_decoder(h: Int, name: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_set_decoder(h, name)


def _omx_dataset_set_decoder(h: Int, name: Int) -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_set_decoder: NULL handle")
    if name == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_set_decoder: name is NULL")
    try:
        _DsP(unsafe_from_address=h)[].ds.set_decoder(_c_text(name))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_PLUGIN, "omx_dataset_set_decoder")


@export
def omx_video_open_with(path: Int, decoder: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_video_open_with(path, decoder, out_handle)


def _omx_video_open_with(path: Int, decoder: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_video_open_with: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_video_open_with: path is NULL")
    var choice = String("auto") if decoder == 0 else _c_text(decoder)
    var p = _c_text(path)
    if not _readable(p):
        return _set_error(OMX_E_IO, "omx_video_open_with: `" + p + "` cannot be opened for reading (missing, not a regular file, or no permission)")
    try:
        check_decoder_name(choice)
    except e:
        return _fail(e, OMX_E_PLUGIN, "omx_video_open_with")
    _runtime()
    try:
        var ctx = engine_context()                    # the GPU, or MAX's CPU context
        var mem = unsafe_alloc[FrameDecoder](1)
        try:
            mem.unsafe_write(FrameDecoder(p, ctx, choice))
        except e:
            mem.free()
            return _fail(e, OMX_E_FORMAT)             # robot code raises with its code (NO_GPU, UNSUPPORTED, PLUGIN, IO); the rest: the file
        _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED)


@export
def omx_video_decoder(h: Int) abi("C") -> Int:
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_video_decoder: NULL handle")
        return 0
    return _DecP(unsafe_from_address=h)[].c_name()
# ---- the embed pipeline (F-239): its own block (omxcore/robot/embed.mojo does the work; this block checks and codes) ----
#
# omx_dataset_embed: sample, decode, batch, call a registered embedder's table, check its rows, add them to an omx_index (a new one
# when *into is NULL). omx_embed_options and omx_embed_stats are read and written at the header's offsets (tests/c checks offsetof).

from omxcore.robot.embed import embed_into as _embed_into, EmbedOptions as _EmbedOptions, EmbedStats as _EmbedStats
from omxcore.robot.embed import embedder_info as _embedder_info
from omxcore.robot.plugins import plugin_entry as _plugin_entry, KIND_EMBEDDER as _KIND_EMBEDDER
from omxcore.robot.index import DEVICE_AUTO as _DEVICE_AUTO, DEVICE_CPU as _DEVICE_CPU, DEVICE_GPU as _DEVICE_GPU
from _handles import _box

comptime _EMBED_OPTIONS_BYTES = 72      # sizeof(omx_embed_options) in ABI 2: size, fps, camera, episodes, n_episodes, per_task, batch, device, dataset
comptime _EMBED_STATS_BYTES = 56        # sizeof(omx_embed_stats): frames, episodes, batches, decode_s, embed_s, wall_s, on_device
comptime _EMBED_EPISODES_MAX = 1 << 24


def _embed_options(opts: Int, mut o: _EmbedOptions) -> Int32:
    """The caller's omx_embed_options (NULL: the defaults) into `o`."""
    if opts == 0:
        return OMX_OK
    var size = Int(_I64(unsafe_from_address=opts)[])
    if size < _EMBED_OPTIONS_BYTES:
        return _set_error(OMX_E_ARG, "omx_dataset_embed: opts->size is " + String(size) + ", not sizeof(omx_embed_options) (" +
                          String(_EMBED_OPTIONS_BYTES) + ")", "set opts.size = sizeof(omx_embed_options)")
    var fps = _F64(unsafe_from_address=opts + 8)[]
    o.fps = 1.0 if fps == 0.0 else fps
    var cam = Int(_I64(unsafe_from_address=opts + 16)[])
    if cam != 0:
        o.camera = _c_text(cam)
    var eps = Int(_I64(unsafe_from_address=opts + 24)[])
    var n = Int(_I64(unsafe_from_address=opts + 32)[])
    if eps != 0 or n != 0:
        if eps == 0 or n < 1 or n > _EMBED_EPISODES_MAX:
            return _set_error(OMX_E_ARG, "omx_dataset_embed: episodes needs 1 .. 16,777,216 entries and a non-NULL array (n_episodes " +
                              String(n) + ")", "pass episodes NULL and n_episodes 0 for every episode")
        var e_in = _I64(unsafe_from_address=eps)
        for i in range(n):
            o.episodes.append(Int(e_in[i]))
        o.has_episodes = True
    o.per_task = Int(_I64(unsafe_from_address=opts + 40)[])
    var batch = Int(_I64(unsafe_from_address=opts + 48)[])
    if batch != 0:
        o.batch = batch
    var dev = Int(_I64(unsafe_from_address=opts + 56)[])  # OMX_EMBED_DEVICE_AUTO 0 (a zeroed struct), _CPU 1, _GPU 2 (D-W239b-2)
    if dev < 0 or dev > 2:
        return _set_error(OMX_E_ARG, "omx_dataset_embed: opts->device is " + String(dev) + ": OMX_EMBED_DEVICE_AUTO (0), _CPU (1, host " +
                          "frames) or _GPU (2, device frames)", "0 (AUTO) picks for the plugin; the OMX_DEVICE_* values are the vector search's")
    o.device = _DEVICE_AUTO if dev == 0 else (_DEVICE_CPU if dev == 1 else _DEVICE_GPU)
    var name = Int(_I64(unsafe_from_address=opts + 64)[])
    if name != 0:
        o.name = _c_text(name)
    return OMX_OK


def _write_stats(stats: Int, s: _EmbedStats):
    if stats == 0:
        return
    _I64(unsafe_from_address=stats)[] = Int64(s.frames)
    _I64(unsafe_from_address=stats + 8)[] = Int64(s.episodes)
    _I64(unsafe_from_address=stats + 16)[] = Int64(s.batches)
    _F64(unsafe_from_address=stats + 24)[] = s.decode_s
    _F64(unsafe_from_address=stats + 32)[] = s.embed_s
    _F64(unsafe_from_address=stats + 40)[] = s.wall_s
    _I64(unsafe_from_address=stats + 48)[] = Int64(1 if s.on_device else 0)


@export
def omx_dataset_embed(h: Int, embedder: Int, opts: Int, into: Int, stats: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_dataset_embed(h, embedder, opts, into, stats)


def _omx_dataset_embed(h: Int, embedder: Int, opts: Int, into: Int, stats: Int) -> Int32:
    """Embeds d's moments with the registered embedder `embedder` into *into (a new index recording it when *into is NULL; the
    same model otherwise, OMX_E_MISMATCH when not). Nothing is added, and *into stays as it was, on an error."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_embed: NULL dataset")
    if embedder == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_embed: the embedder is NULL", "take one from omx_plugin_find(OMX_PLUGIN_EMBEDDER, name)")
    if into == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_embed: into is NULL (pass the address of an omx_index *, NULL inside for a new index)")
    if stats != 0:
        for i in range(_EMBED_STATS_BYTES // 8):
            _I64(unsafe_from_address=stats + 8 * i)[] = 0
    var o = _EmbedOptions()
    var rc = _embed_options(opts, o)
    if rc != OMX_OK:
        return rc
    var d = _DsP(unsafe_from_address=h)
    var have = Int(_I64(unsafe_from_address=into)[])
    var info = EmbedderInfo(1)
    try:
        info = _embedder_info(_plugin_entry(embedder, _KIND_EMBEDDER))
    except e:
        return _fail(e, OMX_E_PLUGIN, "omx_dataset_embed")
    _runtime()                                            # no NVDEC check here: the decode path's decoder choice (NVDEC, or a CPU plugin) reports
    var fresh = 0
    try:
        if have == 0:
            fresh = _box(_Index(MomentIndex(info)))
        var x = _IdxP(unsafe_from_address=have if have != 0 else fresh)
        ref ctx = d[].device()[]
        if o.budget < 0 and on_gpu(ctx):                  # MAX's CPU context: embed's own memory_budget (the host's)
            o.budget = _ctx_budget(ctx)
        var before = x[].idx.info.json() if x[].idx.info.recorded else String()
        var s = _embed_into(d[].ds, embedder, o, ctx, x[].idx)
        if x[].idx.info.json() != before:                 # an empty index took the plugin's record: its C copies are made again when
            for i in range(len(x[].strings)):             # asked (the old ones are left alone, never freed: a caller may still hold one)
                x[].strings[i] = 0
        _write_stats(stats, s)
        if fresh != 0:
            _I64(unsafe_from_address=into)[] = Int64(fresh)
        return OMX_OK
    except e:
        if fresh != 0:
            _free_box[_Index](fresh)
        return _fail(e, OMX_E_FAILED, "omx_dataset_embed")



# ---- dataset readers (F-241): its own block (robot/readers/ does the work; this block checks and codes) -----------------
#
# omx_dataset_open_with   a dataset read by a named reader ("auto", "lerobot", a registered reader plugin), the same handle
# omx_dataset_reader      the reader that filled it; omx_dataset_info_json its info JSON (LeRobot: meta/info.json)
# omx_result_from_arrow_stream   any Arrow C stream into a result (the reader plugins' import path, arrowc.import_stream)
# and the frames calls of a dataset whose reader decodes its own pixels (OMX_CAP_OWN_FRAMES), reached from _dataset_frames and
# omx_dataset_frame_size above.

from omxcore.arrowc import import_stream as _arrow_import, release_stream as _arrow_release_stream, IMPORT_UNSUPPORTED as _IMPORT_UNSUPPORTED, IMPORT_PRODUCER as _IMPORT_PRODUCER
from omxcore.robot.dataset import own_frames_at


def _dataset_open_impl(who: String, path: Int, reader: Int, options_json: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, who + ": out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, who + ": path is NULL")
    var p = _c_text(path)
    var r = String("auto") if reader == 0 else _c_text(reader)
    var opts = String() if options_json == 0 else _c_text(options_json)
    if not isdir(p) and not isfile(p):
        return _set_error(OMX_E_IO, who + ": `" + p + "` is not a folder or a file this process can read")
    _runtime()
    try:
        var ds = open_dataset(p, r, opts)
        _put_box(_Dataset(ds^), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT)


@export
def omx_dataset_open_with(path: Int, reader: Int, out_handle: Int) abi("C") -> Int32:
    """The dataset at `path` (a folder, or a file a reader plugin opens) read by `reader` (NULL or "auto": the reader that claims
    it; "lerobot"; "mcap"; a registered reader plugin's name: OMX_E_PLUGIN for none)."""
    return _dataset_open_impl("omx_dataset_open_with", path, reader, 0, out_handle)


@export
def omx_dataset_open_options(path: Int, reader: Int, options_json: Int, out_handle: Int) abi("C") -> Int32:
    """F-250: as `omx_dataset_open_with`, forwarding `options_json` (NULL or "" for defaults) to the reader."""
    return _dataset_open_impl("omx_dataset_open_options", path, reader, options_json, out_handle)


@export
def omx_mcap_topic_table(path: Int, topic: Int, has_start: Int32, start_ns: Int64, has_end: Int32, end_ns: Int64,
                         out_chunks_total: Int, out_chunks_read: Int, out_handle: Int) abi("C") -> Int32:
    """F-250: read one ROS 2 topic `topic` from `.mcap` bag `path` into `*out_handle` with chunk + `MessageIndex` time pruning."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_mcap_topic_table: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if out_chunks_total != 0:
        _I64(unsafe_from_address=out_chunks_total)[] = 0
    if out_chunks_read != 0:
        _I64(unsafe_from_address=out_chunks_read)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_mcap_topic_table: path is NULL")
    if topic == 0:
        return _set_error(OMX_E_ARG, "omx_mcap_topic_table: topic is NULL")
    var p = _c_text(path)
    var t = _c_text(topic)
    _runtime()
    try:
        var res = read_mcap_topic(p, t, has_start != 0, start_ns, has_end != 0, end_ns)
        if out_chunks_total != 0:
            _I64(unsafe_from_address=out_chunks_total)[] = Int64(res[1])
        if out_chunks_read != 0:
            _I64(unsafe_from_address=out_chunks_read)[] = Int64(res[2])
        _new_result(res[0].copy(), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FORMAT)


@export
def omx_dataset_reader(h: Int) abi("C") -> Int:
    """The reader that filled the dataset ("lerobot", or the plugin's name); owned by the handle."""
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_dataset_reader: NULL handle")
        return 0
    var d = _DsP(unsafe_from_address=h)
    return d[].c_string(1 + len(d[].ds.cameras), d[].ds.reader)


@export
def omx_dataset_info_json(h: Int) abi("C") -> Int:
    """The reader's info JSON (LeRobot: meta/info.json's text as read at open); owned by the handle."""
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_dataset_info_json: NULL handle")
        return 0
    var d = _DsP(unsafe_from_address=h)
    return d[].c_string(2 + len(d[].ds.cameras), d[].ds.info_json)


@export
def omx_result_from_arrow_stream(stream: Int, out_handle: Int) abi("C") -> Int32:
    """An Arrow C stream read into a new result (its values copied); the stream is released, on success and on a refusal."""
    if out_handle == 0:
        _arrow_release_stream(stream)                 # the call takes the stream, also when refused
        return _set_error(OMX_E_ARG, "omx_result_from_arrow_stream: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if stream == 0:
        return _set_error(OMX_E_ARG, "omx_result_from_arrow_stream: stream is NULL")
    _runtime()
    var why = 0
    try:
        var t = _arrow_import(stream, why)
        _new_result(t^.share(), out_handle)
        return OMX_OK
    except e:
        var code = OMX_E_FORMAT
        if why == _IMPORT_UNSUPPORTED:
            code = OMX_E_UNSUPPORTED
        elif why == _IMPORT_PRODUCER:
            code = OMX_E_PLUGIN
        elif why == 0:
            code = OMX_E_FAILED
        return _set_error(code, "omx_result_from_arrow_stream: " + String(e))


def _own_frame_size(d: _DsP, cam: String, episode: Int, out2: Int) -> Int32:
    try:
        var hw = d[].ds.own_frame_size(cam, episode)
        var o = _I64(unsafe_from_address=out2)
        o[0] = Int64(hw[0])
        o[1] = Int64(hw[1])
        return OMX_OK
    except e:
        return _fail(e, OMX_E_ARG, "omx_dataset_frame_size")


def _own_dataset_frames(d: _DsP, cam: String, episodes: Int, times: Int, n: Int, dst: Int, dst_bytes: Int, out_handle: Int,
                        what: String) -> Int32:
    """The frames calls for an OWN_FRAMES reader's dataset: the plugin's decode into the caller's buffer (host), or onto the GPU."""
    var eps = List[Int](capacity=n)
    var ts = List[Float64](capacity=n)
    var e_in = _I64(unsafe_from_address=episodes)
    var t_in = _F64(unsafe_from_address=times)
    var hw = (0, 0)
    try:
        _ = d[].ds.camera_index(cam)
        for i in range(n):
            var t = t_in[i]
            if t != t:
                return _set_error(OMX_E_ARG, what + ": time " + String(i) + " is NaN")
            eps.append(Int(e_in[i]))
            ts.append(t)
            _ = d[].ds.episode_row(Int(e_in[i]))
        hw = d[].ds.own_size_of(eps, cam)
    except e:
        return _fail(e, OMX_E_ARG, what)
    var need = n * 3 * hw[0] * hw[1]
    if out_handle == 0:
        if dst_bytes < need:
            return _set_error(OMX_E_ARG, what + ": the buffer has " + String(dst_bytes) + " bytes, " + String(need) + " needed (" + String(n) +
                              " x 3 x " + String(hw[0]) + " x " + String(hw[1]) + ")")
        try:
            d[].ds.own_decode(eps, ts, cam, hw, dst, dst_bytes)
            return OMX_OK
        except e:
            return _fail(e, OMX_E_PLUGIN, what)
    _runtime()
    try:
        ref ctx = d[].device()[]
        if not on_gpu(ctx):
            return _set_error(OMX_E_NO_GPU, what + ": frames in device memory need a GPU; this process has none", "use omx_dataset_frames (host memory)")
        var budget = _ctx_budget(ctx)
        if need > budget:
            var fit = budget // (3 * hw[0] * hw[1])
            return _set_failure(OMX_E_BUDGET, what + ": " + String(n) + " frames of 3 x " + String(hw[0]) + " x " + String(hw[1]) + " need " +
                                human_bytes(need) + " of device memory, " + human_bytes(budget) + " can be used on this GPU now; ask for fewer frames a call",
                                budget_hint(fit), need, budget, fit)
        var buf = own_frames_at(d[].ds, eps, ts, cam, ctx, budget)
        ctx.synchronize()
        var mem = unsafe_alloc[_Frames](1)
        mem.unsafe_write(_Frames(buf^, n, hw[0], hw[1]))
        _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_PLUGIN, what)
# ---- the per-plugin call guard (F-239b, D-W238-12): its own block (robot/plugins.mojo does the work) -------------------
# omx_plugin_call_begin / omx_plugin_call_end hand a caller outside the engine (Python's NativePlugin.lock()) the guard the
# engine holds around its own calls into a plugin without OMX_CAP_THREAD_SAFE, so the two never overlap inside one plugin.

from omxcore.robot.plugins import (plugin_call_begin as _plugin_call_begin, plugin_call_end as _plugin_call_end,
                                   plugin_call_token_known as _plugin_call_token_known)


@export
def omx_plugin_call_begin(p: Int, out_token: Int) abi("C") -> Int32:
    """Waits for, then holds, the registered plugin's call guard; *token gets what omx_plugin_call_end releases (NULL when the plugin
    is OMX_CAP_THREAD_SAFE: nothing is held)."""
    if out_token == 0:
        return _set_error(OMX_E_ARG, "omx_plugin_call_begin: token is NULL")
    _I64(unsafe_from_address=out_token)[] = 0
    if p == 0:
        return _set_error(OMX_E_HANDLE, "omx_plugin_call_begin: the plugin is NULL")
    try:
        _I64(unsafe_from_address=out_token)[] = Int64(_plugin_call_begin(p))
        return OMX_OK
    except e:
        return _fail(e, OMX_E_ARG)                         # "plugin_call_begin: that address is no registered plugin"


@export
def omx_plugin_call_end(token: Int) abi("C") -> Int32:
    """Releases what omx_plugin_call_begin took (NULL: nothing to release). OMX_E_ARG for a token it never handed out."""
    var known = False
    try:
        known = _plugin_call_token_known(token)
    except e:
        return _fail(e, OMX_E_ARG, "omx_plugin_call_end")
    if not known:
        return _set_error(OMX_E_ARG, "omx_plugin_call_end: that token is no plugin's call guard (pass the one omx_plugin_call_begin wrote)")
    _plugin_call_end(token)
    return OMX_OK


# ---- streaming training DataLoader (F-251): its own block (omxcore/robot/loader.mojo does the work) ----------------------

from omxcore.robot.loader import (Loader as _MojoLoader, LoaderOptions as _LoaderOptions, LoaderBatch as _LoaderBatch,
                                  DEFAULT_LOADER_BATCH as _DEFAULT_LOADER_BATCH, DEFAULT_LOADER_PREFETCH as _DEFAULT_LOADER_PREFETCH,
                                  MAX_LOADER_DELTAS as _MAX_LOADER_DELTAS)

comptime _LOADER_OPTIONS_BYTES = 368    # sizeof(omx_loader_options): 46 x 8-byte slots
comptime _LOADER_CAMS_MAX = 4096
comptime _LOADER_EPS_MAX = 1 << 24


struct _Loader(Movable):
    var loader: _MojoLoader

    def __init__(out self, var loader: _MojoLoader):
        self.loader = loader^


struct _Batch(Movable):
    var batch: _LoaderBatch
    var names: List[Int]

    def __init__(out self, var batch: _LoaderBatch):
        var n = len(batch.tensors)
        self.batch = batch^
        self.names = List[Int](length=n, fill=0)

    def name_ptr(mut self, i: Int) -> Int:
        if self.names[i] != 0:
            return self.names[i]
        var p = _c_string(self.batch.tensors[i].name)
        if _owned(p):
            self.names[i] = p
        return p

    def __del__(deinit self):
        for p in self.names:
            if _owned(p):
                external_call["free", NoneType](p)


comptime _LoaderP = UnsafePointer[_Loader, MutAnyOrigin]
comptime _BatchHandleP = UnsafePointer[_Batch, MutAnyOrigin]
comptime _RawLoaderBatchP = UnsafePointer[_LoaderBatch, MutAnyOrigin]


@always_inline
def _c_finite64(x: Float64) -> Bool:
    return x == x and x - x == 0.0


def _read_c_deltas(arr_addr: Int, n: Int, label: String, mut out: List[Float64]) -> Int32:
    if arr_addr == 0 and n == 0:
        return OMX_OK
    if arr_addr == 0 or n < 1 or n > _MAX_LOADER_DELTAS:
        return _set_error(OMX_E_ARG, "omx_loader_create: " + label + " needs 1 .. " + String(_MAX_LOADER_DELTAS) +
                          " entries and a non-NULL array (got n = " + String(n) + ")")
    var p = _F64(unsafe_from_address=arr_addr)
    for i in range(n):
        out.append(p[i])
    return OMX_OK


def _loader_options(opts: Int, mut o: _LoaderOptions) -> Int32:
    if opts == 0:
        return OMX_OK
    var size = Int(_I64(unsafe_from_address=opts)[])
    if size < _LOADER_OPTIONS_BYTES:
        return _set_error(OMX_E_ARG, "omx_loader_create: opts->size is " + String(size) +
                          ", not sizeof(omx_loader_options) (" + String(_LOADER_OPTIONS_BYTES) + ")",
                          "set opts.size = sizeof(omx_loader_options)")

    var bs = Int(_I64(unsafe_from_address=opts + 8)[])
    o.batch_size = _DEFAULT_LOADER_BATCH if bs == 0 else bs

    var has_cams = Int(_I64(unsafe_from_address=opts + 16)[])
    var cams_ptr = Int(_I64(unsafe_from_address=opts + 24)[])
    var n_cams = Int(_I64(unsafe_from_address=opts + 32)[])
    if has_cams != 0:
        if n_cams < 0 or n_cams > _LOADER_CAMS_MAX or (n_cams > 0 and cams_ptr == 0):
            return _set_error(OMX_E_ARG, "omx_loader_create: invalid cameras array (n_cameras = " + String(n_cams) + ")")
        o.has_cameras = True
        for i in range(n_cams):
            var cp = Int(_I64(unsafe_from_address=cams_ptr + 8 * i)[])
            if cp == 0:
                return _set_error(OMX_E_ARG, "omx_loader_create: cameras[" + String(i) + "] is NULL")
            o.cameras.append(_c_text(cp))
    elif cams_ptr != 0 or n_cams != 0:
        return _set_error(OMX_E_ARG, "omx_loader_create: set opts->has_cameras = 1 when passing cameras / n_cameras")

    var cd_ptrs = Int(_I64(unsafe_from_address=opts + 40)[])
    var cd_lens = Int(_I64(unsafe_from_address=opts + 48)[])
    var n_cd = Int(_I64(unsafe_from_address=opts + 56)[])
    if cd_ptrs != 0 or cd_lens != 0 or n_cd != 0:
        if n_cd < 1 or n_cd > _LOADER_CAMS_MAX or cd_ptrs == 0 or cd_lens == 0:
            return _set_error(OMX_E_ARG, "omx_loader_create: invalid cam_deltas / cam_n_deltas (n_cam_deltas = " + String(n_cd) + ")")
        for i in range(n_cd):
            var sub_ptr = Int(_I64(unsafe_from_address=cd_ptrs + 8 * i)[])
            var sub_n = Int(_I64(unsafe_from_address=cd_lens + 8 * i)[])
            var sub_list = List[Float64]()
            var rc = _read_c_deltas(sub_ptr, sub_n, "cam_deltas[" + String(i) + "]", sub_list)
            if rc != OMX_OK:
                return rc
            o.cam_deltas.append(sub_list^)

    var dis_st = Int(_I64(unsafe_from_address=opts + 64)[])
    o.has_state = (dis_st == 0)
    var st_col = Int(_I64(unsafe_from_address=opts + 72)[])
    if st_col != 0:
        o.state_col = _c_text(st_col)
    var st_d = Int(_I64(unsafe_from_address=opts + 80)[])
    var n_st_d = Int(_I64(unsafe_from_address=opts + 88)[])
    var rc_st = _read_c_deltas(st_d, n_st_d, "state_deltas", o.state_deltas)
    if rc_st != OMX_OK:
        return rc_st

    var dis_ac = Int(_I64(unsafe_from_address=opts + 96)[])
    o.has_action = (dis_ac == 0)
    var ac_col = Int(_I64(unsafe_from_address=opts + 104)[])
    if ac_col != 0:
        o.action_col = _c_text(ac_col)
    var ac_d = Int(_I64(unsafe_from_address=opts + 112)[])
    var n_ac_d = Int(_I64(unsafe_from_address=opts + 120)[])
    var rc_ac = _read_c_deltas(ac_d, n_ac_d, "action_deltas", o.action_deltas)
    if rc_ac != OMX_OK:
        return rc_ac

    var has_crop = Int(_I64(unsafe_from_address=opts + 128)[])
    if has_crop != 0:
        o.has_crop = True
        o.crop_y = Int(_I64(unsafe_from_address=opts + 136)[])
        o.crop_x = Int(_I64(unsafe_from_address=opts + 144)[])
        o.crop_h = Int(_I64(unsafe_from_address=opts + 152)[])
        o.crop_w = Int(_I64(unsafe_from_address=opts + 160)[])

    o.resize_h = Int(_I64(unsafe_from_address=opts + 168)[])
    o.resize_w = Int(_I64(unsafe_from_address=opts + 176)[])
    o.dtype = Int(_I64(unsafe_from_address=opts + 184)[])

    var has_norm = Int(_I64(unsafe_from_address=opts + 192)[])
    if has_norm != 0:
        var m0 = _F64(unsafe_from_address=opts + 200)[]
        var m1 = _F64(unsafe_from_address=opts + 208)[]
        var m2 = _F64(unsafe_from_address=opts + 216)[]
        var s0 = _F64(unsafe_from_address=opts + 224)[]
        var s1 = _F64(unsafe_from_address=opts + 232)[]
        var s2 = _F64(unsafe_from_address=opts + 240)[]
        if not (_c_finite64(m0) and _c_finite64(m1) and _c_finite64(m2)
                and _c_finite64(s0) and _c_finite64(s1) and _c_finite64(s2)):
            return _set_error(OMX_E_ARG, "omx_loader_create: mean and std values must be finite")
        o.mean0 = Float32(m0)
        o.mean1 = Float32(m1)
        o.mean2 = Float32(m2)
        o.std0 = Float32(s0)
        o.std1 = Float32(s1)
        o.std2 = Float32(s2)

    var eps_ptr = Int(_I64(unsafe_from_address=opts + 248)[])
    var n_eps = Int(_I64(unsafe_from_address=opts + 256)[])
    if eps_ptr != 0 or n_eps != 0:
        if eps_ptr == 0 or n_eps < 1 or n_eps > _LOADER_EPS_MAX:
            return _set_error(OMX_E_ARG, "omx_loader_create: episodes needs 1 .. " + String(_LOADER_EPS_MAX) +
                              " entries and a non-NULL array (n_episodes = " + String(n_eps) + ")",
                              "pass episodes NULL and n_episodes 0 for every episode")
        var e_in = _I64(unsafe_from_address=eps_ptr)
        for i in range(n_eps):
            o.episodes.append(Int(e_in[i]))
        o.has_episodes = True

    var wh = Int(_I64(unsafe_from_address=opts + 264)[])
    if wh != 0:
        o.where_sql = _c_text(wh)

    o.shuffle = Int(_I64(unsafe_from_address=opts + 272)[]) != 0
    o.seed = UnsafePointer[UInt64, MutAnyOrigin](unsafe_from_address=opts + 280)[]
    o.drop_last = Int(_I64(unsafe_from_address=opts + 288)[]) != 0

    var raw_pf = Int(_I64(unsafe_from_address=opts + 296)[])
    if raw_pf == 0:
        o.prefetch = _DEFAULT_LOADER_PREFETCH
    elif raw_pf < 0:
        o.prefetch = 0
    else:
        o.prefetch = raw_pf

    var dev = Int(_I64(unsafe_from_address=opts + 304)[])
    if dev < 0 or dev > 2:
        return _set_error(OMX_E_ARG, "omx_loader_create: opts->device is " + String(dev) +
                          ": OMX_LOADER_DEVICE_AUTO (0), _CPU (1), or _GPU (2)")
    o.device = _DEVICE_AUTO if dev == 0 else (_DEVICE_CPU if dev == 1 else _DEVICE_GPU)

    var has_bud = Int(_I64(unsafe_from_address=opts + 312)[])
    if has_bud != 0:
        var bud = Int(_I64(unsafe_from_address=opts + 320)[])
        if bud < 0:
            return _set_error(OMX_E_ARG, "omx_loader_create: opts->gpu_budget must be >= 0 when has_gpu_budget != 0")
        o.budget = bud

    var has_tol = Int(_I64(unsafe_from_address=opts + 328)[])
    if has_tol != 0:
        o.has_tol = True
        o.tol_s = _F64(unsafe_from_address=opts + 336)[]

    var has_dir = Int(_I64(unsafe_from_address=opts + 344)[])
    if has_dir != 0:
        o.direction = Int(_I64(unsafe_from_address=opts + 352)[])

    var dec = Int(_I64(unsafe_from_address=opts + 360)[])
    if dec != 0:
        o.decoder = _c_text(dec)

    return OMX_OK


@export
def omx_loader_create(h: Int, opts: Int, out_handle: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_loader_create(h, opts, out_handle)


def _omx_loader_create(h: Int, opts: Int, out_handle: Int) -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_loader_create: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_loader_create: NULL dataset")
    var o = _LoaderOptions()
    var rc = _loader_options(opts, o)
    if rc != OMX_OK:
        return rc
    var d = _DsP(unsafe_from_address=h)
    _runtime()
    try:
        var mom = Optional[SharedTable](d[].moments) if d[].has_moments else Optional[SharedTable](None)
        var ldr = _MojoLoader(d[].ds, o, mom)
        _put_box(_Loader(ldr^), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_loader_create")


@export
def omx_loader_free(l: Int) abi("C"):
    if l == 0:
        return
    _LoaderP(unsafe_from_address=l)[].loader.stop()        # its thread first: it may be waiting for the turn on the GPU
    with gpu_turn():
        _free_box[_Loader](l)


@export
def omx_loader_anchor_count(l: Int) abi("C") -> Int:
    if l == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_loader_anchor_count: NULL handle")
        return -1
    return _LoaderP(unsafe_from_address=l)[].loader.anchor_count()


@export
def omx_loader_batch_count(l: Int) abi("C") -> Int:
    if l == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_loader_batch_count: NULL handle")
        return -1
    return _LoaderP(unsafe_from_address=l)[].loader.batch_count()


@export
def omx_loader_on_gpu(l: Int) abi("C") -> Int32:
    if l == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_loader_on_gpu: NULL handle")
        return -1
    return 1 if _LoaderP(unsafe_from_address=l)[].loader.on_gpu() else 0


@export
def omx_loader_epoch(l: Int) abi("C") -> Int:
    if l == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_loader_epoch: NULL handle")
        return -1
    return _LoaderP(unsafe_from_address=l)[].loader.epoch()


@export
def omx_loader_set_epoch(l: Int, epoch: Int) abi("C") -> Int32:
    if l == 0:
        return _set_error(OMX_E_HANDLE, "omx_loader_set_epoch: NULL handle")
    if epoch < 0:
        return _set_error(OMX_E_ARG, "omx_loader_set_epoch: epoch must be >= 0, not " + String(epoch))
    _LoaderP(unsafe_from_address=l)[].loader.set_epoch(epoch)
    return OMX_OK


@export
def omx_loader_reset(l: Int) abi("C") -> Int32:
    if l == 0:
        return _set_error(OMX_E_HANDLE, "omx_loader_reset: NULL handle")
    _LoaderP(unsafe_from_address=l)[].loader.reset()
    return OMX_OK


@export
def omx_loader_next(l: Int, out_handle: Int) abi("C") -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_loader_next: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if l == 0:
        return _set_error(OMX_E_HANDLE, "omx_loader_next: NULL handle")
    var lp = _LoaderP(unsafe_from_address=l)
    try:
        var raw_ptr = lp[].loader.next_ptr()
        if raw_ptr == 0:
            return OMX_OK
        var bp = _RawLoaderBatchP(unsafe_from_address=raw_ptr)
        var b = bp.take_pointee()
        bp.free()
        _put_box(_Batch(b^), out_handle)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_loader_next")


@export
def omx_batch_free(b: Int) abi("C"):
    with gpu_turn():
        _omx_batch_free(b)


def _omx_batch_free(b: Int):
    if b == 0:
        return
    _free_box[_Batch](b)


@export
def omx_batch_size(b: Int) abi("C") -> Int:
    if b == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_batch_size: NULL handle")
        return -1
    return _BatchHandleP(unsafe_from_address=b)[].batch.batch_size


@export
def omx_batch_on_gpu(b: Int) abi("C") -> Int32:
    if b == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_batch_on_gpu: NULL handle")
        return -1
    return 1 if _BatchHandleP(unsafe_from_address=b)[].batch.gpu else 0


@export
def omx_batch_device_id(b: Int) abi("C") -> Int:
    if b == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_batch_device_id: NULL handle")
        return -1
    return _BatchHandleP(unsafe_from_address=b)[].batch.device_id


@export
def omx_batch_tensor_count(b: Int) abi("C") -> Int:
    if b == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_batch_tensor_count: NULL handle")
        return -1
    return len(_BatchHandleP(unsafe_from_address=b)[].batch.tensors)


def _check_batch_tensor(b: Int, i: Int, what: String) -> Int32:
    if b == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    var n = len(_BatchHandleP(unsafe_from_address=b)[].batch.tensors)
    if i < 0 or i >= n:
        return _set_error(OMX_E_ARG, what + ": tensor index " + String(i) + " out of range 0 .. " + String(n - 1))
    return OMX_OK


@export
def omx_batch_tensor_name(b: Int, i: Int) abi("C") -> Int:
    if _check_batch_tensor(b, i, "omx_batch_tensor_name") != OMX_OK:
        return 0
    return _BatchHandleP(unsafe_from_address=b)[].name_ptr(i)


@export
def omx_batch_find_tensor(b: Int, name: Int) abi("C") -> Int:
    if b == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_batch_find_tensor: NULL handle")
        return -1
    if name == 0:
        _ = _set_error(OMX_E_ARG, "omx_batch_find_tensor: name is NULL")
        return -1
    return _BatchHandleP(unsafe_from_address=b)[].batch.index_of(_c_text(name))


@export
def omx_batch_tensor_ptr(b: Int, i: Int) abi("C") -> Int:
    if _check_batch_tensor(b, i, "omx_batch_tensor_ptr") != OMX_OK:
        return 0
    return _BatchHandleP(unsafe_from_address=b)[].batch.tensors[i].ptr()


@export
def omx_batch_tensor_dtype(b: Int, i: Int) abi("C") -> Int:
    if _check_batch_tensor(b, i, "omx_batch_tensor_dtype") != OMX_OK:
        return -1
    return _BatchHandleP(unsafe_from_address=b)[].batch.tensors[i].dtype


@export
def omx_batch_tensor_bytes(b: Int, i: Int) abi("C") -> Int:
    if _check_batch_tensor(b, i, "omx_batch_tensor_bytes") != OMX_OK:
        return -1
    return _BatchHandleP(unsafe_from_address=b)[].batch.tensors[i].byte_len


@export
def omx_batch_tensor_ndim(b: Int, i: Int) abi("C") -> Int:
    if _check_batch_tensor(b, i, "omx_batch_tensor_ndim") != OMX_OK:
        return -1
    return len(_BatchHandleP(unsafe_from_address=b)[].batch.tensors[i].shape)


@export
def omx_batch_tensor_shape(b: Int, i: Int, out_dims: Int, max_dims: Int) abi("C") -> Int32:
    var rc = _check_batch_tensor(b, i, "omx_batch_tensor_shape")
    if rc != OMX_OK:
        return rc
    ref sh = _BatchHandleP(unsafe_from_address=b)[].batch.tensors[i].shape
    var nd = len(sh)
    if out_dims == 0 or max_dims < nd:
        return _set_error(OMX_E_ARG, "omx_batch_tensor_shape: out_dims needs at least " + String(nd) +
                          " int64 slots (got max_dims = " + String(max_dims) + ")")
    var o = _I64(unsafe_from_address=out_dims)
    for k in range(nd):
        o[k] = Int64(sh[k])
    return OMX_OK


@export
def omx_batch_tensor_copy_to_host(b: Int, i: Int, dst: Int, dst_bytes: Int) abi("C") -> Int32:
    with gpu_turn():
        return _omx_batch_tensor_copy_to_host(b, i, dst, dst_bytes)


def _omx_batch_tensor_copy_to_host(b: Int, i: Int, dst: Int, dst_bytes: Int) -> Int32:
    var rc = _check_batch_tensor(b, i, "omx_batch_tensor_copy_to_host")
    if rc != OMX_OK:
        return rc
    ref bp = _BatchHandleP(unsafe_from_address=b)[].batch
    ref t = bp.tensors[i]
    var need = t.byte_len
    if dst_bytes < need or (need > 0 and dst == 0):
        return _set_error(OMX_E_ARG, "omx_batch_tensor_copy_to_host: dst has " + String(dst_bytes) +
                          " bytes, " + String(need) + " needed")
    if need == 0:
        return OMX_OK
    try:
        if bp.gpu:
            var ctx = DeviceContext()
            ctx.enqueue_copy(dst_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=dst),
                             src_buf=t.buf.create_sub_buffer[DType.uint8](0, need))
            ctx.synchronize()
        else:
            _ = external_call["memcpy", Int](dst, t.ptr(), need)
        return OMX_OK
    except e:
        return _fail(e, OMX_E_FAILED, "omx_batch_tensor_copy_to_host")

