"""F-230: the robot-data primitives as a stable C interface (`libomxcore_robot.so`, header `include/omxcore_robot.h`).

The engine stands alone: a C, C++, Rust, Go or Python program (omxplorer is one) links this library and calls plain C
functions over opaque handles. No Python is linked. The header is the contract; this file only boxes the engine's own
types behind handles and turns every raised error into a status code plus a message:

    omx_vec    a `VectorIndex` (vector.mojo) and the embedder metadata recorded with it (model id, normalisation)
    omx_video  a `VideoDecoder` (robot/video/nvdec.mojo over robot/video/mp4.mojo) on its own `DeviceContext`
    omx_frames decoded frames kept in device memory (`omx_video_frames_device`), for zero-copy consumers
    omx_dataset a `LeRobotDataset` (robot/readers/lerobot.mojo, F-227) with a Catalog over its tables, and omx_result a result table

Where it lives and how it is built: the kernels_aot/ libraries compile flat sources with `-I kernels_aot`; this one
needs the package (`build/omxcore.mojoc`, vector / video / mp4), so it sits in mojo/capi/ and is built by
`scripts/build_robot_capi.sh` into build/libomxcore_robot.so with the relocatable RUNPATH (`scripts/set_runpath.sh`).
Every `@export` function is defined in this file: a shared library that only re-imports @export functions exports
nothing (docs/lessons.md).

Errors: every call that fails returns a negative `OMX_E_*` status and sets the calling thread's last error
(`omx_last_error()`, a pthread key: per thread, never shared); a call that succeeds leaves it unchanged. Arguments are
checked here before the engine sees them, so each status names its cause; anything the engine raises past those checks
is OMX_E_FAILED with the engine's message.
"""
from std.ffi import external_call, _get_global
from std.math import ceildiv
from std.memory import Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.vector import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, check_query
from omxcore.robot.video.nvdec import VideoDecoder, nvdec_available, NO_NVDEC_MESSAGE
from omxcore.gpu import gpu_available, gpu_budget_override, human_bytes, GPU_USABLE_PERCENT
from std.os.path import isfile, isdir
from omxcore.robot.readers.lerobot import LeRobotDataset, open_lerobot, frames_of_files, _peak_of
from omxcore.bind import Catalog
from omxcore.sqlquery import sql, sql_params
from omxcore.table import SharedTable, TEXT, FLOAT, VECTOR
from omxcore.gpu import gpu_budget_override

comptime ABI_VERSION: Int32 = 1

comptime OMX_OK: Int32 = 0
comptime OMX_E_ARG: Int32 = -1          # a bad argument (range, size, dimension, NULL where data is needed)
comptime OMX_E_HANDLE: Int32 = -2       # a NULL handle
comptime OMX_E_STATE: Int32 = -3        # the handle is not ready for this call (an index not built)
comptime OMX_E_NO_GPU: Int32 = -4       # a GPU / NVDEC was asked for and this machine or build has none
comptime OMX_E_IO: Int32 = -5           # a file could not be opened or read
comptime OMX_E_FORMAT: Int32 = -6       # a file is malformed or truncated
comptime OMX_E_UNSUPPORTED: Int32 = -7  # a valid file the engine does not decode yet (a codec other than AV1)
comptime OMX_E_FAILED: Int32 = -8       # the engine raised past the checks: see omx_last_error()

comptime _MAX_ID = 1 << 31              # row and group ids are int32 inside the GPU kernels

comptime _F32 = Pointer[Float32, MutUntrackedOrigin]
comptime _F64 = Pointer[Float64, MutUntrackedOrigin]
comptime _I64 = Pointer[Int64, MutUntrackedOrigin]
comptime _I32 = Pointer[Int32, MutUntrackedOrigin]
comptime _U8 = Pointer[UInt8, MutUntrackedOrigin]
comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]


# ---- the calling thread's last error (pthread key, created once a process) ------------------------------------
# The process-wide block holds three words: the pthread key, the address of a static "out of memory" message (stored
# when a message cannot be copied) and of a static "" (returned when the thread has no error). Neither static string
# is ever freed: `_owned` tells them from the malloc'd copies.

def _free_message(p: Int):
    """The key's destructor: a thread that ends gives back its last message. It lives in this library, so the library
    must not be dlclose'd while a thread that called it is alive (the header says so)."""
    if _owned(p):
        external_call["free", NoneType](p)


def _static_c(s: String) -> Int:
    var p = Int(unsafe_alloc[UInt8](s.byte_length() + 1))
    var dst = _U8(unsafe_from_address=p)
    var src = s.unsafe_ptr()
    for i in range(s.byte_length()):
        dst[i] = src[i]
    dst[s.byte_length()] = 0
    return p


def _key_init() -> _OPQ:
    var p = unsafe_alloc[UInt64](3)        # pthread_key_t: unsigned int on Linux, unsigned long on macOS
    p[0] = 0
    p[1] = UInt64(_static_c("out of memory (the error message could not be copied)"))
    p[2] = UInt64(_static_c(""))
    var f = _free_message
    _ = external_call["pthread_key_create", Int32](Int(p), UnsafePointer(to=f).bitcast[Int]()[])   # lifetime: ok (copies the code address)
    return _OPQ(Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=Int(p)))


def _key_destroy(p: _OPQ):
    pass


def _block() -> Int:
    return Int(_get_global["OMXCORE_ROBOT_ERR_KEY", _key_init, _key_destroy]().value())


def _key() -> Int:
    var addr = _block()
    comptime if CompilationTarget.is_macos():
        return Int(Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=addr)[])
    else:
        return Int(Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=addr)[])


def _static_word(i: Int) -> Int:
    return Int(Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=_block() + 8 * i)[])


def _owned(p: Int) -> Bool:
    return p != 0 and p != _static_word(1) and p != _static_word(2)


def _c_string(s: String) -> Int:
    """A malloc'd NUL-terminated copy (freed by the next error on the thread, or by the key's destructor at thread
    exit); the static "out of memory" message when malloc fails."""
    var n = s.byte_length()
    var p = external_call["malloc", Int](n + 1)
    if p == 0:
        return _static_word(1)
    var dst = _U8(unsafe_from_address=p)
    var src = s.unsafe_ptr()
    for i in range(n):
        dst[i] = src[i]
    dst[n] = 0
    return p


def _get_message(key: Int) -> Int:
    comptime if CompilationTarget.is_macos():
        return external_call["pthread_getspecific", Int](UInt64(key))
    else:
        return external_call["pthread_getspecific", Int](UInt32(key))


def _set_error(code: Int32, msg: String) -> Int32:
    var key = _key()
    var old = _get_message(key)
    comptime if CompilationTarget.is_macos():
        _ = external_call["pthread_setspecific", Int32](UInt64(key), _c_string(msg))
    else:
        _ = external_call["pthread_setspecific", Int32](UInt32(key), _c_string(msg))
    if _owned(old):
        external_call["free", NoneType](old)
    return code


def _runtime_init() -> _OPQ:
    # a Mojo library loaded by a host process has no async runtime until one is pinned (docs/lessons.md, 2026-09-29)
    _ = external_call["KGEN_CompilerRT_AsyncRT_GetOrCreateCPUDevice", Int]()
    return _OPQ(Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=1))


def _runtime():
    _ = _get_global["OMXCORE_ROBOT_RUNTIME", _runtime_init, _key_destroy]()


@export
def omx_robot_abi_version() abi("C") -> Int32:
    return ABI_VERSION


@export
def omx_last_error() abi("C") -> Int:
    """The calling thread's last error message (UTF-8, NUL-terminated), or "" when no call on this thread has failed.
    Never NULL: it allocates nothing."""
    var p = _get_message(_key())
    return p if p != 0 else _static_word(2)


@export
def omx_gpu_available() abi("C") -> Int32:
    return 1 if gpu_available() else 0


@export
def omx_nvdec_available() abi("C") -> Int32:
    return 1 if nvdec_available() else 0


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
        return _set_error(OMX_E_FAILED, String(e))


@export
def omx_vec_free(h: Int) abi("C"):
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
        return _set_error(OMX_E_ARG, "omx_vec_set_embedder: the model makes " + String(dim) + "-wide vectors, the index holds " + String(v[].dim))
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
        return _set_error(OMX_E_FAILED, String(e))


@export
def omx_vec_build(h: Int, use_gpu: Int) abi("C") -> Int32:
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_vec_build: NULL handle")
    var v = _VecP(unsafe_from_address=h)
    try:
        v[].idx.build(use_gpu != 0)
        return OMX_OK
    except e:
        return _set_error(OMX_E_FAILED, String(e))


@export
def omx_vec_group_vector(h: Int, groups: Int, n: Int, out_q: Int) abi("C") -> Int32:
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
        return _set_error(OMX_E_FAILED, String(e))


@export
def omx_vec_search(h: Int, q: Int, q_len: Int, k: Int, unit: Int, keep: Int, keep_bytes: Int, exclude: Int, n_exclude: Int,
                   device: Int, out_ids: Int, out_scores: Int, out_count: Int) abi("C") -> Int32:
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
            return _set_error(OMX_E_NO_GPU, "omx_vec_search: no GPU on this machine or build")
        return _set_error(OMX_E_STATE, "omx_vec_search: the index is not on the GPU (omx_vec_build(h, 1))")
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
        return _set_error(OMX_E_ARG, "omx_vec_search: " + String(e))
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
        return _set_error(OMX_E_FAILED, String(e))


# ---- video -------------------------------------------------------------------------------------------------------

comptime _DecP = UnsafePointer[VideoDecoder, MutAnyOrigin]


def _readable(path: String) -> Bool:
    """A regular file this process can open for reading (a directory opens on Linux, then fails as a "seek")."""
    if not isfile(path):
        return False
    try:
        var f = open(path, "r")
        f.close()
        return True
    except:
        return False


@export
def omx_video_open(path: Int, out_handle: Int) abi("C") -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_video_open: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if path == 0:
        return _set_error(OMX_E_ARG, "omx_video_open: path is NULL")
    var p = String(unsafe_from_utf8_ptr=UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=path))
    if not _readable(p):
        return _set_error(OMX_E_IO, "omx_video_open: `" + p + "` cannot be opened for reading (missing, not a regular file, or no permission)")
    if not nvdec_available():
        return _set_error(OMX_E_NO_GPU, NO_NVDEC_MESSAGE)
    _runtime()
    try:
        var ctx = DeviceContext()
        var mem = unsafe_alloc[VideoDecoder](1)
        try:
            mem.unsafe_write(VideoDecoder(p, ctx))
        except e:
            mem.free()
            raise e^
        _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
        return OMX_OK
    except e:
        var m = String(e)
        if NO_NVDEC_MESSAGE in m:
            return _set_error(OMX_E_NO_GPU, m)
        if "is not supported yet" in m:
            return _set_error(OMX_E_UNSUPPORTED, m)
        return _set_error(OMX_E_FORMAT, m)


@export
def omx_video_free(h: Int) abi("C"):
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
    return _DecP(unsafe_from_address=h)[].video.samples()


@export
def omx_video_duration(h: Int) abi("C") -> Float64:
    """Seconds until the last frame's interval ends (the latest time omx_video_frames accepts); -1 for a NULL handle."""
    if h == 0:
        _ = _set_error(OMX_E_HANDLE, "omx_video_duration: NULL handle")
        return -1.0
    ref v = _DecP(unsafe_from_address=h)[].video
    return v.seconds(v.end)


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
            _ = d[].video.played_at(t[i])
        except e:
            return _set_error(OMX_E_ARG, what + ": time " + String(i) + ": " + String(e))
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
    var need = n * 3 * d[].height() * d[].width()
    var budget = _device_budget(d)
    if need > budget:
        return _set_error(OMX_E_ARG, what + ": " + String(n) + " frames of 3 x " + String(d[].height()) + " x " +
                          String(d[].width()) + " need " + human_bytes(need) + " of device memory, " +
                          human_bytes(budget) + " can be used on this GPU now; ask for fewer frames a call")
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
        return _set_error(OMX_E_FAILED, String(e))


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
    rc = _fits_device(d, n, "omx_video_frames_device")
    if rc != OMX_OK:
        return rc
    try:
        _device_frames(d, d[].frames(ts), n, out_handle)
        return OMX_OK
    except e:
        if not d[].resized():
            return _set_error(OMX_E_FAILED, String(e))
    # the first pictures showed the decoder's real size: the budget again at it, then once more (no retry in frames)
    rc = _fits_device(d, n, "omx_video_frames_device")
    if rc != OMX_OK:
        return rc
    try:
        _device_frames(d, d[].frames(ts), n, out_handle)
        return OMX_OK
    except e:
        return _set_error(OMX_E_FAILED, String(e))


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
    """The CUDA device ordinal the frames live on (their context is that device's primary context)."""
    if f == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_frames_device_id: NULL handle"))
    try:
        return Int(_FramesP(unsafe_from_address=f)[].buf.context().id())
    except e:
        return Int(_set_error(OMX_E_FAILED, String(e)))


@export
def omx_frames_copy_to_host(f: Int, dst: Int, dst_bytes: Int) abi("C") -> Int32:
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
        return _set_error(OMX_E_FAILED, String(e))


@export
def omx_frames_free(f: Int) abi("C"):
    if f == 0:
        return
    var p = _FramesP(unsafe_from_address=f)
    _ = p.take_pointee()
    p.free()


# ---- LeRobot datasets and SQL results (F-227) ----------------------------------------------------------------------
#
# omx_dataset  a `LeRobotDataset` (robot/readers/lerobot.mojo): its tables, a Catalog over them, the decoders it keeps (one per MP4, at most
#              MAX_DECODERS at once), a DeviceContext made on the first frames call, and one C copy of each of its strings, made on
#              first use (freed with the handle)
# omx_result   a result table (SQL, or one of the dataset's tables, shared): typed column getters, nothing to parse

struct _Dataset(Movable):
    var ds: LeRobotDataset
    var cat: Catalog
    var ctx: Int                    # a heap DeviceContext, 0 until the first frames call
    var strings: List[Int]          # the C strings handed out: [0] robot, [1 + i] camera i; 0 until first asked (freed with the handle)

    def __init__(out self, var ds: LeRobotDataset):
        self.cat = ds.catalog()
        self.strings = List[Int](length=1 + len(ds.cameras), fill=0)
        self.ds = ds^
        self.ctx = 0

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
            var mem = unsafe_alloc[DeviceContext](1)
            mem.unsafe_write(DeviceContext())
            self.ctx = Int(mem)
        return _CtxP(unsafe_from_address=self.ctx)

    def __del__(deinit self):
        for p in self.strings:
            if p != 0:
                external_call["free", NoneType](p)
        if self.ctx != 0:
            var c = _CtxP(unsafe_from_address=self.ctx)
            _ = c.take_pointee()
            c.free()


comptime _CtxP = UnsafePointer[DeviceContext, MutAnyOrigin]
comptime _DsP = UnsafePointer[_Dataset, MutAnyOrigin]


struct _Result(Movable):
    var t: SharedTable
    var words: List[List[Int]]      # per column: C copies of its dictionary's words, made on first use (freed with the handle)

    def __init__(out self, t: SharedTable):
        self.t = t
        self.words = List[List[Int]]()
        for _ in range(t.columns()):
            self.words.append(List[Int]())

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


def _new_result(t: SharedTable, out_handle: Int):
    var mem = unsafe_alloc[_Result](1)
    mem.unsafe_write(_Result(t))
    _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))


def _c_text(p: Int) -> String:
    return String(unsafe_from_utf8_ptr=UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=p))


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
        var ds = open_lerobot(p)
        var mem = unsafe_alloc[_Dataset](1)
        mem.unsafe_write(_Dataset(ds^))
        _I64(unsafe_from_address=out_handle)[] = Int64(Int(mem))
        return OMX_OK
    except e:
        var m = String(e)
        if "is not v3" in m:
            return _set_error(OMX_E_UNSUPPORTED, m)
        return _set_error(OMX_E_FORMAT, m)


@export
def omx_dataset_free(h: Int) abi("C"):
    if h == 0:
        return
    var p = _DsP(unsafe_from_address=h)
    _ = p.take_pointee()
    p.free()


@export
def omx_dataset_episodes(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_episodes: NULL handle"))
    return _DsP(unsafe_from_address=h)[].ds.episodes.rows()


@export
def omx_dataset_frame_count(h: Int) abi("C") -> Int:
    if h == 0:
        return Int(_set_error(OMX_E_HANDLE, "omx_dataset_frame_count: NULL handle"))
    return _DsP(unsafe_from_address=h)[].ds.frames.rows()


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
    if n == "episodes":
        _new_result(d[].ds.episodes, out_handle)
    elif n == "frames":
        _new_result(d[].ds.frames, out_handle)
    elif n == "tasks":
        _new_result(d[].ds.tasks, out_handle)
    else:
        return _set_error(OMX_E_ARG, "omx_dataset_table: no table `" + n + "` (episodes, frames, tasks)")
    return OMX_OK


@export
def omx_dataset_sql(h: Int, query: Int, params: Int, param_lens: Int, n_params: Int, out_handle: Int) abi("C") -> Int32:
    """Runs one SQL query over the dataset's tables. `params`: the `?` vectors, float32, one after the other; `param_lens[i]` floats each."""
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_sql: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_sql: NULL handle")
    if query == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_sql: query is NULL")
    if n_params < 0 or n_params > 64 or (n_params > 0 and (params == 0 or param_lens == 0)):
        return _set_error(OMX_E_ARG, "omx_dataset_sql: 0 .. 64 parameters, with their values and lengths, not " + String(n_params))
    var ps = List[List[Float32]]()
    var at = 0
    var lens = _I64(unsafe_from_address=param_lens)
    var vals = _F32(unsafe_from_address=params)
    for i in range(n_params):
        var ln = Int(lens[i])
        if ln < 1 or ln > 65536:
            return _set_error(OMX_E_ARG, "omx_dataset_sql: parameter " + String(i) + " has " + String(ln) + " values (1 .. 65,536)")
        var v = List[Float32](capacity=ln)
        for k in range(ln):
            v.append(vals[at + k])
        at += ln
        ps.append(v^)
    var d = _DsP(unsafe_from_address=h)
    var text = _c_text(query)
    _runtime()
    try:
        var r = sql_params(d[].cat, text, ps) if n_params > 0 else sql(d[].cat, text)
        _new_result(r.take_table().share(), out_handle)
        return OMX_OK
    except e:
        return _sql_error(String(e))


def _sql_error(m: String) -> Int32:
    """A query the SQL front end refuses (parse, bind, a parameter: "SQL error at line L, column C: ...") is OMX_E_ARG; a feature it does
    not have yet is OMX_E_UNSUPPORTED; no GPU when one was asked for is OMX_E_NO_GPU; anything else the engine raised is OMX_E_FAILED."""
    if m.startswith("SQL error at line "):
        return _set_error(OMX_E_ARG, m)
    if "not supported" in m:
        return _set_error(OMX_E_UNSUPPORTED, m)
    if "no GPU" in m or "No GPU" in m:
        return _set_error(OMX_E_NO_GPU, m)
    return _set_error(OMX_E_FAILED, m)


@export
def omx_dataset_frames(h: Int, camera: Int, episodes: Int, times: Int, n: Int, dst: Int, dst_bytes: Int) abi("C") -> Int32:
    """Frames for n (episode, seconds) rows from one camera, uint8 (n, 3, H, W) into the caller's host buffer."""
    return _dataset_frames(h, camera, episodes, times, n, dst, dst_bytes, 0, "omx_dataset_frames")


@export
def omx_dataset_frames_device(h: Int, camera: Int, episodes: Int, times: Int, n: Int, out_handle: Int) abi("C") -> Int32:
    if out_handle == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_frames_device: out is NULL")
    _I64(unsafe_from_address=out_handle)[] = 0
    return _dataset_frames(h, camera, episodes, times, n, 0, 0, out_handle, "omx_dataset_frames_device")


@export
def omx_dataset_frame_size(h: Int, camera: Int, episode: Int, out2: Int) abi("C") -> Int32:
    """out2[2] = height, width of `camera`'s frames of `episode` (opens, and keeps, that episode's decoder)."""
    if h == 0:
        return _set_error(OMX_E_HANDLE, "omx_dataset_frame_size: NULL handle")
    if camera == 0 or out2 == 0:
        return _set_error(OMX_E_ARG, "omx_dataset_frame_size: camera or out is NULL")
    var d = _DsP(unsafe_from_address=h)
    var cam = _c_text(camera)
    var path = String()
    try:
        _ = d[].ds.camera_index(cam)
        path = d[].ds.video_file(cam, episode)
    except e:
        return _set_error(OMX_E_ARG, "omx_dataset_frame_size: " + String(e))
    try:
        d[].ds.check_inside(path)
    except e:
        return _set_error(OMX_E_FORMAT, "omx_dataset_frame_size: " + String(e))
    if not _readable(path):
        return _set_error(OMX_E_IO, "omx_dataset_frame_size: `" + path + "` cannot be opened for reading")
    if not nvdec_available():
        return _set_error(OMX_E_NO_GPU, NO_NVDEC_MESSAGE)
    _runtime()
    try:
        var hw = d[].ds.frame_size(cam, episode, d[].device()[])
        var o = _I64(unsafe_from_address=out2)
        o[0] = Int64(hw[0])
        o[1] = Int64(hw[1])
        return OMX_OK
    except e:
        return _video_error(String(e))


def _video_error(m: String) -> Int32:
    if NO_NVDEC_MESSAGE in m:
        return _set_error(OMX_E_NO_GPU, m)
    if "is not supported yet" in m:
        return _set_error(OMX_E_UNSUPPORTED, m)
    return _set_error(OMX_E_FAILED, m)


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
        return _set_error(OMX_E_ARG, what + ": " + String(e))
    for f in files[0]:
        try:
            d[].ds.check_inside(f)
        except e:
            return _set_error(OMX_E_FORMAT, what + ": " + String(e))
        if not _readable(f):
            return _set_error(OMX_E_IO, what + ": `" + f + "` cannot be opened for reading")
    if not nvdec_available():
        return _set_error(OMX_E_NO_GPU, NO_NVDEC_MESSAGE)
    _runtime()
    try:
        ref ctx = d[].device()[]
        var hw = d[].ds._size_of(files, cam, ctx)              # info.json's size (or the first file's decoder's); checked per file when decoded
        var need = n * 3 * hw[0] * hw[1]
        if out_handle == 0 and dst_bytes < need:
            return _set_error(OMX_E_ARG, what + ": the buffer has " + String(dst_bytes) + " bytes, " + String(need) + " needed (" + String(n) +
                              " x 3 x " + String(hw[0]) + " x " + String(hw[1]) + ")")
        var budget = _ctx_budget(ctx)
        var peak = _peak_of(files, hw)
        if peak > budget:
            return _set_error(OMX_E_ARG, what + ": " + String(n) + " frames of 3 x " + String(hw[0]) + " x " + String(hw[1]) + " need " +
                              human_bytes(peak) + " of device memory, " + human_bytes(budget) + " can be used on this GPU now; ask for fewer frames a call")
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
        return _video_error(String(e))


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
    if r == 0:
        return
    var p = _ResP(unsafe_from_address=r)
    _ = p.take_pointee()
    p.free()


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


def _col(r: Int, c: Int, what: String) -> Int32:
    if r == 0:
        return _set_error(OMX_E_HANDLE, what + ": NULL handle")
    var n = _ResP(unsafe_from_address=r)[].t.columns()
    if c < 0 or c >= n:
        return _set_error(OMX_E_ARG, what + ": column " + String(c) + " of " + String(n))
    return OMX_OK


@export
def omx_result_column_name(r: Int, c: Int, dst: Int, dst_bytes: Int) abi("C") -> Int:
    """Copies column c's name (UTF-8, NUL-terminated) into dst; returns the bytes the name needs with its NUL (call with dst_bytes 0 to ask)."""
    var rc = _col(r, c, "omx_result_column_name")
    if rc != OMX_OK:
        return Int(rc)
    var name = _ResP(unsafe_from_address=r)[].t.name(c)
    var need = name.byte_length() + 1
    if dst != 0 and dst_bytes >= need:
        var o = _U8(unsafe_from_address=dst)
        var s = name.unsafe_ptr()
        for i in range(need - 1):
            o[i] = s[i]
        o[need - 1] = 0
    _ = name^                                       # (read through its pointer above)
    return need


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


def _rows_fit(r: Int, c: Int, n: Int, per_row: Int, what: String) -> Int32:
    var rc = _col(r, c, what)
    if rc != OMX_OK:
        return rc
    var rows = _ResP(unsafe_from_address=r)[].t.rows()
    if n < rows * per_row:
        return _set_error(OMX_E_ARG, what + ": the buffer holds " + String(n) + " values, " + String(rows * per_row) + " needed")
    return OMX_OK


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
    """The stored integers of an INT, DECIMAL (the scaled integer), DATE (days since 1970), BOOL (0 / 1) or TEXT (dictionary codes)
    column; 0 in a NULL row (n >= rows values)."""
    var rc = _rows_fit(r, c, n, 1, "omx_result_int64")
    if rc != OMX_OK:
        return rc
    ref t = _ResP(unsafe_from_address=r)[].t
    var k = t.kind(c)
    if k == FLOAT or k == VECTOR:
        return _set_error(OMX_E_ARG, "omx_result_int64: column `" + t.name(c) + "` is " + String(k) + " (omx_result_float64 / omx_result_vectors)")
    if dst == 0 and t.rows() > 0:
        return _set_error(OMX_E_ARG, "omx_result_int64: dst is NULL")
    var o = _I64(unsafe_from_address=dst)
    for i in range(t.rows()):
        o[i] = 0 if t.is_null(c, i) else t.get(c, i)
    return OMX_OK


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


def _export_error(m: String) -> Int32:
    """What export raised, as a status: a file that could not be read or written OMX_E_IO; a video or tasks file outside the dataset folder
    OMX_E_FORMAT; every refusal of the arguments or the output folder (module doc of robot/export.mojo) OMX_E_ARG; anything else OMX_E_FAILED."""
    if " is missing" in m or "copying `" in m or "writing `" in m or "reading `" in m or "couldn't write" in m or "could not move" in m:
        return _set_error(OMX_E_IO, m)
    if "outside the dataset folder" in m:
        return _set_error(OMX_E_FORMAT, m)
    if m.startswith("export:") or ": no episode " in m:
        return _set_error(OMX_E_ARG, m)
    return _set_error(OMX_E_FAILED, m)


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
        return _export_error(String(err))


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
        return _export_error(String(err))
