"""F-230: the robot-data primitives as a stable C interface (`libomxcore_robot.so`, header `include/omxcore_robot.h`).

The engine stands alone: a C, C++, Rust, Go or Python program (omxplorer is one) links this library and calls plain C
functions over opaque handles. No Python is linked. The header is the contract; this file only boxes the engine's own
types behind handles and turns every raised error into a status code plus a message:

    omx_vec    a `VectorIndex` (vector.mojo) and the embedder metadata recorded with it (model id, normalisation)
    omx_video  a `VideoDecoder` (video.mojo over mp4.mojo) on its own `DeviceContext`
    omx_frames decoded frames kept in device memory (`omx_video_frames_device`), for zero-copy consumers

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
from omxcore.video import VideoDecoder, nvdec_available, NO_NVDEC_MESSAGE
from omxcore.gpu import gpu_available, gpu_budget_override, human_bytes, GPU_USABLE_PERCENT
from std.os.path import isfile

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
