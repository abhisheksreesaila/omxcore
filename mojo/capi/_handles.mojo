"""F-233b: the C binding's helpers (docs/design/robot-api.md 3.1): the calling thread's last error (F-234: an error record with the
message, the hint and a budget refusal's numbers), C strings, the Mojo runtime pin and
handle boxes. `mojo/capi/libomxcore.mojo` imports them; every `@export` stays defined there (a library that only re-imports
@export functions exports nothing, docs/lessons.md).
"""
from std.ffi import external_call, _get_global
from std.memory import Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from std.os.path import isfile
from std.sys import CompilationTarget
from omxcore.robot.errors import code_name, failure

comptime _I64 = Pointer[Int64, MutUntrackedOrigin]
comptime _U8 = Pointer[UInt8, MutUntrackedOrigin]
comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]


# ---- the calling thread's last error (pthread key, created once a process) ------------------------------------
# The thread's value is an error record (F-234): three int64 (a budget refusal's needed bytes, usable bytes and frames that
# fit; -1 otherwise), then the message and the hint, each NUL-terminated, in one allocation. omx_last_error() is the
# record + _HDR, omx_last_error_hint() the byte after the message's NUL. The process-wide block holds the pthread key,
# then the addresses of static records and strings that are never freed (`_owned` tells them from malloc'd copies):
#   [1] the "out of memory" record (a record that could not be copied), [2] the empty record (no error yet),
#   [3] the "out of memory" C string (`_c_string`), [4 + i] the name of status -i (omx_status_name), [_NAMES] "OMX_E_UNKNOWN".

comptime _HDR = 24
comptime _NAMES = 4 + 12


def _free_message(p: Int):
    """The key's destructor: a thread that ends gives back its last record. It lives in this library, so the library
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


def _write_record(p: Int, msg: String, hint: String, needed: Int, available: Int, max_frames: Int):
    var h = _I64(unsafe_from_address=p)
    h[] = Int64(needed)
    _I64(unsafe_from_address=p + 8)[] = Int64(available)
    _I64(unsafe_from_address=p + 16)[] = Int64(max_frames)
    var dst = _U8(unsafe_from_address=p + _HDR)
    var m = msg.byte_length()
    var src = msg.unsafe_ptr()
    for i in range(m):
        dst[i] = src[i]
    dst[m] = 0
    var hs = hint.unsafe_ptr()
    for i in range(hint.byte_length()):
        dst[m + 1 + i] = hs[i]
    dst[m + 1 + hint.byte_length()] = 0


def _static_record(msg: String) -> Int:
    var p = Int(unsafe_alloc[UInt8](_HDR + msg.byte_length() + 2))
    _write_record(p, msg, "", -1, -1, -1)
    return p


def _key_init() -> _OPQ:
    var p = unsafe_alloc[UInt64](_NAMES + 2)    # [0] pthread_key_t: unsigned int on Linux, unsigned long on macOS; [_NAMES + 1]: 1 once it exists
    p[0] = 0
    p[1] = UInt64(_static_record("out of memory (the error message could not be copied)"))
    p[2] = UInt64(_static_record(""))
    p[3] = UInt64(_static_c("out of memory (the error message could not be copied)"))
    for i in range(12):
        p[4 + i] = UInt64(_static_c(code_name(Int32(-i))))
    p[_NAMES] = UInt64(_static_c("OMX_E_UNKNOWN"))
    var f = _free_message
    var rc = external_call["pthread_key_create", Int32](Int(p), UnsafePointer(to=f).bitcast[Int]()[])   # lifetime: ok (copies the code address)
    p[_NAMES + 1] = UInt64(1 if rc == 0 else 0)   # no key (EAGAIN / ENOMEM): word 0 is not ours, never pass it to pthread_*specific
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
    return p != 0 and p != _static_word(1) and p != _static_word(2) and p != _static_word(3)


def _c_string(s: String) -> Int:
    """A malloc'd NUL-terminated copy (the caller frees it); the static "out of memory" string when malloc fails."""
    var n = s.byte_length()
    var p = external_call["malloc", Int](n + 1)
    if p == 0:
        return _static_word(3)
    var dst = _U8(unsafe_from_address=p)
    var src = s.unsafe_ptr()
    for i in range(n):
        dst[i] = src[i]
    dst[n] = 0
    return p


def _key_ok() -> Bool:
    return _static_word(_NAMES + 1) == 1


def _get_message(key: Int) -> Int:
    """The thread's error record (0 when no call on it has failed, or when the key could not be made)."""
    if not _key_ok():
        return 0
    comptime if CompilationTarget.is_macos():
        return external_call["pthread_getspecific", Int](UInt64(key))
    else:
        return external_call["pthread_getspecific", Int](UInt32(key))


def _record() -> Int:
    """The thread's error record, or the static empty one."""
    var p = _get_message(_key())
    return p if p != 0 else _static_word(2)


def _status_name(status: Int32) -> Int:
    """The static C string naming `status` ("OMX_E_UNKNOWN" for a value that is no status)."""
    if status <= 0 and status >= -11:
        return _static_word(4 - Int(status))
    return _static_word(_NAMES)


def _set_failure(code: Int32, msg: String, hint: String, needed: Int, available: Int, max_frames: Int) -> Int32:
    """Records `code`'s message, hint and budget numbers as the thread's last error; returns `code`."""
    if not _key_ok():
        return code                               # no thread-local slot (pthread_key_create failed): nothing can be recorded
    var key = _key()
    var old = _get_message(key)
    var p = external_call["malloc", Int](_HDR + msg.byte_length() + hint.byte_length() + 2)
    if p == 0:
        p = _static_word(1)
    else:
        _write_record(p, msg, hint, needed, available, max_frames)
    var rc: Int32
    comptime if CompilationTarget.is_macos():
        rc = external_call["pthread_setspecific", Int32](UInt64(key), p)
    else:
        rc = external_call["pthread_setspecific", Int32](UInt32(key), p)
    if rc != 0:                                   # not stored: the thread keeps `old`, so free the new record, never `old`
        if _owned(p):
            external_call["free", NoneType](p)
        return code
    if _owned(old):
        external_call["free", NoneType](old)
    return code


def _set_error(code: Int32, msg: String, hint: String = "") -> Int32:
    return _set_failure(code, msg, hint, -1, -1, -1)


def _runtime_init() -> _OPQ:
    # a Mojo library loaded by a host process has no async runtime until one is pinned (docs/lessons.md, 2026-09-29)
    _ = external_call["KGEN_CompilerRT_AsyncRT_GetOrCreateCPUDevice", Int]()
    return _OPQ(Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=1))


def _runtime():
    _ = _get_global["OMXCORE_ROBOT_RUNTIME", _runtime_init, _key_destroy]()


def _c_text(p: Int) -> String:
    """A NUL-terminated C string (UTF-8) as a String (copied)."""
    return String(unsafe_from_utf8_ptr=UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=p))


# ---- handle boxes: a Mojo value on the heap, its address the C handle ----------------------------------------------

def _box[T: Movable & Deinitable](var v: T) -> Int:
    """`v` moved to the heap; its address is the handle C holds (freed by `_free_box`)."""
    var mem = unsafe_alloc[T](1)
    mem.unsafe_write(v^)
    return Int(mem)


def _put_box[T: Movable & Deinitable](var v: T, out_handle: Int):
    """`_box(v)` written to the caller's `*out_handle`."""
    _I64(unsafe_from_address=out_handle)[] = Int64(_box(v^))


def _free_box[T: Movable & Deinitable](h: Int):
    """Destroys and frees a boxed value (0 is a no-op, as C's free(NULL))."""
    if h == 0:
        return
    var p = UnsafePointer[T, MutAnyOrigin](unsafe_from_address=h)
    _ = p.take_pointee()
    p.free()


def _fail(e: Error, default: Int32, what: String = "") -> Int32:
    """Records a raised error as the thread's last error and returns its status: the code of its prefix (`fail`), or `default`
    for an error with none. The message is stored without the code (omx_status_name gives it), after `what: ` when given."""
    var f = failure(e, default)
    var m = f.message if what.byte_length() == 0 else what + ": " + f.message
    return _set_failure(f.code, m, f.hint, f.needed, f.available, f.max_frames)


def _copy_c_buf(text: String, dst: Int, dst_bytes: Int) -> Int:
    """Copies UTF-8 `text` + NUL into `dst` when `dst != 0` and `dst_bytes >= need`; returns bytes needed including NUL."""
    var need = text.byte_length() + 1
    if dst != 0 and dst_bytes >= need:
        var o = _U8(unsafe_from_address=dst)
        var s = text.unsafe_ptr()
        for i in range(need - 1):
            o[i] = s[i]
        o[need - 1] = 0
    _ = text                                        # keep `text` alive while reading `s` above
    return need


def _readable(path: String) -> Bool:
    """A regular file this process can open for reading (a directory opens on Linux, then fails on seek)."""
    if not isfile(path):
        return False
    try:
        var f = open(path, "r")
        f.close()
        return True
    except:
        return False


# ---- per-handle pthread_mutex_t (40 bytes Linux x86_64, 64 bytes macOS arm64 -> 64 zeroed bytes) -------------------

comptime _MUTEX_BYTES = 64


def _mutex_new() raises -> Int:
    var p = external_call["calloc", Int](1, _MUTEX_BYTES)
    if p == 0:
        raise Error("out of memory allocating pthread_mutex_t")
    var rc = external_call["pthread_mutex_init", Int32](p, 0)
    if rc != 0:
        external_call["free", NoneType](p)
        raise Error("pthread_mutex_init failed with errno " + String(rc))
    return p


def _mutex_free(mu: Int):
    if mu == 0:
        return
    _ = external_call["pthread_mutex_destroy", Int32](mu)
    external_call["free", NoneType](mu)


def _mutex_lock(mu: Int):
    _ = external_call["pthread_mutex_lock", Int32](mu)


def _mutex_unlock(mu: Int):
    _ = external_call["pthread_mutex_unlock", Int32](mu)
