"""F-233b: the C binding's helpers (docs/design/robot-api.md 3.1): the calling thread's last error, C strings, the Mojo runtime pin and
handle boxes. `mojo/capi/omxcore_robot.mojo` imports them; every `@export` stays defined there (a library that only re-imports
@export functions exports nothing, docs/lessons.md).
"""
from std.ffi import external_call, _get_global
from std.memory import Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget

comptime _I64 = Pointer[Int64, MutUntrackedOrigin]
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
