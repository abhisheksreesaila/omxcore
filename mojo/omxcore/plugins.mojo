"""omxcore.plugins: the one plugin registry for embedders, dataset readers and video decoders (F-238, docs/design/robot-api.md
4.1-4.2, D-W07).

The registry is keyed by (kind, name) and holds the address of each plugin's descriptor: a C struct that starts with the common
header `omx_plugin` (include/omxcore_robot.h) followed by the kind's function table (`omx_embedder`, `omx_reader`, `omx_decoder`).
The engine reads only the fields inside the descriptor's `size`, and keeps the facts it checked (name, version, caps, the kind's
facts) as copies, so a listing never reads the plugin's memory again. Entries come from three sources, in this order of precedence;
a later entry with a (kind, name) already registered is refused (OMX_E_PLUGIN), and the refusal is kept for the listing:

  1. built in: what a package on top of the core declares with `plugin_builtin` (robot/readers/ declares its readers), then the
     core's decoder `nvdec`. Header-only entries: the declaring code runs them itself. The core names no field's format here;
  2. native shared libraries: `plugin_load(path)`, or found once a process, on the registry's first use, as `*.so` / `*.dylib` in
     the folders of OMXCORE_PLUGIN_PATH (colon-separated, absolute folders only), then `<this library's folder>/omxcore/plugins/`,
     then, in a source checkout (`<library folder>/..` holds include/omxcore_robot.h, plugins/ and a `.git`), `<checkout>/plugins/
     */build/`. A library exports one function, `const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count)`,
     returning its entries (several allowed). Libraries are opened RTLD_NOW | RTLD_LOCAL: one plugin's symbols never bind
     another's;
  3. in-process registration: `plugin_register(address)` (C programs that link a plugin, and Python's adapters).

Every check names the plugin and what is wrong (`fail(OMX_E_PLUGIN, ...)`): a library that does not load (dlopen's message), one
without `omx_plugin_entry`, an entry of another plugin ABI, a `size` smaller than the header (or than its kind's table, for a
library), an unknown kind, a bad name, a NULL function the kind needs, a duplicate. A library refused while scanning does not fail
the call that triggered the scan: it is listed under "refused" in `plugin_registry_json`. Libraries are never unloaded (their
descriptors stay valid for the process). One recursive lock guards the registry; a plugin library whose constructor calls back
into the registry while it is being loaded is refused (OMX_E_PLUGIN) instead of deadlocking (a constructor that starts a thread
which calls the registry and waits for it still deadlocks: that thread blocks on the lock the loading thread holds).

Trust: opening a library runs its constructors before any check, so what may be opened is decided first (`_trust_problem`): a
relative folder in OMXCORE_PLUGIN_PATH is refused (it would be read against the current directory); a scanned folder must be
owned by you or root and not writable by group or others unless it is sticky (/tmp-like: then each file's owner decides); a
library file (scanned or passed to plugin_load), and the link naming it, must be owned by you or root and not writable by group
or others. Each refusal is listed with its reason; nothing refused is opened.

Calls into a plugin: a plugin without OMX_CAP_THREAD_SAFE is called by one thread at a time. Every engine call into a plugin's
table goes between `plugin_call_begin(addr)` and `plugin_call_end(token)`, which hold that plugin's own mutex unless it declares
OMX_CAP_THREAD_SAFE (Python's NativePlugin does the same with a lock of its own per descriptor).
"""
from ._libc import pthread_mutex_init as _mutex_init, pthread_mutex_lock as _mutex_lock, pthread_mutex_unlock as _mutex_unlock, pthread_mutexattr_init as _mutexattr_init, pthread_mutexattr_settype as _mutexattr_settype
from .addr import ptr_at
from std.ffi import external_call, _get_global, OwnedDLHandle, RTLD
from std.memory import Pointer
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget
from std.os import getenv, listdir, stat, lstat
from std.os.path import realpath, isdir, isfile, exists
from .gpu_turn import gpu_turn_down
from .errors import fail, failure, OMX_E_ARG, OMX_E_IO, OMX_E_PLUGIN
from .json import json_string

comptime PLUGIN_ABI_VERSION: Int32 = 1

comptime KIND_EMBEDDER: Int32 = 1
comptime KIND_READER: Int32 = 2
comptime KIND_DECODER: Int32 = 3

# capability flags (uint64), the header's OMX_CAP_*: bit 0 common, 8.. embedder, 16.. reader, 24.. decoder
comptime CAP_THREAD_SAFE: UInt64 = 1
comptime CAP_TEXT: UInt64 = 1 << 8
comptime CAP_DEVICE_INPUT: UInt64 = 1 << 9
comptime CAP_HOST_INPUT: UInt64 = 1 << 10
comptime CAP_VIDEO_REFS: UInt64 = 1 << 16
comptime CAP_OWN_FRAMES: UInt64 = 1 << 17
comptime CAP_VECTORS: UInt64 = 1 << 18
comptime CAP_HOST_OUTPUT: UInt64 = 1 << 24
comptime CAP_DEVICE_OUTPUT: UInt64 = 1 << 25

# the descriptor layout (byte offsets of include/omxcore_robot.h on a 64-bit machine; tests/c/test_robot_plugins.c checks every one
# with offsetof, and tests/test_robot_plugin_registry.py checks the ctypes mirror against the same numbers)
comptime HEADER_SIZE = 56          # sizeof(omx_plugin)
comptime _OFF_ABI = 8
comptime _OFF_KIND = 12
comptime _OFF_NAME = 16
comptime _OFF_VERSION = 24
comptime _OFF_CAPS = 32
comptime _OFF_SELF = 40
comptime _OFF_LAST_ERROR = 48
comptime EMBEDDER_SIZE = 112       # sizeof(omx_embedder): header, omx_embedder_info (model_id 56, dim 64, normalized 72, plugin 80,
comptime _OFF_MODEL_ID = 56        #   plugin_version 88: the 40-byte info F-237 made), embed_frames 96, embed_text 104
comptime _OFF_DIM = 64
comptime _OFF_NORMALIZED = 72
comptime _OFF_EMBED_FRAMES = 96
comptime _OFF_EMBED_TEXT = 104
comptime READER_SIZE = 112         # sizeof(omx_reader): probe 56, open 64, info 72, table 80, decode 88, frame_size 96, close 104
comptime DECODER_SIZE = 104        # sizeof(omx_decoder): codecs 56, open 64, send 72, receive 80, flush 88, close 96

comptime MAX_ENTRIES = 64          # entries one omx_plugin_entry may return
comptime MAX_NAME = 64
comptime MAX_VERSION = 256
comptime MAX_MODEL_ID = 4096
comptime MAX_CODECS = 256
comptime ENTRY_SYMBOL = "omx_plugin_entry"
comptime NVDEC_CODECS = "av01,avc1,avc3,hvc1,hev1"  # what the built-in decoder decodes (F-240, F-248: listed among its facts)
comptime NVDEC = "nvdec"                               # the core's own decoder
comptime PATH_VAR = "OMXCORE_PLUGIN_PATH"


def _own(s: String) -> String:
    """A heap copy of `s`'s bytes. Strings kept past the call that made them (in the registry, returned from a helper) are made
    with it: a String made from a literal and returned from a function of this module (`kind_name`) pointed at dead memory in
    libomxcore_robot.so (right length, invalid address; the same code ran clean in a Mojo test binary)."""
    var out = List[UInt8](capacity=s.byte_length() + 1)
    for b in s.as_bytes():
        out.append(b)
    return String(unsafe_from_utf8=Span(out))


def kind_name(kind: Int32) -> String:
    if kind == KIND_EMBEDDER:
        return _own("embedder")
    if kind == KIND_READER:
        return _own("reader")
    if kind == KIND_DECODER:
        return _own("decoder")
    return ""


def _kind_json(kind: Int32) -> String:
    """The kind as a JSON value ("null" for none). Spelt out: `json_string(kind_name(k))` built from a refusal's kind came out
    with the wrong length (bytes past the literal) in Mojo 1.1, while the same call over a registered entry's kind did not."""
    if kind == KIND_EMBEDDER:
        return _own("\"embedder\"")
    if kind == KIND_READER:
        return _own("\"reader\"")
    if kind == KIND_DECODER:
        return _own("\"decoder\"")
    return _own("null")


def kind_size(kind: Int32) -> Int:
    """sizeof the kind's descriptor in plugin ABI 1 (its whole function table)."""
    if kind == KIND_EMBEDDER:
        return EMBEDDER_SIZE
    if kind == KIND_READER:
        return READER_SIZE
    if kind == KIND_DECODER:
        return DECODER_SIZE
    return 0


def cap_names(caps: UInt64) -> List[String]:
    """The OMX_CAP_* flags set, by name (lower case, as Python declares them); unknown bits are not named."""
    var out = List[String]()
    var names = List[String]()
    var bits = List[UInt64]()
    names.append("thread_safe")
    bits.append(CAP_THREAD_SAFE)
    names.append("text")
    bits.append(CAP_TEXT)
    names.append("device_input")
    bits.append(CAP_DEVICE_INPUT)
    names.append("host_input")
    bits.append(CAP_HOST_INPUT)
    names.append("video_refs")
    bits.append(CAP_VIDEO_REFS)
    names.append("own_frames")
    bits.append(CAP_OWN_FRAMES)
    names.append("vectors")
    bits.append(CAP_VECTORS)
    names.append("host_output")
    bits.append(CAP_HOST_OUTPUT)
    names.append("device_output")
    bits.append(CAP_DEVICE_OUTPUT)
    for i in range(len(bits)):
        if caps & bits[i] != 0:
            out.append(_own(names[i]))
    return out^


# ---- reading a descriptor ----------------------------------------------------------------------------------------

def _word(a: Int) -> Int:
    return Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](a)[])


def _half(a: Int) -> Int32:
    return ptr_at[Pointer[Int32, MutUntrackedOrigin]](a)[]


def _uword(a: Int) -> UInt64:
    return ptr_at[Pointer[UInt64, MutUntrackedOrigin]](a)[]


def _c_len(p: Int, limit: Int) -> Int:
    """strnlen(p, limit + 1): more than `limit` means too long."""
    return external_call["strnlen", Int](p, limit + 1)


def _copy_text(p: Int, n: Int) -> String:
    var b = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    var out = List[UInt8](capacity=n)
    for i in range(n):
        out.append(b[i])
    return String(unsafe_from_utf8=Span(out))


def _plugin_text(p: Int, limit: Int, field: String, who: String) raises -> String:
    """A descriptor's C string, checked: not NULL, 1 .. limit bytes, no control characters."""
    if p == 0:
        raise fail(OMX_E_PLUGIN, who + ": `" + field + "` is NULL")
    var n = _c_len(p, limit)
    if n == 0 or n > limit:
        raise fail(OMX_E_PLUGIN, who + ": `" + field + "` must be 1 .. " + String(limit) + " bytes")
    var b = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    for i in range(n):
        if b[i] < 32 or b[i] == 127:
            raise fail(OMX_E_PLUGIN, who + ": `" + field + "` holds a control character")
    return _copy_text(p, n)


def _valid_name(p: Int) -> String:
    """The name when it is 1 .. 64 of [a-z0-9_], else ""."""
    if p == 0:
        return String()
    var n = _c_len(p, MAX_NAME)
    if n == 0 or n > MAX_NAME:
        return String()
    var b = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    for i in range(n):
        var c = b[i]
        if not ((c >= 97 and c <= 122) or (c >= 48 and c <= 57) or c == 95):
            return String()
    return _copy_text(p, n)


def _printable(p: Int, limit: Int) -> String:
    """A C string for a message, whatever it holds: at most `limit` bytes, non-printable bytes as `?`."""
    if p == 0:
        return _own("NULL")
    var n = _c_len(p, limit)
    var b = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    var out = List[UInt8]()
    for i in range(min(n, limit)):
        var c = b[i]
        out.append(c if c >= 32 and c < 127 else UInt8(63))
    return String(unsafe_from_utf8=Span(out))


@fieldwise_init
struct PluginEntry(Copyable, Movable):
    """One registered plugin: its descriptor's address and the facts checked when it was registered (copies)."""
    var addr: Int           # the descriptor (const omx_plugin *): what omx_plugin_find returns
    var kind: Int32
    var name: String
    var version: String
    var abi: Int32
    var size: Int
    var caps: UInt64
    var source: String      # "builtin" | "library" | "registered"
    var path: String        # the library's real path ("" otherwise)
    var model_id: String    # embedder facts ("" / 0 otherwise)
    var dim: Int
    var normalized: Int
    var codecs: String      # decoder facts
    var json: Int           # its info JSON, a malloc'd C string kept for the process
    var lock: Int           # its call mutex (pthread_mutex_t *, kept for the process); 0 when it declares OMX_CAP_THREAD_SAFE


@fieldwise_init
struct Refusal(Copyable, Movable):
    """A plugin or library the registry refused, with the reason (listed by plugin_registry_json)."""
    var path: String        # the library ("" for an in-process registration)
    var kind: Int32         # 0 when unknown
    var name: String        # "" when unknown
    var reason: String


def _reason(e: Error) -> String:
    """A refusal's text for the listing: the message without its code (and the hint after it, when there is one)."""
    var f = failure(e, OMX_E_PLUGIN)
    return f.message + (String(" (hint: ") + f.hint + ")" if f.hint.byte_length() > 0 else String())


def _check_descriptor(addr: Int, source: String, path: String) raises -> PluginEntry:
    """The facts of descriptor `addr`, or the reason it breaks the contract (OMX_E_PLUGIN). `source` "library" requires the kind's
    whole table; an in-process registration may be header-only (size == sizeof(omx_plugin): a front end runs it)."""
    var where_ = String(" from `") + path + "`" if path.byte_length() > 0 else String()
    if addr == 0:
        raise fail(OMX_E_PLUGIN, "a NULL plugin descriptor" + where_)
    var size = _word(addr)
    var vname = _valid_name(_word(addr + _OFF_NAME)) if size >= HEADER_SIZE else String()
    var shown = String("?")
    if vname.byte_length() > 0:
        shown = vname.copy()
    var who = String("plugin `") + shown + "`" + where_
    if size < HEADER_SIZE:
        raise fail(OMX_E_PLUGIN, who + ": its size " + String(size) + " is smaller than the omx_plugin header (" + String(HEADER_SIZE) +
                   " bytes)", hint="set size = sizeof(the kind's struct) from include/omxcore_robot.h")
    var abi = _half(addr + _OFF_ABI)
    var kind = _half(addr + _OFF_KIND)
    if abi != PLUGIN_ABI_VERSION:
        raise fail(OMX_E_PLUGIN, who + " was built for plugin ABI " + String(abi) + "; this engine speaks plugin ABI " +
                   String(PLUGIN_ABI_VERSION), hint="rebuild the plugin against this engine's include/omxcore_robot.h")
    var kn = kind_name(kind)
    if kn.byte_length() == 0:
        raise fail(OMX_E_PLUGIN, who + ": kind " + String(kind) + " is not OMX_PLUGIN_EMBEDDER (1), OMX_PLUGIN_READER (2) or OMX_PLUGIN_DECODER (3)")
    var named = kn + " " + who
    who = named^
    if vname.byte_length() == 0:
        raise fail(OMX_E_PLUGIN, who + ": its name `" + _printable(_word(addr + _OFF_NAME), MAX_NAME + 8) +
                   "` is not 1 .. 64 characters of a-z, 0-9 and _")
    var version = _plugin_text(_word(addr + _OFF_VERSION), MAX_VERSION, "version", who)
    var caps = _uword(addr + _OFF_CAPS)
    var full = kind_size(kind)
    var has_table = size >= full
    if not has_table and (size != HEADER_SIZE or source == "library"):
        raise fail(OMX_E_PLUGIN, who + ": its size " + String(size) + " is smaller than the " + kn + "'s descriptor (omx_" + kn + ", " +
                   String(full) + " bytes in plugin ABI 1)", hint="set size = sizeof(omx_" + kn + ")")
    var model_id = String()
    var dim = 0
    var normalized = 0
    var codecs = String()
    if has_table:
        if kind == KIND_EMBEDDER:
            model_id = _plugin_text(_word(addr + _OFF_MODEL_ID), MAX_MODEL_ID, "info.model_id", who)
            dim = _word(addr + _OFF_DIM)
            if dim < 1 or dim > 65536:
                raise fail(OMX_E_PLUGIN, who + ": info.dim must be 1 .. 65536, not " + String(dim))
            normalized = _word(addr + _OFF_NORMALIZED)
            if normalized != 0 and normalized != 1:
                raise fail(OMX_E_PLUGIN, who + ": info.normalized must be 0 or 1, not " + String(normalized))
            _need(addr, _OFF_EMBED_FRAMES, "embed_frames", who)
            if caps & CAP_TEXT != 0:
                _need(addr, _OFF_EMBED_TEXT, "embed_text", who, " (it declares OMX_CAP_TEXT)")
        elif kind == KIND_READER:
            _need(addr, 56, "probe", who)
            _need(addr, 64, "open", who)
            _need(addr, 72, "info", who)
            _need(addr, 80, "table", who)
            if caps & CAP_OWN_FRAMES != 0:
                _need(addr, 88, "decode", who, " (it declares OMX_CAP_OWN_FRAMES)")
                _need(addr, 96, "frame_size", who, " (it declares OMX_CAP_OWN_FRAMES)")
            _need(addr, 104, "close", who)
        else:
            codecs = _plugin_text(_word(addr + 56), MAX_CODECS, "codecs", who)
            _need(addr, 64, "open", who)
            _need(addr, 72, "send", who)
            _need(addr, 80, "receive", who)
            _need(addr, 88, "flush", who)
            _need(addr, 96, "close", who)
            if caps & (CAP_HOST_OUTPUT | CAP_DEVICE_OUTPUT) == 0:
                raise fail(OMX_E_PLUGIN, who + ": a decoder declares OMX_CAP_HOST_OUTPUT, OMX_CAP_DEVICE_OUTPUT or both")
    var e = PluginEntry(addr, kind, _own(vname), _own(version), abi, size, caps, _own(source), _own(path), _own(model_id), dim,
                        normalized, _own(codecs), 0, 0)
    e.json = _c_copy(utf8_clean(_info_json(e)))
    return e^


def _need(addr: Int, off: Int, field: String, who: String, why: String = "") raises:
    if _word(addr + off) == 0:
        raise fail(OMX_E_PLUGIN, who + ": its `" + field + "` function is NULL" + why)


def _info_json(e: PluginEntry) -> String:
    var s = String("{\"kind\": ") + json_string(kind_name(e.kind)) + ", \"name\": " + json_string(e.name) + ", \"version\": " + \
            json_string(e.version) + ", \"abi\": " + String(e.abi) + ", \"size\": " + String(e.size) + ", \"caps\": ["
    var names = cap_names(e.caps)
    for i in range(len(names)):
        s += (", " if i > 0 else "") + json_string(names[i])
    s += "], \"caps_bits\": " + String(e.caps) + ", \"source\": " + json_string(e.source) + ", \"path\": " + \
         (json_string(e.path) if e.path.byte_length() > 0 else String("null")) + ", \"table\": " + \
         ("true" if e.size >= kind_size(e.kind) else "false")
    if e.kind == KIND_EMBEDDER and e.size >= EMBEDDER_SIZE:
        s += ", \"model_id\": " + json_string(e.model_id) + ", \"dim\": " + String(e.dim) + ", \"normalized\": " + \
             ("true" if e.normalized == 1 else "false")
    if e.kind == KIND_DECODER and e.codecs.byte_length() > 0:
        s += ", \"codecs\": " + json_string(e.codecs)
    return s + "}"


def _c_copy(s: String) -> Int:
    """A malloc'd NUL-terminated copy, kept for the process (0 when malloc fails)."""
    var n = s.byte_length()
    var p = external_call["malloc", Int](n + 1)
    if p == 0:
        return 0
    var dst = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    var src = s.unsafe_ptr()
    for i in range(n):
        dst[i] = src[i]
    dst[n] = 0
    return p


def utf8_clean(s: String) -> String:
    """`s` with every byte that is not part of a well-formed UTF-8 sequence replaced by U+FFFD: file names are bytes, and the
    registry's JSON must be valid UTF-8 for its readers."""
    var b = s.as_bytes()
    var n = len(b)
    var out = List[UInt8](capacity=n + 1)
    var i = 0
    while i < n:
        var c = Int(b[i])
        if c < 0x80:
            out.append(b[i])
            i += 1
            continue
        var need = 0
        var lo = 0x80
        var hi = 0xBF
        if c >= 0xC2 and c <= 0xDF:
            need = 1
        elif c >= 0xE0 and c <= 0xEF:
            need = 2
            if c == 0xE0:
                lo = 0xA0
            elif c == 0xED:
                hi = 0x9F
        elif c >= 0xF0 and c <= 0xF4:
            need = 3
            if c == 0xF0:
                lo = 0x90
            elif c == 0xF4:
                hi = 0x8F
        var ok = need > 0 and i + need < n
        if ok:
            for k in range(1, need + 1):
                var d = Int(b[i + k])
                var a = lo if k == 1 else 0x80
                var z = hi if k == 1 else 0xBF
                if d < a or d > z:
                    ok = False
                    break
        if ok:
            for k in range(need + 1):
                out.append(b[i + k])
            i += need + 1
        else:
            out.append(0xEF)
            out.append(0xBF)
            out.append(0xBD)
            i += 1
    return String(unsafe_from_utf8=Span(out))


def _new_mutex() -> Int:
    """A default (non-recursive) pthread mutex kept for the process."""
    var m = external_call["calloc", Int](1, 128)          # pthread_mutex_t: 40 bytes on Linux, 64 on macOS
    if m != 0:
        _ = _mutex_init(m, 0)
    return m


# ---- the registry (one a process) ------------------------------------------------------------------------------

struct Registry(Movable):
    var entries: List[PluginEntry]
    var refused: List[Refusal]
    var libraries: List[String]     # real paths of the libraries registered: each is read once (a refused one is read again)
    var dirs: List[String]          # the folders the scan read, in order
    var ready: Bool                 # the core's built-ins and the scan done
    var declared: Int               # entries [0, declared) came from plugin_builtin
    var gone: List[Int]             # call mutexes of the plugins a late plugin_builtin put out: a call begun before may still hold one
    var busy: Bool                  # inside a library's dlopen / entry call (a re-entrant call is refused)
    var generation: Int             # bumped by every change: the cached report is rebuilt after one
    var report: Int                 # plugin_registry_json's C string (old ones are kept: a caller may still read them)
    var report_gen: Int

    def __init__(out self):
        self.entries = List[PluginEntry]()
        self.refused = List[Refusal]()
        self.libraries = List[String]()
        self.dirs = List[String]()
        self.ready = False
        self.declared = 0
        self.gone = List[Int]()
        self.busy = False
        self.generation = 0
        self.report = 0
        self.report_gen = -1


comptime _RegP = Pointer[Registry, MutAnyOrigin]
comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]


def _registry_init() -> _OPQ:
    var block = unsafe_alloc[Int](2)
    var mem = unsafe_alloc[Registry](1)
    mem.unsafe_write(Registry())
    block[0] = Int(mem)
    var mutex = external_call["calloc", Int](1, 128)       # pthread_mutex_t: 40 bytes on Linux, 64 on macOS
    var attr = external_call["calloc", Int](1, 64)
    _ = _mutexattr_init(attr)
    comptime if CompilationTarget.is_macos():
        _ = _mutexattr_settype(attr, 2)     # PTHREAD_MUTEX_RECURSIVE
    else:
        _ = _mutexattr_settype(attr, 1)
    _ = _mutex_init(mutex, attr)
    block[1] = mutex
    return _OPQ(ptr_at[Pointer[NoneType, MutUntrackedOrigin]](Int(block)))


def _registry_keep(p: _OPQ):
    pass                                                    # kept for the process: descriptors and strings handed out stay valid


def _block() -> Int:
    return Int(_get_global["OMXCORE_PLUGIN_REGISTRY", _registry_init, _registry_keep]().value())


def _lock() raises -> _RegP:
    """Locks the registry and refuses a call made from inside a plugin library's load."""
    var b = _block()
    var mutex = ptr_at[Pointer[Int, MutUntrackedOrigin]](b + 8)[]
    _ = _mutex_lock(mutex)
    var r = ptr_at[_RegP](ptr_at[Pointer[Int, MutUntrackedOrigin]](b)[])
    if r[].busy:
        _ = _mutex_unlock(mutex)
        raise fail(OMX_E_PLUGIN, "the plugin registry was called from inside a plugin library while it is being loaded (its "
                   "constructor or omx_plugin_entry): refused", hint="return the entries from omx_plugin_entry instead")
    return r


def _enter() raises -> _RegP:
    """`_lock`, and the registry filled on first use."""
    var r = _lock()
    if not r[].ready:
        r[].ready = True
        _add_nvdec(r)
        _scan(r)
    return r


def _leave():
    var b = _block()
    _ = _mutex_unlock(ptr_at[Pointer[Int, MutUntrackedOrigin]](b + 8)[])


def _builtin(kind: Int32, name: String, version: String, caps: UInt64) -> Int:
    """A header-only descriptor in memory kept for the process."""
    var p = external_call["calloc", Int](1, HEADER_SIZE)
    var w = ptr_at[Pointer[Int64, MutUntrackedOrigin]](p)
    w[] = Int64(HEADER_SIZE)
    ptr_at[Pointer[Int32, MutUntrackedOrigin]](p + _OFF_ABI)[] = PLUGIN_ABI_VERSION
    ptr_at[Pointer[Int32, MutUntrackedOrigin]](p + _OFF_KIND)[] = kind
    ptr_at[Pointer[Int, MutUntrackedOrigin]](p + _OFF_NAME)[] = _c_copy(name)
    ptr_at[Pointer[Int, MutUntrackedOrigin]](p + _OFF_VERSION)[] = _c_copy(version)
    ptr_at[Pointer[UInt64, MutUntrackedOrigin]](p + _OFF_CAPS)[] = caps
    return p


def _add_nvdec(r: _RegP):
    try:
        var nv = _check_descriptor(_builtin(KIND_DECODER, NVDEC, "builtin (NVIDIA NVDEC, av01,avc1,avc3,hvc1,hev1)", CAP_DEVICE_OUTPUT),
                                   "builtin", String())
        nv.codecs = _own(NVDEC_CODECS)                    # a header-only entry has no table to read it from (F-240)
        nv.json = _c_copy(_info_json(nv))
        _add(r, nv^)
    except e:
        r[].refused.append(Refusal(String(), 0, String(), _reason(e)))


def _source_label(e: PluginEntry) -> String:
    if e.source == "library":
        return "`" + e.path + "`"
    if e.source == "builtin":
        return _own("the engine (built in)")
    return _own("an in-process registration")


def _add(r: _RegP, var e: PluginEntry) raises:
    """Registers `e` unless its (kind, name) is taken (OMX_E_PLUGIN naming both)."""
    for i in range(len(r[].entries)):
        ref old = r[].entries[i]
        if old.kind == e.kind and old.name == e.name:
            var from_ = String(" from `") + e.path + "`" if e.path.byte_length() > 0 else String()
            raise fail(OMX_E_PLUGIN, kind_name(e.kind) + " plugin `" + e.name + "`" + from_ + " is a duplicate: a " + kind_name(e.kind) +
                       " plugin of that name is already registered from " + _source_label(old) + ": refused",
                       hint="rename one of them, or remove one from " + PATH_VAR + " (the first one found wins)")
        if old.addr == e.addr:
            raise fail(OMX_E_PLUGIN, kind_name(e.kind) + " plugin `" + e.name + "`: this descriptor is already registered (as `" +
                       old.name + "`)")
    if e.caps & CAP_THREAD_SAFE == 0:
        e.lock = _new_mutex()
        if e.lock == 0:
            raise fail(OMX_E_PLUGIN, kind_name(e.kind) + " plugin `" + e.name + "`: out of memory")
    r[].entries.append(e^)
    r[].generation += 1


def _dirname(p: String) -> String:
    var slash = p.rfind("/").or_else(-1)
    if slash > 0:
        return String(p[byte=:slash])
    return _own("/")


def _anchor():
    """A function of this binary, for dladdr."""
    pass


def _library_dir() -> String:
    """The folder of the binary this code is in (libomxcore_robot.so, or `mx`), by dladdr; "" when unknown."""
    var f = _anchor
    var code = Pointer(to=f).unsafe_bitcast[Int]()[]     # lifetime: ok (the code address, read at once)
    var info = external_call["calloc", Int](4, 8)          # Dl_info: dli_fname, dli_fbase, dli_sname, dli_saddr
    if info == 0:
        return String()
    var ok = external_call["dladdr", Int32](code, info)
    var fname = _word(info)
    external_call["free", NoneType](info)
    if ok == 0 or fname == 0:
        return String()
    var n = _c_len(fname, 4096)
    if n == 0 or n > 4096:
        return String()
    var path = _copy_text(fname, n)
    if not path.startswith("/"):                         # F-239: a library loaded by a relative path (dlopen("build/lib...so")): dladdr
        try:                                             # gives that path; resolved against the working directory (the one it was
            path = realpath(path)                        # loaded from, unless the process changed it since)
        except:
            return String()
        if not path.startswith("/"):
            return String()
    try:
        return _dirname(realpath(path))
    except:
        return _dirname(path)


def _getuid() -> Int:
    return Int(external_call["getuid", UInt32]())


def _octal(m: Int) -> String:
    var out = String()
    var v = m
    for _ in range(4):
        var longer = String(v % 8) + out
        out = longer^
        v //= 8
    return out


def _trust_problem(p: String, what: String) -> String:
    """Why `p` (a folder to scan or a library file) must not be opened, or "" when it may. Opening a library runs its
    constructors before any check, so this is the only gate: a file (and a link naming it) owned by you or root and not
    writable by group or others; a folder owned by you or root, not writable by group or others unless sticky (a /tmp-like
    folder: others may add files there but each is then judged by its own owner)."""
    var uid = _getuid()
    var mode: Int
    var owner: Int
    try:
        var st = stat(p)
        mode = Int(st.st_mode)
        owner = Int(st.st_uid)
    except:
        return what + " `" + p + "` cannot be inspected (stat failed): refused"
    if owner != uid and owner != 0:
        return (what + " `" + p + "` is owned by uid " + String(owner) + ", neither you (uid " + String(uid) +
                ") nor root: refused (whoever owns it could change what the engine runs)")
    var is_dir = (mode & 0o170000) == 0o040000
    var sticky = (mode & 0o1000) != 0
    if mode & 0o022 != 0 and not (is_dir and sticky):
        return (what + " `" + p + "` is writable by group or others (mode " + _octal(mode & 0o7777) +
                "): refused (anyone who can write there could run code in this process; chmod go-w)")
    if not is_dir:
        try:
            var ln = lstat(p)
            var lmode = Int(ln.st_mode)
            if (lmode & 0o170000) == 0o120000 and Int(ln.st_uid) != uid and Int(ln.st_uid) != 0:
                return (what + " `" + p + "` is a link owned by uid " + String(Int(ln.st_uid)) +
                        ", neither you nor root: refused")
        except:
            return what + " `" + p + "` cannot be inspected (lstat failed): refused"
    return String()


def _env_entries() -> List[String]:
    """OMXCORE_PLUGIN_PATH's non-empty entries, in order (relative ones included: the scan refuses them)."""
    var out = List[String]()
    var env = getenv(PATH_VAR)
    if env.byte_length() > 0:
        for part in env.split(":"):
            var d = String(part)
            if d.byte_length() > 0:
                out.append(d)
    return out^


def is_checkout(root: String) -> Bool:
    """`root` is an omxcore source checkout: include/omxcore_robot.h, plugins/ and a `.git` (a folder, or a worktree's file).
    The header and plugins/ alone also match a conda / pixi prefix that installs the header; no installed prefix has a .git."""
    return isfile(root + "/include/omxcore_robot.h") and isdir(root + "/plugins") and exists(root + "/.git")


def search_path() -> List[String]:
    """The folders the scan reads, in order: OMXCORE_PLUGIN_PATH's absolute ones, then <library folder>/omxcore/plugins, then a
    checkout's plugins/*/build (those that exist). Relative entries of OMXCORE_PLUGIN_PATH are not here: the scan refuses them."""
    var out = List[String]()
    for d in _env_entries():
        if d.startswith("/"):
            out.append(d)
    var lib = _library_dir()
    if lib.byte_length() > 0:
        out.append(lib + "/omxcore/plugins")
        var root = _dirname(lib)
        if is_checkout(root):
            try:
                var names = listdir(root + "/plugins")
                sort(names)
                for name in names:
                    var d = root + "/plugins/" + name + "/build"
                    if isdir(d):
                        out.append(d)
            except:
                pass
    return out^


def _scan(r: _RegP):
    for d in _env_entries():
        if not d.startswith("/"):
            r[].refused.append(Refusal(_own(d), 0, String(), PATH_VAR + " entry `" + d + "` is a relative folder (it would be "
                               "read against the current directory): refused, nothing in it is loaded; use an absolute path"))
            r[].generation += 1
    var dirs = search_path()
    for d in dirs:
        r[].dirs.append(d)
        if not isdir(d):
            continue
        var why = _trust_problem(d, "plugin folder")
        if why.byte_length() > 0:
            r[].refused.append(Refusal(_own(d), 0, String(), why))
            r[].generation += 1
            continue
        var names: List[String]
        try:
            names = listdir(d)
        except:
            continue
        sort(names)
        for name in names:
            if not (name.endswith(".so") or name.endswith(".dylib")):
                continue
            var p = d + "/" + name
            if not isfile(p):
                continue
            try:
                _load(r, p)
            except e:
                r[].refused.append(Refusal(p, 0, String(), _reason(e)))
                r[].generation += 1


comptime _EntryFn = def(Int32, Pointer[Int64, MutAnyOrigin]) thin abi("C") -> Int


def _load(r: _RegP, path: String) raises:
    """dlopen `path`, call its omx_plugin_entry, check every entry, register them all or none. A library already loaded (same real
    path) is not read again."""
    if not exists(path):
        raise fail(OMX_E_IO, "plugin library `" + path + "` does not exist")
    if not isfile(path):
        raise fail(OMX_E_IO, "plugin library `" + path + "` is not a file")
    var why = _trust_problem(path, "plugin library")
    if why.byte_length() > 0:
        raise fail(OMX_E_PLUGIN, why)
    var real = realpath(path)
    for i in range(len(r[].libraries)):
        if r[].libraries[i] == real:
            return
    if real != path:
        why = _trust_problem(real, "plugin library")
        if why.byte_length() > 0:
            raise fail(OMX_E_PLUGIN, why)
    r[].busy = True
    # RTLD_LOCAL, not OwnedDLHandle's default (RTLD_GLOBAL): a global library's symbols bind every library opened after it, so
    # two plugins exporting `helper` ran the first one's from inside the second. Never closed: its descriptors live on.
    var mem = unsafe_alloc[OwnedDLHandle](1)              # never freed: the library stays loaded for the process
    try:
        mem.unsafe_write(OwnedDLHandle(real, RTLD.NOW | RTLD.LOCAL))
    except e:
        mem.unsafe_free()
        r[].busy = False
        raise fail(OMX_E_PLUGIN, "plugin library `" + real + "` could not be loaded: " + String(e))
    var sym = mem[].get_symbol[_EntryFn](ENTRY_SYMBOL)
    if not sym:
        r[].busy = False
        raise fail(OMX_E_PLUGIN, "`" + real + "` is not an omxcore plugin: it exports no `" + ENTRY_SYMBOL + "` function",
                   hint="export const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count) (docs/c-api.md, Plugins)")
    var f: Int = Int(sym.value())
    var entry = Pointer(to=f).unsafe_bitcast[_EntryFn]()[]  # lifetime: ok (read at once)
    var count: Int64 = -1
    var arr = entry(PLUGIN_ABI_VERSION, ptr_at[Pointer[Int64, MutAnyOrigin]](Int(Pointer(to=count))))
    r[].busy = False
    if count < 0 or count > Int64(MAX_ENTRIES):
        raise fail(OMX_E_PLUGIN, "`" + real + "`: " + ENTRY_SYMBOL + " wrote count " + String(count) + " (0 .. " + String(MAX_ENTRIES) +
                   " allowed)")
    if arr == 0 or count == 0:
        raise fail(OMX_E_PLUGIN, "`" + real + "`: " + ENTRY_SYMBOL + " returned no plugin for host plugin ABI " + String(PLUGIN_ABI_VERSION),
                   hint="the library may serve another engine version: rebuild it against this engine's include/omxcore_robot.h")
    var found = List[PluginEntry]()
    for i in range(Int(count)):
        var e = _check_descriptor(_word(arr + 8 * i), "library", real)
        for j in range(len(found)):
            if found[j].kind == e.kind and found[j].name == e.name:
                raise fail(OMX_E_PLUGIN, kind_name(e.kind) + " plugin `" + e.name + "` from `" + real + "` is listed twice by " + ENTRY_SYMBOL)
        found.append(e^)
    for j in range(len(found)):            # all or none: check every duplicate against the registry first
        for i in range(len(r[].entries)):
            ref old = r[].entries[i]
            if old.kind == found[j].kind and old.name == found[j].name:
                raise fail(OMX_E_PLUGIN, kind_name(old.kind) + " plugin `" + old.name + "` from `" + real + "` is a duplicate: a " +
                           kind_name(old.kind) + " plugin of that name is already registered from " + _source_label(old) + ": refused",
                           hint="rename one of them, or remove one from " + PATH_VAR + " (the first one found wins)")
    for j in range(len(found)):
        _add(r, found[j].copy())
    r[].libraries.append(real)


# ---- the public calls (each locks the registry) -----------------------------------------------------------------

def plugin_builtin(kind: Int32, name: String, version: String, caps: UInt64) raises:
    """Declares a plugin that code compiled into this program runs itself (F-310): listed as "builtin", ahead of the core's own, in the
    order declared. Declaring it again does nothing. Declare before the registry's first use; declared later it still wins: the plugin
    that took the name in the meantime leaves the registry then and is listed as refused (its descriptor stays valid; the other plugins
    of its library stay)."""
    if kind == KIND_DECODER and name == NVDEC:                  # before anything is made: the core adds it only on first use
        raise fail(OMX_E_PLUGIN, "built-in plugin `" + name + "` is one of the core's own names")
    var r = _lock()
    try:
        for i in range(r[].declared):
            if r[].entries[i].kind == kind and r[].entries[i].name == name:
                _leave()
                return
        var e = _check_descriptor(_builtin(kind, name, version, caps), "builtin", String())
        if e.caps & CAP_THREAD_SAFE == 0:
            e.lock = _new_mutex()
            if e.lock == 0:
                raise fail(OMX_E_PLUGIN, "built-in plugin `" + name + "`: out of memory")
        for i in range(len(r[].entries)):
            ref old = r[].entries[i]
            if old.kind == kind and old.name == name:
                if old.lock != 0:
                    r[].gone.append(old.lock)
                r[].refused.append(Refusal(_own(old.path), kind, _own(name), kind_name(kind) + " plugin `" + name + "` from " + _source_label(old) +
                                           " is a duplicate: the name is built in: refused"))
                _ = r[].entries.pop(i)
                break
        r[].entries.insert(r[].declared, e^)
        r[].declared += 1
        r[].generation += 1
    except err:
        _leave()
        raise err^
    _leave()


def _check_kind(kind: Int32, any_ok: Bool, what: String) raises:
    if kind == 0 and any_ok:
        return
    if kind_name(kind).byte_length() == 0:
        raise fail(OMX_E_ARG, what + ": kind " + String(kind) + " is not OMX_PLUGIN_EMBEDDER (1), OMX_PLUGIN_READER (2) or " +
                   "OMX_PLUGIN_DECODER (3)" + (String(" or 0 (every kind)") if any_ok else String()))


def plugin_register(addr: Int) raises:
    """Registers an in-process descriptor (C programs that link a plugin; Python's adapters). It must stay valid for the process."""
    var r = _enter()
    try:
        var e = _check_descriptor(addr, "registered", String())
        _add(r, e^)
    except err:
        if addr != 0:
            var n = String()
            var k = Int32(0)
            if _word(addr) >= HEADER_SIZE:
                n = _valid_name(_word(addr + _OFF_NAME))
                var k0 = _half(addr + _OFF_KIND)
                if k0 >= KIND_EMBEDDER and k0 <= KIND_DECODER:
                    k = k0
            r[].refused.append(Refusal(String(), k, n, _reason(err)))
            r[].generation += 1
        _leave()
        raise err
    _leave()


def plugin_load(path: String) raises:
    """Loads a plugin library (every entry it returns, or none); a library already loaded is not read again."""
    var r = _enter()
    try:
        _load(r, path)
    except err:
        r[].refused.append(Refusal(path, 0, String(), _reason(err)))
        r[].generation += 1
        _leave()
        raise err
    _leave()


def plugin_count(kind: Int32) raises -> Int:
    _check_kind(kind, True, "omx_plugin_count")
    var r = _enter()
    var n = 0
    for i in range(len(r[].entries)):
        if kind == 0 or r[].entries[i].kind == kind:
            n += 1
    _leave()
    return n


def plugin_at(kind: Int32, index: Int) raises -> Int:
    """The descriptor of the `index`-th plugin of `kind` (0: every kind) in registration order."""
    _check_kind(kind, True, "omx_plugin_at")
    var r = _enter()
    var n = 0
    for i in range(len(r[].entries)):
        if kind == 0 or r[].entries[i].kind == kind:
            if n == index:
                var a = r[].entries[i].addr
                _leave()
                return a
            n += 1
    _leave()
    raise fail(OMX_E_ARG, "omx_plugin_at: index " + String(index) + " is past the " + String(n) + " " +
               (kind_name(kind) + " " if kind != 0 else String()) + "plugins registered")


def plugin_find(kind: Int32, name: String) raises -> Int:
    _check_kind(kind, False, "omx_plugin_find")
    var r = _enter()
    var have = String()
    for i in range(len(r[].entries)):
        ref e = r[].entries[i]
        if e.kind == kind:
            if e.name == name:
                var a = e.addr
                _leave()
                return a
            have += (", " if have.byte_length() > 0 else "") + e.name
    var dirs = String()
    for d in r[].dirs:
        dirs += (":" if dirs.byte_length() > 0 else "") + d
    _leave()
    if have.byte_length() == 0:
        have = String("none")
    if dirs.byte_length() == 0:
        dirs = String("no folder")
    raise fail(OMX_E_PLUGIN, "no " + kind_name(kind) + " plugin `" + name + "` is registered (" + kind_name(kind) + "s: " +
               have + "; libraries searched in " + dirs + ")",
               hint="put the plugin's library in a folder of " + PATH_VAR + ", or call omx_plugin_load(path)")


def plugin_info_json(addr: Int) raises -> Int:
    """The registered descriptor's facts as JSON (a C string kept for the process)."""
    var r = _enter()
    for i in range(len(r[].entries)):
        if r[].entries[i].addr == addr:
            var j = r[].entries[i].json
            _leave()
            if j == 0:
                raise fail(OMX_E_PLUGIN, "omx_plugin_info_json: out of memory")
            return j
    _leave()
    raise fail(OMX_E_ARG, "omx_plugin_info_json: that address is no registered plugin (take it from omx_plugin_find or omx_plugin_at)")


def plugin_registry_json() raises -> Int:
    """The whole registry as JSON: {"abi", "search_path": [...], "plugins": [info...], "refused": [{"path", "kind", "name",
    "reason"}]}. A C string kept for the process (a new one after each change)."""
    var r = _enter()
    if r[].report_gen != r[].generation or r[].report == 0:
        var s = String("{\"abi\": ") + String(PLUGIN_ABI_VERSION) + ", \"search_path\": ["
        for i in range(len(r[].dirs)):
            s += (", " if i > 0 else "") + json_string(r[].dirs[i])
        s += "], \"plugins\": ["
        for i in range(len(r[].entries)):
            s += (", " if i > 0 else "") + _info_json(r[].entries[i])
        s += "], \"refused\": ["
        for i in range(len(r[].refused)):
            ref f = r[].refused[i]
            # each piece in its own statement: a kind_name() literal inside a conditional expression came out with the wrong length
            var path_j = String("null")
            if f.path.byte_length() > 0:
                path_j = json_string(f.path)
            var kind_j = _kind_json(f.kind)
            var name_j = String("null")
            if f.name.byte_length() > 0:
                name_j = json_string(f.name)
            s += (", " if i > 0 else "") + "{\"path\": " + path_j + ", \"kind\": " + kind_j + ", \"name\": " + name_j + \
                 ", \"reason\": " + json_string(f.reason) + "}"
        s += "]}"
        r[].report = _c_copy(utf8_clean(s))
        r[].report_gen = r[].generation
    var p = r[].report
    _leave()
    if p == 0:
        raise fail(OMX_E_PLUGIN, "omx_plugin_registry_json: out of memory")
    return p


def plugin_call_begin(addr: Int) raises -> Int:
    """Call before any function of the registered plugin at `addr` (and plugin_call_end after it): a plugin without
    OMX_CAP_THREAD_SAFE is called by one thread at a time, so this takes its mutex (the calling thread waits for another's call
    to end). Returns the token for plugin_call_end (0 when the plugin is thread safe: nothing is held). OMX_E_ARG when `addr` is
    no registered plugin. Not re-entrant: a plugin function that calls the same plugin through the engine deadlocks."""
    var r = _enter()
    var m = -1
    for i in range(len(r[].entries)):
        if r[].entries[i].addr == addr:
            m = r[].entries[i].lock
            break
    _leave()
    if m < 0:
        raise fail(OMX_E_ARG, "plugin_call_begin: that address is no registered plugin")
    if m != 0:
        with gpu_turn_down():                      # whoever holds the plugin may be waiting for the turn on the GPU (F-280)
            _ = _mutex_lock(m)
    return m


def plugin_call_end(token: Int):
    """Ends a call begun with plugin_call_begin (releases the plugin's mutex when one was taken)."""
    if token != 0:
        _ = _mutex_unlock(token)


def plugin_call_token_known(token: Int) raises -> Bool:
    """Whether `token` is 0 or a mutex plugin_call_begin hands out (for omx_plugin_call_end, which must not unlock other memory)."""
    if token == 0:
        return True
    var r = _enter()
    var known = False
    for i in range(len(r[].entries)):
        if r[].entries[i].lock == token:
            known = True
            break
    for i in range(len(r[].gone)):
        known = known or r[].gone[i] == token
    _leave()
    return known

# ---- decoders for the decode path (F-240) -------------------------------------------------------------------------

@fieldwise_init
struct DecoderEntry(Copyable, Movable):
    """A registered decoder, as the engine's decode path chooses among them (video/decoder.mojo)."""
    var addr: Int           # the descriptor (const omx_decoder *)
    var name: String
    var codecs: String      # comma-separated sample entries ("av01")
    var caps: UInt64
    var table: Bool         # its size covers omx_decoder's table (a header-only entry is run by the engine: the built-in nvdec)
    var source: String


def decoder_entries() raises -> List[DecoderEntry]:
    """Every registered decoder in registration order (built-ins first, then libraries in the scan's order), copied out."""
    var r = _enter()
    var out = List[DecoderEntry]()
    for i in range(len(r[].entries)):
        ref e = r[].entries[i]
        if e.kind == KIND_DECODER:
            out.append(DecoderEntry(e.addr, _own(e.name), _own(e.codecs), e.caps, e.size >= DECODER_SIZE, _own(e.source)))
    _leave()
    return out^


def decodes(codecs: String, codec: String) -> Bool:
    """Is `codec` one of the comma-separated `codecs` (spaces around a name ignored)?"""
    for part in codecs.split(","):
        if String(String(part).strip()) == codec:
            return True
    return False


def plugin_entry(addr: Int, kind: Int32) raises -> PluginEntry:
    """F-239: the facts the registry checked for the registered descriptor `addr` of `kind` (a copy), for a pipeline about to call its
    table. OMX_E_PLUGIN when the address is no registered plugin of that kind, or its descriptor is header-only (no table to call)."""
    var r = _enter()
    for i in range(len(r[].entries)):
        if r[].entries[i].addr == addr:
            var e = r[].entries[i].copy()
            _leave()
            if e.kind != kind:
                raise fail(OMX_E_PLUGIN, kind_name(e.kind) + " plugin `" + e.name + "` is not of kind " + kind_name(kind))
            if e.size < kind_size(kind):
                raise fail(OMX_E_PLUGIN, kind_name(e.kind) + " plugin `" + e.name + "` has no function table (a header-only " +
                           "descriptor): the engine cannot call it")
            return e^
    _leave()
    raise fail(OMX_E_PLUGIN, "that " + kind_name(kind) + " descriptor is not registered: the engine calls only plugins it has checked",
               hint="omx_plugin_register(&descriptor) first, or take it from omx_plugin_find / omx_plugin_at")


# ---- readers and calls into any plugin (F-241) ----------------------------------------------------------------------

@fieldwise_init
struct ReaderEntry(Copyable, Movable):
    """A registered dataset reader, as the engine's dataset opening chooses among them (robot/readers/)."""
    var addr: Int           # the descriptor (const omx_reader *)
    var name: String
    var caps: UInt64
    var table: Bool         # its size covers omx_reader's table (a header-only entry is run by the code that declared it)
    var source: String


def reader_entries() raises -> List[ReaderEntry]:
    """Every registered reader in registration order (the built-in ones first), copied out."""
    var r = _enter()
    var out = List[ReaderEntry]()
    for i in range(len(r[].entries)):
        ref e = r[].entries[i]
        if e.kind == KIND_READER:
            out.append(ReaderEntry(e.addr, _own(e.name), e.caps, e.size >= READER_SIZE, _own(e.source)))
    _leave()
    return out^


comptime _FnLastError = def(Int) thin abi("C") -> Int
comptime MAX_PLUGIN_MESSAGE = 4096   # bytes of a plugin's last_error read (its memory: never read unbounded)


def plugin_message(addr: Int) -> String:
    """The plugin's last_error(self) after a failing call: at most MAX_PLUGIN_MESSAGE bytes, made valid UTF-8, one line; "" when
    it gives none. Call it inside the same plugin_call_begin / end as the failing call (another call may replace it)."""
    var f = _word(addr + _OFF_LAST_ERROR)
    if f == 0:
        return String()
    var a = f
    var p = Pointer(to=a).unsafe_bitcast[_FnLastError]()[](_word(addr + _OFF_SELF))   # lifetime: ok (read at once)
    if p == 0:
        return String()
    var n = external_call["strnlen", Int](p, MAX_PLUGIN_MESSAGE)
    return utf8_clean(_copy_text(p, n)).replace("\n", " ")


def plugin_check(addr: Int, rc: Int32, who: String) raises:
    """Raises for a failing status of a plugin call: the plugin's own code (OMX_E_ARG .. OMX_E_PLUGIN) with its message, or
    OMX_E_PLUGIN for a value outside the contract. `who` names the plugin and the call ("reader `x`: open")."""
    if rc == 0:
        return
    if rc > 0 or rc < -11:
        raise fail(OMX_E_PLUGIN, who + " returned " + String(rc) + ", not a status of the plugin contract (OMX_OK or a negative "
                   "OMX_E_* code): refused")
    var msg = plugin_message(addr)
    raise fail(rc, who + " failed" + (String(": ") + msg if msg.byte_length() > 0 else String()))
