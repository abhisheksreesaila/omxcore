"""F-235: a `SharedTable` out through the Arrow C Data Interface (docs/design/robot-api.md 1.3).

The spec: https://arrow.apache.org/docs/format/CDataInterface.html and CStreamInterface.html. The three structs are written
field by field at the spec's fixed offsets (every field is a pointer or an int64, so there is no padding; tests/c/test_robot_capi.c
checks the offsets with `offsetof` over the header's declarations):

    struct ArrowSchema       72 bytes  format, name, metadata, flags, n_children, children, dictionary, release, private_data
    struct ArrowArray        80 bytes  length, null_count, offset, n_buffers, n_children, buffers, children, dictionary, release, private_data
    struct ArrowArrayStream  40 bytes  get_schema, get_next, get_last_error, release, private_data

A table is a struct array ("+s", one child a column). The engine's kinds, and what crosses (docs/c-api.md has the table):

    INT     int64 "l"                         zero copy (the value slots; offset = the chunk's first row)
    FLOAT   float64 "g"                       zero copy (the slots hold a float64's bits)
    TEXT    dictionary<int64 "l", utf8 "u">   indices zero copy (the codes); the words copied once a call into utf8 (large_utf8 "U"
                                              past 2 GiB of words)
    VECTOR  fixed_size_list<float32, d>       zero copy (the row-major float32 rows; parent offset = the chunk's first row)
    BOOL    boolean "b"                       converted: bits from the 0 / 1 slots
    DATE    date32 "tdD"                      converted: int32 days
    DECIMAL decimal128(18, s) "d:18,s"        converted: 16-byte little-endian integers (the old copy path's type)
    a wide INT / DECIMAL (a total past int64, F-192): decimal128(38, s), from the lower and upper words
Validity bitmaps are the engine's (Arrow's layout already) for every zero-copy column; a converted column of a chunk that does not
start on a byte boundary gets a shifted copy. A column without nulls in the exported rows has no bitmap (null pointer, null_count 0).

Ownership (the spec's release rules): every exported ArrowSchema / ArrowArray node has its own `_Hold` as private_data: the blocks
it allocated (strings, the buffers and children arrays, converted buffers) and, for a node whose buffers point into the engine, a
`SharedTable` copy, an atomic reference that keeps the columns alive after the engine's result and dataset handles are freed. So a
consumer may move a child out and release the parent first (the spec allows it): each node frees only what it holds. A release
callback releases the children and the dictionary that are not released yet, frees its hold and sets its `release` to NULL;
called again on a released struct it does nothing. The consumer may call release from any thread.

No module of robot/ is imported (the core sits below it, scripts/check_robot_layers.py): errors raised here are plain
("out of memory ..."), and the C binding codes them.
"""
from std.ffi import external_call
from std.os import getenv
from std.sys import CompilationTarget
from std.memory import Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from .table import Table, SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, F32_COLUMN, VECTOR_MAX_DIM

comptime SCHEMA_BYTES = 72
comptime ARRAY_BYTES = 80
comptime STREAM_BYTES = 40

# field offsets in 8-byte words
comptime _S_FORMAT = 0
comptime _S_NAME = 1
comptime _S_METADATA = 2
comptime _S_FLAGS = 3
comptime _S_N_CHILDREN = 4
comptime _S_CHILDREN = 5
comptime _S_DICTIONARY = 6
comptime _S_RELEASE = 7
comptime _S_PRIVATE = 8

comptime _A_LENGTH = 0
comptime _A_NULL_COUNT = 1
comptime _A_OFFSET = 2
comptime _A_N_BUFFERS = 3
comptime _A_N_CHILDREN = 4
comptime _A_BUFFERS = 5
comptime _A_CHILDREN = 6
comptime _A_DICTIONARY = 7
comptime _A_RELEASE = 8
comptime _A_PRIVATE = 9

comptime _T_GET_SCHEMA = 0
comptime _T_GET_NEXT = 1
comptime _T_GET_LAST_ERROR = 2
comptime _T_RELEASE = 3
comptime _T_PRIVATE = 4

comptime FLAG_NULLABLE = 2
comptime _ENOMEM: Int32 = 12             # what get_schema / get_next return when an export fails (the stream spec: an errno)
comptime _UTF8_MAX = 2147483647          # utf8's int32 offsets; more bytes of words go out as large_utf8


def _get(p: Int, w: Int) -> Int:
    return Int(Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=p + 8 * w)[])


def _set(p: Int, w: Int, v: Int):
    Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=p + 8 * w)[] = Int64(v)


def _free(p: Int):
    if p != 0:
        external_call["free", NoneType](p)


struct _Blocks(Movable):
    """malloc'd blocks freed with this value: on an error path the blocks of a half-built node go back by themselves."""
    var p: List[Int]

    def __init__(out self):
        self.p = List[Int]()

    def alloc(mut self, n: Int) raises -> Int:
        """`n` zeroed bytes (at least 16, so an empty buffer is never a null pointer), 16-byte aligned (malloc's)."""
        var q = external_call["calloc", Int](1, max(n, 16))
        if q == 0:
            raise Error("out of memory: " + String(n) + " bytes for an Arrow export")
        self.p.append(q)
        return q

    def c_string(mut self, s: String) raises -> Int:
        var n = s.byte_length()
        var q = self.alloc(n + 1)
        var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=q)
        var src = s.unsafe_ptr()
        for i in range(n):
            dst[i] = src[i]
        return q

    def __del__(deinit self):
        for i in range(len(self.p)):
            _free(self.p[i])


struct _Hold(Movable):
    """An exported node's private_data: its blocks, the engine table its buffers point into (None when every buffer is a copy), its
    children (n_kids structs side by side in one block) and its dictionary struct (0 when none)."""
    var blocks: _Blocks
    var table: Optional[SharedTable]
    var kids: Int
    var n_kids: Int
    var dict: Int

    def __init__(out self, var blocks: _Blocks, table: Optional[SharedTable], kids: Int, n_kids: Int, dict: Int):
        self.blocks = blocks^
        self.table = table
        self.kids = kids
        self.n_kids = n_kids
        self.dict = dict


comptime _HoldP = UnsafePointer[_Hold, MutAnyOrigin]


def _hold(var h: _Hold) -> Int:
    var mem = unsafe_alloc[_Hold](1)
    mem.unsafe_write(h^)
    return Int(mem)


def _drop_hold(addr: Int):
    var h = _HoldP(unsafe_from_address=addr)
    _ = h.take_pointee()
    h.free()


# ---- release callbacks (C calls them through the structs' function pointers) -----------------------------------------------

def release_schema(s: Int):
    """`ArrowSchema.release`: the children and dictionary not released yet, then this node's hold; `release` set to NULL."""
    if s == 0 or _get(s, _S_RELEASE) == 0:
        return
    var h = _HoldP(unsafe_from_address=_get(s, _S_PRIVATE))
    for i in range(h[].n_kids):
        release_schema(h[].kids + SCHEMA_BYTES * i)
    if h[].dict != 0:
        release_schema(h[].dict)
    _drop_hold(_get(s, _S_PRIVATE))
    _set(s, _S_RELEASE, 0)
    _set(s, _S_PRIVATE, 0)


def release_array(a: Int):
    """`ArrowArray.release`: as release_schema (dropping the hold may drop the last reference to the engine's table)."""
    if a == 0 or _get(a, _A_RELEASE) == 0:
        return
    var h = _HoldP(unsafe_from_address=_get(a, _A_PRIVATE))
    for i in range(h[].n_kids):
        release_array(h[].kids + ARRAY_BYTES * i)
    if h[].dict != 0:
        release_array(h[].dict)
    _drop_hold(_get(a, _A_PRIVATE))
    _set(a, _A_RELEASE, 0)
    _set(a, _A_PRIVATE, 0)


def mark_schema_released(s: Int):
    """A struct the caller passed in, marked released (release = NULL) before anything is written: a failed call leaves nothing to free."""
    if s != 0:
        _set(s, _S_RELEASE, 0)


def mark_array_released(a: Int):
    if a != 0:
        _set(a, _A_RELEASE, 0)


def mark_stream_released(st: Int):
    if st != 0:
        _set(st, _T_RELEASE, 0)


def _schema_release_fn() -> Int:
    var f = release_schema
    return UnsafePointer(to=f).bitcast[Int]()[]    # lifetime: ok (copies out the code address)


def _array_release_fn() -> Int:
    var f = release_array
    return UnsafePointer(to=f).bitcast[Int]()[]    # lifetime: ok


# ---- nodes -------------------------------------------------------------------------------------------------------------

def _schema(s: Int, fmt: String, name: String, flags: Int, n_kids: Int, dictionary: Bool) raises:
    """Fills ArrowSchema `s` with n_kids zeroed (released) children and a zeroed dictionary when asked, for the caller to fill."""
    _set(s, _S_RELEASE, 0)
    var b = _Blocks()
    var f = b.c_string(fmt)
    var nm = b.c_string(name)
    var kids = 0
    var ptrs = 0
    if n_kids > 0:
        kids = b.alloc(SCHEMA_BYTES * n_kids)
        ptrs = b.alloc(8 * n_kids)
        for i in range(n_kids):
            _set(ptrs, i, kids + SCHEMA_BYTES * i)
    var d = b.alloc(SCHEMA_BYTES) if dictionary else 0
    _set(s, _S_FORMAT, f)
    _set(s, _S_NAME, nm)
    _set(s, _S_METADATA, 0)
    _set(s, _S_FLAGS, flags)
    _set(s, _S_N_CHILDREN, n_kids)
    _set(s, _S_CHILDREN, ptrs)
    _set(s, _S_DICTIONARY, d)
    _set(s, _S_PRIVATE, _hold(_Hold(b^, None, kids, n_kids, d)))
    _set(s, _S_RELEASE, _schema_release_fn())


def _array(a: Int, length: Int, null_count: Int, offset: Int, bufs: List[Int], n_kids: Int, dictionary: Bool,
           table: Optional[SharedTable], var b: _Blocks) raises:
    """Fills ArrowArray `a`: the buffers (pointers into `table`, or blocks of `b`, which the node takes), n_kids zeroed children
    and a zeroed dictionary when asked, for the caller to fill."""
    _set(a, _A_RELEASE, 0)
    var bp = b.alloc(8 * len(bufs))
    for i in range(len(bufs)):
        _set(bp, i, bufs[i])
    var kids = 0
    var ptrs = 0
    if n_kids > 0:
        kids = b.alloc(ARRAY_BYTES * n_kids)
        ptrs = b.alloc(8 * n_kids)
        for i in range(n_kids):
            _set(ptrs, i, kids + ARRAY_BYTES * i)
    var d = b.alloc(ARRAY_BYTES) if dictionary else 0
    _set(a, _A_LENGTH, length)
    _set(a, _A_NULL_COUNT, null_count)
    _set(a, _A_OFFSET, offset)
    _set(a, _A_N_BUFFERS, len(bufs))
    _set(a, _A_N_CHILDREN, n_kids)
    _set(a, _A_BUFFERS, bp)
    _set(a, _A_CHILDREN, ptrs)
    _set(a, _A_DICTIONARY, d)
    _set(a, _A_PRIVATE, _hold(_Hold(b^, table, kids, n_kids, d)))
    _set(a, _A_RELEASE, _array_release_fn())


def _schema_kid(s: Int, i: Int) -> Int:
    return _get(_get(s, _S_CHILDREN), i)


def _array_kid(a: Int, i: Int) -> Int:
    return _get(_get(a, _A_CHILDREN), i)


# ---- columns -----------------------------------------------------------------------------------------------------------

def _wide(t: SharedTable, c: Int) -> Bool:
    return (t.kind(c) == INT or t.kind(c) == DECIMAL) and t.is_wide(c)


def _text_bytes(t: SharedTable, c: Int) -> Int:
    var words = t.dictionary(c)
    var n = 0
    for i in range(len(words)):
        n += words[i].byte_length()
    return n


def format_of(t: SharedTable, c: Int) -> String:
    """Column c's Arrow format string (a TEXT column's is its indices' "l"; its dictionary is "u" or "U")."""
    var k = t.kind(c)
    if _wide(t, c):
        return "d:38," + String(t.scale(c) if k == DECIMAL else 0)
    if k == INT or k == TEXT:
        return "l"
    if k == FLOAT:
        return "g"
    if k == DECIMAL:
        return "d:19," + String(t.scale(c))   # an int64 holds 19 digits (F-235 review: 18 made arrays full validation refuses)
    if k == DATE:
        return "tdD"
    if k == BOOL:
        return "b"
    return "+w:" + String(t.dim(c))          # VECTOR


def _column_schema(s: Int, t: SharedTable, c: Int) raises:
    var k = t.kind(c)
    if k == VECTOR:
        _schema(s, format_of(t, c), t.name(c), FLAG_NULLABLE, 1, False)
        _schema(_schema_kid(s, 0), "f", "item", FLAG_NULLABLE, 0, False)
    elif k == TEXT:
        _schema(s, "l", t.name(c), FLAG_NULLABLE, 0, True)
        _schema(_get(s, _S_DICTIONARY), "U" if _text_bytes(t, c) > _UTF8_MAX else "u", "", FLAG_NULLABLE, 0, False)
    else:
        _schema(s, format_of(t, c), t.name(c), FLAG_NULLABLE, 0, False)


def _nulls(t: SharedTable, c: Int, start: Int, n: Int) -> Int:
    var all = t.null_count(c)
    if all == 0 or (start == 0 and n == t.rows()):
        return all
    var k = 0
    for i in range(start, start + n):
        if t.is_null(c, i):
            k += 1
    return k


def _bit(p: Int, i: Int):
    var q = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p + i // 8)
    q[] = q[] | (UInt8(1) << UInt8(i % 8))


def _column_array(a: Int, t: SharedTable, c: Int, start: Int, n: Int) raises:
    """Rows [start, start + n) of column c as ArrowArray `a` (the rules in the module's docstring)."""
    var k = t.kind(c)
    var nulls = _nulls(t, c, start, n)
    var vmap = t._table[].cols[c].validity_address() if nulls > 0 else 0       # the engine's bitmap (read only)
    var keep = Optional[SharedTable](t)
    if (k == INT and not _wide(t, c)) or k == FLOAT or k == TEXT:
        var b = _Blocks()
        var data = Int(t.values(c).unsafe_ptr())
        if data == 0:
            data = b.alloc(16)
        var bufs: List[Int] = [vmap, data]
        _array(a, n, nulls, start, bufs, 0, k == TEXT, keep, b^)
        if k == TEXT:
            _dictionary(_get(a, _A_DICTIONARY), t, c)
        return
    if k == VECTOR:
        var b = _Blocks()
        var bufs: List[Int] = [vmap]
        _array(a, n, nulls, start, bufs, 1, False, keep, b^)
        var kb = _Blocks()
        var vec = Int(t.vectors(c).unsafe_ptr())
        if vec == 0:
            vec = kb.alloc(16)
        var kbufs: List[Int] = [0, vec]
        _array(_array_kid(a, 0), t.rows() * t.dim(c), 0, 0, kbufs, 0, False, keep, kb^)
        return
    # converted kinds: the chunk's rows into new buffers, offset 0
    var b = _Blocks()
    var valid = 0
    var shared = nulls > 0 and start % 8 == 0
    if nulls > 0:
        if shared:
            valid = vmap + start // 8                                         # still the engine's bitmap, from the chunk's byte
        else:
            valid = b.alloc((n + 7) // 8)
            for i in range(n):
                if not t.is_null(c, start + i):
                    _bit(valid, i)
    var v = t.values(c)
    var data: Int
    if k == BOOL:
        data = b.alloc((n + 7) // 8)
        for i in range(n):
            if v[start + i] != 0:
                _bit(data, i)
    elif k == DATE:
        data = b.alloc(4 * n)
        var o = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=data)
        for i in range(n):
            o[i] = Int32(v[start + i])
    else:                                                                     # DECIMAL, a wide INT / DECIMAL: decimal128
        data = b.alloc(16 * n)
        var o = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data)
        for i in range(n):
            o[2 * i] = v[start + i]
            o[2 * i + 1] = t.get_high(c, start + i)
    var bufs: List[Int] = [valid, data]
    _array(a, n, nulls, 0, bufs, 0, False, keep if shared else None, b^)


def _dictionary(a: Int, t: SharedTable, c: Int) raises:
    """A TEXT column's words as a utf8 (large_utf8 past 2 GiB) array: offsets and bytes copied, owned by the node."""
    var words = t.dictionary(c)
    var total = _text_bytes(t, c)
    var large = total > _UTF8_MAX
    var b = _Blocks()
    var offs = b.alloc((len(words) + 1) * (8 if large else 4))
    var data = b.alloc(total)
    var at = 0
    var dst = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=data)
    for i in range(len(words)):
        if large:
            Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=offs + 8 * i)[] = Int64(at)
        else:
            Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=offs + 4 * i)[] = Int32(at)
        var src = words[i].unsafe_ptr()
        for j in range(words[i].byte_length()):
            dst[at + j] = src[j]
        at += words[i].byte_length()
    if large:
        Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=offs + 8 * len(words))[] = Int64(at)
    else:
        Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=offs + 4 * len(words))[] = Int32(at)
    var bufs: List[Int] = [0, offs, data]
    _array(a, len(words), 0, 0, bufs, 0, False, None, b^)


# ---- tables and streams --------------------------------------------------------------------------------------------------

def export_schema(t: SharedTable, out_schema: Int) raises:
    """`t`'s schema into the caller's ArrowSchema (a struct "+s" of the columns). On an error nothing is left to release."""
    _schema(out_schema, "+s", "", 0, t.columns(), False)
    try:
        for c in range(t.columns()):
            _column_schema(_schema_kid(out_schema, c), t, c)
    except e:
        release_schema(out_schema)
        raise e^


def export_array(t: SharedTable, out_array: Int, start: Int, n: Int) raises:
    """Rows [start, start + n) of `t` into the caller's ArrowArray (a struct array, no nulls of its own). On an error nothing is left
    to release."""
    if start < 0 or n < 0 or start + n > t.rows():
        raise Error("rows " + String(start) + " .. " + String(start + n) + " are outside the table's " + String(t.rows()))
    var none: List[Int] = [0]
    _array(out_array, n, 0, 0, none, t.columns(), False, None, _Blocks())
    try:
        for c in range(t.columns()):
            _column_array(_array_kid(out_array, c), t, c, start, n)
    except e:
        release_array(out_array)
        raise e^


struct _Stream(Movable):
    var t: SharedTable
    var chunk: Int                  # rows a batch (the whole table when 0)
    var at: Int                     # the next batch's first row
    var err: Int                    # the last failed call's message (malloc'd C string), 0

    def __init__(out self, t: SharedTable, chunk: Int):
        self.t = t
        self.chunk = chunk
        self.at = 0
        self.err = 0

    def failed(mut self, msg: String):
        _free(self.err)
        self.err = 0
        try:
            var b = _Blocks()
            self.err = b.c_string(msg)
            b.p.clear()                 # the message is the stream's now (freed with it)
        except:
            pass

    def __del__(deinit self):
        _free(self.err)


comptime _StreamP = UnsafePointer[_Stream, MutAnyOrigin]


def _stream_get_schema(st: Int, dst: Int) -> Int32:
    var s = _StreamP(unsafe_from_address=_get(st, _T_PRIVATE))
    try:
        export_schema(s[].t, dst)
        return 0
    except e:
        s[].failed(String(e))
        return _ENOMEM


def _stream_get_next(st: Int, dst: Int) -> Int32:
    var s = _StreamP(unsafe_from_address=_get(st, _T_PRIVATE))
    var rows = s[].t.rows()
    if s[].at >= rows:
        _set(dst, _A_RELEASE, 0)        # the end of the stream: a released array
        return 0
    var n = rows - s[].at
    if s[].chunk > 0 and s[].chunk < n:
        n = s[].chunk
    try:
        export_array(s[].t, dst, s[].at, n)
        s[].at += n
        return 0
    except e:
        s[].failed(String(e))
        return _ENOMEM


def _stream_last_error(st: Int) -> Int:
    return _StreamP(unsafe_from_address=_get(st, _T_PRIVATE))[].err


def _stream_release(st: Int):
    if st == 0 or _get(st, _T_RELEASE) == 0:
        return
    var s = _StreamP(unsafe_from_address=_get(st, _T_PRIVATE))
    _ = s.take_pointee()
    s.free()
    _set(st, _T_RELEASE, 0)
    _set(st, _T_PRIVATE, 0)


def export_stream(t: SharedTable, chunk_rows: Int, out_stream: Int):
    """`t` as the caller's ArrowArrayStream: batches of `chunk_rows` rows (the whole table in one when 0; none for a table with no rows),
    each exported when get_next asks (zero copy as export_array). The stream holds `t` until its release."""
    var mem = unsafe_alloc[_Stream](1)
    mem.unsafe_write(_Stream(t, max(chunk_rows, 0)))
    var f1 = _stream_get_schema
    var f2 = _stream_get_next
    var f3 = _stream_last_error
    var f4 = _stream_release
    _set(out_stream, _T_GET_SCHEMA, UnsafePointer(to=f1).bitcast[Int]()[])       # lifetime: ok (copies out the code address)
    _set(out_stream, _T_GET_NEXT, UnsafePointer(to=f2).bitcast[Int]()[])         # lifetime: ok
    _set(out_stream, _T_GET_LAST_ERROR, UnsafePointer(to=f3).bitcast[Int]()[])   # lifetime: ok
    _set(out_stream, _T_PRIVATE, Int(mem))
    _set(out_stream, _T_RELEASE, UnsafePointer(to=f4).bitcast[Int]()[])          # lifetime: ok


def column_data(t: SharedTable, c: Int) -> Int:
    """The engine's own storage of column c: the int64 slots (every kind but VECTOR), or a VECTOR's float32 rows; 0 when empty."""
    if t.kind(c) == VECTOR:
        return Int(t.vectors(c).unsafe_ptr())
    return Int(t.values(c).unsafe_ptr())


# ---- import (F-241): an ArrowArrayStream into a Table ------------------------------------------------------------------
#
# The reader plugins' path in (docs/design/robot-api.md 4.5): a producer (pyarrow, nanoarrow, Arrow C++, a C reader) hands a
# stream, the engine reads its schema and every batch into one `Table`, copying the values into the engine's columns (the
# engine's columns are its own Lists, so nothing is borrowed: the stream and each batch are released as soon as they are read).
# What is taken, by the column's Arrow format:
#
#     int8 .. int64 "c s i l", uint8 .. uint32 "C S I", uint64 "L" (a value past int64 is refused)   INT
#     null "n" (every row NULL)                                                                     INT
#     float64 "g"                                                                                   FLOAT
#     float32 "f"                                                                                   FLOAT (scale F32_COLUMN, as Parquet's)
#     boolean "b"                                                                                   BOOL
#     date32 "tdD", date64 "tdm" (milliseconds, floored to days)                                    DATE
#     decimal128 "d:P,S" (S 0 .. 18; a value past int64 makes the column wide, F-192)               DECIMAL
#     utf8 "u", large_utf8 "U"; a dictionary of either over any integer index                       TEXT
#     fixed_size_list<float32 | float64, d> "+w:d"                                                  VECTOR (d)
#     list / large_list<float32 | float64> "+l" / "+L" whose non-NULL rows all hold d values         VECTOR (d)
#
# Anything else is refused as unsupported (IMPORT_UNSUPPORTED), naming the column and its format. Nothing the producer hands is
# trusted but its buffer addresses (the C Data Interface does not carry buffer sizes): every length, offset, null count, buffer
# count, child count, offsets buffer (starting at 0 or more, never going down, ending inside its child / within the limits),
# dictionary index and UTF-8 text is checked before a value is read, and a struct that breaks the spec is refused
# (IMPORT_MALFORMED) instead of read. A callback that fails or is missing is the producer's fault (IMPORT_PRODUCER). The caller
# codes these (no robot/ module is imported here): OMX_E_FORMAT, OMX_E_PLUGIN, OMX_E_UNSUPPORTED.
#
# Ownership: the importer releases what it was handed, on every path: the stream (its release callback) once read or refused,
# the schema after the last batch, each batch after it is copied (F-241d: all are read first, then copied). A stream whose
# release callback is NULL is refused (released streams cannot be read); a schema returned without one is refused (and
# cannot be freed). End of stream is a batch returned
# released (release NULL), as the spec says. Bounds: IMPORT_MAX_BATCHES batches, IMPORT_MAX_ROWS rows, IMPORT_MAX_COLUMNS columns,
# IMPORT_MAX_WORD bytes a text value: a producer that never ends is cut off.
#
# The memory budget (F-241b, one total per stream since F-241c, the real costs since F-241d): a stream keeps one running count
# (`_Budget.used`) of the bytes it makes the engine hold, and every allocation is checked against `_Budget.limit`
# (import_budget(): half the host's memory, at most IMPORT_MAX_BYTES; OMXCORE_IMPORT_BUDGET lowers it, for tests) before it is
# made, so the count is never below the import's real peak: each batch is held (HELD_BATCH_COST, 128 bytes) and its rows counted (`_row_bytes`:
# 8 a value and 1 of validity a column, 8 more for a DECIMAL) as it arrives, before any of its values is read; at the end of
# the stream each column is allocated once for all its rows (`_reserve`: a list grown batch by batch left every freed buffer
# with the allocator, 1.2 .. 1.9x the values), then the batches are copied and released one by one. A vector column's floats,
# 4 a float for every row, NULL rows included (a NULL row holds `dim` zeros), are counted and allocated once its width is known
# (the schema's, or a list's first non-NULL row: `_set_dim`, the rows before it counted first); each new word a TEXT column
# keeps counts its bytes twice and WORD_COST more (its List slot and Dict entry, both grown by doubling). Memory a batch holds
# only while it is read is checked against what is left without being counted: the batch's text bytes (each value is copied
# once before it is looked up) and a dictionary's remap (8 bytes a word) and text bytes. A length is all a producer states
# about its buffers, so a stream claiming more is refused as malformed (IMPORT_MALFORMED): either its lengths run past its
# buffers (a 3-row null column relabelled 2^31 rows) or the table is too large to import whole, which no reader table should be.

comptime IMPORT_MALFORMED = 1
comptime IMPORT_PRODUCER = 2
comptime IMPORT_UNSUPPORTED = 3
comptime IMPORT_MAX_BATCHES = 1 << 24
comptime IMPORT_MAX_ROWS = 1 << 31
comptime IMPORT_MAX_BYTES = 1 << 34            # 16 GiB: the most memory one imported table may take (import_budget)
comptime IMPORT_BUDGET_ENV = "OMXCORE_IMPORT_BUDGET"  # for tests: a smaller budget in bytes (read once a stream; it never raises one)
comptime IMPORT_MAX_COLUMNS = 65536
comptime HELD_BATCH_COST = 128  # F-241d: a batch held until the stream ends: its calloc'd ArrowArray (80 bytes, 96 with malloc's header) and its
                                # slot in the held list (8, grown by doubling: up to 24 with the freed buffers the allocator keeps)
comptime WORD_COST = 192   # F-241d: bytes a new word costs beside 2x its own (List[String] slot, Dict entry and index, both grown by doubling,
                           # their freed buffers kept by the allocator); measured at the peak, 0.5M .. 25M words (decision D-W241d-1)
comptime IMPORT_MAX_WORD = 1 << 30
comptime _MAX_LEN = 1 << 40               # any length or offset beyond is refused: no sum below can overflow
comptime _MAX_FORMAT = 256
comptime _MAX_NAME = 4096
comptime _MAX_ERROR = 4096

comptime _FnSchema = def(Int, Int) thin abi("C") -> Int32
comptime _FnNext = def(Int, Int) thin abi("C") -> Int32
comptime _FnLastErr = def(Int) thin abi("C") -> Int
comptime _FnRelease = def(Int) thin abi("C") -> Int32     # void in C: the register's value is never read

# source formats
comptime _F_NULL = 0
comptime _F_INT = 1
comptime _F_UINT = 2
comptime _F_F32 = 3
comptime _F_F64 = 4
comptime _F_BOOL = 5
comptime _F_DATE32 = 6
comptime _F_DATE64 = 7
comptime _F_DEC = 8
comptime _F_TEXT = 9
comptime _F_DICT = 10
comptime _F_FSL = 11
comptime _F_LIST = 12


def _fn[FT: TrivialRegisterPassable](addr: Int) -> FT:
    var a = addr
    return UnsafePointer(to=a).bitcast[FT]()[]      # lifetime: ok (read here, at once)


def import_budget() -> Int:
    """The bytes one imported table may take in the engine's columns: half the host's physical memory, at most IMPORT_MAX_BYTES
    (IMPORT_MAX_BYTES when the memory cannot be told)."""
    var pages: Int
    var size: Int
    comptime if CompilationTarget.is_linux():
        pages = external_call["sysconf", Int](Int32(85))         # _SC_PHYS_PAGES
        size = external_call["sysconf", Int](Int32(30))          # _SC_PAGESIZE
    else:
        pages = external_call["sysconf", Int](Int32(200))        # Darwin's _SC_PHYS_PAGES
        size = external_call["sysconf", Int](Int32(29))          # Darwin's _SC_PAGESIZE
    if pages <= 0 or size <= 0:
        return IMPORT_MAX_BYTES
    return min(Int(Float64(pages) * Float64(size) / 2.0), IMPORT_MAX_BYTES)


def _gib(b: Float64) -> String:
    """Bytes as GiB (2^30) with two decimals, the exact count beside them."""
    return String(Float64(Int(b / Float64(1 << 30) * 100.0)) / 100.0) + " GiB (" + String(Int(b)) + " bytes)"


struct _Budget(Movable):
    """One stream's memory budget: `limit` bytes in all, `used` of them taken so far (see "The memory budget" above)."""
    var limit: Int
    var used: Float64
    var lowered: Bool                                      # by IMPORT_BUDGET_ENV

    def __init__(out self):
        self.limit = import_budget()
        self.lowered = False
        var raw = getenv(IMPORT_BUDGET_ENV, "")
        if raw.byte_length() > 0:
            try:
                var v = Int(raw)
                if v >= 0 and v < self.limit:
                    self.limit = v
                    self.lowered = True
            except:
                pass                                       # not a number: the real budget stands
        self.used = 0.0

    def _refuse(self, what: String, bytes: Float64, mut why: Int) raises:
        why = IMPORT_MALFORMED
        raise Error(what + " would take " + _gib(bytes) + " more, " + _gib(self.used + bytes) + " in the engine's columns in " +
                    "all, more than the import's budget of " + _gib(Float64(self.limit)) +
                    (String(" (lowered by ") + IMPORT_BUDGET_ENV + ")" if self.lowered else
                     String(" (half this machine's memory, at most 16 GiB)")) +
                    ": lengths past their buffers, or a table too large to import whole")

    def fits(self, what: String, bytes: Float64, mut why: Int) raises:
        """Refuses (IMPORT_MALFORMED) memory held only while a batch is read when it does not fit what is left; nothing is counted."""
        if self.used + bytes > Float64(self.limit):
            self._refuse(what, bytes, why)

    def take(mut self, what: String, bytes: Float64, mut why: Int) raises:
        """Counts `bytes` the table will keep, refusing (IMPORT_MALFORMED) them before they are allocated when the total passes the limit."""
        self.fits(what, bytes, why)
        self.used += bytes


def _u8(p: Int) -> Int:
    return Int(Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p)[])


def _bit_at(p: Int, i: Int) -> Bool:
    return (_u8(p + i // 8) >> (i % 8)) & 1 == 1


def _int_at(p: Int, i: Int, width: Int, signed: Bool) -> Int64:
    """Element i of an integer buffer of `width` bytes a value."""
    if width == 1:
        var v = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p + i)[]
        return Int64(Int8(v)) if signed else Int64(v)
    if width == 2:
        var v = Pointer[UInt16, MutUntrackedOrigin](unsafe_from_address=p + 2 * i)[]
        return Int64(Int16(v)) if signed else Int64(v)
    if width == 4:
        var v = Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=p + 4 * i)[]
        return Int64(Int32(v)) if signed else Int64(v)
    return Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=p + 8 * i)[]


def _utf8_ok(p: Int, n: Int) -> Bool:
    """Whether the n bytes at p are well-formed UTF-8 (no overlong forms, no surrogates, nothing past U+10FFFF)."""
    var i = 0
    while i < n:
        var b = _u8(p + i)
        if b < 0x80:
            i += 1
            continue
        var need: Int
        var lo = 0x80
        var hi = 0xBF
        if b >= 0xC2 and b <= 0xDF:
            need = 1
        elif b >= 0xE0 and b <= 0xEF:
            need = 2
            if b == 0xE0:
                lo = 0xA0
            elif b == 0xED:
                hi = 0x9F
        elif b >= 0xF0 and b <= 0xF4:
            need = 3
            if b == 0xF0:
                lo = 0x90
            elif b == 0xF4:
                hi = 0x8F
        else:
            return False
        if i + need > n - 1:
            return False
        for k in range(need):
            var c = _u8(p + i + 1 + k)
            var a = lo if k == 0 else 0x80
            var z = hi if k == 0 else 0xBF
            if c < a or c > z:
                return False
        i += need + 1
    return True


def _bytes_text(p: Int, n: Int) -> String:
    var out = List[UInt8](capacity=n)
    for i in range(n):
        out.append(UInt8(_u8(p + i)))
    return String(unsafe_from_utf8=Span(out))


def _shown(p: Int, n: Int) -> String:
    """n bytes as printable text for a message (anything else as `?`)."""
    var out = List[UInt8](capacity=n)
    for i in range(n):
        var b = _u8(p + i)
        out.append(UInt8(b) if b >= 32 and b < 127 else UInt8(63))
    return String(unsafe_from_utf8=Span(out))


def _c_text_checked(p: Int, limit: Int, what: String, mut why: Int) raises -> String:
    """A producer's C string: not NULL, at most `limit` bytes, UTF-8."""
    if p == 0:
        why = IMPORT_MALFORMED
        raise Error(what + " is NULL")
    var n = external_call["strnlen", Int](p, limit + 1)
    if n > limit:
        why = IMPORT_MALFORMED
        raise Error(what + " is longer than " + String(limit) + " bytes (no NUL)")
    if not _utf8_ok(p, n):
        why = IMPORT_MALFORMED
        raise Error(what + " `" + _shown(p, n) + "` is not UTF-8")
    return _bytes_text(p, n)


struct _Spec(Copyable, Movable):
    """One column of the stream: what it is in Arrow, and where it goes in the table."""
    var name: String
    var fmt: String
    var src: Int            # _F_*
    var width: Int          # bytes a value (integers, an offsets buffer, a dictionary's index)
    var signed: Bool
    var text_wide: Bool     # large_utf8 (64-bit offsets): the text itself, or a dictionary's words
    var f64: Bool           # a vector's child is float64
    var dim: Int            # a vector's width (0 while a list column has shown no row)
    var scale: Int
    var col: Int

    def __init__(out self, name: String, fmt: String):
        self.name = name
        self.fmt = fmt
        self.src = -1
        self.width = 0
        self.signed = True
        self.text_wide = False
        self.f64 = False
        self.dim = 0
        self.scale = 0
        self.col = -1


def _int_format(f: String, mut sp: _Spec) -> Bool:
    if f == "c" or f == "C":
        sp.width = 1
    elif f == "s" or f == "S":
        sp.width = 2
    elif f == "i" or f == "I":
        sp.width = 4
    elif f == "l" or f == "L":
        sp.width = 8
    else:
        return False
    sp.signed = f == "c" or f == "s" or f == "i" or f == "l"
    return True


def _digits(s: String) -> Int:
    """A run of decimal digits as an Int; -1 when `s` is empty or holds anything else (or more than 9 digits)."""
    var b = s.as_bytes()
    if len(b) == 0 or len(b) > 9:
        return -1
    var v = 0
    for x in b:
        if x < UInt8(48) or x > UInt8(57):
            return -1
        v = v * 10 + Int(x - UInt8(48))
    return v


def _vector_child(schema: Int, mut sp: _Spec, what: String, mut why: Int) raises:
    if _get(schema, _S_N_CHILDREN) != 1 or _get(schema, _S_CHILDREN) == 0:
        why = IMPORT_MALFORMED
        raise Error(what + " (`" + sp.fmt + "`): a list's schema has one child, not " + String(_get(schema, _S_N_CHILDREN)))
    var kid = _get(_get(schema, _S_CHILDREN), 0)
    if kid == 0:
        why = IMPORT_MALFORMED
        raise Error(what + ": its child schema is NULL")
    var cf = _c_text_checked(_get(kid, _S_FORMAT), _MAX_FORMAT, what + ": the child's format", why)
    if cf == "f":
        sp.f64 = False
    elif cf == "g":
        sp.f64 = True
    else:
        why = IMPORT_UNSUPPORTED
        raise Error(what + ": a list of `" + cf + "` is not imported (a VECTOR is a list of float32 or float64)")


def _spec_of(schema: Int, i: Int, mut why: Int) raises -> _Spec:
    """Column i's schema read and checked."""
    if schema == 0:
        why = IMPORT_MALFORMED
        raise Error("column " + String(i) + ": its schema is NULL")
    var name = _c_text_checked(_get(schema, _S_NAME), _MAX_NAME, "column " + String(i) + "'s name", why)
    var what = "column `" + name + "`"
    var f = _c_text_checked(_get(schema, _S_FORMAT), _MAX_FORMAT, what + "'s format", why)
    var sp = _Spec(name, f)
    var dict = _get(schema, _S_DICTIONARY)
    if dict != 0:
        if not _int_format(f, sp):
            why = IMPORT_MALFORMED
            raise Error(what + ": a dictionary's index is an integer, not `" + f + "`")
        var df = _c_text_checked(_get(dict, _S_FORMAT), _MAX_FORMAT, what + ": its dictionary's format", why)
        if df != "u" and df != "U":
            why = IMPORT_UNSUPPORTED
            raise Error(what + ": a dictionary of `" + df + "` is not imported (TEXT takes a dictionary of utf8 or large_utf8)")
        sp.src = _F_DICT
        sp.text_wide = df == "U"
        return sp^
    if _int_format(f, sp):
        sp.src = _F_INT if sp.signed else _F_UINT
    elif f == "n":
        sp.src = _F_NULL
    elif f == "g":
        sp.src = _F_F64
    elif f == "f":
        sp.src = _F_F32
    elif f == "b":
        sp.src = _F_BOOL
    elif f == "tdD":
        sp.src = _F_DATE32
    elif f == "tdm":
        sp.src = _F_DATE64
    elif f == "u" or f == "U":
        sp.src = _F_TEXT
        sp.text_wide = f == "U"
    elif f.startswith("d:"):
        var parts = String(f[byte=2:]).split(",")
        var ok = len(parts) == 2 or len(parts) == 3
        var p = _digits(String(parts[0])) if ok else -1
        var s = _digits(String(parts[1])) if ok else -1
        if len(parts) == 3 and String(parts[2]) != "128":
            why = IMPORT_UNSUPPORTED
            raise Error(what + ": decimal `" + f + "`: only 128-bit decimals are imported")
        if p < 1 or p > 38 or s < 0:
            why = IMPORT_UNSUPPORTED if p > 38 or (ok and String(parts[1]).startswith("-")) else IMPORT_MALFORMED
            raise Error(what + ": decimal format `" + f + "` is not d:P,S with P 1 .. 38 and S >= 0")
        if s > 18:
            why = IMPORT_UNSUPPORTED
            raise Error(what + ": decimal `" + f + "` has scale " + String(s) + " (a DECIMAL holds 0 .. 18 places)")
        sp.src = _F_DEC
        sp.scale = s
    elif f.startswith("+w:"):
        var d = _digits(String(f[byte=3:]))
        if d < 1:
            why = IMPORT_MALFORMED
            raise Error(what + ": fixed_size_list format `" + f + "` has no width")
        if d > VECTOR_MAX_DIM:
            why = IMPORT_UNSUPPORTED
            raise Error(what + ": a vector of " + String(d) + " values (a VECTOR holds 1 .. " + String(VECTOR_MAX_DIM) + ")")
        _vector_child(schema, sp, what, why)
        sp.src = _F_FSL
        sp.dim = d
    elif f == "+l" or f == "+L":
        _vector_child(schema, sp, what, why)
        sp.src = _F_LIST
        sp.width = 4 if f == "+l" else 8
    else:
        why = IMPORT_UNSUPPORTED
        raise Error(what + ": Arrow format `" + f + "` is not imported (INT, FLOAT, BOOL, DATE, DECIMAL, TEXT and float vectors are)")
    return sp^


def _add_column(mut t: Table, mut sp: _Spec, mut why: Int) raises:
    try:
        if sp.src == _F_FSL:
            sp.col = t.add_vector_column(sp.name, sp.dim)
        elif sp.src == _F_LIST:
            sp.col = t.add_vector_column(sp.name, 1)          # the width is set by the first row that has one
            t.cols[sp.col].dim = 0
        elif sp.src == _F_TEXT or sp.src == _F_DICT:
            sp.col = t.add_column(sp.name, TEXT)
        elif sp.src == _F_F64:
            sp.col = t.add_column(sp.name, FLOAT)
        elif sp.src == _F_F32:
            sp.col = t.add_column(sp.name, FLOAT, F32_COLUMN)
        elif sp.src == _F_BOOL:
            sp.col = t.add_column(sp.name, BOOL)
        elif sp.src == _F_DATE32 or sp.src == _F_DATE64:
            sp.col = t.add_column(sp.name, DATE)
        elif sp.src == _F_DEC:
            sp.col = t.add_column(sp.name, DECIMAL, sp.scale)
        else:
            sp.col = t.add_column(sp.name, INT)
    except e:
        why = IMPORT_MALFORMED
        raise Error("the stream's schema: " + String(e))


struct _Node:
    """One ArrowArray's fields, read once and checked against the spec's limits."""
    var addr: Int
    var length: Int
    var nulls: Int
    var offset: Int
    var n_buffers: Int
    var n_children: Int
    var buffers: Int
    var children: Int
    var dictionary: Int

    def __init__(out self, a: Int, what: String, n_buffers: Int, n_children: Int, mut why: Int) raises:
        self.addr = a
        if a == 0:
            why = IMPORT_MALFORMED
            raise Error(what + ": its array is NULL")
        self.length = _get(a, _A_LENGTH)
        self.nulls = _get(a, _A_NULL_COUNT)
        self.offset = _get(a, _A_OFFSET)
        self.n_buffers = _get(a, _A_N_BUFFERS)
        self.n_children = _get(a, _A_N_CHILDREN)
        self.buffers = _get(a, _A_BUFFERS)
        self.children = _get(a, _A_CHILDREN)
        self.dictionary = _get(a, _A_DICTIONARY)
        if self.length < 0 or self.length > _MAX_LEN or self.offset < 0 or self.offset > _MAX_LEN:
            why = IMPORT_MALFORMED
            raise Error(what + ": length " + String(self.length) + " / offset " + String(self.offset) + " out of range")
        if self.nulls < -1 or self.nulls > self.length:
            why = IMPORT_MALFORMED
            raise Error(what + ": null_count " + String(self.nulls) + " with length " + String(self.length))
        if self.n_buffers != n_buffers:
            why = IMPORT_MALFORMED
            raise Error(what + ": n_buffers is " + String(self.n_buffers) + ", this type has " + String(n_buffers))
        if self.n_children != n_children:
            why = IMPORT_MALFORMED
            raise Error(what + ": n_children is " + String(self.n_children) + ", this type has " + String(n_children))
        if n_buffers > 0 and self.buffers == 0:
            why = IMPORT_MALFORMED
            raise Error(what + ": its buffers array is NULL")
        if n_children > 0 and self.children == 0:
            why = IMPORT_MALFORMED
            raise Error(what + ": its children array is NULL")

    def buffer(self, i: Int) -> Int:
        return _get(self.buffers, i)

    def child(self, i: Int) -> Int:
        return _get(self.children, i)

    def validity(self, what: String, mut why: Int) raises -> Int:
        """The validity bitmap to read (0: every row valid)."""
        if self.n_buffers == 0 or self.nulls == 0:
            return 0
        var v = self.buffer(0)
        if v == 0 and self.nulls > 0:
            why = IMPORT_MALFORMED
            raise Error(what + ": null_count " + String(self.nulls) + " but no validity bitmap")
        return v

    def data(self, i: Int, rows: Int, what: String, mut why: Int) raises -> Int:
        var p = self.buffer(i)
        if p == 0 and rows > 0:
            why = IMPORT_MALFORMED
            raise Error(what + ": buffer " + String(i) + " is NULL")
        return p

    def need(self, rows: Int, what: String, mut why: Int) raises:
        """The rows [0, rows) of the node's logical length must exist."""
        if rows > self.length:
            why = IMPORT_MALFORMED
            raise Error(what + ": its length " + String(self.length) + " is shorter than the " + String(rows) + " rows read from it")


def _offsets(p: Int, width: Int, first: Int, n: Int, limit: Int, what: String, mut why: Int) raises -> Int:
    """Checks offsets [first, first + n] of an offsets buffer: the first 0 or more, never going down, the last at most `limit`.
    Returns the last."""
    if p == 0:
        why = IMPORT_MALFORMED
        raise Error(what + ": its offsets buffer is NULL")
    var prev = Int(_int_at(p, first, width, True))
    if prev < 0:
        why = IMPORT_MALFORMED
        raise Error(what + ": offset " + String(prev) + " is negative")
    for i in range(1, n + 1):
        var o = Int(_int_at(p, first + i, width, True))
        if o < prev:
            why = IMPORT_MALFORMED
            raise Error(what + ": its offsets go down (" + String(prev) + " then " + String(o) + ")")
        prev = o
    if prev > limit:
        why = IMPORT_MALFORMED
        raise Error(what + ": an offset " + String(prev) + " is past its " + String(limit) + " values")
    return prev


def _word_at(offs: Int, data: Int, wide: Bool, k: Int, what: String, mut why: Int) raises -> String:
    var w = 8 if wide else 4
    var a = Int(_int_at(offs, k, w, True))
    var b = Int(_int_at(offs, k + 1, w, True))
    if b - a > IMPORT_MAX_WORD:
        why = IMPORT_UNSUPPORTED
        raise Error(what + ": a text value of " + String(b - a) + " bytes (at most " + String(IMPORT_MAX_WORD) + ")")
    if not _utf8_ok(data + a, b - a):
        why = IMPORT_MALFORMED
        raise Error(what + ": a text value is not UTF-8")
    return _bytes_text(data + a, b - a)


def _push_wide(mut t: Table, c: Int, lo: Int64, hi: Int64, valid: Bool):
    """A DECIMAL value of 128 bits: the column becomes wide (F-192: `high` one a row) on the first that int64 cannot hold (its
    `high` then reserved once at `values`' capacity, the stream's rows: counted with the rows, _row_bytes)."""
    ref col = t.cols[c]
    var wide = len(col.high) > 0
    if valid and hi != (lo >> 63) and not wide:
        col.high.reserve(col.values.capacity())
        for r in range(len(col.values)):
            col.high.append(col.values[r] >> 63)
        wide = True
    col.push(lo if valid else 0, valid)
    if wide:
        col.high.append(hi if valid else 0)


def _set_dim(mut t: Table, mut sp: _Spec, d: Int, rows: Int, what: String, mut bud: _Budget, mut why: Int) raises:
    """A list column's width, from its first row with values: its floats for all the stream's `rows` (the rows before it were
    NULL: they become d zeros each) counted against the budget, then allocated once."""
    if d < 1 or d > VECTOR_MAX_DIM:
        why = IMPORT_UNSUPPORTED if d > VECTOR_MAX_DIM else IMPORT_MALFORMED
        raise Error(what + ": a vector of " + String(d) + " values (a VECTOR holds 1 .. " + String(VECTOR_MAX_DIM) + ")")
    var before = len(t.cols[sp.col].values)
    bud.take(what + "'s " + String(before) + " NULL rows before its first vector, at " + String(d) + " floats each",
             Float64(before) * Float64(d) * 4.0, why)
    _take_vectors(t, sp.col, rows, before, d, what, bud, why)
    sp.dim = d
    ref col = t.cols[sp.col]
    col.dim = d
    col.vecs.resize(before * d, 0)


def _take_vectors(mut t: Table, c: Int, rows: Int, before: Int, d: Int, what: String, mut bud: _Budget, mut why: Int) raises:
    """Counts the floats of a vector column's rows after the first `before` (already counted) and reserves the column's floats
    for all `rows`, once (F-241d: never grown, so no freed buffer stays with the allocator)."""
    bud.take(what + "'s " + String(rows - before) + " rows of " + String(d) + "-float vectors", Float64(rows - before) * Float64(d) * 4.0, why)
    t.cols[c].vecs.reserve(rows * d)


def _keep_word(mut t: Table, c: Int, word: String, what: String, mut bud: _Budget, mut why: Int) raises -> Int:
    """A TEXT column's code for `word`; a word the column does not hold yet is counted against the budget before it is added."""
    if t.cols[c].dict[].codes.get(word, -1) < 0:
        bud.take(what + "'s new word of " + String(word.byte_length()) + " bytes", Float64(2 * word.byte_length() + WORD_COST), why)
    return t.add_word(c, word)


def _column(mut t: Table, mut sp: _Spec, a: Int, poff: Int, n: Int, rows: Int, mut bud: _Budget, mut why: Int) raises:
    """Rows [poff, poff + n) of column array `a` (a child of a batch whose offset is poff) appended to the table."""
    var what = "column `" + sp.name + "`"
    var src = sp.src
    var nb = 2
    var nk = 0
    if src == _F_NULL:
        nb = 0
    elif src == _F_TEXT:
        nb = 3
    elif src == _F_FSL:
        nb = 1
        nk = 1
    elif src == _F_LIST:
        nk = 1
    var nd = _Node(a, what, nb, nk, why)
    nd.need(poff + n, what, why)
    var base = poff + nd.offset
    var c = sp.col
    if src == _F_NULL:
        for _ in range(n):
            t.cols[c].push(0, False)
        return
    var valid = nd.validity(what, why)
    if src == _F_TEXT:
        var w = 8 if sp.text_wide else 4
        var offs = nd.buffer(1)
        var last = _offsets(offs, w, base, n, _MAX_LEN, what, why)
        var tbytes = last - Int(_int_at(offs, base, w, True))
        bud.fits(what + "'s " + String(tbytes) + " text bytes in this batch", Float64(tbytes), why)
        var data = nd.data(2, tbytes, what, why)
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                t.cols[c].push(0, False)
                continue
            var code = _keep_word(t, c, _word_at(offs, data, sp.text_wide, base + i, what, why), what, bud, why)
            t.cols[c].push(Int64(code), True)
        return
    if src == _F_DICT:
        var idx = nd.data(1, n, what, why)
        var d = _Node(nd.dictionary, what + "'s dictionary", 3, 0, why)
        var dw = 8 if sp.text_wide else 4
        var doffs = d.buffer(1)
        if d.length > IMPORT_MAX_ROWS:
            why = IMPORT_MALFORMED
            raise Error(what + "'s dictionary holds " + String(d.length) + " words (at most " + String(IMPORT_MAX_ROWS) + ")")
        bud.fits(what + "'s dictionary of " + String(d.length) + " words", Float64(d.length) * 8.0, why)      # its remap
        var dlast = _offsets(doffs, dw, d.offset, d.length, _MAX_LEN, what + "'s dictionary", why)
        var dbytes = dlast - Int(_int_at(doffs, d.offset, dw, True))
        bud.fits(what + "'s dictionary's " + String(dbytes) + " text bytes", Float64(d.length) * 8.0 + Float64(dbytes), why)
        var ddata = d.data(2, d.length, what + "'s dictionary", why)
        var dvalid = d.validity(what + "'s dictionary", why)
        var remap = List[Int](length=d.length, fill=-1)
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                t.cols[c].push(0, False)
                continue
            var k = Int(_int_at(idx, base + i, sp.width, sp.signed))
            if k < 0 or k >= d.length:
                why = IMPORT_MALFORMED
                raise Error(what + ": index " + String(k) + " is outside its dictionary's " + String(d.length) + " words")
            if dvalid != 0 and not _bit_at(dvalid, d.offset + k):
                t.cols[c].push(0, False)
                continue
            if remap[k] < 0:
                remap[k] = _keep_word(t, c, _word_at(doffs, ddata, sp.text_wide, d.offset + k, what + "'s dictionary", why), what, bud, why)
            t.cols[c].push(Int64(remap[k]), True)
        return
    if src == _F_FSL or src == _F_LIST:
        var kid = _Node(nd.child(0), what + "'s values", 2, 0, why)
        var kvalid = kid.validity(what + "'s values", why)
        var vals = kid.buffer(1)
        var esize = 8 if sp.f64 else 4
        var offs = 0
        if src == _F_FSL:
            kid.need((base + n) * sp.dim, what + "'s values", why)
        else:
            offs = nd.buffer(1)
            _ = _offsets(offs, sp.width, base, n, kid.length, what, why)
            if sp.dim == 0:                                     # the width: the batch's first non-NULL row
                for i in range(n):
                    if valid == 0 or _bit_at(valid, base + i):
                        var w0 = Int(_int_at(offs, base + i + 1, sp.width, True)) - Int(_int_at(offs, base + i, sp.width, True))
                        _set_dim(t, sp, w0, rows, what, bud, why)
                        break
        # every row holds dim floats, a NULL row dim zeros: counted and reserved for the whole stream once its width is known
        # (_reserve for a fixed-size list, _set_dim for a list); an all-NULL batch of a width not known yet holds none
        if vals == 0 and kid.length > 0:
            why = IMPORT_MALFORMED
            raise Error(what + "'s values: buffer 1 is NULL")
        for i in range(n):
            var ok = valid == 0 or _bit_at(valid, base + i)
            var at: Int
            var cnt: Int
            if src == _F_FSL:
                at = (base + i) * sp.dim
                cnt = sp.dim
            else:
                at = Int(_int_at(offs, base + i, sp.width, True))
                cnt = Int(_int_at(offs, base + i + 1, sp.width, True)) - at
                if ok and cnt != sp.dim:
                    why = IMPORT_MALFORMED
                    raise Error(what + ": a row of " + String(cnt) + " values in a column of " + String(sp.dim) + " (a VECTOR has one width)")
            ref col = t.cols[c]
            if not ok:
                for _ in range(sp.dim):
                    col.vecs.append(0)
                col.push(0, False)
                continue
            for j in range(cnt):
                var e = kid.offset + at + j
                if kvalid != 0 and not _bit_at(kvalid, at + j + kid.offset):
                    why = IMPORT_MALFORMED
                    raise Error(what + ": a NULL inside a vector (a vector's values are all present, or its row is NULL)")
                if sp.f64:
                    col.vecs.append(Float32(Pointer[Float64, MutUntrackedOrigin](unsafe_from_address=vals + esize * e)[]))
                else:
                    col.vecs.append(Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=vals + esize * e)[])
            col.push(0, True)
        return
    var data = nd.data(1, n, what, why)
    for i in range(n):
        var k = base + i
        if valid != 0 and not _bit_at(valid, k):
            if src == _F_DEC:
                _push_wide(t, c, 0, 0, False)
            else:
                t.cols[c].push(0, False)
            continue
        if src == _F_INT:
            t.cols[c].push(_int_at(data, k, sp.width, True), True)
        elif src == _F_UINT:
            var v = _int_at(data, k, sp.width, False)
            if sp.width == 8 and v < 0:
                why = IMPORT_UNSUPPORTED
                raise Error(what + ": uint64 value " + String(UInt64(v)) + " is past int64 (an INT is int64)")
            t.cols[c].push(v, True)
        elif src == _F_F64:
            t.cols[c].push(Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 8 * k)[], True)
        elif src == _F_F32:
            var x = Float64(Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=data + 4 * k)[])
            t.cols[c].push(Int64(x.to_bits()), True)
        elif src == _F_BOOL:
            t.cols[c].push(Int64(1) if _bit_at(data, k) else Int64(0), True)
        elif src == _F_DATE32:
            t.cols[c].push(_int_at(data, k, 4, True), True)
        elif src == _F_DATE64:
            var ms = _int_at(data, k, 8, True)
            var days = ms // 86400000
            t.cols[c].push(days, True)
        else:                                                   # _F_DEC: 16-byte little-endian integers
            var lo = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 16 * k)[]
            var hi = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 16 * k + 8)[]
            _push_wide(t, c, lo, hi, True)


def _row_bytes(sp: _Spec) -> Int:
    """The bytes one row of the column takes in the engine before its text or vector floats (a value, its validity, a DECIMAL's
    high word); words and floats are counted by _column once their offsets and width are known."""
    var b = 9
    if sp.src == _F_DEC:
        b += 8
    return b


def _batch_rows(specs: List[_Spec], a: Int, rows_before: Int, mut bud: _Budget, mut why: Int) raises -> Int:
    """One batch (a struct array, one child a column) checked as a whole and its rows counted (_row_bytes: every column's value
    slots, validity and a DECIMAL's upper words), before any value of it is read; returns its rows."""
    var nd = _Node(a, "a batch", 1, len(specs), why)
    if nd.nulls > 0:
        why = IMPORT_MALFORMED
        raise Error("a batch has NULL rows of its own (a record batch's struct array has none)")
    var n = nd.length
    if rows_before + n > IMPORT_MAX_ROWS:
        why = IMPORT_MALFORMED
        raise Error("the stream holds more than " + String(IMPORT_MAX_ROWS) + " rows: refused")
    var per_row = 0
    for c in range(len(specs)):
        per_row += _row_bytes(specs[c])
    bud.take("a batch of " + String(n) + " rows of " + String(len(specs)) + " columns (" + String(rows_before + n) +
             " rows in the stream)", Float64(n) * Float64(per_row), why)
    return n


def _reserve(mut t: Table, specs: List[_Spec], rows: Int, mut bud: _Budget, mut why: Int) raises:
    """Every column's lists allocated once for the stream's `rows` (counted already by _batch_rows; a fixed-size list's floats
    counted here, a list's once its width is known, _set_dim): appends never grow them (F-241d)."""
    for i in range(len(specs)):
        var c = specs[i].col
        t.cols[c].values.reserve(rows)
        t.cols[c].validity.reserve((rows + 7) // 8)
        if specs[i].src == _F_FSL:
            _take_vectors(t, c, rows, 0, specs[i].dim, "column `" + specs[i].name + "`", bud, why)


def _batch(mut t: Table, mut specs: List[_Spec], a: Int, rows: Int, mut bud: _Budget, mut why: Int) raises:
    """One batch's values appended (checked by _batch_rows; `rows` is the stream's, for _set_dim)."""
    var nd = _Node(a, "a batch", 1, len(specs), why)
    for c in range(len(specs)):
        ref sp = specs[c]
        _column(t, sp, nd.child(c), nd.offset, nd.length, rows, bud, why)


def _release_held(mut held: List[Int]):
    """Releases (when get_next filled it) and frees every batch still held (those not copied yet)."""
    for i in range(len(held)):
        if held[i] != 0:
            _release_at(held[i], _A_RELEASE)
            _free(held[i])
            held[i] = 0


def _last_error(stream: Int) -> String:
    var f = _get(stream, _T_GET_LAST_ERROR)
    if f == 0:
        return String()
    var p = _fn[_FnLastErr](f)(stream)
    if p == 0:
        return String()
    var n = external_call["strnlen", Int](p, _MAX_ERROR)
    return _shown(p, n)


def _producer_failed(stream: Int, call: String, rc: Int32, mut why: Int) -> Error:
    why = IMPORT_PRODUCER
    var msg = _last_error(stream)
    return Error("the stream's " + call + " failed (" + String(rc) + ")" + (String(": ") + msg if msg.byte_length() > 0 else String()))


def _release_at(p: Int, field: Int):
    """Calls the release callback in word `field` of the struct at p (a schema's, an array's or a stream's) when it has one."""
    if p == 0:
        return
    var r = _get(p, field)
    if r != 0:
        _ = _fn[_FnRelease](r)(p)


def _import(stream: Int, mut why: Int) raises -> Table:
    var gs = _get(stream, _T_GET_SCHEMA)
    var gn = _get(stream, _T_GET_NEXT)
    if gs == 0 or gn == 0:
        why = IMPORT_PRODUCER
        raise Error("the stream's get_schema or get_next is NULL")
    var s = external_call["calloc", Int](1, SCHEMA_BYTES)
    var a = external_call["calloc", Int](1, ARRAY_BYTES)
    if s == 0 or a == 0:
        _free(s)
        _free(a)
        raise Error("out of memory importing an Arrow stream")
    var rc = _fn[_FnSchema](gs)(stream, s)
    if rc != 0:
        _free(s)
        _free(a)
        raise _producer_failed(stream, "get_schema", rc, why)
    if _get(s, _S_RELEASE) == 0:
        _free(s)
        _free(a)
        why = IMPORT_MALFORMED
        raise Error("get_schema returned a schema without a release callback")
    try:
        var top = _c_text_checked(_get(s, _S_FORMAT), _MAX_FORMAT, "the stream's schema format", why)
        if top != "+s":
            why = IMPORT_MALFORMED
            raise Error("the stream's schema is `" + top + "`, not a struct (`+s`) of columns")
        var ncol = _get(s, _S_N_CHILDREN)
        if ncol < 0 or ncol > IMPORT_MAX_COLUMNS:
            why = IMPORT_MALFORMED
            raise Error("the stream's schema has " + String(ncol) + " columns (0 .. " + String(IMPORT_MAX_COLUMNS) + ")")
        if ncol == 0:
            why = IMPORT_UNSUPPORTED
            raise Error("the stream's schema has no columns (an engine table has at least one)")
        if _get(s, _S_CHILDREN) == 0:
            why = IMPORT_MALFORMED
            raise Error("the stream's schema has " + String(ncol) + " columns and a NULL children array")
        var specs = List[_Spec]()
        var t = Table.empty()
        for i in range(ncol):
            var sp = _spec_of(_get(_get(s, _S_CHILDREN), i), i, why)
            _add_column(t, sp, why)
            specs.append(sp^)
        var rows = 0
        var bud = _Budget()
        # F-241d: every batch is held (get_next fills a new struct each time) until the stream ends, so each column is allocated
        # once at the stream's rows; growing it batch by batch left each freed buffer with the allocator (1.9x the values at 16).
        var held = List[Int]()
        try:
            while True:
                var keep = external_call["calloc", Int](1, ARRAY_BYTES)
                if keep == 0:
                    raise Error("out of memory importing an Arrow stream")
                held.append(keep)                          # (freed by _release_held on a refusal)
                var r2 = _fn[_FnNext](gn)(stream, keep)
                if r2 != 0:
                    raise _producer_failed(stream, "get_next", r2, why)
                if _get(keep, _A_RELEASE) == 0:
                    _free(keep)                            # the end of the stream
                    _ = held.pop()
                    break
                if len(held) > IMPORT_MAX_BATCHES:
                    why = IMPORT_MALFORMED
                    raise Error("the stream holds more than " + String(IMPORT_MAX_BATCHES) + " batches: refused")
                bud.take("batch " + String(len(held)) + " held until the stream ends", Float64(HELD_BATCH_COST), why)
                rows += _batch_rows(specs, keep, rows, bud, why)
            _reserve(t, specs, rows, bud, why)
            for i in range(len(held)):
                _batch(t, specs, held[i], rows, bud, why)
                _release_at(held[i], _A_RELEASE)               # released as soon as it is copied
                _free(held[i])
                held[i] = 0
        except e:
            _release_held(held)
            raise e^
        for i in range(len(specs)):
            if specs[i].src == _F_LIST and specs[i].dim == 0:
                if rows > 0:
                    why = IMPORT_MALFORMED
                    raise Error("column `" + specs[i].name + "`: every row is NULL, so its vectors' width is unknown")
                t.cols[specs[i].col].dim = 1
        t.check()
        _release_at(s, _S_RELEASE)
        _free(s)
        _free(a)
        return t^
    except e:
        if why == 0:
            why = IMPORT_MALFORMED
        _release_at(s, _S_RELEASE)
        _free(s)
        _free(a)
        raise e^


def release_stream(stream: Int):
    """Releases the stream at `stream` (when it is not NULL and not released yet)."""
    _release_at(stream, _T_RELEASE)


def import_stream(stream: Int, mut why: Int) raises -> Table:
    """The stream at `stream` (a `struct ArrowArrayStream *`) read into a new Table, then released (always: also when refused).
    On a refusal `why` says whose fault (IMPORT_MALFORMED, IMPORT_PRODUCER, IMPORT_UNSUPPORTED; 0 for out of memory)."""
    why = 0
    if stream == 0:
        why = IMPORT_MALFORMED
        raise Error("the stream is NULL")
    if _get(stream, _T_RELEASE) == 0:
        why = IMPORT_MALFORMED
        raise Error("the stream is released (its release callback is NULL)")
    try:
        var t = _import(stream, why)
        _release_at(stream, _T_RELEASE)
        return t^
    except e:
        _release_at(stream, _T_RELEASE)
        raise e^
