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
    DECIMAL decimal128(19, s) "d:19,s"        converted: 16-byte little-endian integers (an int64 holds 19 digits)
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
from std.sys import CompilationTarget, size_of
from std.memory import Pointer, UnsafePointer, unsafe_memcpy
from std.memory.alloc import unsafe_alloc
from .table import Table, SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, TIMESTAMP, TS_UTC, F32_COLUMN, VECTOR_MAX_DIM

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
    if k == TIMESTAMP:
        return "tsn:UTC" if t.scale(c) == TS_UTC else "tsn:"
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
    var cv = t.col_view(c)
    if (k == INT and not _wide(t, c)) or k == TIMESTAMP or k == FLOAT or k == TEXT:
        var b = _Blocks()
        if cv.elem_bytes() == 8:
            var data = cv.addr
            if data == 0:
                data = b.alloc(16)
            var bufs: List[Int] = [vmap, data]
            _array(a, n, nulls, start, bufs, 0, k == TEXT, keep, b^)
        else:
            var valid = 0
            var shared = nulls > 0 and start % 8 == 0
            if nulls > 0:
                if shared:
                    valid = vmap + start // 8
                else:
                    valid = b.alloc((n + 7) // 8)
                    for i in range(n):
                        if not t.is_null(c, start + i):
                            _bit(valid, i)
            var data = b.alloc(max(8 * n, 16))
            if n > 0:
                cv.copy_range_to_i64(start, n, data)
            var bufs: List[Int] = [valid, data]
            _array(a, n, nulls, 0, bufs, 0, k == TEXT, keep if shared else None, b^)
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
    var data: Int
    if k == BOOL:
        data = b.alloc((n + 7) // 8)
        for i in range(n):
            if cv.get(start + i) != 0:
                _bit(data, i)
    elif k == DATE:
        data = b.alloc(4 * n)
        var o = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=data)
        for i in range(n):
            o[i] = Int32(cv.get(start + i))
    else:                                                                     # DECIMAL, a wide INT / DECIMAL: decimal128
        data = b.alloc(16 * n)
        var o = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data)
        for i in range(n):
            o[2 * i] = cv.get(start + i)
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
    mark_array_released(out_array)                                   # before any raise: the caller's struct never holds a stale release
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
    """The engine's own storage of column c: the int64 slots (8-byte columns; Robot C API tables load with `compact=False`),
    or a VECTOR's float32 rows; 0 when empty."""
    if t.rows() == 0:
        return 0                                                     # the header's promise: NULL for a column with no rows (capacity aside)
    if t.kind(c) == VECTOR:
        return Int(t.vectors(c).unsafe_ptr())
    debug_assert(t.col_elem_bytes(c) == 8, "column_data called on compact host column; load with compact=False for int64 zero-copy C API")
    return t.col_view(c).addr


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
#     utf8 "u", large_utf8 "U", utf8_view "vu"; a dictionary of any of them over any integer index   TEXT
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
# the schema after the last batch, each batch right after it is copied (F-247: one batch is pulled, checked whole, copied and
# released before the next is pulled, unless a column now holds its dictionary: kept then until no column does, F-247c; on a
# refusal the batch in hand is released once). A stream whose release callback is NULL
# is refused (released streams cannot be read); a schema returned without one is refused (and cannot be freed). End of stream
# is a batch returned released (release NULL), as the spec says. Each batch is checked whole as it arrives (F-241e: structure,
# offsets, UTF-8, dictionary indices, a list's widths, NULLs inside vectors, uint64 range), so a malformed batch stops the
# pull there, before any of its values is copied. Bounds: IMPORT_MAX_BATCHES batches, IMPORT_MAX_ROWS rows,
# IMPORT_MAX_COLUMNS columns, IMPORT_MAX_WORD bytes a text value: a producer that never ends is cut off.
#
# The memory budget (F-241b, one total per stream since F-241c, the real costs since F-241d, copy on arrival since F-247): a
# stream keeps one running count (`_Budget.used`) of the bytes the import keeps alive, and every allocation is checked against
# `_Budget.limit` (import_budget(): half the host's memory, at most IMPORT_MAX_BYTES; OMXCORE_IMPORT_BUDGET lowers it, for
# tests) before it is made. What it counts is what is alive while a batch is copied: the engine's columns so far and the one
# batch in hand. As each batch arrives, before any of its values is read: the producer's state for each of its arrays
# (PRODUCER_ARRAY_COST, 1.6 KB), the producer's buffers the batch reaches (`_batch_bytes`: each buffer from its start to the
# end of the batch's rows, offset + length, so a slice counts its reach into the buffer it slices: values, validity, offsets,
# text bytes to the last offset, a vector's child floats, its dictionary), its rows in the engine (`_row_bytes`: 8 a value
# and 1 of validity a column, 8 more for a DECIMAL) and a vector column's floats in the engine, 4 a float for every row,
# NULL rows included (a NULL row holds `dim` zeros; a list's rows before its first non-NULL row are counted when that row
# gives the width, `_first_width`). The batch's share is given back when it is released. The engine's columns are Lists
# grown as batches arrive (`_grow`): a regrow copies the old buffer in pieces of GROW_PIECE bytes (4 MB) and hands each copied
# piece's pages back to the OS before the old buffer is freed (Mojo's allocator keeps freed buffers resident, so a plain
# regrow kept every old buffer: 1.2 .. 1.9x the values), and the piece in flight must fit what is left; a list of GROW_FAST
# (32 MB) or more regrows 8x, never past the budget (F-247b: fewer copies; its unwritten part is address space only), the
# pages given back are the machine's (page_size); a list past 2 MB counts one huge page more (its last one, touched whole
# under transparent huge pages). Each new word a TEXT column keeps counts its bytes twice and WORD_COST more (its List slot
# and Dict entry, both grown by doubling). A dictionary (F-247c), once checked whole, is held by keeping the whole batch
# that brought it unreleased until a batch brings a different one (the C Data Interface lets a consumer move a batch, not
# its dictionary: a producer may free the dictionary's buffers with its parent); several dictionary columns share one kept
# batch by reference count. The kept batch stays counted (its whole share: buffers, producer state) and so does the
# dictionary's remap (8 bytes a word, the column's code of each word looked up); a batch handing the same dictionary (the
# same length, offset, validity bitmap and buffer addresses: sound, as its owner is alive) costs its indices only, so at
# most one batch more a dictionary column is alive. A kept batch is released once on every path (replaced, the end, a
# refusal, get_next failing, an interrupt, a bad batch). The producer must not change a kept batch's buffers (the
# interface's immutability): a word looked up after its batch was checked is checked again (its offsets inside the
# checked bytes, UTF-8), so such a producer is refused or read wrong, never read past what was checked.
#
# What the count does not see: memory the batch's buffers do not state. A producer whose one batch is a view into a much
# larger buffer of its own (a batch that is the first rows of a decoded chunk, offset 0) keeps that whole buffer alive, and
# the import's real peak then exceeds the count by up to that buffer; a producer's allocator may also keep the memory
# of batches it freed (a pool), which is the producer's, before and after the import. A length is all a producer states
# about its buffers, so a stream claiming more is refused as malformed (IMPORT_MALFORMED): either its lengths run past its
# buffers (a 3-row null column relabelled 2^31 rows) or the table is too large to import whole, which no reader table
# should be.

comptime IMPORT_MALFORMED = 1
comptime IMPORT_PRODUCER = 2
comptime IMPORT_UNSUPPORTED = 3
comptime IMPORT_MAX_BATCHES = 1 << 24
comptime IMPORT_MAX_ROWS = 1 << 31
comptime IMPORT_MAX_BYTES = 1 << 34            # 16 GiB: the most memory one imported table may take (import_budget)
comptime IMPORT_BUDGET_ENV = "OMXCORE_IMPORT_BUDGET"  # for tests: a smaller budget in bytes (read once a stream; it never raises one)
comptime IMPORT_MAX_COLUMNS = 65536
comptime PRODUCER_ARRAY_COST = 1640  # F-241e / F-247: the producer's memory for each array of the batch in hand beyond the buffers its rows
                                    # state (its struct, export state, buffer objects and padding): pyarrow batches 0.76 .. 1.21 KB an array,
                                    # DuckDB's ~1.6 KB (measured at the peak, 100k one-row batches held), counted as 1.6 KB
comptime GROW_PIECE = 1 << 22      # F-247: bytes of a column's old buffer copied before their pages go back to the OS (_grow)
comptime _HUGE = 1 << 21           # a transparent huge page (Linux, `always` here): a list past it is resident in such pages
comptime GROW_FAST = 1 << 25       # F-247b: a list of 32 MB or more regrows 8x, not 2x (fewer copies; the unwritten part is address
                                   # space only), at most to the import's budget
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
comptime _F_TS = 13
comptime _F_TEXT_VIEW = 14
comptime _MAX_VIEW_BUFS = 1 << 20         # cap variadic data buffers on utf8_view so malformed n_buffers cannot spin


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


def page_size() -> Int:
    """This machine's page size (sysconf _SC_PAGESIZE: 4 KB on x86-64 Linux, 16 KB on Apple arm64); 16 KB when it cannot be told
    or is not a power of two (a multiple of both). The give-back (_give_back) aligns to it (F-247b)."""
    var size: Int
    comptime if CompilationTarget.is_linux():
        size = external_call["sysconf", Int](Int32(30))          # _SC_PAGESIZE
    else:
        size = external_call["sysconf", Int](Int32(29))          # Darwin's _SC_PAGESIZE
    if size < 4096 or size > (1 << 20) or (size & (size - 1)) != 0:
        return 16384
    return size


def _gib(b: Float64) -> String:
    """Bytes as GiB (2^30) with two decimals, the exact count beside them."""
    return String(Float64(Int(b / Float64(1 << 30) * 100.0)) / 100.0) + " GiB (" + String(Int(b)) + " bytes)"


struct _Budget(Movable):
    """One stream's memory budget: `limit` bytes in all, `used` of them taken so far (see "The memory budget" above)."""
    var limit: Int
    var used: Float64
    var batch: Float64                                     # F-247: the share of `used` that is the batch in hand (given back on its release)
    var lowered: Bool                                      # by IMPORT_BUDGET_ENV
    var page: Int                                          # F-247b: page_size(), read once a stream

    def __init__(out self):
        self.limit = import_budget()
        self.lowered = False
        self.page = page_size()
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
        self.batch = 0.0

    def over(self, bytes: Float64) -> Bool:
        """Whether `bytes` more would take the total past the limit (the caller then builds its message and refuses)."""
        return self.used + bytes > Float64(self.limit)

    def refuse(self, what: String, bytes: Float64, mut why: Int) raises:
        """Refuses (IMPORT_MALFORMED) `bytes` more: always raises."""
        why = IMPORT_MALFORMED
        raise Error(what + " would take " + _gib(bytes) + " more, " + _gib(self.used + bytes) + " in all (the engine's " +
                    "columns and the batch being copied), more than the import's budget of " +
                    _gib(Float64(self.limit)) +
                    (String(" (lowered by ") + IMPORT_BUDGET_ENV + ")" if self.lowered else
                     String(" (half this machine's memory, at most 16 GiB)")) +
                    ": lengths past their buffers, or a table too large to import whole")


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
        # Fast-path 8 ASCII bytes at a time
        while i + 8 <= n:
            var w = Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p + i)[]
            if (w & 0x8080808080808080) != 0:
                break
            i += 8
        if i >= n:
            break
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
    if n <= 0:
        return String()
    var out = List[UInt8](unsafe_uninit_length=n)
    unsafe_memcpy(dest=out.unsafe_ptr(), src=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=p), count=n)
    var res = String(unsafe_from_utf8=Span(out))
    _ = len(out)
    return res^


def _all_ascii(p: Int, n: Int) -> Bool:
    """Fast 8-byte word check: True iff every byte in [p, p+n) has high bit 0 (guaranteed valid UTF-8 for any slice)."""
    var i = 0
    var acc: UInt64 = 0
    while i + 8 <= n:
        acc |= Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p + i)[]
        i += 8
    if (acc & 0x8080808080808080) != 0:
        return False
    while i < n:
        if (_u8(p + i) & 0x80) != 0:
            return False
        i += 1
    return True


def _raw_eq(a: Int, b: Int, n: Int) -> Bool:
    """Fast inline byte equality without C PLT call overhead for short strings."""
    var i = 0
    while i + 8 <= n:
        if Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=a + i)[] != Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=b + i)[]:
            return False
        i += 8
    while i < n:
        if _u8(a + i) != _u8(b + i):
            return False
        i += 1
    return True


def _fnv1a_raw(p: Int, n: Int) -> UInt64:
    """Fast 64-bit hash over raw bytes (8 bytes per step, then tail) with full SplitMix64 avalanche."""
    var h: UInt64 = 0xCBF29CE484222325 ^ UInt64(n)
    var i = 0
    while i + 8 <= n:
        var w = Pointer[UInt64, MutUntrackedOrigin](unsafe_from_address=p + i)[]
        h ^= w
        h ^= h >> 33
        h *= 0xFF51AFD7ED558CCD
        i += 8
    while i < n:
        h = (h ^ UInt64(_u8(p + i))) * 0x100000001B3
        i += 1
    h ^= h >> 33
    h *= 0xC4CEB9FE1A85EC53
    h ^= h >> 33
    return h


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
    var text_view: Bool     # utf8_view ("vu"): the text itself, or a dictionary's words
    var f64: Bool           # a vector's child is float64
    var dim: Int            # a vector's width (0 while a list column has shown no row)
    var scale: Int
    var ts_mul: Int64       # a timestamp's multiplier to nanoseconds (1, 10^3, 10^6, 10^9)
    var col: Int
    var what: String        # "column `name`", for messages
    var what_kid: String    # "column `name`'s values" (a vector's child) / "'s dictionary"
    # F-247c: the last dictionary checked whole (the producer's struct; 0: none), held by keeping the batch that brought it
    # unreleased (`keep`) until a batch brings another, so a batch handing the same one is told by its addresses (valid:
    # its owner is alive, so they cannot come back holding another). Its fields as they were checked (a snapshot: the
    # producer's struct is never read again), the extent of its checked text bytes, its words' codes in the column (-1: not
    # looked up yet) and their counted bytes.
    var held: Int
    var keep: Int           # the kept batch (a _keep_batch block, shared by reference count; _KEEP_IN_HAND: the batch in hand)
    var h_len: Int
    var h_off: Int
    var h_valid: Int        # the validity bitmap read (0: none: no bitmap or null_count 0)
    var h_offs: Int
    var h_data: Int
    var h_first: Int        # its words' bytes, checked: [h_first, h_last) of h_data
    var h_last: Int
    var h_nbufs: Int        # for utf8_view dictionary: total n_buffers (>= 3)
    var h_vptrs: List[Int]  # for utf8_view dictionary: snapshotted variadic data buffer pointers
    var h_vlens: List[Int]  # for utf8_view dictionary: snapshotted variadic data buffer lengths
    var trusted: Bool       # checked whole in the batch in hand (a remap miss in a later batch re-checks its word, _dict_word)
    var remap: List[Int]
    var remap_cost: Float64
    # Fast zero-alloc raw-byte interning cache for plain TEXT / TEXT_VIEW columns (rebuilt only on miss)
    var intern_slots: List[Int32]
    var intern_hashes: List[UInt64]

    def __init__(out self, name: String, fmt: String):
        self.name = name
        self.fmt = fmt
        self.src = -1
        self.width = 0
        self.signed = True
        self.text_wide = False
        self.text_view = False
        self.f64 = False
        self.dim = 0
        self.scale = 0
        self.ts_mul = 1
        self.col = -1
        self.what = "column `" + name + "`"
        self.what_kid = self.what + "'s values"
        self.held = 0
        self.keep = 0
        self.h_len = 0
        self.h_off = 0
        self.h_valid = 0
        self.h_offs = 0
        self.h_data = 0
        self.h_first = 0
        self.h_last = 0
        self.h_nbufs = 0
        self.h_vptrs = List[Int]()
        self.h_vlens = List[Int]()
        self.trusted = False
        self.remap = List[Int]()
        self.remap_cost = 0.0
        self.intern_slots = List[Int32]()
        self.intern_hashes = List[UInt64]()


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
        if df != "u" and df != "U" and df != "vu":
            why = IMPORT_UNSUPPORTED
            raise Error(what + ": a dictionary of `" + df + "` is not imported (TEXT takes a dictionary of utf8, large_utf8 or utf8_view)")
        sp.src = _F_DICT
        sp.text_wide = df == "U"
        sp.text_view = df == "vu"
        sp.what_kid = what + "'s dictionary"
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
    elif f.startswith("ts"):
        if f.byte_length() < 4 or String(f[byte=3:4]) != ":":
            why = IMPORT_MALFORMED
            raise Error(what + ": timestamp format `" + f + "` is not ts<unit>:<tz>")
        var u = String(f[byte=2:3])
        if u == "n":
            sp.ts_mul = 1
        elif u == "u":
            sp.ts_mul = 1_000
        elif u == "m":
            sp.ts_mul = 1_000_000
        elif u == "s":
            sp.ts_mul = 1_000_000_000
        else:
            why = IMPORT_MALFORMED
            raise Error(what + ": timestamp format `" + f + "` has unknown unit `" + u + "`")
        sp.src = _F_TS
        sp.scale = TS_UTC if f.byte_length() > 4 else 0
    elif f == "u" or f == "U":
        sp.src = _F_TEXT
        sp.text_wide = f == "U"
    elif f == "vu":
        sp.src = _F_TEXT_VIEW
        sp.text_view = True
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
        raise Error(what + ": Arrow format `" + f + "` is not imported (INT, FLOAT, BOOL, DATE, TIMESTAMP, DECIMAL, TEXT and float vectors are)")
    return sp^


def _add_column(mut t: Table, mut sp: _Spec, mut why: Int) raises:
    try:
        if sp.src == _F_FSL:
            sp.col = t.add_vector_column(sp.name, sp.dim)
        elif sp.src == _F_LIST:
            sp.col = t.add_vector_column(sp.name, 1)          # the width is set by the first row that has one
            t.cols[sp.col].dim = 0
        elif sp.src == _F_TEXT or sp.src == _F_TEXT_VIEW or sp.src == _F_DICT:
            sp.col = t.add_column(sp.name, TEXT)
        elif sp.src == _F_F64:
            sp.col = t.add_column(sp.name, FLOAT)
        elif sp.src == _F_F32:
            sp.col = t.add_column(sp.name, FLOAT, F32_COLUMN)
        elif sp.src == _F_BOOL:
            sp.col = t.add_column(sp.name, BOOL)
        elif sp.src == _F_DATE32 or sp.src == _F_DATE64:
            sp.col = t.add_column(sp.name, DATE)
        elif sp.src == _F_TS:
            sp.col = t.add_column(sp.name, TIMESTAMP, sp.scale)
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
        if n_buffers < 0:
            var need_min = -n_buffers
            if self.n_buffers < need_min or self.n_buffers > _MAX_VIEW_BUFS:
                why = IMPORT_MALFORMED
                raise Error(what + ": n_buffers is " + String(self.n_buffers) + ", this type needs at least " + String(need_min))
        elif self.n_buffers != n_buffers:
            why = IMPORT_MALFORMED
            raise Error(what + ": n_buffers is " + String(self.n_buffers) + ", this type has " + String(n_buffers))
        if self.n_children != n_children:
            why = IMPORT_MALFORMED
            raise Error(what + ": n_children is " + String(self.n_children) + ", this type has " + String(n_children))
        if self.n_buffers > 0 and self.buffers == 0:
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


def _word_ok(offs: Int, data: Int, wide: Bool, k: Int, what: String, mut why: Int) raises:
    """Text value k (its offsets checked already) at most IMPORT_MAX_WORD bytes and UTF-8."""
    var w = 8 if wide else 4
    var a = Int(_int_at(offs, k, w, True))
    var b = Int(_int_at(offs, k + 1, w, True))
    if b - a > IMPORT_MAX_WORD:
        why = IMPORT_UNSUPPORTED
        raise Error(what + ": a text value of " + String(b - a) + " bytes (at most " + String(IMPORT_MAX_WORD) + ")")
    if not _utf8_ok(data + a, b - a):
        why = IMPORT_MALFORMED
        raise Error(what + ": a text value is not UTF-8")


def _word_of(offs: Int, data: Int, wide: Bool, k: Int) -> String:
    """Text value k, checked by _word_ok when its batch arrived."""
    var w = 8 if wide else 4
    var a = Int(_int_at(offs, k, w, True))
    return _bytes_text(data + a, Int(_int_at(offs, k + 1, w, True)) - a)


def _view_data_meta(
    nd: _Node, what: String, mut out_ptrs: List[Int], mut out_lens: List[Int], mut why: Int
) raises -> Int:
    """Reads and validates a utf8_view node's variadic data buffers and trailing int64 buffer lengths; returns total data bytes."""
    var n_data = nd.n_buffers - 3
    out_ptrs = List[Int](capacity=max(n_data, 0))
    out_lens = List[Int](capacity=max(n_data, 0))
    if n_data == 0:
        return 0
    var lens_buf = nd.buffer(nd.n_buffers - 1)
    if lens_buf == 0:
        why = IMPORT_MALFORMED
        raise Error(what + ": utf8_view has " + String(n_data) + " data buffers but its buffer-lengths buffer is NULL")
    var total = 0
    for bi in range(n_data):
        var blen = Int(Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=lens_buf + 8 * bi)[])
        if blen < 0 or blen > _MAX_LEN:
            why = IMPORT_MALFORMED
            raise Error(what + ": utf8_view data buffer " + String(bi) + " length " + String(blen) + " out of range")
        var bptr = nd.buffer(2 + bi)
        if blen > 0 and bptr == 0:
            why = IMPORT_MALFORMED
            raise Error(what + ": utf8_view data buffer " + String(bi) + " is NULL with length " + String(blen))
        if blen > _MAX_LEN - total:
            why = IMPORT_MALFORMED
            raise Error(what + ": utf8_view total data buffer bytes exceed limit")
        out_ptrs.append(bptr)
        out_lens.append(blen)
        total += blen
    return total


def _view_ok(views: Int, idx: Int, ptrs: List[Int], lens: List[Int], what: String, mut why: Int) raises:
    """Validates one 16-byte Arrow string_view entry (inline <= 12B or variadic data buffer bounds + UTF-8)."""
    var vp = views + 16 * idx
    var vlen = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp)[])
    if vlen < 0:
        why = IMPORT_MALFORMED
        raise Error(what + ": utf8_view length " + String(vlen) + " is negative")
    if vlen > IMPORT_MAX_WORD:
        why = IMPORT_UNSUPPORTED
        raise Error(what + ": a text value of " + String(vlen) + " bytes (at most " + String(IMPORT_MAX_WORD) + ")")
    if vlen <= 12:
        if not _utf8_ok(vp + 4, vlen):
            why = IMPORT_MALFORMED
            raise Error(what + ": a text value is not UTF-8")
        return
    var bi = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 8)[])
    var bo = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 12)[])
    if bi < 0 or bi >= len(ptrs):
        why = IMPORT_MALFORMED
        raise Error(what + ": utf8_view buffer index " + String(bi) + " out of range (have " + String(len(ptrs)) + ")")
    if bo < 0 or vlen > lens[bi] or bo > lens[bi] - vlen:
        why = IMPORT_MALFORMED
        raise Error(what + ": utf8_view slice [" + String(bo) + ", +" + String(vlen) + ") exceeds data buffer " + String(bi) + " length " + String(lens[bi]))
    var dp = ptrs[bi]
    if dp == 0:
        why = IMPORT_MALFORMED
        raise Error(what + ": utf8_view data buffer " + String(bi) + " is NULL")
    if not _utf8_ok(dp + bo, vlen):
        why = IMPORT_MALFORMED
        raise Error(what + ": a text value is not UTF-8")


def _view_slice_bufs(views: Int, idx: Int, bufs: Int) -> Tuple[Int, Int]:
    """Returns (byte_ptr, byte_len) for validated utf8_view entry `idx` using the ArrowArray's buffers pointer."""
    var vp = views + 16 * idx
    var vlen = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp)[])
    if vlen <= 12:
        return (vp + 4, vlen)
    var bi = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 8)[])
    var bo = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 12)[])
    return (_get(bufs, 2 + bi) + bo, vlen)


def _view_slice_ptrs(views: Int, idx: Int, ptrs: List[Int]) -> Tuple[Int, Int]:
    """Returns (byte_ptr, byte_len) for validated utf8_view entry `idx` using snapshotted data buffer pointers."""
    var vp = views + 16 * idx
    var vlen = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp)[])
    if vlen <= 12:
        return (vp + 4, vlen)
    var bi = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 8)[])
    var bo = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 12)[])
    return (ptrs[bi] + bo, vlen)


def _push_wide(mut t: Table, c: Int, lo: Int64, hi: Int64, valid: Bool):
    """A DECIMAL value of 128 bits: the column becomes wide (F-192: `high` one a row) on the first that int64 cannot hold (its
    `high` then reserved at `values`' capacity, grown with it after: counted with the rows, _row_bytes)."""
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


def _batch_bytes(mut bud: _Budget, sp: _Spec, shown: Int, bytes: Int, pre: StaticString, post: StaticString, batch: Int,
                 mut why: Int) raises:
    """Counts `bytes` of the producer's buffers that batch `batch` reaches (each from its start to the end of the batch's rows),
    alive until the batch is released (F-247: given back then); the message (`column x's <pre><shown><post>`) is built only to
    refuse."""
    var b = Float64(bytes)
    if bud.over(b):
        bud.refuse(sp.what + "'s " + String(pre) + String(shown) + String(post) + " in batch " + String(batch) +
                   " (the producer's buffers it reaches, from their start)", b, why)
    bud.used += b
    bud.batch += b


comptime _KEEP_IN_HAND = -1           # F-247c: _Spec.keep of a dictionary held from the batch in hand (kept once it is copied)
comptime _K_REFS = ARRAY_BYTES // 8    # a kept batch's block: its ArrowArray (moved), then the dictionary columns holding it
comptime _K_COST = _K_REFS + 1         # and its counted bytes (whole: every count is an integer)


def _same_place(sp: _Spec, d: _Node, dvalid: Int) -> Bool:
    """Whether dictionary `d` is the held one (F-247b/c): the same length, offset, validity bitmap read and buffer addresses.
    Sound because the batch that brought the held one is kept unreleased: its buffers stay alive (and, as the interface asks,
    unchanged), so no other dictionary can be at those addresses. A dictionary at addresses that only were the held one's
    (its batch released) never matches: there is one held dictionary a column, and it is always from the kept batch."""
    return (sp.held != 0 and sp.h_len == d.length and sp.h_off == d.offset and sp.h_valid == dvalid and
            sp.h_offs == d.buffer(1) and sp.h_data == d.buffer(2))


def _same_bytes(sp: _Spec, d: _Node, dvalid: Int, dw: Int) -> Bool:
    """Whether dictionary `d` (its buffers checked present) holds the held one's words at other addresses: the same offsets,
    text bytes and NULL entries (F-247b: a producer that hands one dictionary in new buffers each batch keeps its remap). Reads
    the held one only inside what was checked (its first and last offsets must still be the checked ones)."""
    var n = d.length
    if sp.h_len != n or (sp.h_valid == 0) != (dvalid == 0):
        return False
    var doffs = d.buffer(1)
    if (Int(_int_at(sp.h_offs, sp.h_off, dw, True)) != sp.h_first or
            Int(_int_at(sp.h_offs, sp.h_off + n, dw, True)) != sp.h_last):
        return False
    if external_call["memcmp", Int32](doffs + d.offset * dw, sp.h_offs + sp.h_off * dw, (n + 1) * dw) != 0:
        return False
    if sp.h_last > sp.h_first and (d.buffer(2) == 0 or
                                   external_call["memcmp", Int32](d.buffer(2) + sp.h_first, sp.h_data + sp.h_first,
                                                                  sp.h_last - sp.h_first) != 0):
        return False
    if dvalid != 0:
        for k in range(n):
            if _bit_at(dvalid, d.offset + k) != _bit_at(sp.h_valid, sp.h_off + k):
                return False
    return True


def _same_place_view(sp: _Spec, d: _Node, dvalid: Int, vptrs: List[Int], vlens: List[Int]) -> Bool:
    if (sp.held == 0 or sp.h_len != d.length or sp.h_off != d.offset or sp.h_valid != dvalid or
            sp.h_offs != d.buffer(1) or sp.h_nbufs != d.n_buffers or len(sp.h_vptrs) != len(vptrs)):
        return False
    for i in range(len(vptrs)):
        if sp.h_vptrs[i] != vptrs[i] or sp.h_vlens[i] != vlens[i]:
            return False
    return True


def _hold_dict_view(
    mut sp: _Spec, d: _Node, dvalid: Int, var vptrs: List[Int], var vlens: List[Int], mut bud: _Budget, mut why: Int
) raises:
    _drop_held(sp, bud)
    var n = d.length
    var rb = Float64(n) * 8.0
    if bud.over(rb):
        bud.refuse(sp.what + "'s dictionary of " + String(n) + " words (its remap, kept with it)", rb, why)
    sp.held = d.addr
    sp.keep = _KEEP_IN_HAND
    sp.h_len = n
    sp.h_off = d.offset
    sp.h_valid = dvalid
    sp.h_offs = d.buffer(1)
    sp.h_data = 0
    sp.h_first = 0
    sp.h_last = 0
    sp.h_nbufs = d.n_buffers
    sp.h_vptrs = vptrs^
    sp.h_vlens = vlens^
    sp.trusted = True
    sp.remap = List[Int](length=n, fill=-1)
    sp.remap_cost = rb
    bud.used += rb


def _hold_dict(mut sp: _Spec, d: _Node, dvalid: Int, first: Int, last: Int, mut bud: _Budget, mut why: Int) raises:
    """Dictionary `d` (just checked whole, its words' bytes [first, last)) held as the column's (F-247c): the batch in hand
    that brought it is kept unreleased once it is copied (the C Data Interface lets a consumer move a batch's top struct, not
    its dictionary; a producer may free a dictionary's buffers with its parent). The one held before is let go first (its
    kept batch released when no other column holds it); a fresh remap (8 bytes a word) is counted beside it."""
    _drop_held(sp, bud)
    var n = d.length
    var rb = Float64(n) * 8.0
    if bud.over(rb):
        bud.refuse(sp.what + "'s dictionary of " + String(n) + " words (its remap, kept with it)", rb, why)
    sp.held = d.addr
    sp.keep = _KEEP_IN_HAND
    sp.h_len = n
    sp.h_off = d.offset
    sp.h_valid = dvalid
    sp.h_offs = d.buffer(1)
    sp.h_data = d.buffer(2)
    sp.h_first = first
    sp.h_last = last
    sp.trusted = True
    sp.remap = List[Int](length=n, fill=-1)
    sp.remap_cost = rb
    bud.used += rb


def _let_go(k: Int, mut bud: _Budget):
    """One column's hold on kept batch `k` given up: the batch released (once) when it was the last, and its count given back."""
    var refs = _get(k, _K_REFS) - 1
    _set(k, _K_REFS, refs)
    if refs > 0:
        return
    _release_at(k, _A_RELEASE)
    bud.used -= Float64(_get(k, _K_COST))
    _free(k)


def _drop_held(mut sp: _Spec, mut bud: _Budget):
    """The column's held dictionary let go: its kept batch released when no other column holds it (one held from the batch in
    hand is released with that batch, by its own path), its remap given back."""
    if sp.held == 0:
        return
    if sp.keep > 0:
        _let_go(sp.keep, bud)
    sp.held = 0
    sp.keep = 0
    sp.h_nbufs = 0
    sp.h_vptrs = List[Int]()
    sp.h_vlens = List[Int]()
    sp.trusted = False
    sp.remap = List[Int]()
    bud.used -= sp.remap_cost
    sp.remap_cost = 0.0


def _keep_or_release(mut specs: List[_Spec], a: Int, mut bud: _Budget) raises:
    """The batch in hand, copied: kept when a column now holds its dictionary (F-247c: its ArrowArray moved to a block of our
    own, shared by those columns, its count kept with it until the last lets go), else released and its count given back."""
    var holders = 0
    for i in range(len(specs)):
        if specs[i].keep == _KEEP_IN_HAND:
            holders += 1
    if holders == 0:
        _release_at(a, _A_RELEASE)
        bud.used -= bud.batch
        bud.batch = 0.0
        return
    var k = external_call["calloc", Int](1, ARRAY_BYTES + 16)
    if k == 0:
        raise Error("out of memory keeping a batch whose dictionary is held")
    unsafe_memcpy(dest=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=k),
                  src=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=a), count=ARRAY_BYTES)
    _set(a, _A_RELEASE, 0)                                 # moved: ours to release now
    _set(k, _K_REFS, holders)
    _set(k, _K_COST, Int(bud.batch))
    for i in range(len(specs)):
        if specs[i].keep == _KEEP_IN_HAND:
            specs[i].keep = k
    bud.batch = 0.0                                        # stays counted while kept


def _dict_word(sp: _Spec, k: Int, mut why: Int) raises -> String:
    """Word k of the held dictionary. Checked whole when it arrived; looked up in a later batch (a remap miss) its offsets/views are
    checked again inside the checked bytes and its text again as UTF-8 (F-247c: a producer that rewrites a kept batch's
    buffers breaks the interface's immutability, and is then refused or read wrong, never read outside what was checked)."""
    var at = sp.h_off + k
    if sp.text_view:
        if not sp.trusted:
            _view_ok(sp.h_offs, at, sp.h_vptrs, sp.h_vlens, sp.what_kid, why)
        var sl = _view_slice_ptrs(sp.h_offs, at, sp.h_vptrs)
        return _bytes_text(sl[0], sl[1])
    var w = 8 if sp.text_wide else 4
    if not sp.trusted:
        var lo = Int(_int_at(sp.h_offs, at, w, True))
        var hi = Int(_int_at(sp.h_offs, at + 1, w, True))
        if lo < sp.h_first or hi < lo or hi > sp.h_last:
            why = IMPORT_MALFORMED
            raise Error(sp.what_kid + ": word " + String(k) + "'s offsets changed after it was checked (a kept batch's buffers " +
                        "must not change)")
        _word_ok(sp.h_offs, sp.h_data, sp.text_wide, at, sp.what_kid, why)
    return _word_of(sp.h_offs, sp.h_data, sp.text_wide, at)


def _vector_rows(mut bud: _Budget, sp: _Spec, rows: Int, mut why: Int) raises:
    """Counts the engine's floats for `rows` more rows of a vector column whose width is known (4 bytes a float, NULL rows too)."""
    var b = Float64(rows) * Float64(sp.dim) * 4.0
    if bud.over(b):
        bud.refuse(sp.what + "'s " + String(rows) + " rows of " + String(sp.dim) + "-float vectors", b, why)
    bud.used += b


def _first_width(mut bud: _Budget, mut sp: _Spec, d: Int, before: Int, mut why: Int) raises:
    """A list column's width, from the stream's first row with values (row `before`): the NULL rows before it (d zeros each in
    the engine) counted."""
    if d < 1 or d > VECTOR_MAX_DIM:
        why = IMPORT_UNSUPPORTED if d > VECTOR_MAX_DIM else IMPORT_MALFORMED
        raise Error(sp.what + ": a vector of " + String(d) + " values (a VECTOR holds 1 .. " + String(VECTOR_MAX_DIM) + ")")
    var b = Float64(before) * Float64(d) * 4.0
    if bud.over(b):
        bud.refuse(sp.what + "'s " + String(before) + " NULL rows before its first vector, at " + String(d) + " floats each", b, why)
    bud.used += b
    sp.dim = d


def _check_column(mut sp: _Spec, a: Int, poff: Int, n: Int, rows_before: Int, batch: Int, mut bud: _Budget, mut why: Int) raises:
    """Rows [poff, poff + n) of column array `a` (a child of batch `batch`, whose offset is poff) checked whole as the batch
    arrives, before any of it is copied (F-241e): structure, offsets, UTF-8, dictionary indices (its dictionary checked whole
    unless it is the column's held one, told by its addresses, or holds the held one's words, F-247b), a list's widths, NULLs inside vectors, uint64
    range; and the producer's buffers counted to their reach (F-247: each from its start to the end of the batch's rows,
    offset + length: values, validity, offsets, text bytes to the last offset, vector floats, the dictionary), then the
    engine's vector floats. Nothing is copied here."""
    ref what = sp.what
    var src = sp.src
    var nb = 2
    var nk = 0
    if src == _F_NULL:
        nb = 0
    elif src == _F_TEXT:
        nb = 3
    elif src == _F_TEXT_VIEW:
        nb = -3
    elif src == _F_FSL:
        nb = 1
        nk = 1
    elif src == _F_LIST:
        nk = 1
    var nd = _Node(a, what, nb, nk, why)
    nd.need(poff + n, what, why)
    var base = poff + nd.offset
    if src == _F_NULL:
        return
    var valid = nd.validity(what, why)
    var vbytes = (base + n + 7) // 8 if valid != 0 else 0          # every buffer's reach: from its start to the batch's last row
    if src == _F_TEXT:
        var w = 8 if sp.text_wide else 4
        var offs = nd.buffer(1)
        var last = _offsets(offs, w, base, n, _MAX_LEN, what, why)
        var first = Int(_int_at(offs, base, w, True))
        var tbytes = last - first
        _batch_bytes(bud, sp, tbytes, vbytes + (base + n + 1) * w + last, "", " text bytes (with offsets and validity)", batch, why)
        var data = nd.data(2, tbytes, what, why)
        if valid == 0 and tbytes <= IMPORT_MAX_WORD and (tbytes == 0 or _all_ascii(data + first, tbytes)):
            return
        for i in range(n):
            if valid == 0 or _bit_at(valid, base + i):
                _word_ok(offs, data, sp.text_wide, base + i, what, why)
        return
    if src == _F_TEXT_VIEW:
        var views = nd.data(1, n, what, why)
        var vptrs = List[Int]()
        var vlens = List[Int]()
        var dtotal = _view_data_meta(nd, what, vptrs, vlens, why)
        _batch_bytes(bud, sp, dtotal, vbytes + (base + n) * 16 + len(vlens) * 8 + dtotal, "", " utf8_view bytes (with views, lengths and validity)", batch, why)
        # Lazy per-buffer whole-buffer UTF-8 cache (-1: unchecked, 0: contains non-UTF-8 gap bytes, 2: entire buffer is valid UTF-8).
        # If the entire buffer is valid UTF-8, any subslice [bo, bo+vlen) is valid UTF-8 iff neither start nor end splits a codepoint (O(1)!).
        var data_utf8 = List[Int8](length=len(vptrs), fill=-1)
        var data_hits = List[Int](length=len(vptrs), fill=0)
        # Cap actual bytes scanned by per-slice _utf8_ok when a buffer has non-UTF-8 gap bytes (data_utf8 == 0).
        var max_scan = max(dtotal * 8, 64 << 20)
        var scanned = 0
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                continue
            var vp = views + 16 * (base + i)
            var vlen = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp)[])
            if vlen >= 0 and vlen <= 12:
                if vlen == 0 or _all_ascii(vp + 4, vlen):
                    continue
                _view_ok(views, base + i, vptrs, vlens, what, why)
                continue
            if vlen > 12 and vlen <= IMPORT_MAX_WORD:
                var bi = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 8)[])
                var bo = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=vp + 12)[])
                if bi >= 0 and bi < len(vptrs) and bo >= 0 and vlen <= vlens[bi] and bo <= vlens[bi] - vlen and vptrs[bi] != 0:
                    data_hits[bi] += 1
                    if data_utf8[bi] == -1 and (data_hits[bi] >= 64 or vlen * 8 >= vlens[bi]):
                        data_utf8[bi] = Int8(2) if (vlens[bi] == 0 or _utf8_ok(vptrs[bi], vlens[bi])) else Int8(0)
                    if data_utf8[bi] == 2:
                        var end_off = bo + vlen
                        if (_u8(vptrs[bi] + bo) & 0xC0) != 0x80 and (end_off == vlens[bi] or (_u8(vptrs[bi] + end_off) & 0xC0) != 0x80):
                            continue
                        why = IMPORT_MALFORMED
                        raise Error(what + ": a text value is not UTF-8")
                    if vlen > max_scan - scanned:
                        why = IMPORT_MALFORMED
                        raise Error(what + ": utf8_view UTF-8 scan exceeds amplification cap (" + String(max_scan) + " bytes across " + String(dtotal) + " bytes of data buffers)")
                    scanned += vlen
                    if _utf8_ok(vptrs[bi] + bo, vlen):
                        continue
            _view_ok(views, base + i, vptrs, vlens, what, why)
        return
    if src == _F_DICT:
        var idx = nd.data(1, n, what, why)
        var d = _Node(nd.dictionary, sp.what_kid, -3 if sp.text_view else 3, 0, why)
        if d.length > IMPORT_MAX_ROWS:
            why = IMPORT_MALFORMED
            raise Error(what + "'s dictionary holds " + String(d.length) + " words (at most " + String(IMPORT_MAX_ROWS) + ")")
        if _get(nd.dictionary, _A_RELEASE) == 0:
            why = IMPORT_MALFORMED
            raise Error(sp.what_kid + " is released (its release callback is NULL)")
        var dvalid = d.validity(sp.what_kid, why)
        sp.trusted = False                                 # set again when this batch's dictionary is checked whole
        if sp.text_view:
            var vptrs = List[Int]()
            var vlens = List[Int]()
            var dtotal = _view_data_meta(d, sp.what_kid, vptrs, vlens, why)
            if not _same_place_view(sp, d, dvalid, vptrs, vlens):
                var dheld = (d.offset + d.length) * 16 + len(vlens) * 8 + ((d.offset + d.length + 7) // 8 if dvalid != 0 else 0)
                if bud.over(Float64(dheld) + Float64(d.length) * 8.0):
                    bud.refuse(what + "'s dictionary of " + String(d.length) + " words in batch " + String(batch),
                               Float64(dheld) + Float64(d.length) * 8.0, why)
                bud.used += Float64(dheld)
                bud.batch += Float64(dheld)
                _batch_bytes(bud, sp, dtotal, dtotal, "dictionary's ", " utf8_view data bytes", batch, why)
                var dviews = d.data(1, d.length, sp.what_kid, why)
                var d_utf8 = List[Int8](length=len(vptrs), fill=-1)
                var d_hits = List[Int](length=len(vptrs), fill=0)
                var dmax_scan = max(dtotal * 8, 64 << 20)
                var dscanned = 0
                for k in range(d.length):
                    if dvalid != 0 and not _bit_at(dvalid, d.offset + k):
                        continue
                    var dvp = dviews + 16 * (d.offset + k)
                    var dvlen = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=dvp)[])
                    if dvlen >= 0 and dvlen <= 12:
                        if dvlen == 0 or _all_ascii(dvp + 4, dvlen):
                            continue
                    elif dvlen > 12 and dvlen <= IMPORT_MAX_WORD:
                        var dbi = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=dvp + 8)[])
                        var dbo = Int(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=dvp + 12)[])
                        if dbi >= 0 and dbi < len(vptrs) and dbo >= 0 and dvlen <= vlens[dbi] and dbo <= vlens[dbi] - dvlen and vptrs[dbi] != 0:
                            d_hits[dbi] += 1
                            if d_utf8[dbi] == -1 and (d_hits[dbi] >= 64 or dvlen * 8 >= vlens[dbi]):
                                d_utf8[dbi] = Int8(2) if (vlens[dbi] == 0 or _utf8_ok(vptrs[dbi], vlens[dbi])) else Int8(0)
                            if d_utf8[dbi] == 2:
                                var dend_off = dbo + dvlen
                                if (_u8(vptrs[dbi] + dbo) & 0xC0) != 0x80 and (dend_off == vlens[dbi] or (_u8(vptrs[dbi] + dend_off) & 0xC0) != 0x80):
                                    continue
                                why = IMPORT_MALFORMED
                                raise Error(sp.what_kid + ": a text value is not UTF-8")
                            if dvlen > dmax_scan - dscanned:
                                why = IMPORT_MALFORMED
                                raise Error(sp.what_kid + ": utf8_view dictionary UTF-8 scan exceeds amplification cap (" + String(dmax_scan) + " bytes)")
                            dscanned += dvlen
                            if _utf8_ok(vptrs[dbi] + dbo, dvlen):
                                continue
                    _view_ok(dviews, d.offset + k, vptrs, vlens, sp.what_kid, why)
                _hold_dict_view(sp, d, dvalid, vptrs^, vlens^, bud, why)
        else:
            var dw = 8 if sp.text_wide else 4
            var doffs = d.buffer(1)
            # F-247c: the held dictionary (its batch kept unreleased) handed again, told by its addresses: O(1), no check, no
            # count (its kept batch is counted). Any other is counted with the batch and checked whole unless it holds the held
            # one's words at other addresses (compared byte for byte); checked, it becomes the held one and its batch is kept.
            if not _same_place(sp, d, dvalid):
                var dheld = (d.offset + d.length + 1) * dw + ((d.offset + d.length + 7) // 8 if dvalid != 0 else 0)
                if bud.over(Float64(dheld) + Float64(d.length) * 8.0):        # and room for its remap
                    bud.refuse(what + "'s dictionary of " + String(d.length) + " words in batch " + String(batch),
                               Float64(dheld) + Float64(d.length) * 8.0, why)
                bud.used += Float64(dheld)
                bud.batch += Float64(dheld)
                if doffs == 0:
                    why = IMPORT_MALFORMED
                    raise Error(sp.what_kid + ": its offsets buffer is NULL")
                var same = False                               # the held one's words at other addresses
                if sp.held != 0 and d.length == sp.h_len and (d.buffer(2) != 0 or sp.h_last == sp.h_first):
                    same = _same_bytes(sp, d, dvalid, dw)
                var dlast: Int
                if same:                                       # its offsets and words are the ones checked: valid
                    dlast = sp.h_last
                else:
                    dlast = _offsets(doffs, dw, d.offset, d.length, _MAX_LEN, sp.what_kid, why)
                var dfirst = Int(_int_at(doffs, d.offset, dw, True))
                _batch_bytes(bud, sp, dlast - dfirst, dlast, "dictionary's ", " text bytes", batch, why)
                var ddata = d.data(2, dlast - dfirst, sp.what_kid, why)   # NULL is allowed when the words hold no byte at all
                if not same:
                    for k in range(d.length):
                        if dvalid == 0 or _bit_at(dvalid, d.offset + k):
                            _word_ok(doffs, ddata, sp.text_wide, d.offset + k, sp.what_kid, why)
                    _hold_dict(sp, d, dvalid, dfirst, dlast, bud, why)
        _batch_bytes(bud, sp, n, vbytes + (base + n) * sp.width, "", " dictionary indices (with validity)", batch, why)
        if valid == 0 and sp.width == 4 and not sp.signed:
            var p32 = Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=idx + 4 * base)
            var lim = d.length
            for i in range(n):
                var k = Int(p32[i])
                if k >= lim:
                    why = IMPORT_MALFORMED
                    raise Error(what + ": index " + String(k) + " is outside its dictionary's " + String(d.length) + " words")
            return
        if valid == 0 and sp.width == 4 and sp.signed:
            var p32 = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=idx + 4 * base)
            var lim = d.length
            for i in range(n):
                var k = Int(p32[i])
                if k < 0 or k >= lim:
                    why = IMPORT_MALFORMED
                    raise Error(what + ": index " + String(k) + " is outside its dictionary's " + String(d.length) + " words")
            return
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                continue
            var k = Int(_int_at(idx, base + i, sp.width, sp.signed))
            if k < 0 or k >= d.length:
                why = IMPORT_MALFORMED
                raise Error(what + ": index " + String(k) + " is outside its dictionary's " + String(d.length) + " words")
        return
    if src == _F_FSL or src == _F_LIST:
        var kid = _Node(nd.child(0), sp.what_kid, 2, 0, why)
        var kvalid = kid.validity(sp.what_kid, why)
        var vals = kid.buffer(1)
        var esize = 8 if sp.f64 else 4
        var offs = 0
        var floats: Int
        var obytes = 0
        var kreach: Int                                     # the child's floats from its buffer's start to the batch's last
        if src == _F_FSL:
            kid.need((base + n) * sp.dim, sp.what_kid, why)
            floats = n * sp.dim
            kreach = kid.offset + (base + n) * sp.dim
        else:
            offs = nd.buffer(1)
            var last = _offsets(offs, sp.width, base, n, kid.length, what, why)
            floats = last - Int(_int_at(offs, base, sp.width, True))
            obytes = (base + n + 1) * sp.width
            kreach = kid.offset + last
        _batch_bytes(bud, sp, floats, vbytes + obytes + kreach * esize + ((kreach + 7) // 8 if kvalid != 0 else 0), "",
                     " vector values (with offsets and validity)", batch, why)
        if vals == 0 and kid.length > 0:
            why = IMPORT_MALFORMED
            raise Error(sp.what_kid + ": buffer 1 is NULL")
        if src == _F_FSL or sp.dim > 0:                     # the engine's floats: every row, NULL rows too
            _vector_rows(bud, sp, n, why)
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                continue
            var at: Int
            var cnt: Int
            if src == _F_FSL:
                at = (base + i) * sp.dim
                cnt = sp.dim
            else:
                at = Int(_int_at(offs, base + i, sp.width, True))
                cnt = Int(_int_at(offs, base + i + 1, sp.width, True)) - at
                if sp.dim == 0:                             # the stream's first row with values: its width
                    _first_width(bud, sp, cnt, rows_before + i, why)
                    _vector_rows(bud, sp, n - i, why)
                elif cnt != sp.dim:
                    why = IMPORT_MALFORMED
                    raise Error(what + ": a row of " + String(cnt) + " values in a column of " + String(sp.dim) + " (a VECTOR has one width)")
            if kvalid != 0:
                for j in range(cnt):
                    if not _bit_at(kvalid, at + j + kid.offset):
                        why = IMPORT_MALFORMED
                        raise Error(what + ": a NULL inside a vector (a vector's values are all present, or its row is NULL)")
        return
    var data = nd.data(1, n, what, why)
    var vb: Int
    var reach = base + n
    if src == _F_BOOL:
        vb = (reach + 7) // 8
    elif src == _F_INT or src == _F_UINT:
        vb = reach * sp.width
    elif src == _F_F32 or src == _F_DATE32:
        vb = reach * 4
    elif src == _F_DEC:
        vb = reach * 16
    else:
        vb = reach * 8
    _batch_bytes(bud, sp, n, vbytes + vb, "", " values (with validity)", batch, why)
    if src == _F_UINT and sp.width == 8:
        for i in range(n):
            var k = base + i
            if valid != 0 and not _bit_at(valid, k):
                continue
            var v = _int_at(data, k, 8, False)
            if v < 0:
                why = IMPORT_UNSUPPORTED
                raise Error(what + ": uint64 value " + String(UInt64(v)) + " is past int64 (an INT is int64)")
    if src == _F_TS and sp.ts_mul > 1:
        var lim = Int64.MAX // sp.ts_mul
        for i in range(n):
            var k = base + i
            if valid != 0 and not _bit_at(valid, k):
                continue
            var v = _int_at(data, k, 8, True)
            if v < -lim or v > lim:
                why = IMPORT_UNSUPPORTED
                raise Error(what + ": timestamp value " + String(v) + " overflows int64 nanoseconds (TIMESTAMP[ns] covers 1677-09-21 .. 2262-04-11)")


def _keep_word(mut t: Table, c: Int, word: String, sp: _Spec, mut bud: _Budget, mut why: Int) raises -> Int:
    """A TEXT column's code for `word`; a word the column does not hold yet is counted against the budget before it is added."""
    if t.cols[c].dict[].codes.get(word, -1) < 0:
        var b = Float64(2 * word.byte_length() + WORD_COST)
        if bud.over(b):
            bud.refuse(sp.what + "'s new word of " + String(word.byte_length()) + " bytes", b, why)
        bud.used += b
    return t.add_word(c, word)


def _keep_word_raw(
    mut t: Table, c: Int, p: Int, byte_len: Int, mut sp: _Spec, mut bud: _Budget, mut why: Int
) raises -> Int:
    """Zero-allocation raw-byte dictionary interning for TEXT / TEXT_VIEW columns."""
    if len(sp.intern_slots) == 0:
        sp.intern_slots = List[Int32](length=256, fill=0)
    var h = _fnv1a_raw(p, byte_len)
    var cap = len(sp.intern_slots)
    var mask = cap - 1
    var pos = Int(h) & mask
    while True:
        var slot = Int(sp.intern_slots[pos])
        if slot == 0:
            break
        var code = slot - 1
        if sp.intern_hashes[code] == h:
            ref w = t.cols[c].dict[].words[code]
            if w.byte_length() == byte_len:
                if byte_len == 0 or _raw_eq(Int(w.unsafe_ptr()), p, byte_len):
                    _ = w.byte_length()
                    return code
                _ = w.byte_length()
        pos = (pos + 1) & mask
    var b = Float64(2 * byte_len + WORD_COST)
    if bud.over(b):
        bud.refuse(sp.what + "'s new word of " + String(byte_len) + " bytes", b, why)
    bud.used += b
    var word = _bytes_text(p, byte_len)
    var code = t.add_word(c, word)
    while len(sp.intern_hashes) <= code:
        sp.intern_hashes.append(0)
    sp.intern_hashes[code] = h
    if (code + 1) * 10 >= cap * 6:
        var ncap = cap * 2
        var nmask = ncap - 1
        var nslots = List[Int32](length=ncap, fill=0)
        for ci in range(len(sp.intern_hashes)):
            var np = Int(sp.intern_hashes[ci]) & nmask
            while nslots[np] != 0:
                np = (np + 1) & nmask
            nslots[np] = Int32(ci + 1)
        sp.intern_slots = nslots^
    else:
        sp.intern_slots[pos] = Int32(code + 1)
    return code


def _valid_of(a: Int) -> Int:
    """An array's validity bitmap to read (0: every row valid), checked by _Node.validity when its batch arrived."""
    if _get(a, _A_N_BUFFERS) == 0 or _get(a, _A_NULL_COUNT) == 0:
        return 0
    return _get(_get(a, _A_BUFFERS), 0)


def _copy_column(mut t: Table, mut sp: _Spec, a: Int, poff: Int, n: Int, mut bud: _Budget, mut why: Int) raises:
    """Rows [poff, poff + n) of column array `a` appended to the table (its lists grown already, _make_room): checked whole by
    _check_column when its batch arrived, so only the budget (new words, a dictionary's remap) can refuse here."""
    if n == 0:
        return
    var src = sp.src
    var c = sp.col
    if src == _F_NULL:
        for _ in range(n):
            t.cols[c].push(0, False)
        return
    var base = poff + _get(a, _A_OFFSET)
    var bufs = _get(a, _A_BUFFERS)
    var valid = _valid_of(a)
    if src == _F_TEXT:
        var offs = _get(bufs, 1)
        var data = _get(bufs, 2)
        var w = 8 if sp.text_wide else 4
        if valid == 0:
            var start = t.cols[c].row_count()
            var dst = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=t.cols[c].begin_dense_i64(n))
            for i in range(n):
                var lo = Int(_int_at(offs, base + i, w, True))
                var hi = Int(_int_at(offs, base + i + 1, w, True))
                var code = _keep_word_raw(t, c, data + lo, hi - lo, sp, bud, why)
                dst[i] = Int64(code)
            t.cols[c].finish_dense_i64(start, n)
            return
        for i in range(n):
            if not _bit_at(valid, base + i):
                t.cols[c].push(0, False)
                continue
            var lo = Int(_int_at(offs, base + i, w, True))
            var hi = Int(_int_at(offs, base + i + 1, w, True))
            var code = _keep_word_raw(t, c, data + lo, hi - lo, sp, bud, why)
            t.cols[c].push(Int64(code), True)
        return
    if src == _F_TEXT_VIEW:
        var views = _get(bufs, 1)
        # Open-addressed (ptr, len) -> code memo for out-of-line views (grows up to 262,144 slots so large Polars random gathers stay O(1)).
        var mcap = 256
        var mmask = mcap - 1
        var mcount = 0
        var mc_ptr = List[Int](length=mcap, fill=0)
        var mc_len = List[Int32](length=mcap, fill=-1)
        var mc_code = List[Int32](length=mcap, fill=-1)
        if valid == 0:
            var start = t.cols[c].row_count()
            var dst = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=t.cols[c].begin_dense_i64(n))
            for i in range(n):
                var sl = _view_slice_bufs(views, base + i, bufs)
                var code = 0
                if sl[1] > 12:
                    var mpos = Int(((UInt64(sl[0]) * 0x9E3779B97F4A7C15) ^ (UInt64(sl[1]) * 0xBF58476D1CE4E5B9)) >> 32) & mmask
                    var hit = False
                    while mc_len[mpos] >= 0:
                        if mc_ptr[mpos] == sl[0] and Int(mc_len[mpos]) == sl[1]:
                            code = Int(mc_code[mpos])
                            hit = True
                            break
                        mpos = (mpos + 1) & mmask
                    if not hit:
                        code = _keep_word_raw(t, c, sl[0], sl[1], sp, bud, why)
                        if mcount < 150_000:
                            if (mcount + 1) * 10 >= mcap * 6 and mcap < 262_144:
                                var ncap = mcap * 2
                                var nmask = ncap - 1
                                var np = List[Int](length=ncap, fill=0)
                                var nl = List[Int32](length=ncap, fill=-1)
                                var nc = List[Int32](length=ncap, fill=-1)
                                for mi in range(mcap):
                                    if mc_len[mi] >= 0:
                                        var p2 = Int(((UInt64(mc_ptr[mi]) * 0x9E3779B97F4A7C15) ^ (UInt64(mc_len[mi]) * 0xBF58476D1CE4E5B9)) >> 32) & nmask
                                        while nl[p2] >= 0:
                                            p2 = (p2 + 1) & nmask
                                        np[p2] = mc_ptr[mi]
                                        nl[p2] = mc_len[mi]
                                        nc[p2] = mc_code[mi]
                                mc_ptr = np^
                                mc_len = nl^
                                mc_code = nc^
                                mcap = ncap
                                mmask = nmask
                                mpos = Int(((UInt64(sl[0]) * 0x9E3779B97F4A7C15) ^ (UInt64(sl[1]) * 0xBF58476D1CE4E5B9)) >> 32) & mmask
                                while mc_len[mpos] >= 0:
                                    mpos = (mpos + 1) & mmask
                            mc_ptr[mpos] = sl[0]
                            mc_len[mpos] = Int32(sl[1])
                            mc_code[mpos] = Int32(code)
                            mcount += 1
                else:
                    code = _keep_word_raw(t, c, sl[0], sl[1], sp, bud, why)
                dst[i] = Int64(code)
            t.cols[c].finish_dense_i64(start, n)
            return
        for i in range(n):
            if not _bit_at(valid, base + i):
                t.cols[c].push(0, False)
                continue
            var sl = _view_slice_bufs(views, base + i, bufs)
            var code = 0
            if sl[1] > 12:
                var mpos = Int(((UInt64(sl[0]) * 0x9E3779B97F4A7C15) ^ (UInt64(sl[1]) * 0xBF58476D1CE4E5B9)) >> 32) & mmask
                var hit = False
                while mc_len[mpos] >= 0:
                    if mc_ptr[mpos] == sl[0] and Int(mc_len[mpos]) == sl[1]:
                        code = Int(mc_code[mpos])
                        hit = True
                        break
                    mpos = (mpos + 1) & mmask
                if not hit:
                    code = _keep_word_raw(t, c, sl[0], sl[1], sp, bud, why)
                    if mcount < 150_000:
                        if (mcount + 1) * 10 >= mcap * 6 and mcap < 262_144:
                            var ncap = mcap * 2
                            var nmask = ncap - 1
                            var np = List[Int](length=ncap, fill=0)
                            var nl = List[Int32](length=ncap, fill=-1)
                            var nc = List[Int32](length=ncap, fill=-1)
                            for mi in range(mcap):
                                if mc_len[mi] >= 0:
                                    var p2 = Int(((UInt64(mc_ptr[mi]) * 0x9E3779B97F4A7C15) ^ (UInt64(mc_len[mi]) * 0xBF58476D1CE4E5B9)) >> 32) & nmask
                                    while nl[p2] >= 0:
                                        p2 = (p2 + 1) & nmask
                                    np[p2] = mc_ptr[mi]
                                    nl[p2] = mc_len[mi]
                                    nc[p2] = mc_code[mi]
                            mc_ptr = np^
                            mc_len = nl^
                            mc_code = nc^
                            mcap = ncap
                            mmask = nmask
                            mpos = Int(((UInt64(sl[0]) * 0x9E3779B97F4A7C15) ^ (UInt64(sl[1]) * 0xBF58476D1CE4E5B9)) >> 32) & mmask
                            while mc_len[mpos] >= 0:
                                mpos = (mpos + 1) & mmask
                        mc_ptr[mpos] = sl[0]
                        mc_len[mpos] = Int32(sl[1])
                        mc_code[mpos] = Int32(code)
                        mcount += 1
            else:
                code = _keep_word_raw(t, c, sl[0], sl[1], sp, bud, why)
            t.cols[c].push(Int64(code), True)
        return
    if src == _F_DICT:
        var idx = _get(bufs, 1)
        var doff = sp.h_off                                # the held dictionary: this batch's, or one with its words (_check_column)
        var dvalid = sp.h_valid
        if valid == 0 and dvalid == 0:
            var start = t.cols[c].row_count()
            var dst = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=t.cols[c].begin_dense_i64(n))
            if sp.width == 4 and not sp.signed:
                var p32 = Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=idx + 4 * base)
                for i in range(n):
                    var k = Int(p32[i])
                    var code = sp.remap[k]
                    if code < 0:
                        code = _keep_word(t, c, _dict_word(sp, k, why), sp, bud, why)
                        sp.remap[k] = code
                    dst[i] = Int64(code)
            elif sp.width == 4 and sp.signed:
                var p32 = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=idx + 4 * base)
                for i in range(n):
                    var k = Int(p32[i])
                    var code = sp.remap[k]
                    if code < 0:
                        code = _keep_word(t, c, _dict_word(sp, k, why), sp, bud, why)
                        sp.remap[k] = code
                    dst[i] = Int64(code)
            else:
                for i in range(n):
                    var k = Int(_int_at(idx, base + i, sp.width, sp.signed))
                    var code = sp.remap[k]
                    if code < 0:
                        code = _keep_word(t, c, _dict_word(sp, k, why), sp, bud, why)
                        sp.remap[k] = code
                    dst[i] = Int64(code)
            t.cols[c].finish_dense_i64(start, n)
            return
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                t.cols[c].push(0, False)
                continue
            var k = Int(_int_at(idx, base + i, sp.width, sp.signed))
            if dvalid != 0 and not _bit_at(dvalid, doff + k):
                t.cols[c].push(0, False)
                continue
            var code = sp.remap[k]
            if code < 0:
                code = _keep_word(t, c, _dict_word(sp, k, why), sp, bud, why)
                sp.remap[k] = code
            t.cols[c].push(Int64(code), True)
        return
    if src == _F_FSL or src == _F_LIST:
        var kid = _get(_get(a, _A_CHILDREN), 0)
        var koff = _get(kid, _A_OFFSET)
        var vals = _get(_get(kid, _A_BUFFERS), 1)
        var esize = 8 if sp.f64 else 4
        var offs = _get(bufs, 1) if src == _F_LIST else 0
        ref col = t.cols[c]
        if sp.dim > 0 and col.dim != sp.dim:                # a list's width, known from this batch on: the NULL rows before
            col.dim = sp.dim                                # it (no width then) get their zeros now (counted by _first_width)
            for _ in range(len(col.values) * sp.dim - len(col.vecs)):
                col.vecs.append(0)
        for i in range(n):
            if valid != 0 and not _bit_at(valid, base + i):
                col.vecs.resize(len(col.vecs) + sp.dim, 0)
                col.push(0, False)
                continue
            var at = (base + i) * sp.dim if src == _F_FSL else Int(_int_at(offs, base + i, sp.width, True))
            if not sp.f64:                                  # float32 rows copied whole (the room was made: no regrow here)
                var at_end = len(col.vecs)
                col.vecs.resize(unsafe_uninit_length=at_end + sp.dim)
                unsafe_memcpy(dest=col.vecs.unsafe_ptr() + at_end,
                              src=UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=vals + 4 * (koff + at)), count=sp.dim)
                col.push(0, True)
                continue
            for j in range(sp.dim):
                var e = koff + at + j
                if sp.f64:
                    col.vecs.append(Float32(Pointer[Float64, MutUntrackedOrigin](unsafe_from_address=vals + esize * e)[]))
                else:
                    col.vecs.append(Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=vals + esize * e)[])
            col.push(0, True)
        return
    var data = _get(bufs, 1)
    if valid == 0 and src != _F_DEC:
        var start = t.cols[c].row_count()
        var dst = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=t.cols[c].begin_dense_i64(n))
        if (src == _F_INT and sp.width == 8) or (src == _F_UINT and sp.width == 8) or src == _F_F64 or (src == _F_TS and sp.ts_mul == 1):
            unsafe_memcpy(dest=dst, src=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=data + 8 * base), count=n)
        elif src == _F_INT and sp.width == 4 or src == _F_DATE32:
            var src32 = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=data + 4 * base)
            for i in range(n):
                dst[i] = Int64(src32[i])
        elif src == _F_UINT and sp.width == 4:
            var srcu32 = Pointer[UInt32, MutUntrackedOrigin](unsafe_from_address=data + 4 * base)
            for i in range(n):
                dst[i] = Int64(srcu32[i])
        elif src == _F_F32:
            var srcf32 = Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=data + 4 * base)
            for i in range(n):
                dst[i] = Int64(Float64(srcf32[i]).to_bits())
        elif src == _F_INT or src == _F_UINT:
            for i in range(n):
                dst[i] = _int_at(data, base + i, sp.width, src == _F_INT)
        elif src == _F_BOOL:
            for i in range(n):
                dst[i] = Int64(1) if _bit_at(data, base + i) else Int64(0)
        elif src == _F_DATE64:
            var src64 = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 8 * base)
            for i in range(n):
                dst[i] = src64[i] // 86400000
        elif src == _F_TS:
            var src64 = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 8 * base)
            for i in range(n):
                dst[i] = src64[i] * sp.ts_mul
        t.cols[c].finish_dense_i64(start, n)
        return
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
            t.cols[c].push(_int_at(data, k, sp.width, False), True)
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
        elif src == _F_TS:
            t.cols[c].push(_int_at(data, k, 8, True) * sp.ts_mul, True)
        else:                                                   # _F_DEC: 16-byte little-endian integers
            var lo = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 16 * k)[]
            var hi = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=data + 16 * k + 8)[]
            _push_wide(t, c, lo, hi, True)


def _row_bytes(sp: _Spec) -> Int:
    """The bytes one row of the column takes in the engine before its text or vector floats (a value, its validity, a DECIMAL's
    high word); words and floats are counted once their offsets and width are known."""
    var b = 9
    if sp.src == _F_DEC:
        b += 8
    return b


def _batch_rows(mut specs: List[_Spec], a: Int, rows_before: Int, batch: Int, per_row: Int, mut bud: _Budget,
                mut why: Int) raises -> Int:
    """Batch `batch` (a struct array, one child a column) checked whole as it arrives, before the next is pulled (F-241e), and
    counted: its rows in the engine (`per_row`, the columns' _row_bytes), then each column's checks, the producer buffers it reaches and its
    vector floats (_check_column). Returns its rows."""
    var nd = _Node(a, "a batch", 1, len(specs), why)
    if nd.nulls > 0:
        why = IMPORT_MALFORMED
        raise Error("a batch has NULL rows of its own (a record batch's struct array has none)")
    var n = nd.length
    if rows_before + n > IMPORT_MAX_ROWS:
        why = IMPORT_MALFORMED
        raise Error("the stream holds more than " + String(IMPORT_MAX_ROWS) + " rows: refused")
    var b = Float64(n) * Float64(per_row)
    if bud.over(b):
        bud.refuse("a batch of " + String(n) + " rows of " + String(len(specs)) + " columns (" + String(rows_before + n) +
                   " rows in the stream)", b, why)
    bud.used += b
    for c in range(len(specs)):
        _check_column(specs[c], nd.child(c), nd.offset, n, rows_before, batch, bud, why)
    return n


def _give_back(lo: Int, hi: Int, page: Int):
    """The whole pages (of `page` bytes, page_size()) inside [lo, hi) handed back to the OS: their bytes are dead (a buffer about
    to be freed), and Mojo's allocator would keep them resident (F-247)."""
    var a = (lo + page - 1) // page * page
    var b = hi // page * page
    if b > a:
        comptime if CompilationTarget.is_linux():
            _ = external_call["madvise", Int32](a, b - a, Int32(4))           # MADV_DONTNEED
        else:
            _ = external_call["madvise", Int32](a, b - a, Int32(7))           # MADV_FREE_REUSABLE (Darwin)


def _grow[dt: DType](mut xs: List[Scalar[dt]], need: Int, sp: _Spec, part: StaticString, mut bud: _Budget, mut why: Int) raises:
    """`xs` with room for `need` values (F-247): a regrow (2x, 8x from GROW_FAST, F-247b: the untouched part is not resident) copies the old buffer in GROW_PIECE pieces and
    gives each copied piece's pages back before the old buffer is freed, so the peak is the values plus one piece, not the
    old buffer kept by the allocator beside the new one; the piece in flight must fit the budget (the values are counted
    already, with their rows)."""
    var cap = xs.capacity()
    if cap >= need:
        return
    var sz = size_of[Scalar[dt]]()
    var n = len(xs)
    var page = bud.page
    var flight = Float64(min(n * sz, GROW_PIECE) + 2 * page)
    if bud.over(flight):
        bud.refuse(sp.what + "'s " + String(part) + " grown past " + String(cap) + " (a piece of the old buffer in flight)", flight, why)
    var nc = max(need, max(cap * (8 if cap * sz >= GROW_FAST else 2), 16))
    nc = max(need, min(nc, bud.limit // sz))             # never past the budget: address space a column could never fill
    if cap * sz < _HUGE and nc * sz >= _HUGE:            # past 2 MB the list is touched in huge pages: its last one counted
        if bud.over(Float64(_HUGE)):                      # whole, once (a list's capacity crosses this once)
            bud.refuse(sp.what + "'s " + String(part) + " grown past " + String(cap) + " (its last huge page)", Float64(_HUGE), why)
        bud.used += Float64(_HUGE)
    if cap * sz >= GROW_FAST:                             # F-247b: an 8x regrow leaves up to one huge page more resident beside
        if bud.over(Float64(_HUGE)):                      # the columns (the allocator's, outside the values: 1 .. 2 MB measured
            bud.refuse(sp.what + "'s " + String(part) + " grown past " + String(cap) + " (a huge page beside its regrow)",
                       Float64(_HUGE), why)               # with pagemap, 400k x 768 floats), counted for good
        bud.used += Float64(_HUGE)
    var old = xs^
    xs = List[Scalar[dt]](unsafe_uninit_length=nc)       # untouched pages are not resident
    xs.resize(n, 0)                                       # the length back to the values held (the capacity stays)
    var p = Int(old.unsafe_ptr())
    var per = max(GROW_PIECE // sz, 1)
    var done = (p + page - 1) // page * page              # given back up to here
    var i = 0
    while i < n:
        var k = min(per, n - i)
        unsafe_memcpy(dest=xs.unsafe_ptr() + i, src=old.unsafe_ptr() + i, count=k)
        var upto = (p + (i + k) * sz) // page * page
        if upto > done:
            _give_back(done, upto, page)
            done = upto
        i += k
    _ = old^


def _make_room(mut t: Table, specs: List[_Spec], a: Int, rows: Int, mut bud: _Budget, mut why: Int) raises:
    """Every column's lists grown to hold the stream's first `rows` rows before batch `a` is copied (F-247): values, the
    validity bitmap when the column has one or the batch may add a NULL, a wide DECIMAL's upper words, a vector's floats."""
    var kids = _get(a, _A_CHILDREN)
    for i in range(len(specs)):
        ref sp = specs[i]
        ref col = t.cols[sp.col]
        _grow(col.values, rows, sp, "values", bud, why)
        var kid = _get(kids, i)
        var nullable = sp.src == _F_NULL or _valid_of(kid) != 0 or (sp.src == _F_DICT and _valid_of(_get(kid, _A_DICTIONARY)) != 0)
        if len(col.validity) > 0 or nullable:
            _grow(col.validity, (rows + 7) // 8, sp, "validity", bud, why)
        if len(col.high) > 0:
            _grow(col.high, rows, sp, "upper words", bud, why)
        if (sp.src == _F_FSL or sp.src == _F_LIST) and sp.dim > 0:
            _grow(col.vecs, rows * sp.dim, sp, "vector floats", bud, why)


def _batch(mut t: Table, mut specs: List[_Spec], a: Int, mut bud: _Budget, mut why: Int) raises:
    """One batch's values appended (checked whole by _batch_rows as it arrived)."""
    var poff = _get(a, _A_OFFSET)
    var n = _get(a, _A_LENGTH)
    var kids = _get(a, _A_CHILDREN)
    for c in range(len(specs)):
        _copy_column(t, specs[c], _get(kids, c), poff, n, bud, why)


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
    var specs = List[_Spec]()
    var bud = _Budget()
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
        var t = Table.empty()
        var per_row = 0
        var arrays = 1                                     # a batch's arrays: its struct, each column, a list's child, a dictionary
        for i in range(ncol):
            var sp = _spec_of(_get(_get(s, _S_CHILDREN), i), i, why)
            _add_column(t, sp, why)
            per_row += _row_bytes(sp)
            arrays += 2 if sp.src == _F_FSL or sp.src == _F_LIST or sp.src == _F_DICT else 1
            specs.append(sp^)
        var arrays_cost = Float64(arrays * PRODUCER_ARRAY_COST)
        var rows = 0
        var batches = 0
        # F-247: one batch at a time, in the one struct `a`: pulled, checked whole and counted (_batch_rows), the columns grown
        # (_make_room), copied (_batch) and released before the next is pulled, so what is alive is the engine's columns and
        # the batch in hand; its share of the count is given back on its release.
        while True:
            for w in range(ARRAY_BYTES // 8):
                _set(a, w, 0)                              # a failing get_next leaves nothing to release
            var r2 = _fn[_FnNext](gn)(stream, a)
            if r2 != 0:
                raise _producer_failed(stream, "get_next", r2, why)
            if _get(a, _A_RELEASE) == 0:
                break                                      # the end of the stream
            try:
                batches += 1
                if batches > IMPORT_MAX_BATCHES:
                    why = IMPORT_MALFORMED
                    raise Error("the stream holds more than " + String(IMPORT_MAX_BATCHES) + " batches: refused")
                if bud.over(arrays_cost):
                    bud.refuse("batch " + String(batches) + " (the producer's state for its " + String(arrays) + " arrays)",
                               arrays_cost, why)
                bud.used += arrays_cost
                bud.batch += arrays_cost
                var n = _batch_rows(specs, a, rows, batches, per_row, bud, why)
                _make_room(t, specs, a, rows + n, bud, why)
                _batch(t, specs, a, bud, why)
                rows += n
                _keep_or_release(specs, a, bud)            # released once copied, before the next is pulled, or kept (F-247c)
            except e:
                _release_at(a, _A_RELEASE)                 # the batch in hand, once (those before it are released or kept)
                raise e^
        for i in range(len(specs)):
            _drop_held(specs[i], bud)                      # F-247c: each kept batch released once, before the schema
        for i in range(len(specs)):
            if specs[i].src == _F_LIST and specs[i].dim == 0:
                if rows > 0:
                    why = IMPORT_MALFORMED
                    raise Error(specs[i].what + ": every row is NULL, so its vectors' width is unknown")
                t.cols[specs[i].col].dim = 1
        t.check()
        _release_at(s, _S_RELEASE)
        _free(s)
        _free(a)
        return t^
    except e:
        if why == 0:
            why = IMPORT_MALFORMED
        for i in range(len(specs)):
            _drop_held(specs[i], bud)                      # on every path: a refusal, a producer's failure, a bad batch
                                                           # (one held from the batch in hand was released with it)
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
