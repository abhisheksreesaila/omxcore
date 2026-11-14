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
from std.memory import Pointer, UnsafePointer
from std.memory.alloc import unsafe_alloc
from .table import SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR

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
