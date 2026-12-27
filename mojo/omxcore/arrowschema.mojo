"""Arrow's schema in a Parquet footer (F-224): the `ARROW:schema` key-value pair.

Parquet has no fixed-size list: pyarrow writes `fixed_size_list<float32, d>` as a plain LIST and keeps the fixed size in
the Arrow schema it stores beside the Parquet schema (base64 of an Arrow IPC message whose header is the Schema
flatbuffer, `format/Schema.fbs` and `format/Message.fbs` in the Arrow repository). This module reads the fixed sizes
out of one, and writes one for a table that has VECTOR columns, so pyarrow reads them back as fixed-size lists.

Only the parts the engine needs: reading walks the top-level fields and their type unions; writing covers the engine's
kinds (INT int64, DECIMAL decimal128(18, s), TEXT utf8, DATE date32, BOOL bool, FLOAT float64, VECTOR
fixed_size_list<item: float32, d>; a VECTOR column with NULL rows is a list<item: float32>, because pyarrow 22 can neither write
nor read NULL rows of a fixed-size list in Parquet: its rows all hold d values, so the engine reads it back as VECTOR(d)). Every read is bounds-checked: a damaged schema raises, never reads past its bytes.
"""
from .addr import ptr_at
from .table import Table, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, TIMESTAMP, TS_UTC
from .thrift import _valid_utf8

comptime _B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"

# Arrow's Type union (format/Schema.fbs)
comptime AT_INT = 2
comptime AT_FLOAT = 3
comptime AT_UTF8 = 5
comptime AT_BOOL = 6
comptime AT_DECIMAL = 7
comptime AT_DATE = 8
comptime AT_TIMESTAMP = 10
comptime AT_LIST = 12
comptime AT_FIXED_SIZE_LIST = 16
comptime _LIST_OF_F32 = -2           # (`_field`'s kind for a VECTOR with NULL rows: a plain list<float32>)


def base64_encode(data: List[UInt8]) -> String:
    var tab = _B64.as_bytes()
    var out = List[UInt8]()
    var i = 0
    var n = len(data)
    while i + 3 <= n:
        var v = (Int(data[i]) << 16) | (Int(data[i + 1]) << 8) | Int(data[i + 2])
        out.append(tab[(v >> 18) & 63])
        out.append(tab[(v >> 12) & 63])
        out.append(tab[(v >> 6) & 63])
        out.append(tab[v & 63])
        i += 3
    if n - i == 1:
        var v = Int(data[i]) << 16
        out.append(tab[(v >> 18) & 63])
        out.append(tab[(v >> 12) & 63])
        out.append(UInt8(61))
        out.append(UInt8(61))
    elif n - i == 2:
        var v = (Int(data[i]) << 16) | (Int(data[i + 1]) << 8)
        out.append(tab[(v >> 18) & 63])
        out.append(tab[(v >> 12) & 63])
        out.append(tab[(v >> 6) & 63])
        out.append(UInt8(61))
    return String(unsafe_from_utf8=Span(out))


def _b64_value(c: UInt8) -> Int:
    if c >= 65 and c <= 90:
        return Int(c) - 65
    if c >= 97 and c <= 122:
        return Int(c) - 97 + 26
    if c >= 48 and c <= 57:
        return Int(c) - 48 + 52
    if c == 43 or c == 45:          # + (and the URL alphabet's -)
        return 62
    if c == 47 or c == 95:          # / (and _)
        return 63
    return -1


def base64_decode(text: String) raises -> List[UInt8]:
    var out = List[UInt8]()
    var acc = 0
    var bits = 0
    for c in text.as_bytes():
        if c == 61 or c == 10 or c == 13 or c == 32:     # padding, line breaks
            continue
        var v = _b64_value(c)
        if v < 0:
            raise Error("ARROW:schema is not base64")
        acc = (acc << 6) | v
        bits += 6
        if bits >= 8:
            bits -= 8
            out.append(UInt8((acc >> bits) & 0xFF))
            acc &= (1 << bits) - 1
    return out^


# ── reading a flatbuffer ───────────────────────────────────────────────────────────────────────────────

struct _Fb(Copyable, Movable):
    """Bounds-checked reads of a flatbuffer held in `buf` (positions are byte offsets into it)."""
    var base: Int                    # the bytes' address (the caller keeps them alive)
    var n: Int

    def __init__(out self, base: Int, n: Int):
        self.base = base
        self.n = n

    def byte_at(self, at: Int) -> UInt8:
        return ptr_at[Pointer[UInt8, MutAnyOrigin]](self.base)[at]

    def need(self, at: Int, k: Int) raises:
        if at < 0 or k < 0 or at > self.n - k:
            raise Error("ARROW:schema is damaged (an offset outside its bytes)")

    def u8(self, at: Int) raises -> Int:
        self.need(at, 1)
        return Int(self.byte_at(at))

    def u16(self, at: Int) raises -> Int:
        self.need(at, 2)
        return Int(self.byte_at(at)) | (Int(self.byte_at(at + 1)) << 8)

    def i32(self, at: Int) raises -> Int:
        self.need(at, 4)
        var u = Int(self.byte_at(at)) | (Int(self.byte_at(at + 1)) << 8) | (Int(self.byte_at(at + 2)) << 16) | (Int(self.byte_at(at + 3)) << 24)
        return u - (1 << 32) if u >= (1 << 31) else u

    def field_at(self, table: Int, slot: Int) raises -> Int:
        """The position of field `slot` of the table at `table`, or -1 when the table does not hold it."""
        var vt = table - self.i32(table)
        var vsize = self.u16(vt)
        if 4 + 2 * slot + 2 > vsize:
            return -1
        var off = self.u16(vt + 4 + 2 * slot)
        return table + off if off != 0 else -1

    def deref(self, at: Int) raises -> Int:
        """The target of the offset stored at `at`."""
        return at + self.i32(at)


def arrow_fixed_sizes(schema_b64: String) raises -> Tuple[List[String], List[Int]]:
    """The top-level fields of an `ARROW:schema` value that are fixed-size lists: their names and list sizes."""
    var names = List[String]()
    var sizes = List[Int]()
    var raw = base64_decode(schema_b64)
    var fb = _Fb(Int(raw.unsafe_ptr()), len(raw))
    var start = 0
    if fb.i32(0) == -1:                                     # continuation marker, then the length
        start = 8
    else:
        start = 4                                           # (the format before 0.15: the length alone)
    var body = fb.i32(start - 4)
    if body < 8 or body > len(raw) - start:
        raise Error("ARROW:schema is damaged (a message length past its bytes)")
    var mfb = _Fb(Int(raw.unsafe_ptr()) + start, body)
    var msg = mfb.deref(0)
    var ht = mfb.field_at(msg, 1)
    if ht < 0 or mfb.u8(ht) != 1:                           # header_type Schema
        raise Error("ARROW:schema does not hold a schema")
    var hp = mfb.field_at(msg, 2)
    if hp < 0:
        raise Error("ARROW:schema does not hold a schema")
    var schema = mfb.deref(hp)
    var fp = mfb.field_at(schema, 1)
    if fp < 0:
        return (names^, sizes^)
    var vec = mfb.deref(fp)
    var count = mfb.i32(vec)
    if count < 0 or count > body // 4:
        raise Error("ARROW:schema is damaged (a field count past its bytes)")
    for i in range(count):
        var field = mfb.deref(vec + 4 + 4 * i)
        var tt = mfb.field_at(field, 2)
        if tt < 0 or mfb.u8(tt) != AT_FIXED_SIZE_LIST:
            continue
        var np = mfb.field_at(field, 0)
        var tp = mfb.field_at(field, 3)
        if np < 0 or tp < 0:
            continue
        var s = mfb.deref(np)
        var slen = mfb.i32(s)
        mfb.need(s + 4, slen)
        var nb = List[UInt8]()
        for q in range(slen):
            nb.append(mfb.byte_at(s + 4 + q))
        if len(nb) > 0 and not _valid_utf8(Int(nb.unsafe_ptr()), len(nb)):
            raise Error("ARROW:schema has a field name that is not valid UTF-8")
        var name = String(unsafe_from_utf8=Span(nb))
        _ = nb^
        var lt = mfb.deref(tp)
        var sz = mfb.field_at(lt, 0)
        names.append(name^)
        sizes.append(mfb.i32(sz) if sz >= 0 else 0)
    _ = fb^                                                 # (they read `raw` by address: it lives to here)
    _ = mfb^
    _ = raw^
    return (names^, sizes^)


def arrow_timestamp_zones(schema_b64: String) raises -> Tuple[List[String], List[String]]:
    """The top-level fields of an `ARROW:schema` value that are timestamps with a non-empty timezone: their names and zones."""
    var names = List[String]()
    var zones = List[String]()
    if schema_b64.byte_length() == 0:
        return (names^, zones^)
    var raw = base64_decode(schema_b64)
    var fb = _Fb(Int(raw.unsafe_ptr()), len(raw))
    var start = 8 if fb.i32(0) == -1 else 4
    var body = fb.i32(start - 4)
    if body < 8 or body > len(raw) - start:
        raise Error("ARROW:schema is damaged (a message length past its bytes)")
    var mfb = _Fb(Int(raw.unsafe_ptr()) + start, body)
    var msg = mfb.deref(0)
    var ht = mfb.field_at(msg, 1)
    if ht < 0 or mfb.u8(ht) != 1:
        raise Error("ARROW:schema does not hold a schema")
    var hp = mfb.field_at(msg, 2)
    if hp < 0:
        raise Error("ARROW:schema does not hold a schema")
    var schema = mfb.deref(hp)
    var fp = mfb.field_at(schema, 1)
    if fp < 0:
        return (names^, zones^)
    var vec = mfb.deref(fp)
    var count = mfb.i32(vec)
    if count < 0 or count > body // 4:
        raise Error("ARROW:schema is damaged (a field count past its bytes)")
    for i in range(count):
        var field = mfb.deref(vec + 4 + 4 * i)
        var tt = mfb.field_at(field, 2)
        if tt < 0 or mfb.u8(tt) != AT_TIMESTAMP:
            continue
        var np = mfb.field_at(field, 0)
        var tp = mfb.field_at(field, 3)
        if np < 0 or tp < 0:
            continue
        var tst = mfb.deref(tp)
        var tzp = mfb.field_at(tst, 1)
        if tzp < 0:
            continue
        var tzs = mfb.deref(tzp)
        var tzlen = mfb.i32(tzs)
        if tzlen <= 0:
            continue
        mfb.need(tzs + 4, tzlen)
        var tzb = List[UInt8]()
        for q in range(tzlen):
            tzb.append(mfb.byte_at(tzs + 4 + q))
        if not _valid_utf8(Int(tzb.unsafe_ptr()), len(tzb)):
            raise Error("ARROW:schema has a timestamp timezone that is not valid UTF-8")
        var s = mfb.deref(np)
        var slen = mfb.i32(s)
        mfb.need(s + 4, slen)
        var nb = List[UInt8]()
        for q in range(slen):
            nb.append(mfb.byte_at(s + 4 + q))
        if len(nb) > 0 and not _valid_utf8(Int(nb.unsafe_ptr()), len(nb)):
            raise Error("ARROW:schema has a field name that is not valid UTF-8")
        names.append(String(unsafe_from_utf8=Span(nb)))
        zones.append(String(unsafe_from_utf8=Span(tzb)))
        _ = nb^
        _ = tzb^
    _ = fb^
    _ = mfb^
    _ = raw^
    return (names^, zones^)


# ── writing a flatbuffer, front to back ────────────────────────────────────────────────────────────────
#
# Each table is written as its vtable, then the table (soffset back to the vtable, then its fields: 4-byte ones, then
# 2-byte, then 1-byte), then whatever its offset fields point to, later in the buffer (flatbuffer offsets point forward).

struct _Slot(Copyable, Movable):
    var slot: Int
    var size: Int                    # 1, 2 or 4
    var value: Int                   # a scalar's value; for an offset (`is_off`) the field is patched later
    var is_off: Bool

    def __init__(out self, slot: Int, size: Int, value: Int, is_off: Bool = False):
        self.slot = slot
        self.size = size
        self.value = value
        self.is_off = is_off


struct _FbWriter(Movable):
    var b: List[UInt8]
    var last: Int                    # where the last table written starts

    def __init__(out self):
        self.b = List[UInt8]()
        self.last = 0

    def pad(mut self, a: Int):
        while len(self.b) % a != 0:
            self.b.append(0)

    def put(mut self, v: Int, size: Int):
        for k in range(size):
            self.b.append(UInt8((v >> (8 * k)) & 0xFF))

    def set32(mut self, at: Int, v: Int):
        for k in range(4):
            self.b[at + k] = UInt8((v >> (8 * k)) & 0xFF)

    def patch(mut self, at: Int):
        """The offset field at `at` points at what is written next (aligned to 4): a string or a vector (a table starts after its vtable: `point`)."""
        self.pad(4)
        self.set32(at, len(self.b) - at)

    def point(mut self, at: Int, target: Int):
        """The offset field at `at` points at `target` (a table written after it)."""
        self.set32(at, target - at)

    def table(mut self, fields: List[_Slot]) -> List[Int]:
        """Writes a table; returns the position of each offset field, in the order of `fields`."""
        var nslots = 0
        for f in fields:
            nslots = max(nslots, f.slot + 1)
        var order = List[Int]()                              # fields by size, largest first: each lands aligned
        for size in [4, 2, 1]:
            for i in range(len(fields)):
                if fields[i].size == size:
                    order.append(i)
        var tsize = 4
        var foff = List[Int](length=len(fields), fill=0)
        for i in order:
            foff[i] = tsize
            tsize += fields[i].size
        tsize = (tsize + 3) // 4 * 4
        self.pad(2)
        var vsize = 4 + 2 * nslots
        if (len(self.b) + vsize) % 4 != 0:                   # the table after the vtable starts 4-aligned
            self.put(0, 2)
        var vt = len(self.b)
        self.put(vsize, 2)
        self.put(tsize, 2)
        for s in range(nslots):
            var off = 0
            for i in range(len(fields)):
                if fields[i].slot == s:
                    off = foff[i]
            self.put(off, 2)
        var tp = len(self.b)
        self.last = tp
        self.put(tp - vt, 4)
        var at = List[Int](length=len(fields), fill=-1)
        for i in order:
            if fields[i].is_off:
                at[i] = len(self.b)
                self.put(0, 4)
            else:
                self.put(fields[i].value, fields[i].size)
        while len(self.b) < tp + tsize:
            self.b.append(0)
        var offs = List[Int]()
        for i in range(len(fields)):
            if fields[i].is_off:
                offs.append(at[i])
        return offs^

    def string(mut self, s: String):
        self.pad(4)
        var bytes = s.as_bytes()
        self.put(len(bytes), 4)
        for c in bytes:
            self.b.append(c)
        self.b.append(0)

    def vector_header(mut self, count: Int) -> Int:
        """A vector of `count` offsets; returns the position of its first element (each patched later)."""
        self.pad(4)
        self.put(count, 4)
        var first = len(self.b)
        for _ in range(count):
            self.put(0, 4)
        return first


def _field(mut w: _FbWriter, name: String, nullable: Bool, kind: Int, scale: Int, dim: Int) -> Int:
    """A Field table (format/Schema.fbs): name 0, nullable 1, type_type 2, type 3, children 5. Returns where the table starts."""
    var tt = AT_INT
    if kind == DECIMAL.value:
        tt = AT_DECIMAL
    elif kind == TEXT.value:
        tt = AT_UTF8
    elif kind == DATE.value:
        tt = AT_DATE
    elif kind == TIMESTAMP.value:
        tt = AT_TIMESTAMP
    elif kind == BOOL.value:
        tt = AT_BOOL
    elif kind == FLOAT.value or kind == -1:                 # -1: the float32 item of a VECTOR
        tt = AT_FLOAT
    elif kind == VECTOR.value:
        tt = AT_FIXED_SIZE_LIST
    elif kind == _LIST_OF_F32:
        tt = AT_LIST
    var fs = List[_Slot]()
    fs.append(_Slot(0, 4, 0, True))
    fs.append(_Slot(1, 1, 1 if nullable else 0))
    fs.append(_Slot(2, 1, tt))
    fs.append(_Slot(3, 4, 0, True))
    fs.append(_Slot(5, 4, 0, True))
    var offs = w.table(fs)
    var me = w.last
    w.patch(offs[0])
    w.string(name)
    var ts = List[_Slot]()
    if tt == AT_INT:
        ts.append(_Slot(0, 4, 64))                          # bitWidth
        ts.append(_Slot(1, 1, 1))                           # is_signed
    elif tt == AT_FLOAT:
        ts.append(_Slot(0, 2, 1 if kind == -1 else 2))      # precision: SINGLE 1, DOUBLE 2
    elif tt == AT_DECIMAL:
        ts.append(_Slot(0, 4, 18))                          # precision
        ts.append(_Slot(1, 4, scale))                       # scale
        ts.append(_Slot(2, 4, 128))                         # bitWidth
    elif tt == AT_DATE:
        ts.append(_Slot(0, 2, 0))                           # unit DAY
    elif tt == AT_TIMESTAMP:
        ts.append(_Slot(0, 2, 3))                           # unit NANOSECOND
        if scale == TS_UTC:
            ts.append(_Slot(1, 4, 0, True))                 # timezone "UTC"
    elif tt == AT_FIXED_SIZE_LIST:
        ts.append(_Slot(0, 4, dim))                         # listSize
    var toffs = w.table(ts)
    w.point(offs[1], w.last)                                # the type's own table
    if len(toffs) > 0:
        w.patch(toffs[0])
        w.string("UTC")
    w.patch(offs[2])                                        # children (always present: Arrow's reader requires the vector)
    if tt == AT_FIXED_SIZE_LIST or tt == AT_LIST:
        var first = w.vector_header(1)
        var item = _field(w, "item", True, -1, 0, 0)
        w.point(first, item)
    else:
        _ = w.vector_header(0)
    return me


def arrow_schema_of(t: Table, nullable: List[Bool], has_nulls: List[Bool], metadata: List[String] = List[String]()) -> String:
    """The `ARROW:schema` value for a table written by the engine: base64 of an IPC message (continuation marker,
    length, then the Message flatbuffer whose header is the Schema). `metadata` (F-237): key, value, key, value... stored as the
    Schema's custom_metadata, where pyarrow looks for a file's schema metadata when ARROW:schema is present (it writes them in
    both places itself), so `pq.read_schema(path).metadata` sees the file's key-value metadata."""
    var w = _FbWriter()
    w.put(0, 4)                                             # the root offset, patched below
    var ms = List[_Slot]()
    ms.append(_Slot(0, 2, 4))                               # version V5
    ms.append(_Slot(1, 1, 1))                               # header_type Schema
    ms.append(_Slot(2, 4, 0, True))                         # header
    var moffs = w.table(ms)
    w.set32(0, w.last)                                      # the root offset (at 0) points at the Message table
    var ss = List[_Slot]()
    ss.append(_Slot(0, 2, 0))                               # endianness Little
    ss.append(_Slot(1, 4, 0, True))                         # fields
    var pairs = len(metadata) // 2
    if pairs > 0:
        ss.append(_Slot(2, 4, 0, True))                     # custom_metadata: [KeyValue]
    var soffs = w.table(ss)
    w.point(moffs[0], w.last)
    w.patch(soffs[0])
    var first = w.vector_header(t.columns())
    for c in range(t.columns()):
        var kind = t.cols[c].kind.value
        if t.cols[c].kind == VECTOR and has_nulls[c]:
            kind = _LIST_OF_F32                             # pyarrow (22) can neither write nor read NULL rows of a fixed_size_list in Parquet
        var f = _field(w, t.cols[c].name, nullable[c], kind, t.cols[c].scale, t.cols[c].dim)
        w.point(first + 4 * c, f)
    if pairs > 0:
        w.patch(soffs[1])
        var kv0 = w.vector_header(pairs)
        for i in range(pairs):
            var ks = List[_Slot]()
            ks.append(_Slot(0, 4, 0, True))                 # key
            ks.append(_Slot(1, 4, 0, True))                 # value
            var ko = w.table(ks)
            var me = w.last
            w.patch(ko[0])
            w.string(metadata[2 * i])
            w.patch(ko[1])
            w.string(metadata[2 * i + 1])
            w.point(kv0 + 4 * i, me)
    w.pad(8)
    var msg = List[UInt8]()
    for k in range(4):
        msg.append(0xFF)
    var n = len(w.b)
    for k in range(4):
        msg.append(UInt8((n >> (8 * k)) & 0xFF))
    msg.extend(w.b.copy())
    return base64_encode(msg)
