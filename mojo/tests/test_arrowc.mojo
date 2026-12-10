# F-235: omxcore/arrowc.mojo exports a table through the Arrow C Data Interface. A table of every kind (NULLs in each, a NULL
# VECTOR row, a wide INT whose upper words are set) goes out as ArrowSchema + ArrowArray; the fields are read back here at the
# spec's offsets: formats, lengths, null counts, the zero-copy buffers equal the engine's, the converted ones hold the values;
# a chunk that starts off a byte boundary shifts the converted columns' bitmaps; the arrays stay readable after the last
# SharedTable handle is gone, and release is idempotent. (The C test and tests/test_robot_arrow.py check the same through C and
# pyarrow.)
from std.ffi import external_call
from std.memory import Pointer
from omxcore.table import Table, SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR
from omxcore.arrowc import export_schema, export_array, release_schema, release_array, column_data, SCHEMA_BYTES, ARRAY_BYTES, page_size
from std.sys import CompilationTarget


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def w(p: Int, i: Int) -> Int:
    return Int(Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=p + 8 * i)[])


def cstr(p: Int) -> String:
    return String(unsafe_from_utf8_ptr=UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=p))


def kid(p: Int, slot: Int, i: Int) -> Int:
    return w(w(p, slot), i)


def buf(a: Int, i: Int) -> Int:
    return w(w(a, 5), i)


def bit(p: Int, i: Int) -> Bool:
    return (Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=p + i // 8)[] >> UInt8(i % 8)) & 1 == 1


def make() raises -> SharedTable:
    var t = Table()
    var ci = t.add_column("i", INT)
    var cf = t.add_column("f", FLOAT)
    var ct = t.add_column("t", TEXT)
    var cd = t.add_column("d", DATE)
    var cb = t.add_column("b", BOOL)
    var cm = t.add_column("m", DECIMAL, scale=2)
    var cv = t.add_vector_column("v", 3)
    var cw = t.add_column("w", INT)
    for r in range(20):
        if r % 5 == 1:
            t.append_null(ci)
        else:
            t.append(ci, Int64(r * 10))
        t.append_float(cf, Float64(r) + 0.5)
        if r % 4 == 2:
            t.append_null(ct)
        else:
            t.append_text(ct, "word" + String(r % 3))
        t.append(cd, Int64(19000 + r))
        if r % 6 == 3:
            t.append_null(cb)
        else:
            t.append(cb, Int64(r % 2))
        t.append(cm, Int64(r * 125 - 1000))
        if r == 7:
            t.append_null(cv)
        else:
            var row = List[Float32]()
            for k in range(3):
                row.append(Float32(r * 3 + k))
            t.append_vector(cv, row)
        t.append(cw, Int64(-r))
    for r in range(20):                                            # a wide column: upper words (a total past int64)
        t.cols[cw].high.append(Int64(r) - 10)
    t.check()
    return t^.share()


def test_schema() raises:
    var t = make()
    var s = external_call["calloc", Int](1, SCHEMA_BYTES)
    export_schema(t, s)
    expect(cstr(w(s, 0)) == "+s" and w(s, 4) == 8, "a struct of 8 columns")
    var want: List[String] = ["l", "g", "l", "tdD", "b", "d:19,2", "+w:3", "d:38,0"]
    var names: List[String] = ["i", "f", "t", "d", "b", "m", "v", "w"]
    for c in range(8):
        var k = kid(s, 5, c)
        expect(cstr(w(k, 0)) == want[c], "format of " + names[c] + ": " + cstr(w(k, 0)))
        expect(cstr(w(k, 1)) == names[c] and w(k, 3) == 2, "name and nullable flag of " + names[c])
    expect(cstr(w(w(kid(s, 5, 2), 6), 0)) == "u", "TEXT's dictionary is utf8")
    expect(cstr(w(kid(kid(s, 5, 6), 5, 0), 0)) == "f", "VECTOR's child is float32")
    release_schema(s)
    expect(w(s, 7) == 0, "released")
    release_schema(s)                                              # a second call does nothing
    external_call["free", NoneType](s)


def test_array_and_lifetime() raises:
    var a = external_call["calloc", Int](1, ARRAY_BYTES)
    var addr_i = 0
    var addr_v = 0
    if True:
        var t = make()
        addr_i = column_data(t, 0)
        addr_v = column_data(t, 6)
        export_array(t, a, 0, t.rows())
    # the table's last handle is gone: the array holds it
    expect(w(a, 0) == 20 and w(a, 4) == 8, "20 rows, 8 children")
    var ci = kid(a, 6, 0)
    expect(buf(ci, 1) == addr_i and w(ci, 1) == 4 and buf(ci, 0) != 0 and not bit(buf(ci, 0), 1) and bit(buf(ci, 0), 2), "INT zero copy, 4 NULLs")
    var vals = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=buf(ci, 1))
    expect(vals[3] == 30, "INT values readable after the table is gone")
    var cf = kid(a, 6, 1)
    expect(w(cf, 1) == 0 and buf(cf, 0) == 0, "FLOAT without NULLs has no bitmap")
    expect(Pointer[Float64, MutUntrackedOrigin](unsafe_from_address=buf(cf, 1))[4] == 4.5, "FLOAT values")
    var ct = kid(a, 6, 2)
    var dict = w(ct, 7)
    expect(w(ct, 1) == 5 and w(dict, 0) == 3, "TEXT: 5 NULLs, 3 words")
    var offs = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=buf(dict, 1))
    expect(offs[0] == 0 and offs[3] == 15, "the words' offsets")
    var cd = kid(a, 6, 3)
    expect(Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=buf(cd, 1))[5] == 19005, "DATE as int32")
    var cb = kid(a, 6, 4)
    expect(w(cb, 1) == 3 and bit(buf(cb, 1), 1) and not bit(buf(cb, 1), 2) and not bit(buf(cb, 0), 3), "BOOL bits and NULLs")
    var cm = kid(a, 6, 5)
    var dec = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=buf(cm, 1))
    expect(dec[2 * 3] == -625 and dec[2 * 3 + 1] == -1, "DECIMAL: 16 bytes, sign-extended")
    var cv = kid(a, 6, 6)
    var item = kid(cv, 6, 0)
    expect(w(cv, 3) == 1 and w(cv, 1) == 1 and not bit(buf(cv, 0), 7) and w(item, 0) == 60, "VECTOR: a NULL row, 60 floats")
    expect(buf(item, 1) == addr_v and Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf(item, 1))[5] == 5.0, "VECTOR zero copy")
    var cw = kid(a, 6, 7)
    var wide = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=buf(cw, 1))
    expect(wide[2 * 4] == -4 and wide[2 * 4 + 1] == -6, "a wide INT: lower and upper words")
    # a moved child outlives its parent
    var moved = external_call["calloc", Int](1, ARRAY_BYTES)
    for i in range(10):
        Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=moved + 8 * i)[] = Int64(w(cv, i))
    Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=cv + 64)[] = 0
    release_array(a)
    expect(w(a, 8) == 0, "the parent released")
    expect(Pointer[Float32, MutUntrackedOrigin](unsafe_from_address=buf(kid(moved, 6, 0), 1))[59] == 59.0, "the moved VECTOR still reads")
    release_array(moved)
    release_array(moved)
    expect(w(moved, 8) == 0, "the moved child released")
    external_call["free", NoneType](moved)
    external_call["free", NoneType](a)


def test_chunks() raises:
    var t = make()
    var a = external_call["calloc", Int](1, ARRAY_BYTES)
    export_array(t, a, 5, 9)                                       # rows 5 .. 13: not on a byte boundary
    expect(w(a, 0) == 9, "9 rows")
    var ci = kid(a, 6, 0)
    expect(w(ci, 2) == 5 and w(ci, 1) == 2 and w(ci, 0) == 9, "INT: offset 5, the 2 NULLs of rows 6 and 11")
    var cb = kid(a, 6, 4)
    expect(w(cb, 2) == 0 and w(cb, 1) == 1 and not bit(buf(cb, 0), 4) and bit(buf(cb, 0), 0) and bit(buf(cb, 0), 5),
           "BOOL: offset 0, a shifted bitmap (row 9 NULL)")
    expect(buf(cb, 0) != t._table[].cols[4].validity_address(), "a copy of the bitmap")
    expect(bit(buf(cb, 1), 0) and not bit(buf(cb, 1), 1), "BOOL: row 5 true, row 6 false")
    var cd = kid(a, 6, 3)
    expect(w(cd, 2) == 0 and Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=buf(cd, 1))[0] == 19005, "DATE from row 5")
    var cv = kid(a, 6, 6)
    expect(w(cv, 2) == 5 and w(cv, 1) == 1 and w(kid(cv, 6, 0), 0) == 60, "VECTOR: offset 5, the child covers every row")
    release_array(a)
    var b = external_call["calloc", Int](1, ARRAY_BYTES)
    export_array(t, b, 8, 4)                                       # on a byte boundary: the engine's bitmap, from its byte
    expect(buf(kid(b, 6, 4), 0) == t._table[].cols[4].validity_address() + 1 and w(kid(b, 6, 4), 1) == 1, "BOOL rows 8 .. 11")
    release_array(b)
    var raised = False
    Pointer[Int, MutUntrackedOrigin](unsafe_from_address=b + 8 * 8)[0] = 12345   # a stale release word: the refusal must clear it
    try:
        export_array(t, b, 15, 9)
    except:
        raised = True
    expect(raised and w(b, 8) == 0, "rows past the end refused, nothing left to release")
    external_call["free", NoneType](a)
    external_call["free", NoneType](b)


def test_page_size() raises:
    """F-247b: the import's give-back aligns to the machine's page (sysconf), never a fixed 16 KB: 4 KB on x86-64 Linux, 16 KB
    on Apple arm64, a power of two either way."""
    var p = page_size()
    expect(p >= 4096 and (p & (p - 1)) == 0, "page size " + String(p) + " is a power of two of 4 KB or more")
    comptime if CompilationTarget.is_linux() and CompilationTarget.is_x86():
        expect(p == 4096, "x86-64 Linux pages are 4 KB, got " + String(p))
    comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon():
        expect(p == 16384, "Apple arm64 pages are 16 KB, got " + String(p))


def main() raises:
    test_page_size()
    test_schema()
    test_array_and_lifetime()
    test_chunks()
    print("test_arrowc: PASS")
