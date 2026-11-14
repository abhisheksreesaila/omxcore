# F-224: the VECTOR column kind: float32 rows of a fixed dimension beside the per-row slot, validity like the other
# kinds, read back without a copy, gathered with the other columns, uploaded to the GPU once as one float32 buffer,
# and a clear "column `x` is a VECTOR: ..." error from every path that cannot read one.
from omxcore import (Table, SharedTable, ColumnKind, INT, TEXT, FLOAT, VECTOR, DeviceTable, gpu_available, Catalog, sql, Frame,
                     write_parquet, read_parquet, take_rows)


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def expect_error(msg: String, needle: String, what: String) raises:
    expect(needle in msg, what + ": error '" + msg + "' mentions '" + needle + "'")


def vec(a: Float32, b: Float32, c: Float32) -> List[Float32]:
    var v = List[Float32]()
    v.append(a)
    v.append(b)
    v.append(c)
    return v^


def small() raises -> Table:
    var t = Table.empty()
    var id = t.add_column("id", INT)
    var e = t.add_column("episode", TEXT)
    var v = t.add_vector_column("v", 3)
    for r in range(5):
        t.append(id, Int64(r))
        t.append_text(e, "ep" + String(r % 2))
        if r == 3:
            t.append_null(v)
        else:
            t.append_vector(v, vec(Float32(r), Float32(r + 1), Float32(-r)))
    t.check()
    return t^


def test_build_and_read() raises:
    var t = small()
    var v = t.column("v")
    expect(t.kind(v) == VECTOR, "kind VECTOR")
    expect(String(t.kind(v)) == "VECTOR", "VECTOR writes its name")
    expect(t.dim(v) == 3 and t.dim(0) == 0, "dim 3; an INT column has none")
    expect(t.rows() == 5, "rows counted by the slot")
    expect(t.is_null(v, 3) and not t.is_null(v, 2) and t.null_count(v) == 1, "validity like the other kinds")
    var row2 = t.vector(v, 2)
    expect(len(row2) == 3 and row2[0] == 2 and row2[1] == 3 and row2[2] == -2, "a row read back")
    var nul = t.vector(v, 3)
    expect(len(nul) == 3 and nul[0] == 0 and nul[1] == 0 and nul[2] == 0, "a NULL row holds zeros")
    var all = t.vectors(v)
    expect(len(all) == 15 and all[3 * 4] == 4, "the whole column is one contiguous buffer, row-major")
    # no copy: the span points at the column's storage
    expect(Int(all.unsafe_ptr()) == Int(t.cols[v].vecs.unsafe_ptr()), "vectors() is the storage itself")
    var s = t^.share()
    expect(s.dim(v) == 3 and s.vector(v, 4)[1] == 5, "SharedTable reads vectors too")
    expect(Int(s.vectors(v).unsafe_ptr()) == Int(s._table[].cols[v].vecs.unsafe_ptr()), "shared: no copy")


def test_bulk_and_errors() raises:
    var t = Table.empty()
    var v = t.add_vector_column("emb", 4)
    var flat = List[Float32]()
    for i in range(12):
        flat.append(Float32(i))
    t.append_vectors(v, flat.unsafe_ptr(), 3)               # a raw float32 buffer, count and dim
    _ = flat^
    expect(t.rows() == 3 and t.vector(v, 2)[3] == 11, "bulk append of 3 rows")
    try:
        t.append_vector(v, vec(1, 2, 3))
        raise Error("FAILED: a 3-wide row went into a 4-wide column")
    except e:
        expect_error(String(e), "4", "wrong width")
    try:
        t.append(v, 1)
        raise Error("FAILED: append() on a VECTOR")
    except e:
        expect_error(String(e), "column `emb` is a VECTOR", "append on a VECTOR")
    try:
        _ = t.add_vector_column("bad", 0)
        raise Error("FAILED: dim 0")
    except e:
        expect_error(String(e), "dimension", "dim 0")
    try:
        _ = t.add_column("x", VECTOR)
        raise Error("FAILED: add_column(VECTOR)")
    except e:
        expect_error(String(e), "add_vector_column", "add_column with VECTOR")
    try:
        var i = t.add_column("i", INT)
        t.append_vector(i, vec(1, 2, 3))
        raise Error("FAILED: append_vector on an INT")
    except e:
        expect_error(String(e), "not VECTOR", "append_vector on INT")


def test_take_rows() raises:
    var s = small()^.share()
    var rows = List[Int]()
    rows.append(4)
    rows.append(3)
    rows.append(0)
    var g = take_rows(s, rows)
    g.check()
    var v = g.column("v")
    expect(g.rows() == 3 and g.kind(v) == VECTOR and g.dim(v) == 3, "gathered shape")
    expect(g.get(0, 0) == 4 and g.get(0, 2) == 0, "ids gathered in order")
    expect(g.text_of(1, Int(g.get(1, 0))) == "ep0", "TEXT gathered with its dictionary")
    expect(g.vector(v, 0)[0] == 4 and g.is_null(v, 1) and g.vector(v, 2)[1] == 1, "vectors and their nulls gathered")


def test_sql_refuses_clearly() raises:
    var cat = Catalog()
    cat.add_table("t", small()^.share())
    var r = sql(cat, "SELECT id FROM t WHERE id >= 3 ORDER BY id")
    expect(r.table.rows() == 2 and r.table.get(0, 0) == 3, "ordinary columns of a table with a VECTOR still work")
    var bad: List[String] = ["SELECT v FROM t", "SELECT id FROM t WHERE v IS NULL", "SELECT count(v) FROM t", "SELECT id FROM t ORDER BY v LIMIT 2"]
    for q in bad:
        try:
            _ = sql(cat, q)
            raise Error("FAILED: `" + q + "` ran")
        except e:
            expect_error(String(e), "column `v` is a VECTOR", q)
    try:
        _ = sql(cat, "SELECT * FROM t")
        raise Error("FAILED: SELECT * over a VECTOR ran")
    except e:
        expect_error(String(e), "column `v` is a VECTOR", "SELECT *")
    try:
        _ = Frame(small()^.share())
        raise Error("FAILED: a Frame over a VECTOR")
    except e:
        expect_error(String(e), "column `v` is a VECTOR", "Frame")


def test_device_upload() raises:
    if not gpu_available():
        print("  (no GPU: device upload skipped)")
        return
    var s = small()^.share()
    var dt = DeviceTable(s)
    expect(dt.is_resident(), "resident")
    var v = s.column("v")
    expect(dt.vector_address(v) != 0 and dt.vector_address(0) == 0, "one float32 buffer for the VECTOR column, none for INT")
    expect(dt.bytes() >= 5 * 3 * 4, "the vectors count in the device bytes")
    var back = List[Float32](length=15, fill=-1)
    dt.copy_vectors_to(v, back)
    for i in range(15):
        expect(back[i] == s.vectors(v)[i], "device copy equals the host column at " + String(i))


def main() raises:
    test_build_and_read()
    test_bulk_and_errors()
    test_take_rows()
    test_sql_refuses_clearly()
    test_device_upload()
    print("ok")
