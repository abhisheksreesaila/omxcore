# F-224: the VECTOR column kind: float32 rows of a fixed dimension beside the per-row slot, validity like the other
# kinds, read back without a copy, gathered with the other columns, uploaded to the GPU once as one float32 buffer,
# and a clear "column `x` is a VECTOR: ..." error from every path that cannot read one.
from omxcore import (Table, SharedTable, ColumnKind, INT, TEXT, FLOAT, VECTOR, DeviceTable, gpu_available, Catalog, sql, Frame,
                     write_parquet, read_parquet, take_rows, Query, col, lit, sum, count, max_of, count_distinct, top_k, median, CPU,
                     Window, row_number, compute_windows, sql_params, VectorIndex, range_aggregate, read_block)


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


def two_wide() raises -> SharedTable:
    """The reviewer's probe: v = [r + 1, 1], so a slot read (0) and a value read differ on every row."""
    var t = Table.empty()
    var id = t.add_column("id", INT)
    var v = t.add_vector_column("v", 2)
    for r in range(4):
        t.append(id, Int64(r))
        var x = List[Float32]()
        x.append(Float32(r + 1))
        x.append(1.0)
        t.append_vector(v, x)
    return t^.share()


def test_query_builder_refuses_vectors() raises:
    """F-224 review: the builder read a VECTOR's slot (0 for every row): sum(col("v")) was 0 and where(v > 0) kept no row, no error."""
    var s = two_wide()
    var ok = Query(s).where(col("id") > 0).agg(count(), sum(col("id"))).compute(CPU)
    expect(ok.counts[0] == 3, "ordinary columns of a table with a VECTOR still work in the builder")
    var cases: List[String] = ["sum", "max", "where", "where_null", "group", "distinct", "top_k", "median", "count_v", "formula", "window_part",
                               "window_arg", "join_left", "join_right"]
    for name in cases:
        try:
            if name == "sum":
                _ = Query(s).agg(sum(col("v"))).compute(CPU)
            elif name == "max":
                _ = Query(s).agg(max_of(col("v"))).compute(CPU)
            elif name == "where":
                _ = Query(s).where(col("v") > 0).agg(count()).compute(CPU)
            elif name == "where_null":
                _ = Query(s).where(col("v") * 2 > col("id")).agg(count()).compute(CPU)
            elif name == "group":
                _ = Query(s).group_by(col("v"), groups=4).agg(count()).compute(CPU)
            elif name == "distinct":
                _ = Query(s).agg(count_distinct(col("v"))).compute(CPU)
            elif name == "top_k":
                _ = Query(s).agg(top_k(col("v"), 2)).compute(CPU)
            elif name == "median":
                _ = Query(s).agg(median(col("v"))).compute(CPU)
            elif name == "count_v":
                _ = Query(s).agg(count(col("v"))).compute(CPU)
            elif name == "formula":
                _ = Query(s).agg(sum(col("id") + col("v"))).compute(CPU)
            elif name == "window_part":
                _ = compute_windows(Query(s).window(row_number().over(Window().partition_by(col("v")))))
            elif name == "window_arg":
                _ = compute_windows(Query(s).where(col("v") > 0).window(row_number().over(Window().partition_by(col("id")))))
            elif name == "join_left":
                var l: List[String] = ["v"]
                var r: List[String] = ["id"]
                _ = Query(s).join(s, l, r).agg(count()).compute(CPU)
            else:
                var l: List[String] = ["id"]
                var r: List[String] = ["v"]
                _ = Query(s).join(s, l, r).agg(count()).compute(CPU)
            raise Error("FAILED: the builder read a VECTOR (" + name + ") without an error")
        except e:
            expect_error(String(e), "column `v` is a VECTOR", "builder " + name)


def test_blocks_refuse_and_joins_carry_vectors() raises:
    """F-224 re-review: range_aggregate / read_block read a VECTOR's slot (count 4, sum 0, values 0, no error); a builder join of tables
    holding a VECTOR failed with "a VECTOR has a dimension" though neither the key nor the query touched it."""
    var s = two_wide()
    var vc = s.index("v")
    var cols = List[Int]()
    cols.append(vc)
    try:
        _ = range_aggregate(s, cols, 0, s.rows())
        raise Error("FAILED: range_aggregate read a VECTOR without an error")
    except e:
        expect_error(String(e), "column `v` is a VECTOR", "range_aggregate")
    var vals = List[Int64](length=s.rows(), fill=0)
    var nulls = List[UInt8](length=s.rows(), fill=0)
    try:
        read_block(s, cols, 0, s.rows(), vals, nulls)
        raise Error("FAILED: read_block read a VECTOR without an error")
    except e:
        expect_error(String(e), "column `v` is a VECTOR", "read_block")
    var l: List[String] = ["id"]
    var r: List[String] = ["id"]
    var j = Query(s).join(s, l, r).agg(count(), sum(col("id"))).compute(CPU)
    expect(j.counts[0] == s.rows(), "a builder join of tables holding a VECTOR, on ordinary keys, runs")


def test_group_layout_is_kept_and_float_zero_is_one_group() raises:
    """F-225 review: per-group nearest-k built its group ids every query (a Dict lookup a row); they are now built once and kept with the
    table. And a FLOAT key groups as the engine's GROUP BY does: -0.0 and 0.0 one group, every NaN one group."""
    var t = Table.empty()
    var g = t.add_column("g", FLOAT)
    var v = t.add_vector_column("v", 2)
    var nan = Float64(from_bits=UInt64(0x7FF8000000000000))
    var nan2 = Float64(from_bits=UInt64(0xFFF8000000000001))       # another NaN's bits
    var keys: List[Float64] = [0.0, -0.0, 1.0, nan, nan2]
    for r in range(5):
        t.append_float(g, keys[r])
        var x = List[Float32]()
        x.append(Float32(r + 1))
        x.append(0.0)
        t.append_vector(v, x)
    var s = t^.share()
    var cat = Catalog()
    cat.add_table("t", s)
    var q: List[List[Float32]] = [[1.0, 0.0]]
    expect(s._table[].groups[].size() == 0, "no layout before a per-group query")
    for round in range(2):
        var r = sql_params(cat, "SELECT g, max(dot(v, ?)) AS s FROM t GROUP BY g ORDER BY s DESC LIMIT 10", q)
        expect(r.table.rows() == 3, "three groups (0.0 = -0.0, 1.0, NaN), round " + String(round) + ": " + String(r.table.rows()))
        expect(r.table.get_float(1, 0) == 5 and r.table.get_float(1, 1) == 3 and r.table.get_float(1, 2) == 2, "each group's best row")
        var z = r.table.get_float(0, 2)
        expect(z == 0.0 and UInt64(z.to_bits()) == 0, "the zero group is shown by its first row, 0.0")
        expect(s._table[].groups[].size() == 1, "one layout kept, built by the first query only")


def test_nan_and_infinite_query_vectors_raise() raises:
    """F-225 review: a NaN in the query vector returned no row and no error; every search now refuses NaN or an infinity in the query."""
    var idx = VectorIndex(2)
    var data: List[Float32] = [1, 0, 0, 1]
    idx.add_rows(data, List[Int]())
    idx.build(use_gpu=True)
    var bad: List[Float32] = [Float32(from_bits=UInt32(0x7FC00000)), Float32(from_bits=UInt32(0x7F800000)), Float32(from_bits=UInt32(0xFF800000))]
    var words: List[String] = ["NaN", "infinity", "infinity"]
    for i in range(3):
        var q: List[Float32] = [1.0, bad[i]]
        for dev in range(2 if idx.on_gpu() else 1):
            try:
                _ = idx.search(q, 2, device=dev)
                raise Error("FAILED: a query holding " + words[i] + " ran")
            except e:
                expect_error(String(e), words[i], "VectorIndex.search device " + String(dev))
        var cat = Catalog()
        var t = Table.empty()
        var vc = t.add_vector_column("v", 2)
        var row: List[Float32] = [1, 0]
        t.append_vector(vc, row)
        cat.add_table("t", t^.share())
        var ps: List[List[Float32]] = [q.copy()]
        try:
            _ = sql_params(cat, "SELECT dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 1", ps)
            raise Error("FAILED: SQL ran a query holding " + words[i])
        except e:
            expect_error(String(e), words[i], "SQL")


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
    test_query_builder_refuses_vectors()
    test_blocks_refuse_and_joins_carry_vectors()
    test_group_layout_is_kept_and_float_zero_is_one_group()
    test_nan_and_infinite_query_vectors_raise()
    test_device_upload()
    print("ok")
