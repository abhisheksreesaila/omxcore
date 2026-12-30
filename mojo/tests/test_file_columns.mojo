"""F-293: a file's column left undecoded is never read as zeros: SQL refuses it by name, on the CPU and the GPU, over one table and in a join."""
from omxcore import (Table, INT, TEXT, VECTOR, write_parquet, read_parquet_named, scan_parquet, names_in, Catalog, sql, PlannerOptions, CPU, GPU, gpu_available,
                     DeviceTable, SharedTable)


def check(ok: Bool, what: String) raises:
    if not ok:
        raise Error("FAILED: " + what)


def load(path: String, var names: List[String]) raises -> SharedTable:
    var p = read_parquet_named(path, names^)
    return p.take_table().share()


def refused(mut cat: Catalog, text: String, column: String, device: Int = CPU) raises:
    var o = PlannerOptions()
    o.device = device
    refused_with(cat, text, column, o)


def refused_with(mut cat: Catalog, text: String, column: String, o: PlannerOptions) raises:
    try:
        _ = sql(cat, text, o)
    except e:
        check(("column `" + column + "` was not read from its file") in String(e), text + ": " + String(e))
        return
    raise Error("FAILED: " + text + " answered from a column that was never decoded")


def names(text: String) raises -> String:
    var n = names_in(text)
    return " ".join(n.value()) if n else String("every column")


def main() raises:
    var t = Table.empty()
    var a = t.add_column("a", INT)
    var b = t.add_column("b", INT)
    var s = t.add_column("s", TEXT)
    var v = t.add_vector_column("v", 2)
    for i in range(3000):
        t.append(a, Int64(i))
        t.append(b, 7)
        t.append_text(s, "w" + String(i % 3))
        var row: List[Float32] = [Float32(i), 1]
        t.append_vector(v, row)
    write_parquet("cols.parquet", t, "")

    var part = load("cols.parquet", ["a"])
    check(part.rows() == 3000 and part.columns() == 4, "the schema and the rows are the file's")
    check(part.is_decoded(0) and not part.is_decoded(1) and not part.is_decoded(2) and not part.is_decoded(3), "only `a` is decoded")
    check(part.get(0, 2999) == 2999, "a's values")
    var cat = Catalog()
    cat.add_table("t", part)
    cat.add_table("whole", t^.share())
    var r = sql(cat, "SELECT COUNT(*), SUM(a) FROM t")
    check(r.table.get(0, 0) == 3000 and r.table.get(1, 0) == 4498500, "a decoded column answers")
    refused(cat, "SELECT SUM(b) FROM t", "b")
    refused(cat, "SELECT a, b FROM t LIMIT 2", "b")
    refused(cat, "SELECT a FROM t WHERE b = 0", "b")
    refused(cat, "SELECT s, COUNT(*) FROM t GROUP BY s", "s")
    refused(cat, "SELECT a FROM t ORDER BY b LIMIT 1", "b")
    refused(cat, "SELECT COUNT(*) FROM whole JOIN t ON whole.a = t.b", "b")
    refused(cat, "SELECT COUNT(*) FROM whole JOIN t USING (b)", "b")
    refused(cat, "SELECT whole.a, t.b FROM whole JOIN t ON whole.a = t.a", "b")
    refused(cat, "SELECT COUNT(*) FROM whole x, whole y, t WHERE x.a = y.a AND y.a = t.b", "b")
    refused(cat, "SELECT a, SUM(b) OVER (ORDER BY a) FROM t", "b")
    refused(cat, "SELECT COUNT(*) FROM whole WHERE EXISTS (SELECT 1 FROM t WHERE t.b = whole.a)", "b")
    # what runs outside the binder: vector functions, nearest-k and ASOF JOIN
    for q in ["SELECT v[1] FROM t", "SELECT v[a] FROM t LIMIT 3", "SELECT length(v) FROM t", "SELECT list_avg(v) FROM t", "SELECT avg(v) FROM t", "SELECT a, max(v) FROM t GROUP BY a"]:
        refused(cat, q, "v")
    var near = PlannerOptions()
    near.params.append([Float32(1), Float32(0)])
    refused_with(cat, "SELECT a FROM t ORDER BY dot(v, ?) DESC LIMIT 1", "v", near)
    refused_with(cat, "SELECT a, b FROM t ORDER BY dot(v, ?) DESC LIMIT 1", "v", near)
    var two = Table.empty()                          # two vector columns, one decoded: the other is refused as a select item too
    var id = two.add_column("a", INT)
    var v1 = two.add_vector_column("v", 2)
    var v2 = two.add_vector_column("v2", 2)
    for i in range(10):
        two.append(id, Int64(i))
        var row: List[Float32] = [Float32(i), 1]
        two.append_vector(v1, row)
        two.append_vector(v2, row)
    write_parquet("two.parquet", two, "")
    var vc = Catalog()
    vc.add_table("t", load("two.parquet", ["a", "v"]))
    check(sql(vc, "SELECT a, v FROM t ORDER BY dot(v, ?) DESC LIMIT 1", near).table.get(0, 0) == 9, "nearest-k over the decoded vector")
    refused_with(vc, "SELECT a, v2 FROM t ORDER BY dot(v, ?) DESC LIMIT 1", "v2", near)
    refused_with(vc, "SELECT * FROM t ORDER BY dot(v, ?) DESC LIMIT 1", "v2", near)
    refused(cat, "SELECT whole.a FROM whole ASOF JOIN t ON whole.a >= t.b", "b")
    refused(cat, "SELECT t.a FROM t ASOF JOIN whole ON t.b >= whole.a", "b")
    refused(cat, "SELECT whole.a FROM whole ASOF JOIN t ON whole.b = t.b AND whole.a >= t.a", "b")
    refused(cat, "SELECT whole.a, t.b FROM whole ASOF JOIN t ON whole.a >= t.a", "b")
    if gpu_available():
        refused(cat, "SELECT SUM(b) FROM t", "b", GPU)
        var dt = DeviceTable(part)
        check(dt.is_resident() and dt.data_address(0) != 0 and dt.data_address(1) == 0, "only `a` is on the GPU")

    var none = load("cols.parquet", List[String]())
    cat.add_table("none", none)
    check(sql(cat, "SELECT COUNT(*) FROM none").table.get(0, 0) == 3000, "COUNT(*) with no column decoded")
    var sc = Catalog()
    var small = Table.empty()                        # (a scan holds no VECTOR column)
    var k = small.add_column("k", INT)
    for i in range(20):
        small.append(k, Int64(i))
    write_parquet("scan.parquet", small, "", row_group_rows=8)
    sc.add_scan("t", scan_parquet("scan.parquet"))
    check(sql(sc, "SELECT COUNT(*) FROM t").table.get(0, 0) == 20, "COUNT(*) of a scan")

    check(names("SELECT Region, SUM(qty * 2) FROM 'f.parquet' WHERE \"Odd Name\" > 1") == "select region sum qty from where odd name", "names, in lower case")
    check(names("SELECT COUNT(*) FROM f") == "select count from f", "COUNT(*) names no column")
    check(names("SELECT count ( * ), (a) * b, 2 * 3 * c, ? * d, v[1] * e FROM f") == "select count a b c d v e from f", "a multiplication is not a star")
    for q in ["SELECT * FROM f", "SELECT f.* FROM f", "SELECT DISTINCT * FROM f", "SELECT ALL * FROM f", "SELECT a, * FROM f", "SELECT a FROM (SELECT * FROM f)",
              "SELECT a FROM f ASOF JOIN g ON f.t >= g.t", "SELECT 'open"]:
        check(names(q) == "every column", q)
    print("ok")
