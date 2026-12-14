# Wave 4 GPU regressions: compact DeviceTable (UInt8 / Int32 / Int64 / FLOAT + NULLs),
# fused joins & hashed group-by on compact tables, and 128-bit wide-sum Mode 0 (ns > 48)
# with shift-based OP_IDIV/OP_IMOD (including negative values).
from omxcore import (Table, SharedTable, Catalog, PlannerOptions, sql, SqlResult,
                     INT, DECIMAL, TEXT, FLOAT, DATE, CPU, GPU, AUTO, gpu_available, DeviceTable)
from omxcore.table import ColumnView, COL_DT_U8, COL_DT_I32, COL_DT_I64, COL_DT_F32, COL_DT_F64, col_elem_bytes
from omxcore.query import Program, resolve_program_dtypes, DT_I64, DT_F64
from omxcore.joincore import column_ndv, check_row_id_limit, extract_bitmask_ids, MAX_I32_ROWS
from max.gpu.host import DeviceContext


def fail(msg: String) raises:
    raise Error(msg)


def rows_of(t: Table) raises -> String:
    var out = String()
    for r in range(t.rows()):
        for c in range(t.columns()):
            var s = String()
            if t.is_null(c, r):
                s = "NULL"
            elif t.kind(c).value == TEXT.value:
                s = t.text_of(c, Int(t.get(c, r)))
            elif t.kind(c).value == FLOAT.value:
                s = String(Float64(from_bits=UInt64(t.get(c, r))))
            else:
                var lo = t.get(c, r)
                var hi = t.cols[c].high[r] if r < len(t.cols[c].high) else Int64(0)
                s = String(lo) + (":" + String(hi) if hi != 0 else "")
            out += (" " if c > 0 else "") + s
        out += "\n"
    return out^


def expect_same(mut cat: Catalog, query: String, og: PlannerOptions, label: String) raises:
    var oc = PlannerOptions()
    oc.device = CPU
    var rc = sql(cat, query, oc)
    var rg = sql(cat, query, og)
    var sc = rows_of(rc.table)
    var sg = rows_of(rg.table)
    if sc != sg:
        fail(label + " mismatch:\nCPU:\n" + sc + "\nGPU/AUTO:\n" + sg)


def test_compact_device_table_and_joins() raises:
    if not gpu_available():
        print("SKIP test_compact_device_table_and_joins (no GPU)")
        return
    # Build fact table with UInt8 [0..255], signed Int32 (negatives + extremes), Int64 (>32-bit), FLOAT, and NULLs
    var f = Table.empty()
    var c_u8 = f.add_column("u8", INT)
    var c_i32 = f.add_column("i32", INT)
    var c_i64 = f.add_column("i64", INT)
    var c_fl = f.add_column("fl", FLOAT)
    var c_nu8 = f.add_column("nu8", INT)
    var c_ni32 = f.add_column("ni32", INT)
    var c_k1 = f.add_column("k1", INT)
    var c_k2 = f.add_column("k2", INT)
    var c_flag = f.add_column("flag", TEXT)
    var c_stat = f.add_column("stat", TEXT)
    var N = 600_000
    for i in range(N):
        f.append(c_u8, Int64(i % 256))
        if i == 0:
            f.append(c_i32, Int64(-2147483648))
        elif i == 1:
            f.append(c_i32, Int64(2147483647))
        else:
            f.append(c_i32, Int64((i % 1000) - 500))
        f.append(c_i64, Int64(5_000_000_000) * (Int64(1) if (i % 2 == 0) else Int64(-1)) + Int64(i))
        f.append_float(c_fl, Float64(i % 100) * 0.25)
        if i % 11 == 0:
            f.append_null(c_nu8)
            f.append_null(c_ni32)
        else:
            f.append(c_nu8, Int64(i % 200))
            f.append(c_ni32, Int64((i % 2000) - 1000))
        f.append(c_k1, Int64(i % 1000))
        f.append(c_k2, Int64(i % 50))
        f.append_text(c_flag, "A" if i % 3 == 0 else ("N" if i % 3 == 1 else "R"))
        f.append_text(c_stat, "F" if i % 2 == 0 else "O")
    var sf = f^.share()

    var d = Table.empty()
    var dk1 = d.add_column("dk1", INT)
    var dk2 = d.add_column("dk2", INT)
    var dval = d.add_column("dval", INT)
    for j in range(1000):
        d.append(dk1, Int64(j))
        d.append(dk2, Int64(j % 50))
        d.append(dval, Int64(j - 500))
    var sd = d^.share()

    var ctx = DeviceContext()
    var dtf = DeviceTable(sf, ctx, compact=1)
    var dtd = DeviceTable(sd, ctx, compact=1)
    if not dtf.is_resident():
        fail("compact fact DeviceTable should be resident")
    if dtf.col_dtype(c_u8) != 4:
        fail("expected u8 col_dtype=4, got " + String(dtf.col_dtype(c_u8)))
    if dtf.col_dtype(c_i32) != 0:
        fail("expected i32 col_dtype=0, got " + String(dtf.col_dtype(c_i32)))
    if dtf.col_dtype(c_i64) != 1:
        fail("expected i64 col_dtype=1, got " + String(dtf.col_dtype(c_i64)))
    if dtf.col_dtype(c_fl) != 3:
        fail("expected FLOAT col_dtype=3 (never compacted), got " + String(dtf.col_dtype(c_fl)))
    if dtf.col_dtype(c_nu8) != 4 or dtf.col_dtype(c_ni32) != 0:
        fail("expected nullable u8/i32 compact dtypes")

    var cat = Catalog()
    cat.add_table("f", sf)
    cat.add_table("d", sd)

    var og = PlannerOptions()
    og.device = GPU
    og.device_table = dtf
    og.device_tables = [dtf, dtd]

    # 1. Plain scan over UInt8, Int32 (with Int32.MIN/MAX), Int64, NULL checks
    expect_same(cat,
        "SELECT flag, stat, count(*), sum(u8), sum(i32), sum(i64), sum(nu8), sum(ni32), count(nu8) "
        "FROM f WHERE u8 >= 10 AND i32 > -2147483648 AND (nu8 IS NULL OR ni32 < 200) GROUP BY flag, stat ORDER BY flag, stat",
        og, "compact plain scan")

    # 2. Fused 1-key join on compact probe + compact build
    expect_same(cat,
        "SELECT f.flag, count(*), sum(f.u8 + d.dval), min(d.dval), max(f.i32) "
        "FROM f JOIN d ON f.k1 = d.dk1 WHERE f.u8 < 200 AND d.dval >= -200 GROUP BY f.flag ORDER BY f.flag",
        og, "compact 1-key fused join")

    # 3. Fused 2-key join on compact probe keys (pack2 on GPU)
    expect_same(cat,
        "SELECT f.stat, count(*), sum(d.dval) FROM f JOIN d ON f.k1 = d.dk1 AND f.k2 = d.dk2 "
        "WHERE f.u8 > 5 GROUP BY f.stat ORDER BY f.stat",
        og, "compact 2-key fused join")

    # 4. Hashed group-by on compact join + GPU
    expect_same(cat,
        "SELECT f.k1, d.dk2, count(*), sum(f.u8), sum(d.dval) "
        "FROM f JOIN d ON f.k1 = d.dk1 WHERE f.u8 < 100 GROUP BY f.k1, d.dk2 ORDER BY f.k1, d.dk2 LIMIT 20",
        og, "compact hashed group-by")

    # 5. Resident AUTO mode matches CPU
    var oa = PlannerOptions()
    oa.device = AUTO
    oa.gpu_min_rows = 100_000
    oa.device_table = dtf
    oa.device_tables = [dtf, dtd]
    expect_same(cat,
        "SELECT f.flag, f.stat, count(*), sum(f.u8), sum(f.i32) FROM f WHERE f.u8 >= 5 GROUP BY f.flag, f.stat ORDER BY f.flag, f.stat",
        oa, "compact AUTO plain scan")
    expect_same(cat,
        "SELECT f.flag, count(*), sum(d.dval) FROM f JOIN d ON f.k1 = d.dk1 GROUP BY f.flag ORDER BY f.flag",
        oa, "compact AUTO fused join")

    dtf.release()
    dtd.release()
    print("PASS test_compact_device_table_and_joins")


def test_wide_128bit_mode0_positive_and_negative() raises:
    """Tests 128-bit split-sum (ns = (10+1)*6 = 66 > old SMALL=48) with positive and negative overflows on CPU and GPU."""
    var t = Table.empty()
    var c_g1 = t.add_column("g1", TEXT)
    var c_g2 = t.add_column("g2", TEXT)
    var c_v1 = t.add_column("v1", INT)
    var c_v2 = t.add_column("v2", INT)
    var c_v3 = t.add_column("v3", INT)
    var c_v4 = t.add_column("v4", INT)
    var c_v5 = t.add_column("v5", INT)
    var BIG: Int64 = 1_000_000_000_000_000  # 1e15: 20,000 rows per group => 2e19 > INT64_MAX (9.22e18)
    var N = 120_000
    for i in range(N):
        var g1 = "A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C")
        var g2 = "X" if (i // 3) % 2 == 0 else "Y"
        t.append_text(c_g1, g1)
        t.append_text(c_g2, g2)
        var sgn: Int64 = -1 if g2 == "Y" else 1
        t.append(c_v1, sgn * (BIG + Int64(i)))
        t.append(c_v2, sgn * (BIG - Int64(i % 997)))
        t.append(c_v3, -sgn * (BIG + Int64(i % 13)))
        t.append(c_v4, sgn * Int64(i % 1000))
        t.append(c_v5, sgn * (BIG + Int64(7)))
    var st = t^.share()
    var cat = Catalog()
    cat.add_table("w", st)

    var q = (
        "SELECT g1, g2, sum(v1), sum(v2), sum(v3), sum(v4), sum(v5), count(*) "
        "FROM w GROUP BY g1, g2 ORDER BY g1, g2"
    )
    var oc = PlannerOptions()
    oc.device = CPU
    var rc = sql(cat, q, oc)
    if rc.table.rows() != 6:
        fail("expected 6 groups, got " + String(rc.table.rows()))
    # Verify exact 128-bit sum(v5) for group (A, Y): 20,000 rows of -(1e15 + 7) = -20,000,000,000,140,000,000
    var expect_pos = Int128(20_000) * Int128(BIG + 7)
    var expect_neg = -expect_pos
    var got_ax = (Int128(rc.table.cols[6].high[0]) << Int128(64)) | Int128(UInt64(rc.table.get(6, 0)))
    var got_ay = (Int128(rc.table.cols[6].high[1]) << Int128(64)) | Int128(UInt64(rc.table.get(6, 1)))
    if got_ax != expect_pos:
        fail("CPU wide positive sum mismatch: " + String(got_ax) + " vs " + String(expect_pos))
    if got_ay != expect_neg:
        fail("CPU wide negative sum mismatch: " + String(got_ay) + " vs " + String(expect_neg))

    if gpu_available():
        var ctx = DeviceContext()
        var dt = DeviceTable(st, ctx, compact=1)
        var og = PlannerOptions()
        og.device = GPU
        og.device_table = dt
        og.device_tables = [dt]
        var rg = sql(cat, q, og)
        if rg.device != GPU:
            fail("expected wide-sum ns=66 to run on GPU, got CPU: " + rg.fallback_reason)
        if rows_of(rc.table) != rows_of(rg.table):
            fail("GPU wide-sum mismatch:\nCPU:\n" + rows_of(rc.table) + "\nGPU:\n" + rows_of(rg.table))
        dt.release()
    print("PASS test_wide_128bit_mode0_positive_and_negative")


def test_auto_compaction_at_1m_rows() raises:
    """Wave 4 review should-fix: automatic compaction triggers at >= 1,000,000 rows without compact=1."""
    if not gpu_available():
        print("SKIP test_auto_compaction_at_1m_rows (no GPU)")
        return
    var t = Table.empty()
    var c_u8 = t.add_column("u8", INT)
    var c_i32 = t.add_column("i32", INT)
    var c_i64 = t.add_column("i64", INT)
    var c_fl = t.add_column("fl", FLOAT)
    var N = 1_000_000
    for i in range(N):
        t.append(c_u8, Int64(i % 200))
        t.append(c_i32, Int64((i % 100_000) - 50_000))
        t.append(c_i64, Int64(4_000_000_000) + Int64(i))
        t.append_float(c_fl, Float64(i % 10) * 0.5)
    var st = t^.share()
    var ctx = DeviceContext()
    var dt = DeviceTable(st, ctx)
    if not dt.is_resident():
        fail("1M-row auto-compact DeviceTable should be resident")
    if dt.col_dtype(c_u8) != 4 or dt.col_dtype(c_i32) != 0 or dt.col_dtype(c_i64) != 1 or dt.col_dtype(c_fl) != 3:
        fail("unexpected auto col_dtypes: " + String(dt.col_dtype(c_u8)) + "," + String(dt.col_dtype(c_i32)) + "," +
             String(dt.col_dtype(c_i64)) + "," + String(dt.col_dtype(c_fl)))
    var expected_bytes = N * (1 + 4 + 8 + 8)
    if dt.bytes() != expected_bytes:
        fail("expected auto-compact bytes=" + String(expected_bytes) + ", got " + String(dt.bytes()))
    var cat = Catalog()
    cat.add_table("m", st)
    var oa = PlannerOptions()
    oa.device = AUTO
    oa.device_table = dt
    oa.device_tables = [dt]
    var q = "SELECT count(*), sum(u8), sum(i32), sum(i64) FROM m WHERE u8 >= 10 AND i32 < 0"
    var oc = PlannerOptions()
    oc.device = CPU
    var rc = sql(cat, q, oc)
    var ra = sql(cat, q, oa)
    if ra.device != GPU:
        fail("expected 1M-row auto-compact AUTO query to run on GPU, got CPU: " + ra.fallback_reason)
    if rows_of(rc.table) != rows_of(ra.table):
        fail("auto-compact 1M AUTO mismatch:\nCPU:\n" + rows_of(rc.table) + "\nAUTO:\n" + rows_of(ra.table))
    dt.release()
    print("PASS test_auto_compaction_at_1m_rows")


def test_ndv_cache_and_invalidation() raises:
    var t = Table.empty()
    var ck = t.add_column("k", INT)
    for i in range(100):
        t.append(ck, Int64(i % 10))
    if t.cols[ck].ndv_cache != -1:
        fail("expected fresh column ndv_cache == -1")
    # Mutating via push after setting a sentinel resets ndv_cache
    t.cols[ck].ndv_cache = 999
    t.append(ck, Int64(10))
    if t.cols[ck].ndv_cache != -1:
        fail("expected Column.push to invalidate ndv_cache")
    var st = t^.share()
    if st.cached_ndv(ck) != -1:
        fail("expected uncomputed SharedTable cached_ndv == -1")
    var n1 = column_ndv(st, ck)
    if n1 != 11:
        fail("expected exact ndv=11, got " + String(n1))
    if st.cached_ndv(ck) != 11:
        fail("expected cached_ndv == 11 after first call, got " + String(st.cached_ndv(ck)))
    var n2 = column_ndv(st, ck)
    if n2 != n1:
        fail("cached ndv mismatch: " + String(n2) + " vs " + String(n1))
    print("PASS test_ndv_cache_and_invalidation")


def test_mode_bits_gpu_hashed_high_group_cardinality() raises:
    """Wave 5A: MODE_BITS join grouping by a high-cardinality sparse probe key runs on GPU hashed group-by and matches CPU."""
    if not gpu_available():
        print("SKIP test_mode_bits_gpu_hashed_high_group_cardinality (no GPU)")
        return
    var n_dim = 4_000
    var n_fact = 1_200_000
    var d = Table.empty()
    var c_dk = d.add_column("dk", INT)
    var c_keep = d.add_column("keep", INT)
    for i in range(n_dim):
        d.append(c_dk, Int64(i))
        d.append(c_keep, Int64(1 if i % 4 == 0 else 0))
    var sd = d^.share()

    var f = Table.empty()
    var c_fk = f.add_column("fk", INT)
    var c_grp = f.add_column("grp", INT)
    var c_val = f.add_column("val", INT)
    for i in range(n_fact):
        f.append(c_fk, Int64(i % n_dim))
        # Sparse domain [0 .. 5,000,000] with 200,000 distinct keys -> forces hashed group-by (not dense)
        f.append(c_grp, Int64((i % 200_000) * 25))
        f.append(c_val, Int64((i % 97) + 1))
    var sf = f^.share()

    var ctx = DeviceContext()
    var dtf = DeviceTable(sf, ctx)
    var dtd = DeviceTable(sd, ctx)
    var cat = Catalog()
    cat.add_table("fact", sf)
    cat.add_table("dim", sd)

    # No dim column in SELECT/GROUP BY -> presence bitmap (MODE_BITS); sparse grp -> GPU hashed group-by
    var q = (
        "SELECT f.grp, sum(f.val) AS sv, count(*) AS cnt "
        "FROM fact f JOIN dim d ON f.fk = d.dk "
        "WHERE d.keep = 1 GROUP BY f.grp HAVING sum(f.val) > 100 ORDER BY sv DESC, f.grp ASC LIMIT 20"
    )
    var oc = PlannerOptions()
    oc.device = CPU
    var og = PlannerOptions()
    og.device = AUTO
    og.device_table = dtf
    og.device_tables = [dtf, dtd]
    var rc = sql(cat, q, oc)
    var rg = sql(cat, q, og)
    if rg.device != GPU:
        fail("expected MODE_BITS hashed join to run on GPU, got CPU: " + rg.fallback_reason)
    var saw_bits = False
    var saw_hashed = False
    for nt in rg.notes:
        if "presence bitmap" in nt:
            saw_bits = True
        if "group: hashed" in nt:
            saw_hashed = True
    if not saw_bits or not saw_hashed:
        fail("expected presence bitmap + hashed group-by in notes; saw_bits=" + String(saw_bits) + " saw_hashed=" + String(saw_hashed))
    if rows_of(rc.table) != rows_of(rg.table):
        fail("MODE_BITS GPU hashed mismatch:\nCPU:\n" + rows_of(rc.table) + "\nAUTO:\n" + rows_of(rg.table))
    dtf.release()
    dtd.release()
    print("PASS test_mode_bits_gpu_hashed_high_group_cardinality")


def test_w60_row_id_overflow_guards() raises:
    # Just below 2^31 is accepted
    check_row_id_limit(MAX_I32_ROWS - 1, "row query")
    # At or above 2^31 raises cleanly instead of silently wrapping Int32
    var raised_chk = False
    try:
        check_row_id_limit(MAX_I32_ROWS, "row query")
    except e:
        if "2^31" in String(e):
            raised_chk = True
    if not raised_chk:
        fail("expected check_row_id_limit(2^31) to raise")
    var raised_bm = False
    try:
        _ = extract_bitmask_ids(0, MAX_I32_ROWS, 1)
    except e:
        if "2^31" in String(e):
            raised_bm = True
    if not raised_bm:
        fail("expected extract_bitmask_ids(2^31) to raise")
    print("PASS test_w60_row_id_overflow_guards")


def test_w61_column_view() raises:
    # Verify ColumnView across UInt8, Int32, Int64, Float64 buffers + Arrow validity bitmap
    var u8_buf: List[UInt8] = [0, 7, 255]
    var i32_buf: List[Int32] = [-2147483648, -42, 2147483647]
    var i64_buf: List[Int64] = [-9000000000000, 0, 9000000000000]
    var valid_bits: List[UInt8] = [0b101]     # row 0 valid, row 1 null, row 2 valid

    var vu8 = ColumnView(Int(u8_buf.unsafe_ptr()), COL_DT_U8, 3, Int(valid_bits.unsafe_ptr()))
    var vi32 = ColumnView(Int(i32_buf.unsafe_ptr()), COL_DT_I32, 3, 0)
    var vi64 = ColumnView(Int(i64_buf.unsafe_ptr()), COL_DT_I64, 3, 0)

    if vu8.elem_bytes() != 1 or vi32.elem_bytes() != 4 or vi64.elem_bytes() != 8 or col_elem_bytes(COL_DT_F64) != 8:
        fail("unexpected elem_bytes")
    if vu8.get(0) != 0 or vu8.get(1) != 7 or vu8.get(2) != 255:
        fail("u8 ColumnView.get mismatch")
    if vu8.is_null(0) or not vu8.is_null(1) or vu8.is_null(2):
        fail("ColumnView.is_null mismatch")
    if vi32.get(0) != -2147483648 or vi32.get(1) != -42 or vi32.get(2) != 2147483647:
        fail("i32 ColumnView.get sign-extension mismatch")
    if vi64.get(0) != -9000000000000 or vi64.get(2) != 9000000000000:
        fail("i64 ColumnView.get mismatch")
    var f32_buf: List[Float32] = [Float32(1.5), Float32(-2.25)]
    var vf32 = ColumnView(Int(f32_buf.unsafe_ptr()), COL_DT_F32, 2, 0)
    if vf32.elem_bytes() != 4 or vf32.get_float(0) != 1.5 or vf32.get_float(1) != -2.25:
        fail("f32 ColumnView mismatch")
    _ = u8_buf^, i32_buf^, i64_buf^, f32_buf^, valid_bits^

    # Verify Table / SharedTable col_view and resolve_program_dtypes
    var t = Table.empty()
    var ci = t.add_column("i", INT)
    var cf = t.add_column("f", FLOAT)
    t.append(ci, 123)
    t.append_float(cf, 3.5)
    t.append_null(ci)
    t.append_float(cf, -2.25)
    var st = t^.share()
    var svi = st.col_view(ci)
    var svf = st.col_view(cf)
    if svi.rows != 2 or svi.dtype != COL_DT_I64 or svi.get(0) != 123 or not svi.is_null(1):
        fail("SharedTable INT col_view mismatch")
    if svf.rows != 2 or svf.dtype != COL_DT_F64 or svf.get_float(0) != 3.5 or svf.get_float(1) != -2.25:
        fail("SharedTable FLOAT col_view mismatch")
    var p = Program(2)
    p.cols = [ci, cf, ci, 99]
    p.dtypes = [Int32(DT_I64) | (Int32(3) << 8), Int32(DT_F64), Int32(8) | (Int32(2) << 8), Int32(DT_I64)]
    var rd = resolve_program_dtypes(st, p)
    if len(rd) != 4 or rd[0] != (COL_DT_I64 | (Int32(3) << 8)) or rd[1] != COL_DT_F64 or rd[2] != (COL_DT_I64 | (Int32(2) << 8)) or rd[3] != COL_DT_I64:
        fail("resolve_program_dtypes mismatch (including high-bit preservation)")
    print("PASS test_w61_column_view")


def main() raises:
    test_compact_device_table_and_joins()
    test_wide_128bit_mode0_positive_and_negative()
    test_auto_compaction_at_1m_rows()
    test_ndv_cache_and_invalidation()
    test_mode_bits_gpu_hashed_high_group_cardinality()
    test_w60_row_id_overflow_guards()
    test_w61_column_view()
