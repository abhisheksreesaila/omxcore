# Wave 4 GPU regressions: compact DeviceTable (UInt8 / Int32 / Int64 / FLOAT + NULLs),
# fused joins & hashed group-by on compact tables, and 128-bit wide-sum Mode 0 (ns > 48)
# with shift-based OP_IDIV/OP_IMOD (including negative values).
from omxcore.addr import ptr_at
from omxcore import (Table, SharedTable, Catalog, PlannerOptions, sql, SqlResult, Query, col, sum as agg_sum, count as agg_count, min_of,
                     INT, DECIMAL, TEXT, FLOAT, DATE, BOOL, TIMESTAMP, CPU, GPU, AUTO, gpu_available, DeviceTable, write_parquet, read_parquet, scan_parquet,
                     Frame, range_aggregate, read_block)
from omxcore.gpu import _concat_valid_rg, _pack_u8_checked, _pack_i32_checked
from omxcore.table import ColumnView, COL_DT_U8, COL_DT_I32, COL_DT_I64, COL_DT_F32, COL_DT_F64, col_elem_bytes
from omxcore.query import Program, resolve_program_dtypes, DT_I64, DT_F64
from omxcore.metal_jit import (
    metal_jit_supported, emit_msl_agg,
    metal_jit_join_supported, emit_msl_join_agg,
    metal_jit_hashed_supported, emit_msl_hashed,
)
from omxcore.cuda_jit import (
    cuda_jit_supported, emit_ptx_agg,
    cuda_jit_join_supported, emit_ptx_join_agg,
    cuda_jit_hashed_supported, emit_ptx_hashed,
)
from omxcore.joincore import column_ndv, check_row_id_limit, extract_bitmask_ids, MAX_I32_ROWS
from omxcore.arrowc import export_array, release_array, ARRAY_BYTES
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget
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
    if dtf.has_device_buffers():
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
    if dt.has_device_buffers():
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


def test_w62_streaming_scan_device_table() raises:
    """W6.2: streaming ParquetScan -> compact DeviceTable with prime row-group validity concat, dense/hashed/wide/fused-join GPU queries."""
    if not gpu_available():
        print("SKIP test_w62_streaming_scan_device_table (no GPU)")
        return
    # Test _pack_u8_checked and _pack_i32_checked bounds validation (catches lying footer statistics)
    var s_ok_u8: List[Int64] = [0, 128, 255]
    var s_bad_u8_hi: List[Int64] = [0, 256, 1]
    var s_bad_u8_lo: List[Int64] = [0, -1, 1]
    var d_u8 = List[UInt8](length=3, fill=0)
    if not _pack_u8_checked(Int(s_ok_u8.unsafe_ptr()), Int(d_u8.unsafe_ptr()), 3):
        fail("_pack_u8_checked rejected valid [0, 255] values")
    if _pack_u8_checked(Int(s_bad_u8_hi.unsafe_ptr()), Int(d_u8.unsafe_ptr()), 3):
        fail("_pack_u8_checked accepted 256")
    if _pack_u8_checked(Int(s_bad_u8_lo.unsafe_ptr()), Int(d_u8.unsafe_ptr()), 3):
        fail("_pack_u8_checked accepted -1")
    _ = s_ok_u8^, s_bad_u8_hi^, s_bad_u8_lo^, d_u8^

    var s_ok_i32: List[Int64] = [-2147483648, 0, 2147483647]
    var s_bad_i32_hi: List[Int64] = [0, 2147483648, 1]
    var s_bad_i32_lo: List[Int64] = [0, -2147483649, 1]
    var d_i32 = List[Int32](length=3, fill=0)
    if not _pack_i32_checked(Int(s_ok_i32.unsafe_ptr()), Int(d_i32.unsafe_ptr()), 3):
        fail("_pack_i32_checked rejected valid Int32 range")
    if _pack_i32_checked(Int(s_bad_i32_hi.unsafe_ptr()), Int(d_i32.unsafe_ptr()), 3):
        fail("_pack_i32_checked accepted 2^31")
    if _pack_i32_checked(Int(s_bad_i32_lo.unsafe_ptr()), Int(d_i32.unsafe_ptr()), 3):
        fail("_pack_i32_checked accepted -2^31 - 1")
    _ = s_ok_i32^, s_bad_i32_hi^, s_bad_i32_lo^, d_i32^

    # First unit-test _concat_valid_rg on prime non-byte-aligned chunk sizes (3, 10, 2, 13, 9) with mixed null/all-valid chunks!
    var chunk_lens: List[Int] = [3, 10, 2, 13, 9]
    var expected = List[Bool]()
    var out_bytes = List[UInt8]()
    var tb = UInt8(0)
    var r0 = 0
    for ci in range(len(chunk_lens)):
        var cl = chunk_lens[ci]
        if ci == 1:
            # All-valid chunk (src_valid_addr == 0)
            for _ in range(cl):
                expected.append(True)
            _ = _concat_valid_rg(0, cl, r0, tb, out_bytes)
        else:
            var cb = List[UInt8](length=(cl + 7) // 8, fill=0)
            for j in range(cl):
                var ok = ((r0 + j) % 3 != 0)
                expected.append(ok)
                if ok:
                    cb[j >> 3] |= UInt8(1) << UInt8(j & 7)
            _ = _concat_valid_rg(Int(cb.unsafe_ptr()), cl, r0, tb, out_bytes)
            _ = cb^
        r0 += cl
    if (r0 & 7) != 0:
        out_bytes.append(tb)
    if len(out_bytes) != (r0 + 7) // 8:
        fail("_concat_valid_rg byte count mismatch")
    for idx in range(r0):
        var got_ok = ((out_bytes[idx >> 3] >> UInt8(idx & 7)) & 1) != 0
        if got_ok != expected[idx]:
            fail("_concat_valid_rg bit mismatch at row " + String(idx))

    comptime if CompilationTarget.is_macos():
        print("PASS test_w62_streaming_scan_device_table (bit-concat only on macOS; unified memory uses zero-copy metal_pin)")
        return

    var path = "/tmp/omxcore_test_w62_scan.parquet"
    var N = 500_003
    var t = Table.empty()
    var c_u8 = t.add_column("u8", INT)
    var c_i32 = t.add_column("i32", INT)
    var c_i64 = t.add_column("i64", INT)
    var c_txt = t.add_column("txt", TEXT)
    var c_nul = t.add_column("nul", INT)
    var c_fk = t.add_column("fk", INT)
    var words: List[String] = ["alpha", "beta", "gamma", "delta", "epsilon"]
    for i in range(N):
        t.append(c_u8, Int64(i % 200))
        t.append(c_i32, Int64((i % 20_000) - 10_000))
        t.append(c_i64, Int64(5_000_000_000) + Int64(i % 1000))
        t.append_text(c_txt, words[i % 5])
        # row_group_rows = 70,000 (last rg has 10,003 rows): rg 1 has 0 nulls; other rgs have sparse nulls!
        if (i < 70_000 or i >= 140_000) and (i % 17 == 0):
            t.append_null(c_nul)
        else:
            t.append(c_nul, Int64((i % 500) - 100))
        t.append(c_fk, Int64(i % 1000))
    var st = t^.share()
    write_parquet(path, st, row_group_rows=70_000)

    var scan = scan_parquet(path)
    var ctx = DeviceContext()
    var dt = DeviceTable(scan, ctx, compact=1)
    if not dt.is_scan() or not dt.is_resident():
        fail("expected scan-backed DeviceTable to be resident")
    if not dt.mirrors_scan(scan) or dt.mirrors(scan.schema):
        fail("unexpected mirrors / mirrors_scan identity")
    if dt.col_dtype(c_u8) != COL_DT_U8 or dt.col_dtype(c_i32) != COL_DT_I32 or dt.col_dtype(c_i64) != COL_DT_I64 or dt.col_dtype(c_txt) != COL_DT_U8 or dt.col_dtype(c_nul) != COL_DT_I32 or dt.col_dtype(c_fk) != COL_DT_I32:
        fail("unexpected scan compact col_dtypes: " + String(dt.col_dtype(c_u8)) + "," + String(dt.col_dtype(c_i32)) + "," +
             String(dt.col_dtype(c_i64)) + "," + String(dt.col_dtype(c_txt)) + "," + String(dt.col_dtype(c_nul)) + "," + String(dt.col_dtype(c_fk)))

    # Build a small dimension table for fused scan-probe GPU join
    var dim = Table.empty()
    var c_dk = dim.add_column("dk", INT)
    var c_cat = dim.add_column("cat", INT)
    var c_wt = dim.add_column("wt", INT)
    for k in range(1000):
        dim.append(c_dk, Int64(k))
        dim.append(c_cat, Int64(k % 12))
        dim.append(c_wt, Int64((k % 7) + 1))
    var sdim = dim^.share()

    var cat = Catalog()
    cat.add_scan("s", scan)
    cat.add_table("d", sdim)

    var oc = PlannerOptions()
    oc.device = CPU
    var og = PlannerOptions()
    og.device = GPU
    og.device_tables = [dt]

    var queries: List[String] = [
        # 1. Global agg + non-byte-aligned NULLs across mixed null/non-null row groups
        "SELECT count(*), count(nul), sum(nul), min(nul), max(nul), sum(i64) FROM s WHERE nul IS NOT NULL OR u8 < 10",
        # 2. Dense GROUP BY compact UInt8 + TEXT filter
        "SELECT u8, count(*), count(nul), sum(i32) FROM s WHERE txt = 'gamma' OR txt = 'alpha' GROUP BY u8 ORDER BY u8 LIMIT 20",
        # 3. Hashed GROUP BY high-cardinality Int32
        "SELECT i32, count(*), sum(nul) FROM s WHERE u8 >= 50 GROUP BY i32 ORDER BY i32 LIMIT 20",
        # 4. 128-bit wide sum (forces Int64 overflow retry directly on resident scan DeviceTable)
        "SELECT u8 % 4 AS b, sum(i64 * 1000000) AS ws FROM s GROUP BY u8 % 4 ORDER BY b",
        # 5. Fused GPU join (scan-backed resident probe x table build)
        "SELECT d.cat, count(*), sum(s.nul * d.wt) FROM s JOIN d ON s.fk = d.dk WHERE s.u8 >= 20 AND d.wt >= 3 GROUP BY d.cat ORDER BY d.cat",
    ]
    for q in queries:
        var rc = sql(cat, q, oc)
        var rg = sql(cat, q, og)
        if rg.device != GPU:
            fail("expected W6.2 scan query on GPU, got CPU (" + rg.fallback_reason + "): " + q)
        if rows_of(rc.table) != rows_of(rg.table):
            fail("W6.2 GPU scan mismatch on " + q + ":\nCPU:\n" + rows_of(rc.table) + "\nGPU:\n" + rows_of(rg.table))

    # 6. Query builder API on_device(DeviceTable(scan)) with nullable filter, count(col), min_of, and nullable group_by key!
    var q_cpu = Query(scan).where(col("nul") < 12).agg(agg_count(), agg_count(col("nul")), min_of(col("nul")), agg_sum(col("nul"))).compute(CPU)
    var q_gpu = Query(scan).on_device(dt).where(col("nul") < 12).agg(agg_count(), agg_count(col("nul")), min_of(col("nul")), agg_sum(col("nul"))).compute(GPU)
    if (q_gpu.device != GPU or q_gpu.values(0)[0] != q_cpu.values(0)[0] or q_gpu.values(1)[0] != q_cpu.values(1)[0]
            or q_gpu.values(2)[0] != q_cpu.values(2)[0] or q_gpu.values(3)[0] != q_cpu.values(3)[0]):
        fail("W6.2 Query(scan).on_device(dt) nullable filter/count/min mismatch: gpu=" +
             String(q_gpu.values(0)[0]) + "," + String(q_gpu.values(1)[0]) + "," + String(q_gpu.values(2)[0]) + " cpu=" +
             String(q_cpu.values(0)[0]) + "," + String(q_cpu.values(1)[0]) + "," + String(q_cpu.values(2)[0]))

    # Nullable group_by key + count(col) + min_of on positive values (so NULL-as-0 would return wrong group 0 / min 0!)
    var p_nul = "/tmp/omxcore_test_w62_nulkey.parquet"
    var tn = Table.empty()
    var cn_k = tn.add_column("k", INT)
    var cn_v = tn.add_column("v", INT)
    for i in range(60_000):
        if i % 4 == 0:
            tn.append_null(cn_k)
        else:
            tn.append(cn_k, Int64(i % 3))
        if i % 5 == 0:
            tn.append_null(cn_v)
        else:
            tn.append(cn_v, Int64(10 + (i % 50)))
    write_parquet(p_nul, tn^.share(), row_group_rows=10_000)
    var sn = scan_parquet(p_nul)
    var dtn = DeviceTable(sn, ctx, compact=1)
    var g_cpu = Query(sn).group_by(col("k"), groups=3).agg(agg_count(), agg_count(col("v")), min_of(col("v"))).compute(CPU)
    var g_gpu = Query(sn).on_device(dtn).group_by(col("k"), groups=3).agg(agg_count(), agg_count(col("v")), min_of(col("v"))).compute(GPU)
    if g_gpu.device != GPU:
        fail("expected nullable group_by Query(scan).on_device to run on GPU")
    for grp in range(3):
        if (g_gpu.values(0)[grp] != g_cpu.values(0)[grp] or g_gpu.values(1)[grp] != g_cpu.values(1)[grp]
                or g_gpu.values(2)[grp] != g_cpu.values(2)[grp]):
            fail("W6.2 nullable group_by mismatch at grp " + String(grp) + ": gpu=" +
                 String(g_gpu.values(0)[grp]) + "," + String(g_gpu.values(1)[grp]) + "," + String(g_gpu.values(2)[grp]) +
                 " cpu=" + String(g_cpu.values(0)[grp]) + "," + String(g_cpu.values(1)[grp]) + "," + String(g_cpu.values(2)[grp]))
    # Verify scan_unchanged() prevents stale GPU results when the path is rewritten
    if not dtn.scan_unchanged():
        fail("expected dtn.scan_unchanged() == True before rewrite")
    var f_touch = open(p_nul, "w")
    f_touch.write("rewritten")
    f_touch^.close()
    if dtn.scan_unchanged():
        fail("expected dtn.scan_unchanged() == False after file rewrite")
    # W6.2 review tightening: Query(sn).on_device(dtn).compute(GPU) must refuse stale DeviceTable after file rewrite
    var stale_raised = False
    try:
        _ = Query(sn).on_device(dtn).agg(agg_count()).compute(GPU)
    except:
        stale_raised = True
    if not stale_raised:
        fail("expected Query(sn).on_device(dtn).compute(GPU) to fail after underlying file was rewritten")
    dtn.release()

    # 7. Verify non-OOM file-change/decode error raises from DeviceTable(scan) instead of silently returning is_resident()==False
    var raised_changed = False
    try:
        var _bad_dt = DeviceTable(sn, ctx, compact=1)
    except:
        raised_changed = True
    if not raised_changed:
        fail("expected DeviceTable(scan) to raise on truncated/changed file instead of treating as OOM")

    dt.release()
    # After release, AUTO falls back cleanly to CPU streaming and still matches
    var oa = PlannerOptions()
    oa.device = AUTO
    oa.device_tables = [dt]
    var r_after = sql(cat, queries[0], oa)
    if r_after.device != CPU:
        fail("expected CPU fallback after DeviceTable.release()")
    print("PASS test_w62_streaming_scan_device_table")


def test_w63_compact_host_columns() raises:
    """W6.3b: compact immutable host columns (UInt8/Int32/Int64/Float64) across all operators + widen_to_i64 safety."""
    var path = "/tmp/omxcore_test_w63_fact.parquet"
    var dim_path = "/tmp/omxcore_test_w63_dim.parquet"
    var rt_path = "/tmp/omxcore_test_w63_rt.parquet"

    # Build multi-row-group table exercising every physical width + NULLs across row-group boundaries
    var N = 25_000
    var t = Table.empty()
    var c_u8 = t.add_column("u8_col", INT)             # [0, 200] -> COL_DT_U8
    var c_bool = t.add_column("flag", BOOL)            # {0, 1}   -> COL_DT_U8
    var c_lo_txt = t.add_column("lo_txt", TEXT)        # 5 words  -> COL_DT_U8
    var c_i32 = t.add_column("i32_col", INT)           # [-50000, 50000] -> COL_DT_I32
    var c_dec = t.add_column("dec_col", DECIMAL, 2)    # fits Int32 -> COL_DT_I32
    var c_day = t.add_column("day", DATE)              # Parquet INT32 -> COL_DT_I32
    var c_hi_txt = t.add_column("hi_txt", TEXT)        # 300 words -> COL_DT_I32
    var c_i64 = t.add_column("i64_col", INT)           # > Int32.MAX -> COL_DT_I64
    var c_ts = t.add_column("ts", TIMESTAMP)           # TIMESTAMP -> COL_DT_I64
    var c_flt = t.add_column("flt", FLOAT)             # FLOAT -> COL_DT_F64

    var lo_words: List[String] = ["A", "B", "C", "D", "E"]
    for i in range(N):
        if i % 19 == 0:
            t.append_null(c_u8)
        else:
            t.append(c_u8, Int64(i % 200))
        t.append(c_bool, Int64(i & 1))
        if i % 23 == 0:
            t.append_null(c_lo_txt)
        else:
            t.append_text(c_lo_txt, lo_words[i % 5])
        if i % 17 == 0:
            t.append_null(c_i32)
        else:
            t.append(c_i32, Int64((i % 1000) - 500))
        t.append(c_dec, Int64((i % 5000) - 2500))
        t.append(c_day, Int64(19000 + (i % 400)))
        t.append_text(c_hi_txt, "w_" + String(i % 300))
        t.append(c_i64, Int64(5_000_000_000) + Int64(i))
        t.append(c_ts, Int64(1_700_000_000_000_000_000) + Int64(i) * 1000)
        t.append_float(c_flt, Float64(i % 100) * 0.5)
    write_parquet(path, t^.share(), row_group_rows=8_000)

    var d = Table.empty()
    var cd_k = d.add_column("dk", INT)
    var cd_v = d.add_column("dv", INT)
    var cd_tag = d.add_column("dtag", TEXT)
    for k in range(200):
        d.append(cd_k, Int64(k))
        d.append(cd_v, Int64(k * 7 - 50))
        d.append_text(cd_tag, "tag_" + String(k % 4))
    write_parquet(dim_path, d^.share(), row_group_rows=64)

    # 1. Verify read_parquet compacts widths and cuts memory > 2x vs compact=False
    var pr_c = read_parquet(path)
    var pr_w = read_parquet(path, compact=False)
    var sc = pr_c.take_table().share()
    var sw = pr_w.take_table().share()
    var pr_dc = read_parquet(dim_path)
    var pr_dw = read_parquet(dim_path, compact=False)
    var dc = pr_dc.take_table().share()
    var dw = pr_dw.take_table().share()

    if sc.col_dtype(0) != COL_DT_U8 or sc.col_dtype(1) != COL_DT_U8 or sc.col_dtype(2) != COL_DT_U8:
        fail("W6.3b expected U8 for u8_col/flag/lo_txt, got " + String(sc.col_dtype(0)) + "," + String(sc.col_dtype(1)) + "," + String(sc.col_dtype(2)))
    if sc.col_dtype(3) != COL_DT_I32 or sc.col_dtype(4) != COL_DT_I32 or sc.col_dtype(5) != COL_DT_I32 or sc.col_dtype(6) != COL_DT_I32:
        fail("W6.3b expected I32 for i32_col/dec_col/day/hi_txt")
    if sc.col_dtype(7) != COL_DT_I64 or sc.col_dtype(8) != COL_DT_I64 or sc.col_dtype(9) != COL_DT_F64:
        fail("W6.3b expected I64/I64/F64 for i64_col/ts/flt")
    if sw.col_dtype(0) != COL_DT_I64 or sw.col_dtype(3) != COL_DT_I64:
        fail("W6.3b expected compact=False to keep COL_DT_I64")

    var bytes_c = 0
    var bytes_w = 0
    for c in range(sc.columns()):
        bytes_c += sc._table[].cols[c].byte_size()
        bytes_w += sw._table[].cols[c].byte_size()
    if bytes_c * 100 >= bytes_w * 55:
        fail("W6.3b expected >45% host byte reduction, got compact=" + String(bytes_c) + " vs wide=" + String(bytes_w))

    # 2. Verify ParquetScan.read_group also returns compact columns matching cell-for-cell
    var scan = scan_parquet(path)
    var rg0 = scan.read_group(0, [0, 2, 3, 6]).share()
    if rg0.col_dtype(0) != COL_DT_U8 or rg0.col_dtype(1) != COL_DT_U8 or rg0.col_dtype(2) != COL_DT_I32 or rg0.col_dtype(3) != COL_DT_I32:
        fail("W6.3b expected ParquetScan.read_group to return compact U8/I32 columns")
    for r in range(rg0.rows()):
        if rg0.is_null(0, r) != sw.is_null(0, r) or (not rg0.is_null(0, r) and rg0.get(0, r) != sw.get(0, r)):
            fail("W6.3b read_group mismatch on u8_col row " + String(r))
        if rg0.is_null(2, r) != sw.is_null(3, r) or (not rg0.is_null(2, r) and rg0.get(2, r) != sw.get(3, r)):
            fail("W6.3b read_group mismatch on i32_col row " + String(r))

    # 3. Verify SQL across dense agg, hashed agg, top-k, fused join, materialized join, window, ASOF on compact vs wide
    var cat_c = Catalog()
    cat_c.add_table("f", sc)
    cat_c.add_table("d", dc)
    var cat_w = Catalog()
    cat_w.add_table("f", sw)
    cat_w.add_table("d", dw)

    var queries: List[String] = [
        "SELECT lo_txt, count(*), sum(i32_col), min(u8_col), max(dec_col) FROM f WHERE flag = true AND day >= DATE '2022-03-01' GROUP BY lo_txt ORDER BY lo_txt",
        "SELECT hi_txt, count(*), sum(i32_col + u8_col) FROM f WHERE i32_col > -200 GROUP BY hi_txt ORDER BY hi_txt LIMIT 15",
        "SELECT d.dtag, count(*), sum(f.i32_col + d.dv), sum(f.dec_col) FROM f JOIN d ON f.u8_col = d.dk WHERE f.flag = false GROUP BY d.dtag ORDER BY d.dtag",
        "SELECT f.u8_col, f.i32_col, d.dv FROM f JOIN d ON f.u8_col = d.dk WHERE f.i32_col > 495 ORDER BY f.i64_col LIMIT 20",
        "SELECT lo_txt, i32_col, sum(i32_col) OVER (PARTITION BY lo_txt ORDER BY i64_col ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) AS rsum, row_number() OVER (PARTITION BY lo_txt ORDER BY i64_col) AS rn FROM f WHERE i64_col < 5000000100 ORDER BY lo_txt, rn LIMIT 25",
        "SELECT f.i64_col, f.u8_col, d.dv FROM f ASOF JOIN d ON f.u8_col >= d.dk WHERE f.i64_col < 5000000050 ORDER BY f.i64_col LIMIT 20",
        "SELECT i64_col, day, dec_col FROM f ORDER BY day ASC, i64_col ASC LIMIT 10",
        "SELECT i64_col, day, dec_col FROM f ORDER BY day DESC, i64_col DESC LIMIT 10",
        "SELECT i64_col, dec_col FROM f ORDER BY dec_col ASC, i64_col ASC LIMIT 10",
        "SELECT i64_col, dec_col FROM f ORDER BY dec_col DESC, i64_col DESC LIMIT 10",
    ]
    var oc = PlannerOptions()
    oc.device = CPU
    for qi in range(len(queries)):
        var rc = sql(cat_c, queries[qi], oc)
        var rw = sql(cat_w, queries[qi], oc)
        if rows_of(rc.table) != rows_of(rw.table):
            fail("W6.3b CPU compact vs wide mismatch on query " + String(qi) + ":\ncompact=" + rows_of(rc.table) + "\nwide=" + rows_of(rw.table))

    # Also test scan-backed SQL (including Top-N front on narrow null-free DATE/DECIMAL/U8 keys!)
    var cat_scan = Catalog()
    cat_scan.add_scan("f", scan)
    cat_scan.add_table("d", dc)
    for qi in [0, 1, 2, 6, 7, 8, 9]:
        var rs = sql(cat_scan, queries[qi], oc)
        var rw = sql(cat_w, queries[qi], oc)
        if rows_of(rs.table) != rows_of(rw.table):
            fail("W6.3b scan compact vs wide mismatch on query " + String(qi))

    # Also test GPU on compact host SharedTable (zero-pack direct upload + compact=0 guaranteed int64!)
    if gpu_available():
        var ctx = DeviceContext()
        var dt_sc = DeviceTable(sc, ctx)
        var dt_dc = DeviceTable(dc, ctx)
        var dt_wide0 = DeviceTable(sc, ctx, compact=0)
        if dt_wide0.col_dtype(0) != COL_DT_I64 or dt_wide0.col_dtype(3) != COL_DT_I64:
            fail("W6.3b expected DeviceTable(sc, compact=0) to honor compact=0 int64 guarantee")
        dt_wide0.release()
        var og = PlannerOptions()
        og.device = GPU
        og.device_tables = [dt_sc, dt_dc]
        for qi in [0, 1, 2, 3, 6, 7, 8, 9]:
            var rg = sql(cat_c, queries[qi], og)
            var rw = sql(cat_w, queries[qi], oc)
            if rows_of(rg.table) != rows_of(rw.table):
                fail("W6.3b GPU compact vs wide mismatch on query " + String(qi))
        dt_sc.release()
        dt_dc.release()

    # 4. Verify Frame, range_aggregate, read_block on compact SharedTable
    var fr_c = Frame(sc)
    var fr_w = Frame(sw)
    var ra_c = range_aggregate(fr_c, [0, 2, 3, 4], 100, 12_000)
    var ra_w = range_aggregate(fr_w, [0, 2, 3, 4], 100, 12_000)
    for k in range(4):
        if ra_c.columns[k].count != ra_w.columns[k].count or ra_c.columns[k].sum != ra_w.columns[k].sum:
            fail("W6.3b range_aggregate mismatch at col " + String(k))
    var bv_c = List[Int64](length=2 * 50, fill=0)
    var bn_c = List[UInt8](length=2 * 50, fill=0)
    var bv_w = List[Int64](length=2 * 50, fill=0)
    var bn_w = List[UInt8](length=2 * 50, fill=0)
    read_block(fr_c, [0, 3], 100, 150, bv_c, bn_c)
    read_block(fr_w, [0, 3], 100, 150, bv_w, bn_w)
    for i in range(100):
        if bv_c[i] != bv_w[i] or bn_c[i] != bn_w[i]:
            fail("W6.3b read_block mismatch at idx " + String(i))

    # 5. Verify Arrow C Data Interface export on compact SharedTable produces exact int64 buffer values
    var arr = unsafe_alloc[UInt8](ARRAY_BYTES)
    export_array(sc, Int(arr), 5, 64)
    # ArrowArray struct layout (arrowc.mojo): _A_BUFFERS = 5, _A_CHILDREN = 6
    var children_p = ptr_at[Pointer[Int, ImmutAnyOrigin]](ptr_at[Pointer[Int, ImmutAnyOrigin]](Int(arr))[6])
    for check_c in [0, 3]:  # col 0 = U8 INT, col 3 = I32 INT -> both exported as int64 ("l") with offset 0
        var child_a = children_p[check_c]
        var bufs_p = ptr_at[Pointer[Int, ImmutAnyOrigin]](ptr_at[Pointer[Int, ImmutAnyOrigin]](child_a)[5])
        var vals_p = ptr_at[Pointer[Int64, ImmutAnyOrigin]](bufs_p[1])
        for i in range(64):
            if not sw.is_null(check_c, 5 + i) and vals_p[i] != sw.get(check_c, 5 + i):
                release_array(Int(arr))
                arr.unsafe_free()
                fail("W6.3b Arrow export value mismatch at c=" + String(check_c) + " i=" + String(i))
    release_array(Int(arr))
    arr.unsafe_free()

    # 5b. Nulls confined to ONLY first, ONLY middle, or ONLY last row group + null-free U8 Top-N front
    var p_mrg = "/tmp/omxcore_test_w63_mrg_nulls.parquet"
    var tm = Table.empty()
    var cm_u8 = tm.add_column("u_nn", INT)   # null-free [0, 200] -> U8 (tests Top-N front on U8!)
    var cm_n0 = tm.add_column("n_first", INT)
    var cm_n1 = tm.add_column("n_mid", INT)
    var cm_n2 = tm.add_column("n_last", INT)
    var cm_id = tm.add_column("id", INT)
    for i in range(3000):
        tm.append(cm_u8, Int64((i * 73) % 200))
        if i < 1000 and i % 11 == 0:
            tm.append_null(cm_n0)
        else:
            tm.append(cm_n0, Int64(i % 150))
        if 1000 <= i < 2000 and i % 13 == 0:
            tm.append_null(cm_n1)
        else:
            tm.append(cm_n1, Int64((i % 500) - 250))
        if i >= 2000 and i % 17 == 0:
            tm.append_null(cm_n2)
        else:
            tm.append(cm_n2, Int64(i % 180))
        tm.append(cm_id, Int64(i))
    write_parquet(p_mrg, tm^.share(), row_group_rows=1000)
    var pr_mc = read_parquet(p_mrg)
    var pr_mw = read_parquet(p_mrg, compact=False)
    var smc = pr_mc.take_table().share()
    var smw = pr_mw.take_table().share()
    if smc.col_dtype(0) != COL_DT_U8 or smc.col_dtype(1) != COL_DT_U8 or smc.col_dtype(2) != COL_DT_I32 or smc.col_dtype(3) != COL_DT_U8:
        fail("W6.3b expected U8/U8/I32/U8 for multi-RG null table")
    for r in range(3000):
        for c in range(5):
            if smc.is_null(c, r) != smw.is_null(c, r) or (not smc.is_null(c, r) and smc.get(c, r) != smw.get(c, r)):
                fail("W6.3b multi-RG null mismatch at c=" + String(c) + " r=" + String(r))
    var cat_mc = Catalog()
    cat_mc.add_table("m", smc)
    var cat_mw = Catalog()
    cat_mw.add_table("m", smw)
    var cat_ms = Catalog()
    cat_ms.add_scan("m", scan_parquet(p_mrg))
    for tq in [
        "SELECT id, u_nn FROM m ORDER BY u_nn ASC, id ASC LIMIT 7",
        "SELECT id, u_nn FROM m ORDER BY u_nn DESC, id DESC LIMIT 7",
    ]:
        var r_mc = sql(cat_mc, tq, oc)
        var r_mw = sql(cat_mw, tq, oc)
        var r_ms = sql(cat_ms, tq, oc)
        if rows_of(r_mc.table) != rows_of(r_mw.table) or rows_of(r_ms.table) != rows_of(r_mw.table):
            fail("W6.3b U8 Top-N front mismatch on: " + tq)

    # 5c. Lying footer statistics: patch max_le in Parquet footer to claim <= 10 when actual value is 1000
    var p_lie = "/tmp/omxcore_test_w63_lying_stats.parquet"
    var tl = Table.empty()
    var cl_v = tl.add_column("v", INT)
    for i in range(1000):
        tl.append(cl_v, Int64(1000 if i == 500 else (i % 10)))
    write_parquet(p_lie, tl^.share(), row_group_rows=1000)
    # Locate the 8-byte little-endian max_le=1000 (0xE8,0x03,0x00,0x00,0x00,0x00,0x00,0x00) in the footer and overwrite with 10
    var f_in = open(p_lie, "r")
    var fbytes = f_in.read_bytes()
    f_in^.close()
    var flen = Int(fbytes[len(fbytes) - 8]) | (Int(fbytes[len(fbytes) - 7]) << 8) | (Int(fbytes[len(fbytes) - 6]) << 16) | (Int(fbytes[len(fbytes) - 5]) << 24)
    var fstart = len(fbytes) - 8 - flen
    var patched = 0
    for idx in range(fstart, len(fbytes) - 16):
        if (fbytes[idx] == 0xE8 and fbytes[idx + 1] == 0x03 and fbytes[idx + 2] == 0 and fbytes[idx + 3] == 0
                and fbytes[idx + 4] == 0 and fbytes[idx + 5] == 0 and fbytes[idx + 6] == 0 and fbytes[idx + 7] == 0):
            fbytes[idx] = 10
            fbytes[idx + 1] = 0
            patched += 1
    if patched == 0:
        fail("W6.3b test setup failed: could not locate max_le=1000 in Parquet footer")
    var f_out = open(p_lie, "w")
    f_out.write_bytes(fbytes)
    f_out^.close()
    var pr_lie = read_parquet(p_lie)
    var t_lie = pr_lie.take_table().share()
    if t_lie.col_dtype(0) != COL_DT_I64 or t_lie.get(0, 500) != 1000:
        fail("W6.3b read_parquet should gracefully widen lying-stats column to Int64 with exact value 1000")
    if gpu_available():
        var scan_lie = scan_parquet(p_lie)
        var lie_raised = False
        try:
            var _dt_lie = DeviceTable(scan_lie, DeviceContext(), compact=1)
        except e:
            if "statistics lied" in String(e):
                lie_raised = True
        if not lie_raised:
            fail("W6.3b DeviceTable(scan) must raise on lying footer statistics")

    # 6. Verify Parquet write round-trip of a compact Table preserves every value & null bit
    write_parquet(rt_path, sc, row_group_rows=6_000)
    var pr_rt = read_parquet(rt_path)
    var rt = pr_rt.take_table().share()
    if rt.rows() != N:
        fail("W6.3b round-trip row count mismatch")
    for r in range(N):
        for c in range(sc.columns()):
            if rt.is_null(c, r) != sw.is_null(c, r):
                fail("W6.3b round-trip null mismatch at c=" + String(c) + " r=" + String(r))
            if not rt.is_null(c, r) and rt.get(c, r) != sw.get(c, r):
                if sc.kind(c) == TEXT:
                    if rt.text_of(c, Int(rt.get(c, r))) != sw.text_of(c, Int(sw.get(c, r))):
                        fail("W6.3b round-trip text mismatch at c=" + String(c) + " r=" + String(r))
                else:
                    fail("W6.3b round-trip value mismatch at c=" + String(c) + " r=" + String(r))

    # 7. Verify single-owner widen_to_i64 via append() on a compact Table (regression for libero ASAP UAF)
    var pr_mut = read_parquet(path)
    var mut_t = pr_mut.take_table()
    if mut_t.col_dtype(0) != COL_DT_U8 or mut_t.col_dtype(3) != COL_DT_I32:
        fail("W6.3b expected compact table before append")
    mut_t.append(0, Int64(999999))          # triggers widen_to_i64 on U8 column
    mut_t.append(3, Int64(5_000_000_000))   # triggers widen_to_i64 on I32 column
    if mut_t.col_dtype(0) != COL_DT_I64 or mut_t.col_dtype(3) != COL_DT_I64:
        fail("W6.3b expected widen_to_i64 after append")
    for r in range(N):
        if mut_t.is_null(0, r) != sw.is_null(0, r) or (not mut_t.is_null(0, r) and mut_t.get(0, r) != sw.get(0, r)):
            fail("W6.3b U8 widen_to_i64 corrupted row " + String(r) + ": got " + String(mut_t.get(0, r)) + " want " + String(sw.get(0, r)))
        if mut_t.is_null(3, r) != sw.is_null(3, r) or (not mut_t.is_null(3, r) and mut_t.get(3, r) != sw.get(3, r)):
            fail("W6.3b I32 widen_to_i64 corrupted row " + String(r) + ": got " + String(mut_t.get(3, r)) + " want " + String(sw.get(3, r)))
    if mut_t.get(0, N) != 999999 or mut_t.get(3, N) != 5_000_000_000:
        fail("W6.3b appended values after widen mismatch")

    print("PASS test_w63_compact_host_columns")


def test_w64_scale_ndv_and_column_metadata() raises:
    """W6.4: adaptive column_ndv at large scale (SF100 / 1B+) + clear_values / append_range_nonnull ordered_rows."""
    # 1. Column.clear_values() must reset ordered_rows (and clear high) so a same-length descending refill is not reported sorted.
    var t_clr = Table.empty()
    _ = t_clr.add_column("ts", TIMESTAMP)
    for v in range(4):
        t_clr.append(0, Int64(v + 1))
    t_clr.cols[0].high.append(1)
    if t_clr.cols[0].ordered_state() != 0:
        fail("expected ordered_state == 0 while high is non-empty")
    t_clr.cols[0].clear_values()
    if len(t_clr.cols[0].high) != 0:
        fail("clear_values must clear high")
    if t_clr.cols[0].ordered_state() != 1:
        fail("expected ordered_state == 1 on empty column after clear_values")
    for v in range(4):
        t_clr.append(0, Int64(4 - v))
    if t_clr.cols[0].ordered_state() != -1:
        fail("clear_values left stale ordered_rows: descending refill got ordered_state=" + String(t_clr.cols[0].ordered_state()))

    # 2. Column.append_range_nonnull() preserves ordered_rows across monotonic sorted chunks (including lo > 0) and drops it on dips / unsorted inputs.
    var s1 = Table.empty()
    _ = s1.add_column("x", INT)
    s1.append(0, 5)
    s1.append(0, 10)
    s1.append(0, 20)
    s1.append(0, 30)
    var s2 = Table.empty()
    _ = s2.add_column("x", INT)
    s2.append(0, 30)
    s2.append(0, 40)
    var s3 = Table.empty()
    _ = s3.add_column("x", INT)
    s3.append(0, 25)
    s3.append(0, 50)
    var s4 = Table.empty()
    _ = s4.add_column("x", INT)
    s4.append(0, 5)
    s4.append(0, 1)

    var dst = Table.empty()
    _ = dst.add_column("x", INT)
    dst.cols[0].append_range_nonnull(s1.cols[0], 1, 4)
    if dst.cols[0].ordered_state() != 1 or dst.get(0, 0) != 10 or dst.get(0, 2) != 30:
        fail("append_range_nonnull on sorted slice [1, 4) should preserve ordered_state == 1 and exact values")
    dst.cols[0].append_range_nonnull(s2.cols[0], 0, 2)
    if dst.cols[0].ordered_state() != 1:
        fail("append_range_nonnull on non-decreasing src2 should preserve ordered_state == 1")
    dst.cols[0].append_range_nonnull(s3.cols[0], 0, 2)
    if dst.cols[0].ordered_state() != -1:
        fail("append_range_nonnull with boundary dip (25 < 40) must set ordered_state == -1")

    var dst2 = Table.empty()
    _ = dst2.add_column("x", INT)
    dst2.cols[0].append_range_nonnull(s4.cols[0], 0, 2)
    if dst2.cols[0].ordered_state() != -1:
        fail("append_range_nonnull from unsorted src4 must set ordered_state == -1")

    # 3. column_ndv 65,536-sample tier (n = 20M):
    #    - fk: 5M distinct (4 rows/key) -> within [2.5M, 10M]
    #    - pk: 20M unique -> exact 20M
    #    - near_u: 19M distinct (1M duplicated pairs) -> must detect collisions and return < 20M
    #      (fails with old 8192 sample which sees 0 collisions, and fails without the pairs > 0 -> <= n - 1 clamp)
    comptime N20 = 20_000_000
    var t20 = Table.empty()
    _ = t20.add_column("fk", INT)
    _ = t20.add_column("pk", INT)
    _ = t20.add_column("near_u", INT)
    var fk_buf = List[Int32](unsafe_uninit_length=N20)
    var pk_buf = List[Int32](unsafe_uninit_length=N20)
    var nu_buf = List[Int32](unsafe_uninit_length=N20)
    for i in range(N20):
        fk_buf[i] = Int32(i >> 2)
        pk_buf[i] = Int32(i)
        nu_buf[i] = Int32(i - 1) if (i % 20 == 1) else Int32(i)
    t20.cols[0].storage_dt = COL_DT_I32
    t20.cols[0].values_i32 = fk_buf^
    t20.cols[1].storage_dt = COL_DT_I32
    t20.cols[1].values_i32 = pk_buf^
    t20.cols[2].storage_dt = COL_DT_I32
    t20.cols[2].values_i32 = nu_buf^
    var s20 = t20^.share()
    var ndv_fk = column_ndv(s20, 0)
    var ndv_pk = column_ndv(s20, 1)
    var ndv_nu = column_ndv(s20, 2)
    if ndv_fk < 2_500_000 or ndv_fk > 10_000_000:
        fail("column_ndv(20M rows, 5M distinct) out of range: got " + String(ndv_fk))
    if ndv_pk != N20:
        fail("column_ndv(20M unique) must equal 20,000,000, got " + String(ndv_pk))
    if ndv_nu >= N20:
        fail("column_ndv(20M rows, 19M distinct) must not report unique, got " + String(ndv_nu))

    # 4. column_ndv 131,072-sample tier (n = 150M, slots = 1 << 18, UInt8 -> 143 MB): exercises full 18-bit hash table.
    comptime N150 = 150_000_000
    var t150 = Table.empty()
    _ = t150.add_column("tag", INT)
    var tag_buf = List[UInt8](unsafe_uninit_length=N150)
    for i in range(N150):
        tag_buf[i] = UInt8(i % 200)
    t150.cols[0].storage_dt = COL_DT_U8
    t150.cols[0].values_u8 = tag_buf^
    var s150 = t150^.share()
    var ndv_tag = column_ndv(s150, 0)
    if ndv_tag < 180 or ndv_tag > 220:
        fail("column_ndv(150M rows, 200 distinct) out of range: got " + String(ndv_tag))

    print("PASS test_w64_scale_ndv_and_column_metadata (ndv_fk=" + String(ndv_fk) + ", ndv_pk=" + String(ndv_pk) + ", ndv_tag=" + String(ndv_tag) + ")")


def test_wave7_jit_codegen_and_parity() raises:
    """Wave 7A/7B: verify Metal MSL & NVIDIA PTX JIT support gates, codegen invariants, and live GPU vs CPU differential parity."""
    # 1. Support gate checks (both Metal and CUDA JIT)
    var p_ok: List[Int32] = [56, 0, 0, 0, 23,   56, 1, 1, 1, 20,   30, 2, 0, 1, 0]
    var b_ok: List[Int32] = [3, 3, 2, 0, 0,   3, 4, 3, 0, 0,   17, 5, 3, 4, 0]
    var a_ok: List[Int32] = [53, 0, 5, 0, 0]
    var dts: List[Int32] = [0, 0, 0, 4]
    if not metal_jit_supported(p_ok, b_ok, a_ok, dts, 4, 1, 1, False) or not cuda_jit_supported(p_ok, b_ok, a_ok, dts, 4, 1, 1, False):
        fail("Wave 7: valid G=1 program rejected")
    if not metal_jit_supported(p_ok, b_ok, a_ok, dts, 4, 4, 8, True) or not cuda_jit_supported(p_ok, b_ok, a_ok, dts, 4, 4, 8, True):
        fail("Wave 7: valid G=4 A=8 keyed program rejected")
    if metal_jit_supported(p_ok, b_ok, a_ok, dts, 4, 4, 8, False) or cuda_jit_supported(p_ok, b_ok, a_ok, dts, 4, 4, 8, False):
        fail("Wave 7: G>1 non-keyed program must be rejected")
    if metal_jit_supported(p_ok, b_ok, a_ok, dts, 4, 4097, 1, True) or cuda_jit_supported(p_ok, b_ok, a_ok, dts, 4, 2049, 1, True):
        fail("Wave 7: group count above cap must be rejected")
    if not metal_jit_supported(p_ok, b_ok, a_ok, dts, 4, 50, 4, True) or not cuda_jit_supported(p_ok, b_ok, a_ok, dts, 4, 175, 1, True):
        fail("Wave 7: dense G<=2048 keyed program must be supported")
    if metal_jit_supported(p_ok, b_ok, a_ok, dts, 4, 50, 11, True) or cuda_jit_supported(p_ok, b_ok, a_ok, dts, 4, 2048, 2, True):
        fail("Wave 7: slot count above cap must be rejected")
    var dts_f: List[Int32] = [Int32(DT_F64)]
    if metal_jit_supported(p_ok, b_ok, a_ok, dts_f, 1, 1, 1, False) or cuda_jit_supported(p_ok, b_ok, a_ok, dts_f, 1, 1, 1, False):
        fail("Wave 7: DT_F64 column must be rejected")
    var b_bad: List[Int32] = [11, 0, 0, 0, 0]
    if metal_jit_supported(p_ok, b_bad, a_ok, dts, 4, 1, 1, False) or cuda_jit_supported(p_ok, b_bad, a_ok, dts, 4, 1, 1, False):
        fail("Wave 7: unsupported opcode must be rejected")

    # 2. Generated MSL & PTX: constants buffer (constant-independent kernel cache), conjunctive short-circuiting
    #    including reused registers + trailing OP_IMAX self-copy, unsigned wrap + mulhi / mul.hi.s64, static SSA accs
    var has_data: List[Bool] = [True, True, True, True]
    var msl = emit_msl_agg(p_ok, b_ok, a_ok, 2, 6, dts, has_data, 1, 1, False)
    var ptx = emit_ptx_agg(p_ok, b_ok, a_ok, 2, 6, dts, has_data, 1, 1, False)
    if msl.find("consts[0]").or_else(-1) < 0 or msl.find("if (r0 == 0) continue;").or_else(-1) < 0 or msl.find("if (r1 == 0) continue;").or_else(-1) < 0:
        fail("Wave 7A: expected consts buffer & conjunctive short-circuiting in MSL:\n" + msl)
    if msl.find("mulhi(_x, _y)").or_else(-1) < 0 or msl.find("(uint64_t)_x * (uint64_t)_y").or_else(-1) < 0:
        fail("Wave 7A: expected unsigned wrap + mulhi overflow check for OP_IMUL")
    if ptx.find(".target sm_80").or_else(-1) < 0 or ptx.find("mul.hi.s64").or_else(-1) < 0 or ptx.find("shfl.sync.down.b32").or_else(-1) < 0:
        fail("Wave 7B: expected sm_80 PTX with mul.hi.s64 and warp-shuffle reduction:\n" + ptx)

    # Reused-register + trailing OP_IMAX copy (Q6 shape) must short-circuit after each conjunct
    var p_reuse: List[Int32] = [
        56, 5, 0, 0, 23,   # r5 = c0 >= consts[0]
        56, 4, 0, 1, 21,   # r4 = c0 <= consts[1]
        30, 5, 5, 4, 0,    # r5 = r5 AND r4
        56, 4, 1, 2, 20,   # r4 = c1 < consts[2]
        30, 5, 5, 4, 0,    # r5 = r5 AND r4
        45, 1, 5, 5, 0,    # r1 = max(r5, r5) (copy)
    ]
    var msl_r = emit_msl_agg(p_reuse, List[Int32](), a_ok, 1, 6, dts, has_data, 1, 1, False)
    if msl_r.find("if (r5 == 0) continue;").or_else(-1) < 0 or msl_r.find("if (r4 == 0) continue;").or_else(-1) < 0:
        fail("Wave 7A: reused-register Q6 pred must short-circuit:\n" + msl_r)

    # 3. Predicates with overflow-capable ops must NOT short-circuit
    var p_ovf: List[Int32] = [3, 0, 0, 0, 0,  3, 1, 1, 0, 0,  17, 2, 0, 1, 0,  30, 3, 0, 2, 0]
    var msl_ovf = emit_msl_agg(p_ovf, List[Int32](), a_ok, 3, 4, dts, has_data, 1, 1, False)
    if msl_ovf.find("if (r3 == 0) continue;").or_else(-1) < 0 or msl_ovf.find("if (r0 == 0) continue;").or_else(-1) >= 0:
        fail("Wave 7A: overflow-capable pred must not short-circuit:\n" + msl_ovf)

    # 4. OP_ISNULL byte cast, OP_TAB unsigned subtract, OP_IDIV shift & floor
    var dts_null: List[Int32] = [Int32(7 | (1 << 8)), Int32(4)]
    var has_null: List[Bool] = [False, True]
    var b_ops: List[Int32] = [
        41, 0, 0, 0, 0,     # OP_ISNULL col 0 -> slot 1
        2, 1, 2, 0, 0,      # OP_LOAD_CONST consts[2]
        42, 2, 1, 0, 32,    # OP_IDIV shift 32
        43, 3, 1, 0, 32,    # OP_IMOD shift 32
    ]
    var a_mm: List[Int32] = [54, 0, 2, 0, 0,  55, 1, 3, 0, 0]
    var msl_ops = emit_msl_agg(List[Int32](), b_ops, a_mm, -1, 4, dts_null, has_null, 2, 2, True)
    if msl_ops.find("(device const uint8_t *)c1").or_else(-1) < 0 or msl_ops.find("consts[2]").or_else(-1) < 0:
        fail("Wave 7A: OP_ISNULL byte cast or consts[2] load missing")
    if msl_ops.find(">> 32;").or_else(-1) < 0 or msl_ops.find("else if (_g == 1LL)").or_else(-1) < 0:
        fail("Wave 7A: expected shift div and unrolled G=2 branch")
    var msl_dense = emit_msl_agg(p_ok, b_ok, a_ok, 2, 6, dts, has_data, 50, 1, True)
    if msl_dense.find("threadgroup int32_t tg_g[256];").or_else(-1) < 0 or msl_dense.find("((uint)_gg & 31u) == tid").or_else(-1) < 0:
        fail("Wave 7A: expected atomic-free dense G=50 Metal path:\n" + msl_dense)

    # 5. Live GPU vs CPU differential parity on tricky edge cases (runs on RTX 3090 PTX JIT or Apple Metal JIT)
    if not gpu_available():
        print("PASS test_wave7_jit_codegen_and_parity (codegen only; no GPU)")
        return

    var t = Table.empty()
    var cg = t.add_column("g", INT)
    var ca = t.add_column("a", INT)
    var cb = t.add_column("b", INT)
    var cn = t.add_column("n", INT)
    var vals_a: List[Int64] = [
        Int64(0), Int64(1), Int64(-1), Int64(7), Int64(-7),
        Int64(2147483647), Int64(-2147483648), Int64(3037000499), Int64(-3037000499),
        Int64(1_000_000_000_000_000), Int64(-1_000_000_000_000_000),
    ]
    var vals_b: List[Int64] = [
        Int64(3), Int64(-3), Int64(2), Int64(-2), Int64(1),
        Int64(2), Int64(-1), Int64(3037000499), Int64(1000000),
        Int64(5), Int64(-5),
    ]
    for i in range(600):
        var k = i % len(vals_a)
        t.append(cg, Int64(i % 4))
        t.append(ca, vals_a[k])
        t.append(cb, vals_b[k])
        if i % 5 == 0:
            t.append_null(cn)
        else:
            t.append(cn, Int64((i % 19) - 9))
    var st = t^.share()
    var cat = Catalog()
    cat.add_table("edge", st)
    var dt = DeviceTable(st)

    var queries: List[String] = [
        "SELECT g, sum(a), min(a), max(a), count(n), count(*) FROM edge GROUP BY g ORDER BY g",
        "SELECT g, sum(a // 3), sum(a % 3), sum(a // -3), sum(a % -3), count(*) FROM edge WHERE a > -2147483648 GROUP BY g ORDER BY g",
        "SELECT sum(a * b), count(*) FROM edge WHERE a <= 3037000499 AND a >= -3037000499 AND b <= 3037000499",
        "SELECT g, sum(CASE WHEN n IS NULL THEN 100 ELSE n * 3 END), min(n), max(n) FROM edge GROUP BY g ORDER BY g",
        "SELECT count(*), sum(a) FROM edge WHERE g IN (0, 2) AND (n IS NULL OR n > 0)",
        # Cache-reuse test: same query shape, different filter literal!
        "SELECT count(*), sum(a) FROM edge WHERE g IN (1, 3) AND (n IS NULL OR n > 2)",
    ]
    for qi in range(len(queries)):
        var oc = PlannerOptions()
        oc.device = CPU
        var rc = sql(cat, queries[qi], oc)
        var og = PlannerOptions()
        og.device = GPU
        og.device_table = dt
        var rg = sql(cat, queries[qi], og)
        if rg.device != GPU or rows_of(rg.table) != rows_of(rc.table):
            fail("Wave 7 differential mismatch on `" + queries[qi] + "`\nGPU:\n" + rows_of(rg.table) + "\nCPU:\n" + rows_of(rc.table))

    # 128-bit overflow retry parity (sum of huge values > INT64_MAX triggers F-192 retry)
    var tov = Table.empty()
    var c_big = tov.add_column("big", INT)
    var c_grp = tov.add_column("grp", INT)
    for i in range(20):
        tov.append(c_big, Int64(1_000_000_000_000_000_000))
        tov.append(c_grp, Int64(i % 2))
    var stov = tov^.share()
    var cat_ov = Catalog()
    cat_ov.add_table("ov", stov)
    var dt_ov = DeviceTable(stov)
    var q_ov = "SELECT grp, sum(big) FROM ov GROUP BY grp ORDER BY grp"
    var o1 = PlannerOptions()
    o1.device = CPU
    var r_ov_c = sql(cat_ov, q_ov, o1)
    var o2 = PlannerOptions()
    o2.device = GPU
    o2.device_table = dt_ov
    var r_ov_g = sql(cat_ov, q_ov, o2)
    if rows_of(r_ov_g.table) != rows_of(r_ov_c.table):
        fail("Wave 7 128-bit overflow retry mismatch:\nGPU:\n" + rows_of(r_ov_g.table) + "\nCPU:\n" + rows_of(r_ov_c.table))

    # Exact multiply overflow detection (3037000500 * 3037000500 > INT64_MAX must raise overflow on GPU just like CPU)
    var tmul = Table.empty()
    var cm = tmul.add_column("m", INT)
    tmul.append(cm, Int64(3037000500))
    var stmul = tmul^.share()
    var cat_m = Catalog()
    cat_m.add_table("tm", stmul)
    var dt_m = DeviceTable(stmul)
    var om = PlannerOptions()
    om.device = GPU
    om.device_table = dt_m
    var mul_raised = False
    try:
        _ = sql(cat_m, "SELECT sum(m * m) FROM tm", om)
    except:
        mul_raised = True
    if not mul_raised:
        fail("Wave 7: expected mulhi/mul.hi.s64 overflow error on 3037000500 * 3037000500")

    # Should-fix #2 regression: single lane (row 31 of 32) holding 2^62 must NOT trigger spurious
    # warp-shuffle overflow (`x + x` in out-of-range lane 31) or false 128-bit retry!
    var tw = Table.empty()
    var cw = tw.add_column("v", INT)
    for i in range(32):
        tw.append(cw, Int64(1) << 62 if i == 31 else Int64(0))
    var stw = tw^.share()
    var cat_w = Catalog()
    cat_w.add_table("tw", stw)
    var dt_w = DeviceTable(stw)
    var ow_c = PlannerOptions()
    ow_c.device = CPU
    var rw_c = sql(cat_w, "SELECT sum(v), count(*) FROM tw", ow_c)
    var ow_g = PlannerOptions()
    ow_g.device = GPU
    ow_g.device_table = dt_w
    var rw_g = sql(cat_w, "SELECT sum(v), count(*) FROM tw", ow_g)
    if rw_g.device != GPU or rows_of(rw_g.table) != rows_of(rw_c.table):
        fail("Wave 7: lane-31 2^62 sum mismatch")
    for n_str in rw_g.notes:
        if n_str.find("ran again with 128-bit totals").or_else(-1) >= 0:
            fail("Wave 7: spurious warp-shuffle overflow triggered 128-bit retry on 2^62 sum")

    # Must-fix M1 regression: 300,000-row attached DeviceTable running row-returning SELECT ... WHERE
    # (>= 262,144 rows triggers rows.mojo try_gpu_filter_bitmask) and a fused join; on Apple Silicon
    # pinned zero-copy DeviceTable, non-Metal GPU consumers must decline cleanly via has_device_buffers().
    comptime N_BIG = 300_000
    var tb = Table.empty()
    var cb_k = tb.add_column("k", INT)
    var cb_v = tb.add_column("v", INT)
    for i in range(N_BIG):
        tb.append(cb_k, Int64(i % 100))
        tb.append(cb_v, Int64(i % 1000))
    var stb = tb^.share()
    var td = Table.empty()
    var cd_k = td.add_column("dk", INT)
    var cd_t = td.add_column("tag", INT)
    for i in range(100):
        td.append(cd_k, Int64(i))
        td.append(cd_t, Int64(i % 4))
    var std = td^.share()
    var cat_b = Catalog()
    cat_b.add_table("big", stb)
    cat_b.add_table("dim", std)
    var dt_b = DeviceTable(stb)
    var ob_c = PlannerOptions()
    ob_c.device = CPU
    var ob_a = PlannerOptions()
    ob_a.device = AUTO
    ob_a.device_table = dt_b
    var q_rows = "SELECT k, v FROM big WHERE v > 995 ORDER BY k, v LIMIT 10"
    var q_join = "SELECT dim.tag, sum(big.v), count(*) FROM big JOIN dim ON big.k = dim.dk WHERE big.v > 500 GROUP BY dim.tag ORDER BY dim.tag"
    if rows_of(sql(cat_b, q_rows, ob_a).table) != rows_of(sql(cat_b, q_rows, ob_c).table):
        fail("Wave 7 M1 regression: 300k SELECT ... WHERE mismatch with attached DeviceTable")
    if rows_of(sql(cat_b, q_join, ob_a).table) != rows_of(sql(cat_b, q_join, ob_c).table):
        fail("Wave 7 M1 regression: 300k fused join mismatch with attached DeviceTable")

    print("PASS test_wave7_jit_codegen_and_parity")


def test_wave7c_jit_joins_and_hashed() raises:
    """Wave 7C: verify CUDA PTX 7.0 & Metal 3.2 JIT codegen and live GPU parity for fused joins,
    dense shared-memory group-by (G=175 + CSR multi-match), OP_I2F+OP_IN_SET (LIKE / IN),
    LEFT/SEMI/ANTI NULL semantics, and hashed group-by (plain + joined)."""
    # 1. Codegen checks (host-only, runs on both Linux and macOS)
    var pred = List[Int32]()
    pred.append(Int32(3)); pred.append(Int32(0)); pred.append(Int32(0)); pred.append(Int32(0)); pred.append(Int32(0))   # OP_LOADI r0 = c0
    pred.append(Int32(19)); pred.append(Int32(1)); pred.append(Int32(0)); pred.append(Int32(0)); pred.append(Int32(0))  # OP_I2F r1 = r0 (c=0)
    pred.append(Int32(37)); pred.append(Int32(1)); pred.append(Int32(1)); pred.append(Int32(0)); pred.append(Int32(0))  # OP_IN_SET r1 = in_set(r1, 0)
    var body = List[Int32]()
    body.append(Int32(3)); body.append(Int32(0)); body.append(Int32(1)); body.append(Int32(0)); body.append(Int32(0))   # OP_LOADI r0 = c1
    body.append(Int32(3)); body.append(Int32(2)); body.append(Int32(2)); body.append(Int32(0)); body.append(Int32(0))   # OP_LOADI r2 = c2
    var aggs = List[Int32]()
    aggs.append(Int32(53)); aggs.append(Int32(0)); aggs.append(Int32(2)); aggs.append(Int32(0)); aggs.append(Int32(0))  # OP_AGG_ISUM slot0 = r2
    var dts = List[Int32]()
    dts.append(Int32(4)); dts.append(Int32(0)); dts.append(Int32(1))
    var has_data = List[Bool]()
    has_data.append(True); has_data.append(True); has_data.append(True)
    var caddrs = List[UInt64]()
    caddrs.append(UInt64(1)); caddrs.append(UInt64(1)); caddrs.append(UInt64(1))
    var cstage = List[Int32]()
    cstage.append(Int32(-1)); cstage.append(Int32(0)); cstage.append(Int32(0))
    var stages = List[Int64](length=22, fill=0)
    stages[0] = 1   # JMODE_DIRECT
    stages[1] = 0   # JFM_INNER
    stages[2] = 1   # unique

    if not cuda_jit_join_supported(pred, body, aggs, dts, caddrs, 1, stages, 175, 1, True):
        fail("Wave 7C: cuda_jit_join_supported rejected valid OP_I2F+OP_IN_SET G=175 fused join")
    if not metal_jit_join_supported(pred, body, aggs, dts, caddrs, 1, stages, 175, 1, True):
        fail("Wave 7C: metal_jit_join_supported rejected valid OP_I2F+OP_IN_SET G=175 fused join")
    if not cuda_jit_hashed_supported(pred, body, aggs, dts, caddrs, 1, stages, 2, 1):
        fail("Wave 7C: cuda_jit_hashed_supported rejected valid hashed join")
    if not metal_jit_hashed_supported(pred, body, aggs, dts, caddrs, 1, stages, 2, 1):
        fail("Wave 7C: metal_jit_hashed_supported rejected valid hashed join")

    # Scaled OP_I2F (c != 0) must be rejected by both JIT backends
    var bad_pred = pred.copy()
    bad_pred[9] = Int32(3)
    if cuda_jit_join_supported(bad_pred, body, aggs, dts, caddrs, 1, stages, 4, 1, True):
        fail("Wave 7C: cuda_jit_join_supported accepted scaled OP_I2F (c!=0)")
    if metal_jit_join_supported(bad_pred, body, aggs, dts, caddrs, 1, stages, 4, 1, True):
        fail("Wave 7C: metal_jit_join_supported accepted scaled OP_I2F (c!=0)")

    # Three-valued-logic OP_EQ/OP_NE against LOAD_CONST (float-bit 1.0/0.5) must be rejected by both JIT backends
    var tvl_pred = List[Int32]()
    tvl_pred.append(Int32(3)); tvl_pred.append(Int32(0)); tvl_pred.append(Int32(0)); tvl_pred.append(Int32(0)); tvl_pred.append(Int32(0))   # OP_LOADI r0 = c0
    tvl_pred.append(Int32(2)); tvl_pred.append(Int32(1)); tvl_pred.append(Int32(0)); tvl_pred.append(Int32(0)); tvl_pred.append(Int32(0))   # OP_LOAD_CONST r1 = const[0] (e.g. 1.0)
    tvl_pred.append(Int32(24)); tvl_pred.append(Int32(2)); tvl_pred.append(Int32(0)); tvl_pred.append(Int32(1)); tvl_pred.append(Int32(0))  # OP_EQ r2 = (r0 == r1)
    if cuda_jit_supported(tvl_pred, body, aggs, dts, len(caddrs), 4, 1, True):
        fail("Wave 7C: cuda_jit_supported accepted OP_EQ against LOAD_CONST (3VL soundness bug)")
    if metal_jit_supported(tvl_pred, body, aggs, dts, len(caddrs), 4, 1, True):
        fail("Wave 7C: metal_jit_supported accepted OP_EQ against LOAD_CONST (3VL soundness bug)")
    if cuda_jit_join_supported(tvl_pred, body, aggs, dts, caddrs, 1, stages, 4, 1, True):
        fail("Wave 7C: cuda_jit_join_supported accepted OP_EQ against LOAD_CONST")
    if metal_jit_join_supported(tvl_pred, body, aggs, dts, caddrs, 1, stages, 4, 1, True):
        fail("Wave 7C: metal_jit_join_supported accepted OP_EQ against LOAD_CONST")
    if cuda_jit_hashed_supported(tvl_pred, body, aggs, dts, caddrs, 1, stages, 2, 1):
        fail("Wave 7C: cuda_jit_hashed_supported accepted OP_EQ against LOAD_CONST")
    if metal_jit_hashed_supported(tvl_pred, body, aggs, dts, caddrs, 1, stages, 2, 1):
        fail("Wave 7C: metal_jit_hashed_supported accepted OP_EQ against LOAD_CONST")

    # Truncated stages_host and out-of-bounds set_meta must be rejected
    var short_stages = List[Int64](length=10, fill=0)
    if cuda_jit_join_supported(pred, body, aggs, dts, caddrs, 1, short_stages, 4, 1, True):
        fail("Wave 7C: cuda_jit_join_supported accepted truncated stages_host")
    if metal_jit_join_supported(pred, body, aggs, dts, caddrs, 1, short_stages, 4, 1, True):
        fail("Wave 7C: metal_jit_join_supported accepted truncated stages_host")
    if cuda_jit_supported(pred, body, aggs, dts, len(caddrs), 4, 1, True, set_meta_len=2):
        fail("Wave 7C: cuda_jit_supported accepted out-of-bounds OP_IN_SET set_meta")

    var ptx_j = emit_ptx_join_agg(pred, body, aggs, 1, 0, 0, -1, -1, 3, dts, has_data, cstage, 1, stages, 175, 1, True)
    if ptx_j.find(".entry omx_jagg").or_else(-1) < 0 or ptx_j.find("atom.shared.add.u64").or_else(-1) < 0 or ptx_j.find("L_INS_E_").or_else(-1) < 0:
        fail("Wave 7C: emit_ptx_join_agg missing expected dense shared-mem or OP_IN_SET PTX")
    var ptx_h = emit_ptx_hashed(pred, body, aggs, 1, 0, 0, -1, -1, 3, dts, has_data, cstage, 1, stages, 2, 1)
    if ptx_h.find(".entry omx_hagg").or_else(-1) < 0 or ptx_h.find("atom.acquire.gpu.global.max.s32").or_else(-1) < 0:
        fail("Wave 7C: emit_ptx_hashed missing expected coherent hash-table PTX")
    var msl_j = emit_msl_join_agg(pred, body, aggs, 1, 0, 0, -1, -1, 3, dts, has_data, cstage, 1, stages, 175, 1, True)
    if msl_j.find("kernel void omx_jagg").or_else(-1) < 0 or msl_j.find("set_bytes[").or_else(-1) < 0:
        fail("Wave 7C: emit_msl_join_agg missing expected entry or OP_IN_SET MSL")
    var msl_h = emit_msl_hashed(pred, body, aggs, 1, 0, 0, -1, -1, 3, dts, has_data, cstage, 1, stages, 2, 1)
    if msl_h.find("kernel void omx_hagg").or_else(-1) < 0 or msl_h.find("memory_order_seq_cst, thread_scope_device").or_else(-1) < 0:
        fail("Wave 7C: emit_msl_hashed missing expected Metal 3.2 seq_cst device fence")

    if not gpu_available():
        print("PASS test_wave7c_jit_joins_and_hashed (codegen only, no GPU)")
        return

    # 2. Live GPU vs CPU parity on all Wave 7C execution shapes
    comptime N = 20_000
    var f = Table.empty()
    var cf_fk = f.add_column("fk", INT)
    var cf_fk2 = f.add_column("fk2", INT)
    var cf_grp = f.add_column("grp", INT)
    var cf_hk = f.add_column("hk", INT)
    var cf_val = f.add_column("val", INT)
    var cf_mode = f.add_column("mode", TEXT)
    for i in range(N):
        if i % 13 == 0:
            f.append_null(cf_fk)
        else:
            f.append(cf_fk, Int64(i % 250))
        f.append(cf_fk2, Int64(i % 100))
        f.append(cf_grp, Int64(i % 175))
        f.append(cf_hk, Int64(i % 3500))
        f.append(cf_val, Int64((i % 200) - 90))
        var ms = "AIR" if i % 4 == 0 else ("MAIL" if i % 4 == 1 else ("SHIP" if i % 4 == 2 else "RAIL"))
        f.append_text(cf_mode, ms)
    var sf = f^.share()

    # Non-unique dimension table (CSR multi-match: keys 0..199 have 2 rows each, keys 200..249 absent)
    var d = Table.empty()
    var cd_k = d.add_column("dk", INT)
    var cd_w = d.add_column("w", INT)
    var cd_ty = d.add_column("ptype", TEXT)
    for k in range(200):
        for dup in range(2):
            d.append(cd_k, Int64(k))
            d.append(cd_w, Int64((k % 11) + dup - 4))
            var pt = "PROMO BRUSHED" if (k + dup) % 3 == 0 else ("STANDARD TIN" if (k + dup) % 3 == 1 else "PROMO STEEL")
            d.append_text(cd_ty, pt)
    var sd = d^.share()

    var d2 = Table.empty()
    var cd2_k = d2.add_column("k2", INT)
    var cd2_b = d2.add_column("bonus", INT)
    for k in range(60):
        d2.append(cd2_k, Int64(k))
        d2.append(cd2_b, Int64(k * 3 - 50))
    var sd2 = d2^.share()

    var cat = Catalog()
    cat.add_table("f", sf)
    cat.add_table("d", sd)
    cat.add_table("d2", sd2)

    var ctx = DeviceContext()
    var dtf = DeviceTable(sf, ctx)
    var dtd = DeviceTable(sd, ctx)
    var dtd2 = DeviceTable(sd2, ctx)
    var og = PlannerOptions()
    og.device = GPU
    og.device_table = dtf
    og.device_tables = [dtf, dtd, dtd2]

    # (a) Q14/Q19 pattern: LIKE 'PROMO%' + IN (...) + CASE on fused join (OP_I2F + OP_IN_SET)
    expect_same(cat,
        "SELECT sum(CASE WHEN d.ptype LIKE 'PROMO%' THEN f.val * d.w ELSE 0 END), sum(f.val), count(*) "
        "FROM f JOIN d ON f.fk = d.dk WHERE f.mode IN ('AIR', 'MAIL', 'SHIP')",
        og, "W7C OP_I2F+OP_IN_SET LIKE+IN fused join")

    # (b) Q9 pattern: Dense G=175 shared-memory/TG atomic fused join with CSR multi-match
    expect_same(cat,
        "SELECT f.grp, sum(f.val + d.w), count(*) FROM f JOIN d ON f.fk = d.dk GROUP BY f.grp ORDER BY f.grp",
        og, "W7C dense G=175 CSR fused join")

    # (c) LEFT join NULL handling (including NULL probe keys + unmatched keys)
    expect_same(cat,
        "SELECT f.mode, sum(CASE WHEN d2.bonus IS NULL THEN 1 ELSE 0 END), sum(CASE WHEN d2.bonus IS NULL THEN 0 ELSE d2.bonus END), count(*) "
        "FROM f LEFT JOIN d2 ON f.fk2 = d2.k2 GROUP BY f.mode ORDER BY f.mode",
        og, "W7C LEFT join NULL semantics")

    # (d) Hashed group-by (plain scan, high cardinality 3500 groups, SUM/MIN/MAX/COUNT)
    expect_same(cat,
        "SELECT hk, sum(val), min(val), max(val), count(*) FROM f WHERE mode IN ('AIR', 'RAIL') GROUP BY hk ORDER BY hk LIMIT 50",
        og, "W7C hashed group-by plain")

    # (e) Hashed group-by on multi-stage fused join (Q3/Q10/Q18 pattern)
    expect_same(cat,
        "SELECT f.hk, f.mode, sum(f.val * d.w + d2.bonus), min(d.w), max(d2.bonus), count(*) "
        "FROM f JOIN d ON f.fk = d.dk JOIN d2 ON f.fk2 = d2.k2 "
        "WHERE d.ptype LIKE 'PROMO%' GROUP BY f.hk, f.mode ORDER BY f.hk, f.mode LIMIT 50",
        og, "W7C hashed group-by 2-stage CSR fused join")

    # (f) Must-fix #1 regression: three-valued-logic nullable comparison under OR and NOT
    expect_same(cat,
        "SELECT mode, count(*), sum(val) FROM f WHERE fk > 100 OR val > 50 GROUP BY mode ORDER BY mode",
        og, "W7C 3VL nullable OR plain scan")
    expect_same(cat,
        "SELECT mode, count(*), sum(val) FROM f WHERE NOT (fk = 5) GROUP BY mode ORDER BY mode",
        og, "W7C 3VL nullable NOT plain scan")
    expect_same(cat,
        "SELECT f.mode, count(*), sum(f.val + d2.bonus) FROM f JOIN d2 ON f.fk2 = d2.k2 "
        "WHERE f.fk > 120 OR d2.bonus > 30 GROUP BY f.mode ORDER BY f.mode",
        og, "W7C 3VL nullable OR fused join")

    # (g) SEMI (IN / EXISTS), ANTI (NOT EXISTS), and ANTI_NA (NOT IN with NULLs)
    expect_same(cat,
        "SELECT mode, count(*), sum(val) FROM f WHERE fk2 IN (SELECT k2 FROM d2) GROUP BY mode ORDER BY mode",
        og, "W7C SEMI join (IN)")
    expect_same(cat,
        "SELECT mode, count(*), sum(val) FROM f WHERE NOT EXISTS (SELECT 1 FROM d2 WHERE d2.k2 = f.fk2) GROUP BY mode ORDER BY mode",
        og, "W7C ANTI join (NOT EXISTS)")
    expect_same(cat,
        "SELECT mode, count(*), sum(val) FROM f WHERE fk NOT IN (SELECT k2 FROM d2) GROUP BY mode ORDER BY mode",
        og, "W7C ANTI_NA join (NOT IN with NULLs)")

    # (h) Hashed group-by 96-bit carry (> 2^33) + overflow retry (> INT64_MAX) + high-cardinality full-retry + all-NULL MIN/MAX
    var th = Table.empty()
    var ch_k = th.add_column("hk", INT)
    var ch_big = th.add_column("big", INT)
    var ch_ov = th.add_column("ov", INT)
    var ch_nul = th.add_column("nul", INT)
    for i in range(40_000):
        th.append(ch_k, Int64(i % 12_000))
        th.append(ch_big, Int64(5_000_000_000) * (Int64(1) if i % 3 != 0 else Int64(-1)))
        th.append(ch_ov, Int64(4_000_000_000_000_000_000) if i % 12_000 == 0 else Int64(1))
        if i % 12_000 == 1:
            th.append_null(ch_nul)
        else:
            th.append(ch_nul, Int64((i % 97) - 48))
    var sth = th^.share()
    var cat_h = Catalog()
    cat_h.add_table("th", sth)
    var dth = DeviceTable(sth, ctx)
    var ogh = PlannerOptions()
    ogh.device = GPU
    ogh.device_table = dth
    ogh.device_tables = [dth]
    expect_same(cat_h,
        "SELECT hk, sum(big), min(nul), max(nul), count(*) FROM th GROUP BY hk ORDER BY hk LIMIT 50",
        ogh, "W7C hashed 96-bit carry + all-NULL MIN/MAX + high cardinality")
    expect_same(cat_h,
        "SELECT hk, sum(ov), count(*) FROM th GROUP BY hk ORDER BY hk LIMIT 10",
        ogh, "W7C hashed Int64 overflow 128-bit retry")

    print("PASS test_wave7c_jit_joins_and_hashed")


def main() raises:
    test_compact_device_table_and_joins()
    test_wide_128bit_mode0_positive_and_negative()
    test_auto_compaction_at_1m_rows()
    test_ndv_cache_and_invalidation()
    test_mode_bits_gpu_hashed_high_group_cardinality()
    test_w60_row_id_overflow_guards()
    test_w61_column_view()
    test_w62_streaming_scan_device_table()
    test_w63_compact_host_columns()
    test_w64_scale_ndv_and_column_metadata()
    test_wave7_jit_codegen_and_parity()
    test_wave7c_jit_joins_and_hashed()
