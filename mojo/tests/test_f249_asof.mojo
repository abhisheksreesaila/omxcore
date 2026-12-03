"""F-249 Mojo engine tests: TIMESTAMP[ns] + Parquet sorting_columns metadata, Query.asof_join (CPU & GPU, zero hash tables,
require_sorted / sort_budget diagnostics), and asof_windows episode-clamped horizon gather."""
from std.os import remove
from omxcore import Query, col, sum, count, CPU, GPU
from omxcore.table import Table, SharedTable, INT, FLOAT, TEXT, BOOL, VECTOR, TIMESTAMP, TS_UTC
from omxcore.frame import Frame
from omxcore.parquet import write_parquet, read_parquet, scan_parquet, ParquetWriter, ZSTD
from omxcore.gpu import gpu_available
from omxcore.asof import (AsofSpec, ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST,
                          asof_match, asof_join, asof_windows)


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def test_timestamp_parquet_ordered() raises:
    var t = Table()
    var cep = t.add_column("ep", INT)
    var cts = t.add_column("ts", TIMESTAMP, scale=TS_UTC)
    var cnaive = t.add_column("ts_local", TIMESTAMP, scale=0)
    var cunsorted = t.add_column("jitter", INT)
    var base = Int64(1_700_000_000_000_000_000)
    for i in range(16):
        t.append(cep, Int64(i // 8))
        t.append(cts, base + Int64(i) * 10_000_000)
        t.append(cnaive, Int64(i) * 5_000_000)
        t.append(cunsorted, Int64(10 - (i % 5)))
    var st = t^.share()
    expect(st._table[].ordered_state(cts) == 1, "ts marked ordered (1) on monotonic append")
    expect(st._table[].ordered_state(cep) == 1, "ep marked ordered (1) on non-decreasing append")
    expect(st._table[].ordered_state(cunsorted) == -1, "jitter marked unsorted (-1)")

    var path = String("/tmp/omx_test_f249_ts.parquet")
    write_parquet(path, st)
    var sc = scan_parquet(path)
    expect(sc.column_ordered(cts), "ParquetScan preserves auto-detected sorting_columns for ts")
    expect(len(sc.group_sorting_columns(0)) == 1 and sc.group_sorting_columns(0)[0] == cts, "group_sorting_columns(0) == [cts]")
    expect(not sc.column_ordered(cunsorted), "ParquetScan does not mark unsorted jitter ordered")

    var path2 = String("/tmp/omx_test_f249_ts_lex.parquet")
    var opt = List[Bool](length=4, fill=False)
    var pw = ParquetWriter(path2, st._table[], opt, ZSTD)
    pw.set_sorting_columns([cep, cts])
    pw.write_group(st._table[])
    pw.finish("")
    var sc2 = scan_parquet(path2)
    expect(sc2.column_ordered(cep), "ParquetScan preserves primary sorting_column cep")
    var gsc2 = sc2.group_sorting_columns(0)
    expect(len(gsc2) == 2 and gsc2[0] == cep and gsc2[1] == cts, "group_sorting_columns(0) == [cep, cts]")
    try:
        remove(path2)
    except:
        pass

    var rp = read_parquet(path)
    var rt = rp.take_table().share()
    expect(rt.kind(cts) == TIMESTAMP and rt.scale(cts) == TS_UTC, "UTC TIMESTAMP round-trips kind & scale")
    expect(rt.kind(cnaive) == TIMESTAMP and rt.scale(cnaive) == 0, "naive TIMESTAMP round-trips kind & scale")
    expect(rt._table[].ordered_state(cts) == 1, "read_parquet restores ordered_state == 1 from sorting_columns")
    for i in range(16):
        expect(rt._table[].get(cts, i) == base + Int64(i) * 10_000_000, "nanosecond value exact at row " + String(i))
    try:
        remove(path)
    except:
        pass


def test_builder_asof_cpu_gpu() raises:
    var l = Table()
    var lep = l.add_column("ep", INT)
    var lts = l.add_column("ts", TIMESTAMP, scale=TS_UTC)
    var lq = l.add_column("q_id", INT)
    # Episode 0: queries at 0, 15, 30, 95 ms; Episode 1: queries at 5, 25, 50 ms
    var l_eps: List[Int] = [0, 0, 0, 0, 1, 1, 1]
    var l_ms: List[Int] = [0, 15, 30, 95, 5, 25, 50]
    for i in range(len(l_eps)):
        l.append(lep, Int64(l_eps[i]))
        l.append(lts, Int64(l_ms[i]) * 1_000_000)
        l.append(lq, Int64(i))
    var left = l^.share()

    var r = Table()
    var rep = r.add_column("ep", INT)
    var rts = r.add_column("ts", TIMESTAMP, scale=TS_UTC)
    var rval = r.add_column("reading", INT)
    # Episode 0: samples at 10, 30, 50 ms -> values 100, 300, 500
    # Episode 1: samples at 10, 40 ms -> values 110, 140
    var r_eps: List[Int] = [0, 0, 0, 1, 1]
    var r_ms: List[Int] = [10, 30, 50, 10, 40]
    var r_vs: List[Int] = [100, 300, 500, 110, 140]
    for i in range(len(r_eps)):
        r.append(rep, Int64(r_eps[i]))
        r.append(rts, Int64(r_ms[i]) * 1_000_000)
        r.append(rval, Int64(r_vs[i]))
    var right = r^.share()

    var by_cols = List[String]()
    by_cols.append("ep")

    # 1. Backward left join with 30 ms tolerance (table materialization + aggregate pipeline)
    var q_bwd = Query(left).asof_join(
        right, "ts", by=by_cols, direction="backward", how="left", tolerance=30_000_000, require_sorted=True
    )
    var cpu_bwd = q_bwd.table(device=CPU)
    var rc = cpu_bwd.index("reading")
    expect(rc >= 0, "reading column present in joined table")
    # Expected readings for [0, 15, 30, 95] in ep 0 and [5, 25, 50] in ep 1:
    # 0ms -> NULL (before 10ms); 15ms -> 100; 30ms -> 300; 95ms -> NULL (95-50 = 45ms > 30ms tol)
    # 5ms -> NULL; 25ms -> 110; 50ms -> 140
    expect(cpu_bwd.rows() == 7, "backward left join row count")
    expect(cpu_bwd.is_null(rc, 0), "row 0 before first sample is NULL")
    expect(not cpu_bwd.is_null(rc, 1) and cpu_bwd.get(rc, 1) == 100, "row 1 matched 10ms -> 100")
    expect(not cpu_bwd.is_null(rc, 2) and cpu_bwd.get(rc, 2) == 300, "row 2 exact match 30ms -> 300")
    expect(cpu_bwd.is_null(rc, 3), "row 3 past 30ms tolerance is NULL")
    expect(cpu_bwd.is_null(rc, 4), "row 4 ep 1 before 10ms is NULL")
    expect(cpu_bwd.get(rc, 5) == 110 and cpu_bwd.get(rc, 6) == 140, "ep 1 matches 110, 140")

    var agg_cpu = (
        Query(left)
        .asof_join(right, "ts", by=by_cols, direction="backward", how="left", tolerance=30_000_000, require_sorted=True)
        .agg(sum(col("reading")), count(col("reading")), count())
        .compute(device=CPU)
    )
    expect(agg_cpu.values(0)[0] == 650 and agg_cpu.values(1)[0] == 4 and agg_cpu.values(2)[0] == 7, "CPU aggregate over ASOF JOIN")

    if gpu_available():
        var gpu_bwd = (
            Query(left)
            .asof_join(right, "ts", by=by_cols, direction="backward", how="left", tolerance=30_000_000, require_sorted=True)
            .table(device=GPU)
        )
        expect(gpu_bwd.rows() == 7, "GPU backward row count")
        for i in range(7):
            expect(gpu_bwd.is_null(rc, i) == cpu_bwd.is_null(rc, i), "GPU null parity at " + String(i))
            if not cpu_bwd.is_null(rc, i):
                expect(gpu_bwd.get(rc, i) == cpu_bwd.get(rc, i), "GPU value parity at " + String(i))

        var agg_gpu = (
            Query(left)
            .asof_join(right, "ts", by=by_cols, direction="backward", how="left", tolerance=30_000_000, require_sorted=True)
            .agg(sum(col("reading")), count(col("reading")), count())
            .compute(device=GPU)
        )
        expect(agg_gpu.values(0)[0] == 650 and agg_gpu.values(1)[0] == 4 and agg_gpu.values(2)[0] == 7, "GPU aggregate over ASOF JOIN")
        expect(len(agg_gpu.notes) >= 2 and "GPU, zero hash tables" in agg_gpu.notes[1], "GPU zero-hash-table note recorded")

    # 2. Strict backward (`>`): 30ms should match 10ms (100), not 30ms (300)!
    var cpu_strict = (
        Query(left)
        .asof_join(right, "ts", by=by_cols, direction="backward", how="left", strict=True)
        .table(device=CPU)
    )
    expect(cpu_strict.get(rc, 2) == 100, "strict backward at 30ms picks 10ms -> 100")

    # 3. Nearest inner join (with Frame wrapper on right!)
    var fr_right = Frame(right)
    var cpu_near = (
        Query(left)
        .asof_join(fr_right, "ts", by=by_cols, direction="nearest", how="inner", tolerance_f64=0.025)
        .table(device=CPU)
    )
    # 0ms->100 (diff 10ms), 15ms->100 (diff 5ms vs 15ms), 30ms->300 (diff 0), 95ms->dropped (diff 45ms > 25ms),
    # 5ms->110 (diff 5ms), 25ms->140 (tie 15ms vs 15ms -> higher timestamp 140, matching Polars join_asof!), 50ms->140 (diff 10ms)
    expect(cpu_near.rows() == 6, "nearest inner join drops out-of-tolerance row 3")
    var exp_near: List[Int64] = [100, 100, 300, 110, 140, 140]
    for i in range(6):
        expect(cpu_near.get(rc, i) == exp_near[i], "nearest value at " + String(i))
    if gpu_available():
        var gpu_near = (
            Query(left)
            .asof_join(right, "ts", by=by_cols, direction="nearest", how="inner", tolerance_f64=0.025)
            .table(device=GPU)
        )
        expect(gpu_near.rows() == 6, "GPU nearest row count")
        for i in range(6):
            expect(gpu_near.get(rc, i) == exp_near[i], "GPU nearest value at " + String(i))

    # 4. Unsorted right table diagnostics & sort-under-budget
    var ru = Table()
    var ruep = ru.add_column("ep", INT)
    var ruts = ru.add_column("ts", TIMESTAMP, scale=TS_UTC)
    var ruv = ru.add_column("reading", INT)
    var u_idx: List[Int] = [2, 0, 4, 1, 3]
    for k in range(len(u_idx)):
        var j = u_idx[k]
        ru.append(ruep, Int64(r_eps[j]))
        ru.append(ruts, Int64(r_ms[j]) * 1_000_000)
        ru.append(ruv, Int64(r_vs[j]))
    var right_unsorted = ru^.share()

    var raised_req = False
    try:
        _ = Query(left).asof_join(right_unsorted, "ts", by=by_cols, how="left", require_sorted=True).table(device=CPU)
    except e:
        raised_req = "ORDER BY" in String(e)
    expect(raised_req, "require_sorted=True raises with ORDER BY hint on unsorted right side")

    var raised_budget = False
    try:
        _ = Query(left).asof_join(right_unsorted, "ts", by=by_cols, how="left", sort_budget=8).table(device=CPU)
    except e:
        raised_budget = "ORDER BY" in String(e) and "sort budget" in String(e)
    expect(raised_budget, "sort_budget=8 raises with ORDER BY hint on unsorted right side")

    var sorted_auto = (
        Query(left)
        .asof_join(right_unsorted, "ts", by=by_cols, direction="backward", how="left", tolerance=30_000_000)
        .table(device=CPU)
    )
    for i in range(7):
        expect(sorted_auto.is_null(rc, i) == cpu_bwd.is_null(rc, i), "auto-sorted null parity at " + String(i))
        if not cpu_bwd.is_null(rc, i):
            expect(sorted_auto.get(rc, i) == cpu_bwd.get(rc, i), "auto-sorted value parity at " + String(i))


def test_asof_windows_mojo() raises:
    var src = Table()
    var cep = src.add_column("ep", INT)
    var cts = src.add_column("ts", TIMESTAMP, scale=TS_UTC)
    var cvec = src.add_vector_column("state", 2)
    for ep in range(2):
        for step in range(4):
            src.append(cep, Int64(ep))
            src.append(cts, Int64(step) * 100_000_000)   # 0.0, 0.1, 0.2, 0.3 s
            var v = List[Float32]()
            v.append(Float32(ep * 10 + step))
            v.append(Float32(step * 2))
            src.append_vector(cvec, v)
    var st = src^.share()
    var deltas: List[Float64] = [-0.2, -0.1, 0.0]
    var lb: List[Int] = [0]
    var rb: List[Int] = [0]
    var rc: List[Int] = [2]
    var w_cpu = asof_windows(st, st, deltas, 1, 1, lb.copy(), rb.copy(), rc.copy(), device=CPU)
    expect(w_cpu.rows() == 8 * 3, "windows 8 anchors x 3 deltas = 24 rows")
    var pad_c = w_cpu.index("is_pad")
    var vec_c = w_cpu.index("state")
    expect(w_cpu.kind(vec_c) == VECTOR and w_cpu.cols[vec_c].dim == 2, "VECTOR(2) preserved in windows")
    # Anchor 0 (ep=0, t=0.0s): [-0.2, -0.1, 0.0] -> first two clamped to 0.0s (is_pad=1,1,0), all state[0]=0.0
    expect(w_cpu.get(pad_c, 0) == 1 and w_cpu.get(pad_c, 1) == 1 and w_cpu.get(pad_c, 2) == 0, "anchor 0 clamping pad flags")
    if gpu_available():
        var w_gpu = asof_windows(st, st, deltas, 1, 1, lb^, rb^, rc^, device=GPU)
        expect(w_gpu.rows() == w_cpu.rows(), "GPU windows row count")
        for r in range(w_cpu.rows()):
            expect(w_gpu.get(pad_c, r) == w_cpu.get(pad_c, r), "GPU windows pad parity at " + String(r))
            expect(w_gpu.cols[vec_c].vecs[2 * r] == w_cpu.cols[vec_c].vecs[2 * r], "GPU windows vector parity")


def main() raises:
    test_timestamp_parquet_ordered()
    test_builder_asof_cpu_gpu()
    test_asof_windows_mojo()
    print("test_f249_asof.mojo: OK")
