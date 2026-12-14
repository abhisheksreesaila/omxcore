"""Regression tests for perf-beat-duckdb Waves 1-3 (cross-family review findings & optimization edge cases)."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
MX = ROOT / "build" / "mx"


def _run_mx(sql: str, tables: dict[str, Path], device: str = "cpu", extra: list[str] | None = None) -> tuple[int, dict, str]:
    assert MX.exists(), f"build/mx not found at {MX}; run scripts/build_mx.sh"
    cmd = [str(MX), "sql", "--max-rows", "0", "--stream", "never", "--device", device]
    if extra:
        cmd.extend(extra)
    cmd.append(sql)
    for name, path in tables.items():
        cmd.extend(["-t", f"{name}={path}"])
    env = dict(os.environ)
    if device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = "-1"
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=60)
    try:
        data = json.loads(p.stdout)
    except ValueError:
        data = {}
    return p.returncode, data, p.stderr


def test_mistyped_correlated_joined_key_raises_clean_error(tmp_path: Path):
    """Sonnet review Must-fix #1: TEXT outer key vs INT inner key in joined correlated subquery (>1000 rows) must error cleanly, never SIGILL."""
    o_path = tmp_path / "o.parquet"
    f_path = tmp_path / "f.parquet"
    dm_path = tmp_path / "dm.parquet"
    pq.write_table(pa.table({"k": ["1", "2", "3", "4"], "x": [10, 20, 30, 40]}), o_path)
    n_f = 1200
    pq.write_table(pa.table({"fk": [i % 50 for i in range(n_f)], "g": [i % 10 for i in range(n_f)], "v": [i for i in range(n_f)]}), f_path)
    pq.write_table(pa.table({"g": list(range(10)), "lbl": [f"g{i}" for i in range(10)]}), dm_path)

    sql = "SELECT count(*) AS c FROM o WHERE o.x < (SELECT sum(f.v) FROM f JOIN dm ON f.g = dm.g WHERE f.fk = o.k)"
    rc, data, stderr = _run_mx(sql, {"o": o_path, "f": f_path, "dm": dm_path})
    assert rc != 0, f"expected clean SQL error, got rc=0 data={data}"
    assert rc > 0, f"process crashed with signal {-rc}: {stderr}"
    msg = (data.get("error", {}).get("message", "") + stderr).lower()
    assert "cannot join" in msg or "type" in msg or "mismatch" in msg, f"unexpected error: {data} {stderr}"


def test_ambiguous_column_in_joined_correlated_subquery_still_errors(tmp_path: Path):
    """Sonnet review Should-fix #3: direct semi-join pruning must not silently hide an ambiguous unqualified column name."""
    o_path = tmp_path / "o.parquet"
    f_path = tmp_path / "f.parquet"
    dm_path = tmp_path / "dm.parquet"
    pq.write_table(pa.table({"k": [1, 2, 3], "x": [10, 20, 30]}), o_path)
    n_f = 1200
    pq.write_table(pa.table({"fk": [i % 50 for i in range(n_f)], "g": [i % 10 for i in range(n_f)], "shared": [i for i in range(n_f)]}), f_path)
    pq.write_table(pa.table({"g": list(range(10)), "shared": list(range(10))}), dm_path)

    sql = "SELECT count(*) AS c FROM o WHERE o.x < (SELECT sum(shared) FROM f JOIN dm ON f.g = dm.g WHERE f.fk = o.k)"
    rc, data, stderr = _run_mx(sql, {"o": o_path, "f": f_path, "dm": dm_path})
    assert rc != 0 and rc > 0, f"expected clean ambiguous-column error, got rc={rc} data={data} stderr={stderr}"
    msg = (data.get("error", {}).get("message", "") + stderr).lower()
    assert "ambiguous" in msg or "more than one" in msg, f"unexpected error: {data} {stderr}"


def test_correlated_joined_subquery_exact_parity_and_many_keys(tmp_path: Path):
    """Wave 3D: direct presence semi-join matches DuckDB exactly (including NULLs and unmatched keys)."""
    o_path = tmp_path / "o.parquet"
    f_path = tmp_path / "f.parquet"
    dm_path = tmp_path / "dm.parquet"
    pq.write_table(pa.table({"k": [i if i % 7 != 0 else None for i in range(100)], "x": [i * 3 for i in range(100)]}), o_path)
    n_f = 20_000
    pq.write_table(pa.table({"fk": [i % 5000 for i in range(n_f)], "g": [i % 20 for i in range(n_f)], "v": [(i % 97) + 1 for i in range(n_f)]}), f_path)
    pq.write_table(pa.table({"g": list(range(20)), "keep": [i % 2 for i in range(20)]}), dm_path)

    sql = (
        "SELECT o.k, o.x FROM o "
        "WHERE o.x >= (SELECT min(f.v) FROM f JOIN dm ON f.g = dm.g WHERE f.fk = o.k AND dm.keep = 1) "
        "ORDER BY o.k"
    )
    rc, data, stderr = _run_mx(sql, {"o": o_path, "f": f_path, "dm": dm_path})
    assert rc == 0, f"mx failed: {data} {stderr}"

    con = duckdb.connect(":memory:")
    for nm, p in [("o", o_path), ("f", f_path), ("dm", dm_path)]:
        con.execute(f"CREATE TABLE {nm} AS SELECT * FROM read_parquet('{p}')")
    want = con.execute(sql).fetchall()
    got = [tuple(r) for r in data["rows"]]
    assert got == want


def test_star_cross_cluster_semijoin_parity_and_empty_cluster(tmp_path: Path):
    """Wave 3A: cross-cluster semijoin pushdown in _run_star matches DuckDB for normal and empty-dimension star joins."""
    fact_p = tmp_path / "fact.parquet"
    d1_p = tmp_path / "d1.parquet"
    d2_p = tmp_path / "d2.parquet"
    d3_p = tmp_path / "d3.parquet"
    d4_p = tmp_path / "d4.parquet"

    n_d3 = 80_000
    n_d4 = 120_000
    n_fact = 100_000
    pq.write_table(pa.table({"r_key": [0, 1, 2, 3, 4], "r_name": ["A", "B", "C", "D", "E"]}), d1_p)
    pq.write_table(pa.table({"s_key": list(range(1000)), "r_key": [i % 5 for i in range(1000)]}), d2_p)
    pq.write_table(pa.table({"c_key": list(range(n_d3)), "r_key": [i % 5 for i in range(n_d3)]}), d3_p)
    pq.write_table(pa.table({"o_key": list(range(n_d4)), "c_key": [i % n_d3 for i in range(n_d4)], "yr": [1994 + (i % 3) for i in range(n_d4)]}), d4_p)
    pq.write_table(pa.table({
        "o_key": [i % n_d4 for i in range(n_fact)],
        "s_key": [i % 1000 for i in range(n_fact)],
        "val": [(i % 100) + 1 for i in range(n_fact)],
    }), fact_p)

    tables = {"fact": fact_p, "d1": d1_p, "d2": d2_p, "d3": d3_p, "d4": d4_p}
    con = duckdb.connect(":memory:")
    for nm, p in tables.items():
        con.execute(f"CREATE TABLE {nm} AS SELECT * FROM read_parquet('{p}')")

    for target in ("A", "ZZZ_NO_MATCH"):
        sql = (
            "SELECT d1.r_name, sum(fact.val) AS total "
            "FROM fact, d4, d3, d2, d1 "
            "WHERE fact.o_key = d4.o_key AND d4.c_key = d3.c_key "
            "AND fact.s_key = d2.s_key AND d2.r_key = d1.r_key AND d3.r_key = d2.r_key "
            f"AND d1.r_name = '{target}' AND d4.yr = 1994 "
            "GROUP BY d1.r_name ORDER BY d1.r_name"
        )
        rc, data, stderr = _run_mx(sql, tables)
        assert rc == 0, f"mx failed for {target}: {data} {stderr}"
        want = con.execute(sql).fetchall()
        got = [tuple(r) for r in data["rows"]]
        assert got == want, f"mismatch for {target}: got={got} want={want}"


def test_conjunct_reordering_preserves_overflow_and_parity(tmp_path: Path):
    """Wave 3B: pure AND conjunct ordering + 25% sparse cutoff preserves exact DuckDB parity and int64 overflow reporting."""
    t_p = tmp_path / "t.parquet"
    n = 100_000
    pq.write_table(pa.table({
        "a": [i % 10 for i in range(n)],
        "b": [i % 100 for i in range(n)],
        "c": [(i * 7) % 100 for i in range(n)],
        "d": [1990 + (i % 10) for i in range(n)],
        "big": [1 << 60 for _ in range(n)],
    }), t_p)

    sql = "SELECT count(*) AS cnt, sum(a) AS sa FROM t WHERE a IN (1, 2) AND b < c AND c < 50 AND d >= 1994 AND d < 1996"
    rc, data, stderr = _run_mx(sql, {"t": t_p})
    assert rc == 0, f"mx failed: {data} {stderr}"
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{t_p}')")
    want = con.execute(sql).fetchall()
    assert [tuple(r) for r in data["rows"]] == want

    sql_ovf = "SELECT count(*) FROM t WHERE (big * big) > 0 AND a = 100"
    rc2, data2, stderr2 = _run_mx(sql_ovf, {"t": t_p})
    assert rc2 != 0 and rc2 > 0, f"expected overflow error, got rc={rc2} data={data2}"
    assert "int64" in (data2.get("error", {}).get("message", "") + stderr2).lower()


def test_wide_128bit_sums_positive_and_negative_parity(tmp_path: Path):
    """Wave 4A: 128-bit split sums using shift OP_IDIV/OP_IMOD match DuckDB for positive and negative values past INT64_MAX."""
    p = tmp_path / "wide.parquet"
    n = 60_000
    big = 10**15
    g1 = ["A" if i % 3 == 0 else ("B" if i % 3 == 1 else "C") for i in range(n)]
    g2 = ["X" if (i // 3) % 2 == 0 else "Y" for i in range(n)]
    v1 = [-(big + i) if g2[i] == "Y" else (big + i) for i in range(n)]
    v2 = [-(big - (i % 997)) if g2[i] == "Y" else (big - (i % 997)) for i in range(n)]
    v3 = [(big + (i % 13)) if g2[i] == "Y" else -(big + (i % 13)) for i in range(n)]
    v4 = [-(i % 1000) if g2[i] == "Y" else (i % 1000) for i in range(n)]
    v5 = [-(big + 7) if g2[i] == "Y" else (big + 7) for i in range(n)]
    pq.write_table(pa.table({"g1": g1, "g2": g2, "v1": v1, "v2": v2, "v3": v3, "v4": v4, "v5": v5}), p)

    sql = (
        "SELECT g1, g2, sum(v1) AS s1, sum(v2) AS s2, sum(v3) AS s3, sum(v4) AS s4, sum(v5) AS s5, count(*) AS cnt "
        "FROM w GROUP BY g1, g2 ORDER BY g1, g2"
    )
    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE w AS SELECT * FROM read_parquet('{p}')")
    want = con.execute(sql).fetchall()

    for dev in ("cpu", "gpu", "auto"):
        rc, data, stderr = _run_mx(sql, {"w": p}, device=dev)
        assert rc == 0, f"mx ({dev}) failed: {data} {stderr}"
        got = [tuple(r) for r in data["rows"]]
        assert got == want, f"wide-sum mismatch on {dev}: got={got} want={want}"


def test_python_gpu_scratch_size_for_ns_between_49_and_96(monkeypatch):
    """Wave 4 review must-fix: Python GPU path queries mx_pipeline_gpu_mode and allocates full scratch for 48 < ns <= 96."""
    import numpy as np
    import pytest
    import omxcore as mx
    from omxcore import pipeline_kernels as pk

    if not pk.cuda_usable():
        pytest.skip("no CUDA GPU")

    cu = pk._get_cuda()
    orig_checkout = cu.checkout
    scratch_sizes = []

    def spy_checkout(name, size):
        if name == "scratch":
            scratch_sizes.append(size)
        return orig_checkout(name, size)

    monkeypatch.setattr(cu, "checkout", spy_checkout)

    n = 10_000
    for n_groups, n_sums in ((6, 8), (12, 5)):
        scratch_sizes.clear()
        cols = {"g": np.arange(n, dtype=np.int64) % n_groups}
        for k in range(n_sums):
            cols[f"v{k}"] = (np.arange(n, dtype=np.int64) % 97) + k
        lf = mx.LazyFrame(pa.table(cols))
        aggs = [mx.col(f"v{k}").sum().alias(f"s{k}") for k in range(n_sums)]
        got_gpu = lf.groupby("g").agg(*aggs).sort("g").compute(device="gpu").to_pydict()
        got_cpu = lf.groupby("g").agg(*aggs).sort("g").compute(device="cpu").to_pydict()
        assert got_gpu == got_cpu, f"GPU/CPU mismatch for G={n_groups}, A={n_sums}"
        ns = (n_sums + 1) * n_groups
        assert 48 < ns <= 96
        min_expected = cu.sm_count * 8 * ns * 8
        assert scratch_sizes, f"expected GPU scratch allocation for G={n_groups}, A={n_sums}"
        assert max(scratch_sizes) >= min_expected, (
            f"GPU scratch too small for ns={ns}: allocated {max(scratch_sizes)} bytes, need >= {min_expected}"
        )


def test_wave5_sparse_topk_text_order_on_fused_joins(tmp_path: Path):
    """Wave 5 review must-fix #1: sparse top-k text_ranks on fused joins maps x.value through inp.pos[raw_idx]."""
    a_p = tmp_path / "a.parquet"
    b_p = tmp_path / "b.parquet"
    c_p = tmp_path / "c.parquet"
    n = 6_000
    # Filtered tables retain the 6,000-word shared dict with << 1,000 rows (rows*2 < nwords), entering sparse text_ranks.
    # Extra leading columns shift joined-schema x.value away from inp.pos[x.value] on fused joins.
    pq.write_table(pa.table({
        "pad_a": [i * 3 for i in range(n)],
        "k": list(range(n)),
        "j": [(i * 7) % n for i in range(n)],
        "f": [i % 1000 for i in range(n)],
    }), a_p)
    pq.write_table(pa.table({
        "pad_b0": [i * 5 for i in range(n)],
        "pad_b1": [i * 11 for i in range(n)],
        "k": list(range(n)),
        "f": [(i * 13) % 1000 for i in range(n)],
        "txt": [None if i % 29 == 0 else f"val_{(i * 997) % n:05d}" for i in range(n)],
        "score": [float((i * 17) % 19) for i in range(n)],
    }), b_p)
    pq.write_table(pa.table({
        "pad_c": [i * 2 for i in range(n)],
        "k": list(range(n)),
        "f": [(i * 23) % 1000 for i in range(n)],
    }), c_p)

    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE a AS SELECT * FROM read_parquet('{a_p}')")
    con.execute(f"CREATE TABLE b AS SELECT * FROM read_parquet('{b_p}')")
    con.execute(f"CREATE TABLE c AS SELECT * FROM read_parquet('{c_p}')")

    # 3-way filtered fused joins (sparse partner text_ranks) + 2-way filtered inner/left joins, ASC/DESC/NULLS
    queries = [
        "SELECT b.txt, a.k FROM a JOIN b ON a.j = b.k JOIN c ON a.k = c.k WHERE a.f < 100 AND b.f < 600 AND c.f < 700 ORDER BY b.txt ASC NULLS LAST, a.k LIMIT 12",
        "SELECT b.txt, a.k FROM a JOIN b ON a.j = b.k JOIN c ON a.k = c.k WHERE a.f < 100 AND b.f < 600 AND c.f < 700 ORDER BY b.txt DESC NULLS FIRST, a.k LIMIT 12",
        "SELECT b.txt, a.k, b.score FROM a JOIN b ON a.j = b.k JOIN c ON a.k = c.k WHERE a.f < 120 AND b.f < 400 AND c.f < 800 ORDER BY b.score DESC, b.txt ASC NULLS LAST, a.k LIMIT 15",
        "SELECT b.txt, a.k FROM a JOIN b ON a.k = b.k WHERE a.f < 200 AND b.f < 200 ORDER BY b.txt ASC NULLS LAST, a.k ASC LIMIT 15",
        "SELECT b.txt, a.k FROM a LEFT JOIN b ON a.k = b.k WHERE a.f < 80 ORDER BY b.txt ASC NULLS LAST, a.k ASC LIMIT 15",
    ]
    for sql in queries:
        want = con.execute(sql).fetchall()
        assert len(want) > 0, f"test query returned 0 rows: {sql}"
        for dev in ("cpu", "auto"):
            rc, data, stderr = _run_mx(sql, {"a": a_p, "b": b_p, "c": c_p}, device=dev)
            assert rc == 0, f"mx ({dev}) failed on {sql}: {data} {stderr}"
            got = [tuple(r) for r in data["rows"]]
            assert got == want, f"mismatch on {dev} for {sql}:\ngot={got[:5]}\nwant={want[:5]}"


def test_wave5_parquet_export_dictionary_compact_no_leak(tmp_path: Path):
    """Wave 5 review must-fix #2: filtered SQL output compacts TEXT dictionaries (no filtered-out tenant values leak into Parquet)."""
    u_p = tmp_path / "users.parquet"
    n = 10_000
    tenants = [i % 10 for i in range(n)]
    emails = [f"secret_tenant{i % 10}_user{i:05d}@example.com" for i in range(n)]
    extra = [f"note_tenant{i % 10}_{i:05d}" for i in range(n)]
    pq.write_table(pa.table({"id": list(range(n)), "tenant": tenants, "email": emails, "note": extra}), u_p)

    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE u AS SELECT * FROM read_parquet('{u_p}')")

    # Unordered exercises parallel _put_rows_owned; ORDER BY exercises parallel _to_table (1,000 rows, 2 TEXT cols).
    cases = [
        ("unordered", "SELECT id, email, note FROM u WHERE tenant = 7"),
        ("ordered", "SELECT id, email, note FROM u WHERE tenant = 7 ORDER BY id DESC"),
    ]
    for label, sql in cases:
        out_p = tmp_path / f"tenant7_{label}.parquet"
        cmd = [
            str(MX), "sql", "--device", "cpu", "--stream", "never",
            "-t", f"u={u_p}", "--format", "parquet", "--out", str(out_p), sql,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert p.returncode == 0, f"mx parquet export ({label}) failed: {p.stdout} {p.stderr}"
        # Inspect the ACTUAL decompressed Parquet dictionary pages (catches leaks even under compression!)
        dict_tbl = pq.read_table(out_p, read_dictionary=["email", "note"])
        assert dict_tbl.num_rows == 1_000
        for col_name, prefix in (("email", "secret_tenant7_"), ("note", "note_tenant7_")):
            col_dict = dict_tbl[col_name].combine_chunks().dictionary.to_pylist()
            assert len(col_dict) == 1_000, f"expected compact 1,000-word dict for {col_name} ({label}), got {len(col_dict)}"
            assert all(w.startswith(prefix) for w in col_dict), f"leaked non-tenant7 word in {col_name} ({label}) dictionary!"
        # Also verify exact row equality with DuckDB
        got_tbl = pq.read_table(out_p)
        want = con.execute(sql if "ORDER BY" in sql else (sql + " ORDER BY id")).fetchall()
        got = list(zip(got_tbl["id"].to_pylist(), got_tbl["email"].to_pylist(), got_tbl["note"].to_pylist()))
        if "ORDER BY" not in sql:
            got.sort()
        assert got == want, f"row mismatch for {label}"


def test_w60b_multi_chunk_streaming_dense_agg_nulls_and_parallel_merge(tmp_path: Path):
    """W6.0b: multi-chunk _run_cpu_chunks (with OP_ISNULL bit_base=-r0), persistent file_map, parallel _merge_partial (>65K groups), and top-k read-ahead."""
    p = tmp_path / "stream_rg.parquet"
    n = 280_000
    # 70,000 groups with 280,000 rows (<= 4x rows -> planned DENSE!) and prime row_group_size=70,003 (non-byte-aligned chunks -> tests bit_base=-r0!).
    g_hi = [i % 70_000 for i in range(n)]
    g_lo = [i % 5 for i in range(n)]
    val = [None if (i % 13 == 0) else ((i % 1000) - 250) for i in range(n)]
    pq.write_table(pa.table({"g_hi": g_hi, "g_lo": g_lo, "val": val}), p, row_group_size=70_003)

    con = duckdb.connect(":memory:")
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{p}')")

    queries = [
        # Small-group dense agg: guaranteed multi-chunk _run_cpu_chunks + OP_ISNULL with non-byte-aligned chunk offsets
        "SELECT g_lo, count(*) AS c, count(val) AS cv, sum(val) AS sv FROM t WHERE val IS NOT NULL OR g_lo = 2 GROUP BY g_lo ORDER BY g_lo",
        # 70,000-group dense agg (280K rows / 70K groups = 4 -> DENSE): hits BOTH _run_cpu_chunks AND parallel _merge_partial (>65,536 groups)
        "SELECT g_hi, count(*) AS c, count(val) AS cv, sum(val) AS sv, min(val) AS mn, max(val) AS mx "
        "FROM t WHERE val IS NOT NULL OR g_lo = 2 GROUP BY g_hi ORDER BY sv DESC NULLS LAST, g_hi ASC LIMIT 25",
        # Exercises streaming top-k _read_ahead with NULLs
        "SELECT g_hi, g_lo, val FROM t WHERE g_lo IN (1, 3) ORDER BY val DESC NULLS LAST, g_hi ASC LIMIT 30",
    ]
    for sql in queries:
        want = con.execute(sql).fetchall()
        for stream in ("always", "never"):
            rc, data, stderr = _run_mx(sql, {"t": p}, device="auto", extra=["--stream", stream])
            assert rc == 0, f"mx (--stream {stream}) failed: {data} {stderr}"
            got = [tuple(r) for r in data["rows"]]
            assert got == want, f"mismatch (--stream {stream}) for {sql}:\ngot={got[:5]}\nwant={want[:5]}"
            if stream == "always" and "GROUP BY g_hi" in sql:
                assert any("group: dense" in nt for nt in data.get("notes", [])), f"expected dense group-by, got {data.get('notes')}"


def test_w60b_stream_auto_decoded_size_branch(tmp_path: Path):
    """W6.0b: --stream auto streams highly-compressed Parquet whose decoded RAM exceeds memory/2 even when file size << memory/4."""
    import numpy as np
    p = tmp_path / "compressed.parquet"
    n = 4_500_000
    # 4.5M rows x 2 constant/RLE columns: < 200 KB on disk, 72 MB decoded (> 128 MiB / 2 -> triggers decoded-size auto-streaming!)
    c0 = pa.array(np.zeros(n, dtype=np.int32))
    c1 = pa.array(np.ones(n, dtype=np.int32))
    pq.write_table(pa.table({"a": c0, "b": c1}), p, compression="zstd", row_group_size=500_000)
    assert p.stat().st_size < 1_000_000

    mem_128m = str(128 * 1024 * 1024)
    # 4.5M * 16 * 2 = 144 MB > 128 MB -> must stream under --stream auto --memory 128 MiB
    rc_s, data_s, stderr_s = _run_mx("SELECT count(*) FROM t", {"t": p}, device="auto", extra=["--stream", "auto", "--memory", mem_128m])
    assert rc_s == 0, f"mx failed: {data_s} {stderr_s}"
    assert data_s["rows"] == [[n]]
    assert any("streamed a row group at a time" in nt for nt in data_s.get("notes", [])), data_s.get("notes")

    # With 512 MiB memory (> 144 MB), the same file reads into memory
    mem_512m = str(512 * 1024 * 1024)
    rc_m, data_m, stderr_m = _run_mx("SELECT count(*) FROM t", {"t": p}, device="auto", extra=["--stream", "auto", "--memory", mem_512m])
    assert rc_m == 0, f"mx failed: {data_m} {stderr_m}"
    assert data_m["rows"] == [[n]]
    assert any("read into memory" in nt for nt in data_m.get("notes", [])), data_m.get("notes")


def test_w61_column_view_guard():
    """W6.1 CI guard: no new raw `.values` accesses outside table.mojo and the shrinking allowlist."""
    p = subprocess.run(
        ["python3", str(ROOT / "scripts/check_column_views.py")],
        capture_output=True, text=True, check=False,
    )
    assert p.returncode == 0, f"check_column_views.py failed:\n{p.stdout}\n{p.stderr}"
