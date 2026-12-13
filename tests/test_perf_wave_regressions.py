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
