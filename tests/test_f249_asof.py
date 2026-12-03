"""F-249: TIMESTAMP[ns], GPU & SIMD ASOF JOIN (zero hash tables), and episode-clamped `delta_timestamps` windows.

Verifies:
1. Unit 1 (`TIMESTAMP[ns]` & sortedness metadata):
   - Parquet `TIMESTAMP` (`NANOS`, `MICROS`, `MILLIS`; UTC and naive) round-trip and `sorting_columns` sortedness.
   - Arrow C Data Interface `"tsn:"` / `"tsn:UTC"` zero-copy buffer address identity (`Result.column_data`) and
     import of `timestamp[ns]` / `[us]` / `[ms]` / `[s]`.
   - SQL `TIMESTAMP` literals, `CAST`, `EXTRACT`, `DATE_TRUNC`, and `INTERVAL` arithmetic vs DuckDB.
2. Unit 2 (GPU & SIMD `ASOF JOIN` — SQL & Mojo builder):
   - Multi-rate robotics sensor fixture (500 Hz IMU + `VECTOR(6)` joined with 30 Hz camera/command + `VECTOR(4)`).
   - `ASOF JOIN` (`INNER`) and `ASOF LEFT JOIN` across `>=`, `>`, `<=`, `<`, `NEAREST`, `BY` (`INT`, cross-dictionary
     `TEXT`, multi-key), `USING`, `TOLERANCE` (`INTERVAL` and numeric), `VECTOR` pass-through, `EXPLAIN` / `EXPLAIN ANALYZE`,
     and unsorted right-side auto-sorting vs `require_sorted` / `sort_budget` diagnostics.
   - Exact oracle parity: `CPU == GPU == DuckDB ASOF JOIN == Polars join_asof`.
3. Unit 3 (`delta_timestamps` horizon windows — `robot.windows` & `Dataset.windows`):
   - Past & future horizons (`[-0.2, -0.1, 0.0]` and `[-0.1, 0.0, 0.1, 0.2]`) on `FLOAT` seconds and `TIMESTAMP[ns]`
     tables, plus LeRobot v3 dataset `ds.windows(...)`, verifying episode `[ep_min, ep_max]` clamping, `is_pad`,
     `tolerance`, contiguous `[N, K, D]` `VECTOR` layout, doctests, and `CPU == GPU == Polars + LeRobot reference`.
"""
from __future__ import annotations

import doctest
import json
import shutil
import subprocess
from pathlib import Path

import duckdb
import numpy as np
import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from capi_common import ROOT, build_lib

HAS_GPU = shutil.which("nvidia-smi") is not None
DEVICES = ["cpu", "gpu"] if HAS_GPU else ["cpu"]


@pytest.fixture(scope="module")
def robot_mod():
    build_lib()
    import omxcore.robot as robot
    return robot


# ---------------------------------------------------------------------------
# Helpers & Oracles
# ---------------------------------------------------------------------------

def _assert_arrow_close(got: pa.Table, want: pa.Table, *, atol: float = 1e-6):
    assert got.column_names == want.column_names, f"{got.column_names} != {want.column_names}"
    assert got.num_rows == want.num_rows, f"{got.num_rows} != {want.num_rows}"
    for name in got.column_names:
        gc = got.column(name)
        wc = want.column(name)
        g_list = gc.to_pylist()
        w_list = wc.to_pylist()
        for idx, (gv, wv) in enumerate(zip(g_list, w_list)):
            if gv is None or wv is None:
                assert gv is None and wv is None, f"col {name!r} row {idx}: {gv!r} != {wv!r}"
            elif isinstance(gv, list) and isinstance(wv, list):
                np.testing.assert_allclose(gv, wv, atol=atol, err_msg=f"col {name!r} row {idx}")
            elif isinstance(gv, float) or isinstance(wv, float):
                assert abs(float(gv) - float(wv)) <= atol, f"col {name!r} row {idx}: {gv!r} != {wv!r}"
            else:
                assert gv == wv, f"col {name!r} row {idx}: {gv!r} != {wv!r}"


def _lerobot_windows_oracle(
    src_df: pl.DataFrame,
    deltas: list[float],
    *,
    anchors_df: pl.DataFrame | None = None,
    by: list[str] | None = None,
    time_col: str = "timestamp",
    columns: list[str] | None = None,
    direction: str = "backward",
    tolerance: float | None = None,
) -> dict[str, list]:
    """Reference LeRobot `delta_timestamps` gather implemented over Polars `join_asof` + episode `[ep_min, ep_max]` clamp."""
    anc_df = src_df if anchors_df is None else anchors_df
    by_cols = list(by or [])
    is_ts = src_df.schema[time_col] != pl.Float64 and src_df.schema[time_col] != pl.Float32
    if columns is None:
        skip = set(by_cols) | {time_col}
        columns = [c for c in src_df.columns if c not in skip]

    # Compute per-partition [ep_min, ep_max] from source
    if by_cols:
        bounds = src_df.group_by(by_cols).agg(
            pl.col(time_col).min().alias("_ep_min"),
            pl.col(time_col).max().alias("_ep_max"),
        )
    else:
        bounds = pl.DataFrame({
            "_ep_min": [src_df[time_col].min()],
            "_ep_max": [src_df[time_col].max()],
        })

    # Expand N anchors x K deltas in (anchor_row, step) order (select only by + time on anchors to avoid column collisions!)
    anc_indexed = anc_df.select(by_cols + [time_col]).with_row_index("anchor_row")
    steps_df = pl.DataFrame({
        "step": np.arange(len(deltas), dtype=np.int64),
        "_delta_s": np.asarray(deltas, dtype=np.float64),
    })
    expanded = anc_indexed.join(steps_df, how="cross").sort(["anchor_row", "step"])
    if by_cols:
        expanded = expanded.join(bounds, on=by_cols, how="left")
    else:
        expanded = expanded.with_columns(
            pl.lit(bounds["_ep_min"][0]).alias("_ep_min"),
            pl.lit(bounds["_ep_max"][0]).alias("_ep_max"),
        )

    if is_ts:
        raw_ns = expanded[time_col].dt.epoch("ns").to_numpy()
        delta_ns = np.rint(expanded["_delta_s"].to_numpy() * 1e9).astype(np.int64)
        unclamped_ns = raw_ns + delta_ns
        has_ep = ~expanded["_ep_min"].is_null().to_numpy()
        ep_min_ns = expanded["_ep_min"].dt.epoch("ns").fill_null(0).to_numpy()
        ep_max_ns = expanded["_ep_max"].dt.epoch("ns").fill_null(0).to_numpy()
        clamped_ns = unclamped_ns.copy()
        was_clamped = np.ones(len(expanded), dtype=bool)
        for i in range(len(expanded)):
            if has_ep[i]:
                lo = int(ep_min_ns[i])
                hi = int(ep_max_ns[i])
                c = min(max(int(unclamped_ns[i]), lo), hi)
                clamped_ns[i] = c
                was_clamped[i] = int(unclamped_ns[i]) != c
        tz = src_df.schema[time_col].time_zone
        q_series = pl.Series(f"query_{time_col}", clamped_ns, dtype=pl.Int64).cast(pl.Datetime("ns", time_zone=tz))
    else:
        raw_s = expanded[time_col].to_numpy().astype(np.float64)
        unclamped_s = raw_s + expanded["_delta_s"].to_numpy()
        has_ep = ~expanded["_ep_min"].is_null().to_numpy()
        lo_s = expanded["_ep_min"].fill_null(0.0).to_numpy()
        hi_s = expanded["_ep_max"].fill_null(0.0).to_numpy()
        clamped_s = unclamped_s.copy()
        was_clamped = np.ones(len(expanded), dtype=bool)
        for i in range(len(expanded)):
            if has_ep[i]:
                c = min(max(float(unclamped_s[i]), float(lo_s[i])), float(hi_s[i]))
                clamped_s[i] = c
                was_clamped[i] = float(unclamped_s[i]) != c
        q_series = pl.Series(f"query_{time_col}", clamped_s, dtype=pl.Float64)

    expanded = expanded.with_columns(
        pl.col(time_col).alias(f"anchor_{time_col}"),
        q_series,
        pl.Series("_clamped", was_clamped),
    )

    # Sort expanded queries by query_ts for Polars join_asof, then restore (anchor_row, step) order
    right_sorted = src_df.select(by_cols + [time_col] + columns).rename({time_col: f"matched_{time_col}"})
    right_sorted = right_sorted.sort(by_cols + [f"matched_{time_col}"])
    left_for_asof = expanded.sort(by_cols + [f"query_{time_col}", "anchor_row", "step"])
    joined = left_for_asof.join_asof(
        right_sorted,
        left_on=f"query_{time_col}",
        right_on=f"matched_{time_col}",
        by=by_cols if by_cols else None,
        strategy=direction,
        check_sortedness=False,
    ).sort(["anchor_row", "step"])

    matched_null = joined[f"matched_{time_col}"].is_null().to_numpy()
    if tolerance is not None:
        if is_ts:
            tol_ns = int(round(tolerance * 1e9))
            q_v = joined[f"query_{time_col}"].dt.epoch("ns").fill_null(0).to_numpy()
            m_v = joined[f"matched_{time_col}"].dt.epoch("ns").fill_null(0).to_numpy()
            over_tol = np.abs(q_v - m_v) > tol_ns
        else:
            q_v = joined[f"query_{time_col}"].fill_null(0.0).to_numpy()
            m_v = joined[f"matched_{time_col}"].fill_null(0.0).to_numpy()
            over_tol = np.abs(q_v - m_v) > tolerance
    else:
        over_tol = np.zeros(len(joined), dtype=bool)

    is_pad = (joined["_clamped"].to_numpy() | matched_null | over_tol).tolist()
    out: dict[str, list] = {"anchor_row": joined["anchor_row"].cast(pl.Int64).to_list()}
    for b in by_cols:
        out[b] = joined[b].to_list()
    out[f"anchor_{time_col}"] = joined[f"anchor_{time_col}"].to_list()
    out["step"] = joined["step"].cast(pl.Int64).to_list()
    out[f"query_{time_col}"] = joined[f"query_{time_col}"].to_list()
    out[f"matched_{time_col}"] = joined[f"matched_{time_col}"].to_list()
    out["is_pad"] = is_pad
    for c in columns:
        out[c] = joined[c].to_list()
    return out


@pytest.fixture(scope="module")
def multirate_fixture():
    """Tiny multi-rate sensor fixture: 3 episodes, 500 Hz IMU (`VECTOR(6)`) + 30 Hz camera/command (`VECTOR(4)`)."""
    rng = np.random.default_rng(249)
    imu_ep, imu_robot, imu_arm, imu_ts_ns, imu_t_s, imu_vec = [], [], [], [], [], []
    cam_ep, cam_robot, cam_arm, cam_ts_ns, cam_t_s, cam_vec, cam_seq = [], [], [], [], [], [], []

    base_ns = 1_713_500_000_000_000_000  # ~2024-04-19 UTC
    robots = ["so100_a", "so100_b", "aloha_0"]
    seq = 0
    for ep in range(3):
        ep_start_ns = base_ns + ep * 10_000_000_000
        # 500 Hz IMU: 120 samples = 0.24 s (every 2 ms, plus microsecond jitter)
        for i in range(120):
            dt_ns = i * 2_000_000 + int(rng.integers(0, 400_000))
            imu_ep.append(ep)
            imu_robot.append(robots[ep])
            imu_arm.append(i % 2)
            imu_ts_ns.append(ep_start_ns + dt_ns)
            imu_t_s.append(dt_ns / 1e9)
            imu_vec.append(rng.standard_normal(6).astype(np.float32).tolist())
        # 30 Hz camera/cmd: 8 samples (~33.333 ms apart, starting at +12 ms so early IMU rows precede first cam!)
        for j in range(8):
            dt_ns = 12_000_000 + j * 33_333_333
            for arm in (0, 1):
                cam_ep.append(ep)
                cam_robot.append(robots[ep])
                cam_arm.append(arm)
                cam_ts_ns.append(ep_start_ns + dt_ns + arm * 500_000)
                cam_t_s.append((dt_ns + arm * 500_000) / 1e9)
                cam_vec.append((np.arange(4, dtype=np.float32) + float(seq)).tolist())
                cam_seq.append(seq)
                seq += 1

    # Ensure strict ordering within (ep, arm, ts) and (ep, ts) variants
    imu_tbl = pa.table(
        {
            "ep": pa.array(imu_ep, pa.int64()),
            "robot": pa.array(imu_robot, pa.string()),
            "arm": pa.array(imu_arm, pa.int64()),
            "ts": pa.array(imu_ts_ns, pa.timestamp("ns", tz="UTC")),
            "t_sec": pa.array(imu_t_s, pa.float64()),
            "imu_v": pa.FixedSizeListArray.from_arrays(
                pa.array(np.asarray(imu_vec, dtype=np.float32).reshape(-1), pa.float32()), 6
            ),
        }
    )
    # Give cam_tbl a different dictionary ordering than imu_tbl ("aloha_0" first via dictionary encoding)
    cam_dict = pa.DictionaryArray.from_arrays(
        pa.array([{"aloha_0": 0, "so100_b": 1, "so100_a": 2}[r] for r in cam_robot], pa.int32()),
        pa.array(["aloha_0", "so100_b", "so100_a"], pa.string()),
    )
    cam_tbl = pa.table(
        {
            "ep": pa.array(cam_ep, pa.int64()),
            "robot": cam_dict,
            "arm": pa.array(cam_arm, pa.int64()),
            "ts": pa.array(cam_ts_ns, pa.timestamp("ns", tz="UTC")),
            "t_sec": pa.array(cam_t_s, pa.float64()),
            "cmd_seq": pa.array(cam_seq, pa.int64()),
            "cmd_v": pa.FixedSizeListArray.from_arrays(
                pa.array(np.asarray(cam_vec, dtype=np.float32).reshape(-1), pa.float32()), 4
            ),
        }
    )
    return imu_tbl, cam_tbl


# ---------------------------------------------------------------------------
# Unit 1: TIMESTAMP[ns], Parquet sorting_columns & Zero-Copy Arrow
# ---------------------------------------------------------------------------

def test_mojo_engine_builder_and_parquet_sorting_columns():
    """Compiles and runs `mojo/tests/test_f249_asof.mojo` once (builder ASOF CPU/GPU, sorting_columns, asof_windows)."""
    src_mojo = ROOT / "mojo" / "tests" / "test_f249_asof.mojo"
    mojoc = ROOT / "build" / "omxcore.mojoc"
    out_bin = ROOT / "build" / "test_f249_asof_mojo"
    pixi_lib = str(ROOT / ".pixi" / "envs" / "default" / "lib")
    need_build = (
        not out_bin.exists()
        or out_bin.stat().st_mtime < src_mojo.stat().st_mtime
        or (mojoc.exists() and out_bin.stat().st_mtime < mojoc.stat().st_mtime)
    )
    if need_build:
        p_build = subprocess.run(
            [
                "pixi", "run", "mojo", "build", "--disable-warnings",
                "-I", "build",
                "-Xlinker", f"-L{pixi_lib}", "-Xlinker", "-lzstd", "-Xlinker", "-lsnappy",
                "-Xlinker", "-rpath", "-Xlinker", pixi_lib,
                "mojo/tests/test_f249_asof.mojo",
                "-o", str(out_bin),
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        assert p_build.returncode == 0, p_build.stderr
    p_run = subprocess.run([str(out_bin)], cwd=ROOT, capture_output=True, text=True)
    assert p_run.returncode == 0, p_run.stderr + "\n" + p_run.stdout
    assert "test_f249_asof.mojo: OK" in p_run.stdout


def test_timestamp_parquet_units_and_zero_copy_arrow(robot_mod, tmp_path: Path):
    """Parquet NANOS/MICROS/MILLIS (UTC & naive) + Arrow C Data Interface zero-copy buffer address identity."""
    from omxcore.robot import _lib

    ns_vals = [1_700_000_000_123_456_789, 1_700_000_001_000_000_000, None, 1_700_000_002_987_654_321]
    us_vals = [1_700_000_000_123_456, 1_700_000_001_000_000, None, 1_700_000_002_987_654]
    ms_vals = [1_700_000_000_123, 1_700_000_001_000, None, 1_700_000_002_987]

    tbl = pa.table(
        {
            "id": pa.array([0, 1, 2, 3], pa.int64()),
            "ts_ns_utc": pa.array(ns_vals, pa.timestamp("ns", tz="UTC")),
            "ts_ns_naive": pa.array(ns_vals, pa.timestamp("ns")),
            "ts_us_utc": pa.array(us_vals, pa.timestamp("us", tz="UTC")),
            "ts_ms_naive": pa.array(ms_vals, pa.timestamp("ms")),
        }
    )
    pq_path = tmp_path / "ts_units.parquet"
    pq.write_table(tbl, pq_path, sorting_columns=[pq.SortingColumn(0)])

    with _lib.sql_result(f"SELECT * FROM '{pq_path}' ORDER BY id") as res:
        arrow_out = res.to_arrow()
        assert arrow_out.schema.field("ts_ns_utc").type == pa.timestamp("ns", tz="UTC")
        assert arrow_out.schema.field("ts_ns_naive").type == pa.timestamp("ns")
        assert arrow_out.schema.field("ts_us_utc").type == pa.timestamp("ns", tz="UTC")
        assert arrow_out.schema.field("ts_ms_naive").type == pa.timestamp("ns")

        # Zero-copy proof: Arrow buffer[1] address == engine column_data(c)
        col_ptr = res.column_data(1)
        arr_chunk = arrow_out.column("ts_ns_utc").chunk(0)
        assert col_ptr != 0
        assert arr_chunk.buffers()[1].address == col_ptr

    # Verify nanosecond fidelity after unit scaling
    assert arrow_out.column("ts_ns_utc").cast(pa.int64()).to_pylist() == ns_vals
    assert arrow_out.column("ts_ns_naive").cast(pa.int64()).to_pylist() == ns_vals
    assert arrow_out.column("ts_us_utc").cast(pa.int64()).to_pylist() == [
        None if v is None else v * 1_000 for v in us_vals
    ]
    assert arrow_out.column("ts_ms_naive").cast(pa.int64()).to_pylist() == [
        None if v is None else v * 1_000_000 for v in ms_vals
    ]

    # Arrow C stream import of timestamp[s], [ms], [us], [ns]
    in_tbl = pa.table(
        {
            "s": pa.array([1_700_000_000, 1_700_000_005], pa.timestamp("s", tz="UTC")),
            "ms": pa.array([1_700_000_000_500, 1_700_000_005_250], pa.timestamp("ms")),
            "us": pa.array([1_700_000_000_500_125, 1_700_000_005_250_750], pa.timestamp("us", tz="UTC")),
            "ns": pa.array([1_700_000_000_500_125_001, 1_700_000_005_250_750_999], pa.timestamp("ns")),
        }
    )
    round_trip = robot_mod.sql("SELECT s, ms, us, ns FROM t", tables={"t": in_tbl})
    assert round_trip.column("s").cast(pa.int64()).to_pylist() == [1_700_000_000_000_000_000, 1_700_000_005_000_000_000]
    assert round_trip.column("ms").cast(pa.int64()).to_pylist() == [1_700_000_000_500_000_000, 1_700_000_005_250_000_000]
    assert round_trip.column("us").cast(pa.int64()).to_pylist() == [1_700_000_000_500_125_000, 1_700_000_005_250_750_000]
    assert round_trip.column("ns").cast(pa.int64()).to_pylist() == [1_700_000_000_500_125_001, 1_700_000_005_250_750_999]


def test_timestamp_sql_expressions_vs_duckdb(robot_mod):
    """SQL TIMESTAMP literals, EXTRACT, DATE_TRUNC, CAST, and INTERVAL arithmetic match DuckDB."""
    ts_tbl = pa.table(
        {
            "id": pa.array([1, 2, 3], pa.int64()),
            "ts": pa.array(
                [
                    1_713_529_845_123_456_789,  # 2024-04-19 12:30:45.123456789
                    1_713_533_400_000_000_000,  # 2024-04-19 13:30:00.000000000
                    1_713_616_245_987_654_321,  # 2024-04-20 12:30:45.987654321
                ],
                pa.timestamp("ns"),
            ),
        }
    )
    q = """
        SELECT
            id,
            EXTRACT(YEAR FROM ts) AS yr,
            EXTRACT(MONTH FROM ts) AS mo,
            EXTRACT(DAY FROM ts) AS dy,
            EXTRACT(HOUR FROM ts) AS hr,
            EXTRACT(MINUTE FROM ts) AS mi,
            DATE_TRUNC('second', ts) AS trunc_s,
            DATE_TRUNC('day', ts) AS trunc_d,
            ts + INTERVAL '250 milliseconds' AS plus_ms,
            ts - INTERVAL '2 seconds' AS minus_s
        FROM t
        WHERE ts >= TIMESTAMP '2024-04-19 12:30:45'
        ORDER BY id
    """
    got = robot_mod.sql(q, tables={"t": ts_tbl})
    con = duckdb.connect()
    con.register("t", ts_tbl)
    want = con.execute(q).to_arrow_table()
    for col_name in ("id", "yr", "mo", "dy", "hr", "mi"):
        assert got.column(col_name).to_pylist() == want.column(col_name).to_pylist()
    for ts_col in ("trunc_s", "trunc_d"):
        got_ns = got.column(ts_col).cast(pa.timestamp("ns")).cast(pa.int64()).to_pylist()
        want_ns = want.column(ts_col).cast(pa.timestamp("ns")).cast(pa.int64()).to_pylist()
        assert got_ns == want_ns, f"mismatch on {ts_col}: {got_ns} != {want_ns}"
    # omxcore preserves full nanosecond precision on TIMESTAMP + INTERVAL (whereas DuckDB coerces TIMESTAMP_NS + INTERVAL to microsecond TIMESTAMP)
    raw_in = ts_tbl.column("ts").cast(pa.int64()).to_pylist()
    assert got.column("plus_ms").cast(pa.int64()).to_pylist() == [v + 250_000_000 for v in raw_in]
    assert got.column("minus_s").cast(pa.int64()).to_pylist() == [v - 2_000_000_000 for v in raw_in]


# ---------------------------------------------------------------------------
# Unit 2: GPU & SIMD ASOF JOIN (SQL == DuckDB == Polars, CPU == GPU)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("join_kw", ["ASOF LEFT JOIN", "ASOF JOIN"])
@pytest.mark.parametrize("op", [">=", ">", "<=", "<"])
def test_sql_asof_join_directions_vs_duckdb_and_polars(robot_mod, multirate_fixture, device: str, join_kw: str, op: str):
    """Multi-rate 500 Hz IMU joined with 30 Hz camera across BACKWARD/FORWARD (inclusive & strict) and INNER/LEFT."""
    imu_tbl, cam_tbl = multirate_fixture
    cam_ep01 = pl.from_arrow(cam_tbl).filter(pl.col("arm") == 0).sort(["ep", "ts"]).to_arrow()

    q = f"""
        SELECT
            l.ep,
            l.ts AS imu_ts,
            r.ts AS cam_ts,
            r.cmd_seq,
            l.imu_v,
            r.cmd_v
        FROM imu l
        {join_kw} cam r
          ON l.ep = r.ep AND l.ts {op} r.ts
        ORDER BY l.ep, l.ts
    """
    got = robot_mod.sql(q, tables={"imu": imu_tbl, "cam": cam_ep01}, device=device)
    assert got.schema.field("imu_ts").type == pa.timestamp("ns", tz="UTC")
    assert got.schema.field("cam_ts").type == pa.timestamp("ns", tz="UTC")

    # Register naive timestamp[ns] in DuckDB so DuckDB uses TIMESTAMP_NS (64-bit ns) instead of microsecond TIMESTAMPTZ
    imu_duck = imu_tbl.set_column(imu_tbl.schema.get_field_index("ts"), "ts", imu_tbl.column("ts").cast(pa.timestamp("ns")))
    cam_duck = cam_ep01.set_column(cam_ep01.schema.get_field_index("ts"), "ts", cam_ep01.column("ts").cast(pa.timestamp("ns")))
    con = duckdb.connect()
    con.register("imu", imu_duck)
    con.register("cam", cam_duck)
    duck_q = f"""
        SELECT
            l.ep,
            l.ts AS imu_ts,
            r.ts AS cam_ts,
            r.cmd_seq
        FROM imu l
        {join_kw} cam r
          ON l.ep = r.ep AND l.ts {op} r.ts
        ORDER BY l.ep, l.ts
    """
    want = con.execute(duck_q).to_arrow_table()
    assert got.num_rows == want.num_rows
    assert got.column("ep").to_pylist() == want.column("ep").to_pylist()
    assert got.column("imu_ts").cast(pa.int64()).to_pylist() == want.column("imu_ts").cast(pa.int64()).to_pylist()
    assert got.column("cam_ts").cast(pa.int64()).to_pylist() == want.column("cam_ts").cast(pa.int64()).to_pylist()
    assert got.column("cmd_seq").to_pylist() == want.column("cmd_seq").to_pylist()

    # Also cross-check inclusive >= and <= against Polars join_asof (including VECTOR payload)!
    if join_kw == "ASOF LEFT JOIN" and op in (">=", "<="):
        strategy = "backward" if op == ">=" else "forward"
        pl_got = (
            pl.from_arrow(imu_tbl)
            .sort(["ep", "ts"])
            .join_asof(
                pl.from_arrow(cam_ep01).select(["ep", "ts", "cmd_seq", "cmd_v"]).rename({"ts": "cam_ts"}),
                left_on="ts",
                right_on="cam_ts",
                by="ep",
                strategy=strategy,
                check_sortedness=False,
            )
        )
        assert got.column("cmd_seq").to_pylist() == pl_got["cmd_seq"].to_list()
        assert got.column("cmd_v").to_pylist() == pl_got["cmd_v"].to_list()


@pytest.mark.parametrize("device", DEVICES)
def test_sql_asof_tolerance_text_by_multikey_nearest_and_unsorted(robot_mod, multirate_fixture, device: str):
    """Tests BY TEXT (distinct dictionaries), multi-key BY (ep, arm), TOLERANCE (INTERVAL & float), NEAREST, USING,
    unsorted right-side auto-sort, and EXPLAIN."""
    imu_tbl, cam_tbl = multirate_fixture

    # 1. Cross-dictionary TEXT BY + INTERVAL TOLERANCE
    cam_arm0 = pl.from_arrow(cam_tbl).filter(pl.col("arm") == 0).sort(["ep", "ts"]).to_arrow()
    # Keep distinct dictionary on cam_arm0
    cam_arm0 = cam_arm0.set_column(
        1,
        "robot",
        pa.DictionaryArray.from_arrays(
            pa.array([{"aloha_0": 0, "so100_b": 1, "so100_a": 2}[r] for r in cam_arm0.column("robot").to_pylist()], pa.int32()),
            pa.array(["aloha_0", "so100_b", "so100_a"], pa.string()),
        ),
    )
    q_tol = """
        SELECT l.robot, l.ts AS imu_ts, r.cmd_seq
        FROM imu l
        ASOF LEFT JOIN cam r
          BY robot
          ON l.ts >= r.ts
          TOLERANCE INTERVAL '20 milliseconds'
        ORDER BY l.ep, l.ts
    """
    got_tol = robot_mod.sql(q_tol, tables={"imu": imu_tbl, "cam": cam_arm0}, device=device)
    pl_tol = (
        pl.from_arrow(imu_tbl)
        .with_columns(pl.col("robot").cast(pl.String))
        .sort(["ep", "ts"])
        .join_asof(
            pl.from_arrow(cam_arm0).with_columns(pl.col("robot").cast(pl.String)).select(["robot", "ts", "cmd_seq"]),
            on="ts",
            by="robot",
            strategy="backward",
            tolerance="20ms",
            check_sortedness=False,
        )
    )
    assert got_tol.column("cmd_seq").to_pylist() == pl_tol["cmd_seq"].to_list()
    # Ensure some rows exceeded the 20ms tolerance (since camera spacing is ~33.3ms!)
    assert any(v is None for v in got_tol.column("cmd_seq").to_pylist())

    # 2. Multi-key BY (ep, arm) + FLOAT seconds + numeric TOLERANCE + NEAREST + shuffled right table!
    rng = np.random.default_rng(77)
    perm = rng.permutation(cam_tbl.num_rows)
    cam_shuffled = cam_tbl.take(pa.array(perm, pa.int64()))

    with pytest.raises(robot_mod.ArgError, match="conflicts with"):
        robot_mod.sql(
            "SELECT l.ep FROM imu l ASOF NEAREST LEFT JOIN cam r BY (ep, arm) ON l.t_sec >= r.t_sec",
            tables={"imu": imu_tbl, "cam": cam_shuffled},
            device=device,
        )

    q_near = """
        SELECT l.ep, l.arm, l.t_sec, r.cmd_seq, r.cmd_v
        FROM imu l
        ASOF NEAREST LEFT JOIN cam r
          BY (ep, arm)
          ON l.t_sec = r.t_sec
          TOLERANCE 0.015
        ORDER BY l.ep, l.ts
    """
    got_near = robot_mod.sql(q_near, tables={"imu": imu_tbl, "cam": cam_shuffled}, device=device)
    pl_near = (
        pl.from_arrow(imu_tbl)
        .with_row_index("_ord")
        .sort(["ep", "arm", "t_sec"])
        .join_asof(
            pl.from_arrow(cam_tbl).sort(["ep", "arm", "t_sec"]).select(["ep", "arm", "t_sec", "cmd_seq", "cmd_v"]),
            on="t_sec",
            by=["ep", "arm"],
            strategy="nearest",
            tolerance=0.015,
            check_sortedness=False,
        )
        .sort("_ord")
    )
    assert got_near.column("cmd_seq").to_pylist() == pl_near["cmd_seq"].to_list()
    assert got_near.column("cmd_v").to_pylist() == pl_near["cmd_v"].to_list()

    # 3. USING (ep, ts) vs DuckDB ASOF JOIN ... USING (ep, ts)
    q_using = "SELECT ep, ts, cmd_seq FROM imu ASOF LEFT JOIN cam USING (ep, ts) ORDER BY ep, ts"
    got_using = robot_mod.sql(q_using, tables={"imu": imu_tbl, "cam": cam_arm0}, device=device)
    imu_duck_u = imu_tbl.set_column(imu_tbl.schema.get_field_index("ts"), "ts", imu_tbl.column("ts").cast(pa.timestamp("ns")))
    cam_duck_u = cam_arm0.set_column(cam_arm0.schema.get_field_index("ts"), "ts", cam_arm0.column("ts").cast(pa.timestamp("ns")))
    con = duckdb.connect()
    con.register("imu", imu_duck_u)
    con.register("cam", cam_duck_u)
    want_using = con.execute(q_using).to_arrow_table()
    assert got_using.column("cmd_seq").to_pylist() == want_using.column("cmd_seq").to_pylist()

    # 4. EXPLAIN & EXPLAIN ANALYZE include ASOF JOIN details
    exp = robot_mod.sql("EXPLAIN " + q_tol, tables={"imu": imu_tbl, "cam": cam_arm0}, device=device)
    exp_text = "\n".join(exp.column(0).to_pylist())
    assert "ASOF" in exp_text and "BACKWARD" in exp_text
    exp_an = robot_mod.sql("EXPLAIN ANALYZE " + q_tol, tables={"imu": imu_tbl, "cam": cam_arm0}, device=device)
    assert "ASOF" in "\n".join(exp_an.column(0).to_pylist())


# ---------------------------------------------------------------------------
# Unit 3: `delta_timestamps` Horizon Windows (`robot.windows` & `ds.windows`)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("time_mode", ["float_sec", "timestamp_ns"])
@pytest.mark.parametrize("direction", ["backward", "forward", "nearest"])
def test_robot_windows_episode_clamping_vs_polars_oracle(robot_mod, multirate_fixture, device: str, time_mode: str, direction: str):
    """`robot.windows` matches LeRobot's episode-clamped `delta_timestamps` over Polars `join_asof` on CPU and GPU."""
    imu_tbl, cam_tbl = multirate_fixture
    cam_src = pl.from_arrow(cam_tbl).filter(pl.col("arm") == 0).sort(["ep", "ts"])
    anchors = pl.from_arrow(imu_tbl).filter(pl.col("arm") == 0).slice(0, 45).sort(["ep", "ts"])
    # Include both past observation offsets and future action offsets so both episode start AND episode end clamp!
    deltas = [-0.2, -0.1, 0.0, 0.1, 0.25]
    time_col = "t_sec" if time_mode == "float_sec" else "ts"

    got = robot_mod.windows(
        cam_src.to_arrow(),
        deltas,
        anchors=anchors.to_arrow(),
        by="ep",
        time=time_col,
        columns=["cmd_seq", "cmd_v"],
        tolerance=0.025,
        direction=direction,
        device=device,
    )
    want = _lerobot_windows_oracle(
        cam_src,
        deltas,
        anchors_df=anchors,
        by=["ep"],
        time_col=time_col,
        columns=["cmd_seq", "cmd_v"],
        direction=direction,
        tolerance=0.025,
    )
    assert got.num_rows == len(anchors) * len(deltas)
    assert got.column("anchor_row").to_pylist() == want["anchor_row"]
    assert got.column("ep").to_pylist() == want["ep"]
    assert got.column("step").to_pylist() == want["step"]
    assert got.column("is_pad").to_pylist() == want["is_pad"]
    assert got.column("cmd_seq").to_pylist() == want["cmd_seq"]
    np.testing.assert_allclose(got.column("cmd_v").to_pylist(), want["cmd_v"], atol=1e-6)

    # Contiguous [N, K, D] zero-copy vector layout check
    vec_col = got.column("cmd_v").chunk(0)
    flat_f32 = np.frombuffer(vec_col.values.buffers()[1], dtype=np.float32, count=got.num_rows * 4)
    shaped = flat_f32.reshape(len(anchors), len(deltas), 4)
    assert shaped.shape == (len(anchors), 5, 4)
    np.testing.assert_allclose(shaped[0, 0], want["cmd_v"][0], atol=1e-6)


def _make_mini_lerobot_v3(root: Path):
    """Creates a minimal self-contained LeRobot v3 folder (2 episodes, 30 fps, `action` VECTOR(3)) for offline testing."""
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    info = {
        "codebase_version": "v3.0",
        "robot_type": "so100",
        "total_episodes": 2,
        "total_frames": 10,
        "total_tasks": 1,
        "fps": 30,
        "splits": {"train": "0:2"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "features": {
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "action": {"dtype": "float32", "shape": [3], "names": ["x", "y", "z"]},
        },
    }
    (root / "meta" / "info.json").write_text(json.dumps(info))
    pq.write_table(
        pa.table({"task_index": pa.array([0], pa.int64()), "task": pa.array(["pick"], pa.string())}),
        root / "meta" / "tasks.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0, 1], pa.int64()),
                "length": pa.array([5, 5], pa.int64()),
                "tasks": pa.array([["pick"], ["pick"]], pa.list_(pa.string())),
                "data/chunk_index": pa.array([0, 0], pa.int64()),
                "data/file_index": pa.array([0, 0], pa.int64()),
                "dataset_from_index": pa.array([0, 5], pa.int64()),
                "dataset_to_index": pa.array([5, 10], pa.int64()),
            }
        ),
        root / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    ep_idx, fr_idx, g_idx, ts, acts = [], [], [], [], []
    for e in range(2):
        for f in range(5):
            ep_idx.append(e)
            fr_idx.append(f)
            g_idx.append(e * 5 + f)
            ts.append(f / 30.0)
            acts.append([float(e * 10 + f), float(f * 2), -float(f)])
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array(ep_idx, pa.int64()),
                "frame_index": pa.array(fr_idx, pa.int64()),
                "index": pa.array(g_idx, pa.int64()),
                "task_index": pa.array([0] * 10, pa.int64()),
                "timestamp": pa.array(ts, pa.float32()),
                "action": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.asarray(acts, dtype=np.float32).reshape(-1), pa.float32()), 3
                ),
            }
        ),
        root / "data" / "chunk-000" / "file-000.parquet",
    )


@pytest.mark.parametrize("device", DEVICES)
def test_dataset_windows_and_doctests(robot_mod, tmp_path: Path, device: str):
    """`ds.windows([-0.2, -0.1, 0.0])` clamps at episode boundaries and reshapes `[N, K, D]` identically on CPU & GPU."""
    ds_dir = tmp_path / "mini_lerobot"
    _make_mini_lerobot_v3(ds_dir)
    deltas = [-0.2, -0.1, 0.0]

    with robot_mod.open(ds_dir, device="cpu") as ds:
        w = ds.windows(deltas, columns=["frame_index", "action"], device=device)
        src_pl = pl.from_arrow(ds.frames)
        want = _lerobot_windows_oracle(
            src_pl, deltas, by=["episode_index"], time_col="timestamp", columns=["frame_index", "action"], direction="nearest"
        )
        assert w.num_rows == 10 * 3
        assert w.column("is_pad").to_pylist() == want["is_pad"]
        assert w.column("frame_index").to_pylist() == want["frame_index"]
        np.testing.assert_allclose(w.column("action").to_pylist(), want["action"], atol=1e-6)

        # Episode 1 frame 0 (anchor_row=5, t=0.0s): deltas -0.2s and -0.1s MUST clamp to episode 1's start (action=[10, 0, 0]),
        # NEVER bleeding back into episode 0's end!
        rows_ep1_f0 = w.slice(5 * 3, 3)
        assert rows_ep1_f0.column("is_pad").to_pylist() == [True, True, False]
        assert rows_ep1_f0.column("frame_index").to_pylist() == [0, 0, 0]
        assert rows_ep1_f0.column("action").to_pylist() == [[10.0, 0.0, 0.0]] * 3

    # 10 fps float32 timestamp precision check (float32(0.4) - 0.1 < float32(0.3) and float32(0.7) - 0.7 < 0.0)
    ds10_dir = tmp_path / "mini_lerobot_10fps"
    _make_mini_lerobot_v3(ds10_dir)
    info10 = json.loads((ds10_dir / "meta" / "info.json").read_text())
    info10["fps"] = 10
    info10["total_episodes"] = 1
    info10["total_frames"] = 8
    (ds10_dir / "meta" / "info.json").write_text(json.dumps(info10))
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0], pa.int64()),
                "length": pa.array([8], pa.int64()),
                "tasks": pa.array([["pick"]], pa.list_(pa.string())),
                "data/chunk_index": pa.array([0], pa.int64()),
                "data/file_index": pa.array([0], pa.int64()),
                "dataset_from_index": pa.array([0], pa.int64()),
                "dataset_to_index": pa.array([8], pa.int64()),
            }
        ),
        ds10_dir / "meta" / "episodes" / "chunk-000" / "file-000.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "episode_index": pa.array([0] * 8, pa.int64()),
                "frame_index": pa.array(list(range(8)), pa.int64()),
                "index": pa.array(list(range(8)), pa.int64()),
                "task_index": pa.array([0] * 8, pa.int64()),
                "timestamp": pa.array([f / 10.0 for f in range(8)], pa.float32()),
                "action": pa.FixedSizeListArray.from_arrays(
                    pa.array(np.asarray([[float(f), 0.0, 0.0] for f in range(8)], dtype=np.float32).reshape(-1), pa.float32()), 3
                ),
            }
        ),
        ds10_dir / "data" / "chunk-000" / "file-000.parquet",
    )
    with robot_mod.open(ds10_dir, device="cpu") as ds10:
        w10 = ds10.windows([-0.7, -0.1, 0.0], columns=["frame_index"], device=device)
        # Anchor frame 4 (t = float32(0.4)): step -0.1 must pick frame 3 (not frame 2!)
        r_f4 = w10.slice(4 * 3, 3)
        assert r_f4.column("frame_index").to_pylist() == [0, 3, 4]
        assert r_f4.column("is_pad").to_pylist() == [True, False, False]
        # Anchor frame 7 (t = float32(0.7)): step -0.7 lands at -1.19e-8 via float32 rounding -> frame 0 with is_pad=False!
        r_f7 = w10.slice(7 * 3, 3)
        assert r_f7.column("frame_index").to_pylist() == [0, 6, 7]
        assert r_f7.column("is_pad").to_pylist() == [False, False, False]

    # SQL WHERE vs ON right-table predicate semantics on ASOF JOIN (matches DuckDB)
    l_sem = pa.table({"t": pa.array([10], pa.int64())})
    r_sem = pa.table({"t": pa.array([5, 9], pa.int64()), "flag": pa.array([1, 0], pa.int64())})
    q_where = "SELECT l.t, r.t AS rt, r.flag FROM l ASOF JOIN r ON l.t >= r.t WHERE r.flag = 1"
    q_on = "SELECT l.t, r.t AS rt, r.flag FROM l ASOF JOIN r ON l.t >= r.t AND r.flag = 1"
    got_where = robot_mod.sql(q_where, tables={"l": l_sem, "r": r_sem}, device=device)
    got_on = robot_mod.sql(q_on, tables={"l": l_sem, "r": r_sem}, device=device)
    con = duckdb.connect()
    con.register("l", l_sem)
    con.register("r", r_sem)
    assert got_where.num_rows == con.execute(q_where).to_arrow_table().num_rows == 0
    assert got_on.column("rt").to_pylist() == con.execute(q_on).to_arrow_table().column("rt").to_pylist() == [5]

    # Run robot.windows doctest directly
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for dt in finder.find(robot_mod.windows, "robot.windows", globs={"robot": robot_mod}):
        res = runner.run(dt)
        assert res.failed == 0
