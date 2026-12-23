"""F-287 and F-288: what the reviews before the 2026-12-23 stable version found. Each test here gave a wrong answer, or a crash, before its fix.

SQL answers are compared with DuckDB on the same tables; the rest is checked against values worked out by hand."""
from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal

import duckdb
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from capi_common import build_lib
from test_f245_vectors import cuda_drv, robot_mod  # noqa: F401  (GPU arrays without torch)
from test_f250_mcap import McapBuilder, encode_imu_cdr, encode_joint_state_cdr, encode_compressed_image_cdr


@pytest.fixture(scope="module")
def omx():
    build_lib()
    import omxcore
    return omxcore


@pytest.fixture(scope="module")
def tables():
    n = 2000
    return {
        "so": pa.table({"k": range(n), "flag": [int(i < 5) for i in range(n)], "extra_col": [f"val_{i % 7}" for i in range(n)],
                        "secret_num": [i * 100 for i in range(n)]}),
        "si": pa.table({"k": [i % n for i in range(5 * n)], "v": range(5 * n)}),
        "o": pa.table({"k": pa.array([1, 2, 999, None], pa.int64()), "v": [10, 20, 40, 5]}),
        "i": pa.table({"k": [1, 2, 1], "w": [100, 200, 300]}),
    }


@pytest.fixture(scope="module")
def both(omx, tables):
    mx, dk = omx.connect(), duckdb.connect()
    for name, t in tables.items():
        mx.register(name, t)
        dk.register(name, t)
    yield mx, dk
    mx.close()


def _plain(v):
    return float(v) if isinstance(v, (int, float, Decimal)) and not isinstance(v, bool) else v


def _same(both, q):
    mx, dk = both
    cur = dk.execute(q)
    names = [d[0] for d in cur.description]
    want = [tuple(map(_plain, r)) for r in cur.fetchall()]
    got = mx.sql(q).to_pydict()
    assert list(got) == names, q
    assert [tuple(map(_plain, r)) for r in zip(*got.values())] == want, q
    return want


# ---- F-287: SELECT * beside a filter and EXISTS / IN ----------------------------------------------------------------------------------

EXISTS = "EXISTS (SELECT 1 FROM si WHERE si.k = so.k AND si.v < 9000)"


@pytest.mark.parametrize("q", [
    f"SELECT * FROM so WHERE flag = 1 AND {EXISTS} ORDER BY k",
    f"SELECT so.* FROM so WHERE flag = 1 AND {EXISTS} ORDER BY k",
    f"SELECT *, secret_num + 1 AS p FROM so WHERE flag = 1 AND {EXISTS} ORDER BY k",
    "SELECT * FROM so WHERE flag = 1 AND NOT EXISTS (SELECT 1 FROM si WHERE si.k = so.k AND si.v < 2) ORDER BY k",
    "SELECT * FROM so WHERE flag = 1 AND k IN (SELECT k FROM si WHERE v < 9000) ORDER BY k",
])
def test_select_star_with_a_filter_and_a_subquery(both, q):
    assert _same(both, q)


# ---- F-287: a correlated scalar subquery whose group is empty -------------------------------------------------------------------------

AGG = "FROM i WHERE i.k = o.k"


@pytest.mark.parametrize("cond", [
    f"o.v > (SELECT COALESCE(SUM(i.w), 0) {AGG})",
    f"o.v > (SELECT COALESCE(SUM(i.w), 0) + 1 {AGG})",
    f"o.v > (SELECT count(*) {AGG})",
    f"o.v > (SELECT count(i.w) + 3 {AGG})",
    f"o.v > (SELECT COALESCE(MAX(i.w), 30) {AGG})",
    f"o.v = (SELECT CASE WHEN SUM(i.w) IS NULL THEN 40 ELSE 10 END {AGG})",
    f"o.v > (SELECT SUM(i.w) {AGG})",
    f"o.v > (SELECT COALESCE(SUM(i.w), count(*)) {AGG})",
    f"o.v > (SELECT COALESCE(SUM(i.w), 0) - COALESCE(MIN(i.w), 3) {AGG})",
    f"o.v >= (SELECT count(*) * 10 + COALESCE(MAX(i.w), 0) {AGG})",
    f"o.v = (SELECT COALESCE(SUM(i.w), 40) {AGG})",
    f"o.v > (SELECT COALESCE(SUM(i.w), 0) {AGG}) AND o.v > (SELECT COALESCE(MIN(i.w), 1) {AGG})",
    f"o.v > (SELECT COALESCE(SUM(i.w), 0) {AGG} AND i.w > 150)",
    # subqueries inside the expression: a value, EXISTS, IN, and one inside the aggregate
    f"o.v > (SELECT COALESCE(SUM(i.w), (SELECT MIN(v) FROM o)) {AGG})",
    f"o.v > (SELECT CASE WHEN EXISTS (SELECT 1 FROM so) THEN COALESCE(SUM(i.w), 0) ELSE 999 END {AGG})",
    f"o.v > (SELECT CASE WHEN 1 IN (SELECT k FROM so WHERE k < 9) THEN COALESCE(SUM(i.w), 0) ELSE 999 END {AGG})",
    f"o.v > (SELECT COALESCE(SUM(i.w + (SELECT MIN(k) FROM i)), 0) {AGG})",
])
def test_a_correlated_subquery_over_an_empty_group(both, cond):
    _same(both, f"SELECT o.k, o.v FROM o WHERE {cond} ORDER BY o.k NULLS LAST")


def test_an_outer_column_named_like_the_engine_s_own(omx):
    mx, dk = omx.connect(), duckdb.connect()
    for name, t in {"c": pa.table({"k": [1, 2, 999], "v": [10, 20, 40], "__v_0": [77, 88, 99]}), "i": pa.table({"k": [1, 2, 1], "w": [100, 200, 300]})}.items():
        mx.register(name, t)
        dk.register(name, t)
    assert _same((mx, dk), "SELECT k, v, __v_0 FROM c WHERE v > (SELECT COALESCE(SUM(i.w), 0) FROM i WHERE i.k = c.k) ORDER BY k") == [(999, 40, 99)]
    mx.close()


# ---- F-288: element-wise VECTOR aggregates ---------------------------------------------------------------------------------------------

def _vec(rows):
    return pa.array(rows, pa.list_(pa.float32(), len(rows[0])))


@pytest.fixture()
def con(omx):
    c = omx.connect()
    yield c
    c.close()


@pytest.mark.parametrize("sel,group", [("g", "1"), ("g AS grp", "grp"), ("g + 1 AS g1", "g1"), ("g + 1 AS g1", "1"), ("g, h", "1, 2"), ("g, h", "2, 1")])
def test_vector_aggregate_groups_by_number_and_alias(con, sel, group):
    con.register("t", pa.table({"g": [10, 20, 10, 20], "h": [1, 1, 1, 1], "v": _vec([[1, 2], [10, 20], [3, 4], [30, 40]])}))
    got = con.sql(f"SELECT {sel}, avg(v) AS av FROM t GROUP BY {group} ORDER BY 1").to_pydict()
    assert got["av"] == [[2.0, 3.0], [20.0, 30.0]]


@pytest.mark.parametrize("item", ["2", "99", "'x'"])
@pytest.mark.parametrize("group", ["1", "k"])
def test_vector_aggregate_groups_by_a_constant_item(con, item, group):
    con.register("t", pa.table({"g": [10, 20], "v": _vec([[1, 2], [3, 4]])}))
    assert con.sql(f"SELECT {item} AS k, avg(v) AS av FROM t GROUP BY {group}").to_pydict() == {"k": [eval(item)], "av": [[2.0, 3.0]]}
    with pytest.raises(Exception, match="GROUP BY"):
        con.sql(f"SELECT {item} AS k, g, avg(v) AS av FROM t GROUP BY {group}")


@pytest.mark.parametrize("group,says", [("3", "out of range"), ("2", "refers to an aggregate"), ("av", "refers to an aggregate")])
def test_vector_aggregate_group_by_refusals(con, group, says):
    con.register("t", pa.table({"g": [1, 2], "v": _vec([[1, 2], [3, 4]])}))
    with pytest.raises(Exception, match=says):
        con.sql(f"SELECT g, avg(v) AS av FROM t GROUP BY {group}")


@pytest.mark.parametrize("tail", ["ORDER BY a", "ORDER BY A DESC", "ORDER BY 2 DESC", "ORDER BY 02", "HAVING a > 1", "HAVING count(*) > 0 AND a IS NOT NULL"])
def test_a_vector_aggregate_cannot_order_or_filter(con, tail):
    con.register("t", pa.table({"g": [2, 1, 2, 0], "v": _vec([[1, 2], [10, 20], [3, 4], [0, 0]])}))
    with pytest.raises(Exception, match="returns a VECTOR"):
        con.sql(f"SELECT g, avg(v) AS a FROM t GROUP BY g {tail}")


def test_an_alias_equal_to_the_vector_column_still_reads_the_column_inside_an_aggregate(con):
    con.register("t", pa.table({"g": [2, 1, 2], "v": _vec([[1, 2], [10, 20], [3, 4]])}))
    got = con.sql("SELECT g, avg(v) AS v FROM t GROUP BY g HAVING avg(v)[1] < 5 ORDER BY avg(v)[2]").to_pydict()
    assert got == {"g": [2], "v": [[2.0, 3.0]]}


@pytest.mark.parametrize("q", [
    "SELECT d FROM t", "SELECT * FROM t", "SELECT x FROM t WHERE d = 1", "SELECT x FROM t ORDER BY d", "SELECT DISTINCT d FROM t",
    "SELECT d, count(*) FROM t GROUP BY d", "SELECT k, max(d) FROM t GROUP BY k", "SELECT sum(d + 1) FROM t", "SELECT median(d) FROM t",
    "SELECT row_number() OVER (ORDER BY d) FROM t", "WITH a AS (SELECT d, x FROM t) SELECT x FROM a WHERE d = 1",
    "SELECT t.x FROM t JOIN u ON t.d = u.x", "SELECT t.x FROM t JOIN u USING (d)", "SELECT t.x, u.d FROM t JOIN u ON t.x = u.x",
    "SELECT x FROM u WHERE x IN (SELECT d FROM t)", "SELECT x FROM u WHERE EXISTS (SELECT 1 FROM t WHERE t.d = u.x)",
    "SELECT d, k, avg(v) FROM t GROUP BY d, k", "SELECT d, avg(v) FROM t GROUP BY d", "SELECT group_vector(v, d) FROM t",
    "SELECT d FROM t WHERE v[1] > 0", "SELECT t.x FROM t ASOF JOIN u ON t.d >= u.x", "SELECT t.d FROM t ASOF JOIN u ON t.x >= u.x",
    "SELECT t.x FROM t ASOF JOIN u ON t.x >= u.x WHERE t.d = 1", "SELECT t.x FROM t ASOF JOIN u BY d ON t.x >= u.x",
])
def test_a_stored_128_bit_column_is_refused_not_cut_to_64_bits(con, q):
    """An Arrow DECIMAL(38) column with values past int64, registered as a table: every query read the lower halves (2^64 + 1 as 1)."""
    d = pa.array([Decimal(1), Decimal(1 + (1 << 64)), Decimal(1)], pa.decimal128(38, 0))
    con.register("t", pa.table({"d": d, "k": [1, 1, 1], "x": [1, 2, 3], "v": _vec([[1, 0], [100, 0], [3, 0]])}))
    con.register("u", pa.table({"x": [1, 2, 3], "d": d}))
    with pytest.raises(Exception, match="past int64"):
        con.sql(q)
    # the other columns of the same table still answer
    assert con.sql("SELECT sum(x) AS s, count(*) AS n FROM t").to_pydict() == {"s": [6], "n": [3]}
    assert con.sql("SELECT k, avg(v) AS a FROM t WHERE x <> 2 GROUP BY k").to_pydict() == {"k": [1], "a": [[2.0, 0.0]]}


# ---- F-288: ASOF JOIN ------------------------------------------------------------------------------------------------------------------

def test_asof_names_a_table_by_its_alias_first(con):
    t1, t2 = pa.table({"ts": [10, 20], "val": [100, 200]}), pa.table({"ts": [5, 15], "val": [1, 2]})
    con.register("t1", t1)
    con.register("t2", t2)
    for how in ("USING (ts)", "ON a.ts >= t1.ts"):
        src = f"FROM t1 AS a ASOF JOIN t2 AS t1 {how} ORDER BY a.ts"
        assert con.sql(f"SELECT a.val AS l, t1.val AS r {src}").to_pydict() == {"l": [100, 200], "r": [1, 2]}
        assert con.sql(f"SELECT t1.* {src}").to_pydict() == {"ts": [5, 15], "val": [1, 2]}
    # an aliased table's own name still answers when nothing else does
    assert con.sql("SELECT t1.val AS l, r.val AS r FROM t1 a ASOF JOIN t2 r ON a.ts >= r.ts ORDER BY 1").to_pydict() == {"l": [100, 200], "r": [1, 2]}
    with pytest.raises(Exception, match="used for both tables"):
        con.sql("SELECT t1.val FROM t1 ASOF JOIN t2 AS t1 USING (ts)")


@pytest.mark.parametrize("scale,tol", [(6, "18446744073710"), (2, "500000000000000000"), (18, "10")])
def test_asof_decimal_tolerance_overflow_is_refused(con, scale, tol):
    for name, x in (("l", 2), ("r", 1)):
        con.register(name, pa.table({"ts": pa.array([Decimal(x).scaleb(-1)], pa.decimal128(18, scale)), name + "v": [x]}))
    with pytest.raises(Exception, match="overflows DECIMAL"):
        con.sql(f"SELECT l.lv, r.rv FROM l ASOF JOIN r ON l.ts >= r.ts TOLERANCE {tol}")
    assert con.sql("SELECT l.lv, r.rv FROM l ASOF JOIN r ON l.ts >= r.ts TOLERANCE 9").to_pydict() == {"lv": [2], "rv": [1]}


def test_asof_filters_on_vector_elements_and_never_orders_by_a_vector(con):
    con.register("l", pa.table({"ts": [10, 20, 30], "lv": _vec([[1, 2], [-5, 4], [3, 6]])}))
    con.register("r", pa.table({"ts": [5, 15, 25], "rv": _vec([[10, 20], [-1, 2], [30, 40]])}))
    src = "SELECT l.ts, r.ts AS rts, r.rv AS v FROM l ASOF JOIN r ON l.ts >= r.ts"
    assert con.sql(src + " WHERE l.lv[1] > 0 ORDER BY l.ts").to_pydict() == {"ts": [10, 30], "rts": [5, 25], "v": [[10, 20], [30, 40]]}
    assert con.sql(src + " AND r.rv[1] > 0 ORDER BY l.ts").to_pydict()["rts"] == [5, 5, 25]
    for key in ("v DESC", "V", "3", "03 DESC"):
        with pytest.raises(Exception, match="VECTOR"):
            con.sql(f"{src} ORDER BY {key}")
    assert con.sql(src + " ORDER BY 1 DESC").to_pydict()["ts"] == [30, 20, 10]


# ---- F-288: Arrow, the vector index -----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("steps", ["gBc", "cBc", "cBg", "gBcBg", "cBcg", "gBcg", "gBcgBc", "gcg", "cgc"])
@pytest.mark.parametrize("last", ["gpu", "cpu"])
def test_an_index_keeps_every_row_however_they_come(robot_mod, cuda_drv, steps, last):
    """g: two rows from GPU memory, c: two from the CPU, B: a build on the GPU in between; the last build is on `last`."""
    rows = np.eye(16, dtype=np.float32)
    vi, n = robot_mod.VectorIndex(16), 0
    for s in steps:
        if s == "B":
            vi.build(gpu=True)
            continue
        part = rows[n:n + 2]
        vi.add_rows(cuda_drv.alloc_from_host(part) if s == "g" else part, [n, n + 1])
        n += 2
    vi.build(gpu=last == "gpu")
    for dev in ("gpu", "cpu") if last == "gpu" else ("cpu",):
        for want in range(n):
            ids, score = vi.search(rows[want], k=1, unit="rows", device=dev)
            assert ids.tolist() == [want] and abs(score[0] - 1) < 1e-6, (dev, want)
    vi.close()


# ---- F-288: robot datasets --------------------------------------------------------------------------------------------------------------

@pytest.fixture()
def lazy_ds(tmp_path):
    """Two episodes of three frames whose metadata does not say the task, so `task` is read from the data on first use."""
    for d in ("meta/episodes/chunk-000", "data/chunk-000"):
        (tmp_path / d).mkdir(parents=True)
    (tmp_path / "meta/info.json").write_text(json.dumps({
        "codebase_version": "v3.0", "robot_type": "t", "total_episodes": 2, "total_frames": 6, "total_tasks": 1, "fps": 10,
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet", "video_path": None,
        "features": {"action": {"dtype": "float32", "shape": [2], "names": ["a", "b"]}}}))
    pq.write_table(pa.table({"task_index": [0], "task": ["pick"]}), tmp_path / "meta/tasks.parquet")
    pq.write_table(pa.table({"episode_index": [0, 1], "length": [3, 3], "data/chunk_index": [0, 0], "data/file_index": [0, 0]}),
                   tmp_path / "meta/episodes/chunk-000/file-000.parquet")
    pq.write_table(pa.table({"episode_index": [0, 0, 0, 1, 1, 1], "frame_index": [0, 1, 2] * 2, "index": range(6), "task_index": [0] * 6,
                             "timestamp": pa.array([0, .1, .2] * 2, pa.float32()), "action": _vec([[1, 2]] * 6)}),
                   tmp_path / "data/chunk-000/file-000.parquet")
    return tmp_path


@pytest.mark.parametrize("q,want", [
    ('SELECT count(*) AS n FROM "frames"', {"n": [6]}),
    ('WITH f AS (SELECT * FROM "Frames") SELECT count(*) AS n FROM f', {"n": [6]}),
    ('SELECT episode_index, "task" FROM episodes ORDER BY 1', {"episode_index": [0, 1], "task": ["pick", "pick"]}),
    ('SELECT episode_index, task FROM "episodes" ORDER BY 1', {"episode_index": [0, 1], "task": ["pick", "pick"]}),
])
def test_quoted_names_load_a_lazy_dataset(omx, lazy_ds, q, want):
    with omx.robot.open(lazy_ds) as ds:
        assert ds.sql(q).to_pydict() == want


T0 = 1_750_000_000_000_000_000


def _bag(path, schema, topic, payloads):
    b = McapBuilder()
    c = b.add_channel(b.add_schema(schema), topic, "cdr")
    b.add_chunk([(c, i, T0 + i * 10_000_000, T0 + i * 10_000_000, p) for i, p in enumerate(payloads)])
    path.write_bytes(b.to_bytes())


def _cdr_string(s):
    raw = s.encode() + b"\0"
    return b"\0\1\0\0" + len(raw).to_bytes(4, "little") + raw


def test_bags_that_disagree_on_a_topic_are_refused(omx, tmp_path):
    """In a child process: this used to end it."""
    _bag(tmp_path / "bag_0.mcap", "sensor_msgs/msg/Imu", "/sensor", [encode_imu_cdr(T0, [0, 0, 0, 1], [0, 0, 0], [0, 0, 9.8])])
    _bag(tmp_path / "bag_1.mcap", "sensor_msgs/msg/CompressedImage", "/sensor", [encode_compressed_image_cdr(T0, "jpeg", b"\xff\xd8\xff")])
    p = subprocess.run([sys.executable, "-c", "import sys, omxcore.robot, omxcore.robot.errors\ntry: omxcore.robot.open(sys.argv[1])\nexcept omxcore.robot.errors.FormatError as e: print('refused', e)",
                        str(tmp_path)], capture_output=True, text=True)
    assert p.returncode == 0 and "refused" in p.stdout and "/sensor" in p.stdout and "bag_1.mcap" in p.stdout, (p.returncode, p.stdout, p.stderr[-500:])


@pytest.mark.parametrize("options,name", [({}, "notes.data"), ({"feature_map": {"/notes": "note"}}, "note"), ({"feature_map": {"/notes.data": "n2"}}, "n2")])
def test_a_string_topic_asked_for_is_in_the_frames(omx, tmp_path, options, name):
    _bag(tmp_path / "n.mcap", "std_msgs/msg/String", "/notes", [_cdr_string("hello"), _cdr_string("wörld")])
    with omx.robot.open(tmp_path / "n.mcap", reader="mcap", options={"topics": ["/notes"], **options}) as ds:
        assert ds.sql(f'SELECT "{name}" AS t FROM frames ORDER BY index').to_pydict() == {"t": ["hello", "wörld"]}
        assert ds.info["features"][name]["dtype"] == "string"


@pytest.mark.parametrize("le", [True, False])
@pytest.mark.parametrize("dheader", [True, False])
@pytest.mark.parametrize("names", [["", *(f"j{i}" for i in range(1, 8))], ["a"], [], ["left_arm", "b", "", "dd"], ["x" * n for n in range(4)]])
def test_joint_names_with_and_without_their_length_prefix(omx, tmp_path, names, dheader, le):
    pos = [float(i + 1) for i in range(len(names) or 3)]
    _bag(tmp_path / "j.mcap", "sensor_msgs/msg/JointState", "/joint_states",
         [encode_joint_state_cdr(T0, names, pos, vel=pos[::-1], little_endian=le, xcdr2=True, dheader_names=dheader)] * 2)
    got = omx.robot.read_mcap(tmp_path / "j.mcap", "/joint_states").to_pydict()
    assert got["position"] == [pos] * 2 and got["velocity"] == [pos[::-1]] * 2
