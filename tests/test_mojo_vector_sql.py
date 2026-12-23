"""F-225: nearest-k in SQL over a VECTOR column, against DuckDB and a NumPy brute force.

`ORDER BY dot(v, ?) DESC LIMIT k` (rows) and `max(dot(v, ?)) ... GROUP BY g` (each group's best row) with WHERE on ordinary columns,
any select list, the query vector a bound parameter (mojo/tools/sql_probe.mojo `--param`). Vectors are small integers, so every dot
product is exact in float32 whatever the order of the sum: the engine (CPU, GPU, GPU over an attached DeviceTable) and DuckDB
(`list_dot_product`, ties broken by the lower row id / the first group, the engine's rule) must agree exactly."""
import json
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import oracle_connection
from test_mojo_sql import probe  # noqa: F401  (the session fixture that builds sql_probe)

HAS_GPU = shutil.which("nvidia-smi") is not None
DEVICES = ["cpu", "gpu", "attach"] if HAS_GPU else ["cpu"]
N = 5000
D = 24


def run(probe, sql, path, params=(), device="cpu", expect_error=False):
    cmd = [str(probe), "--mode", "table"]
    for q in params:
        cmd += ["--param", ",".join(repr(float(x)) for x in q)]
    if device == "attach":
        cmd += ["--device", "gpu", "--attach"]
    else:
        cmd += ["--device", device]
    cmd += [sql, f"t={path}"]
    p = subprocess.run(cmd, capture_output=True)
    text = p.stdout.decode("utf-8")
    out = json.loads(text) if text.strip() else {"error": "no output: " + p.stderr.decode("utf-8", "replace")[-400:]}
    if "error" in out and not expect_error:
        raise AssertionError(f"the probe failed on `{sql}`: {out['error']}")
    if expect_error:
        assert "error" in out, out
    return out


def run_any(probe, sql, path, q, device):
    """The rows, or the error's message."""
    try:
        return run(probe, sql, path, [q], device)["rows"]
    except AssertionError as e:
        return str(e)


def values(out):
    rows = []
    for r in out["rows"]:
        row = []
        for c, v in zip(out["columns"], r):
            if c["kind"] == "FLOAT" and isinstance(v, str) and v.startswith("0x"):
                v = float(np.frombuffer(int(v, 16).to_bytes(8, "little"), dtype=np.float64)[0])
            row.append(v)
        rows.append(row)
    return rows


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    rng = np.random.default_rng(11)
    vecs = rng.integers(-3, 4, size=(N, D)).astype(np.float32)
    episode = np.repeat(np.arange(N // 25), 25)                      # 200 episodes of 25 rows, in row order
    robot = np.array(["aloha", "koch", "so100"])[rng.integers(0, 3, N)]
    null_rows = set(range(7, N, 97))
    arr = pa.array([None if i in null_rows else vecs[i].tolist() for i in range(N)], pa.list_(pa.float32()))   # (pyarrow writes NULL rows of a list, not of a fixed_size_list)
    t = pa.table({"id": pa.array(np.arange(N), pa.int64()), "episode": pa.array(episode, pa.int64()),
                  "ep_name": pa.array([f"e{e:04d}" for e in episode]), "robot": pa.array(robot), "v": arr,
                  "w": pa.array(rng.integers(0, 100, N), pa.int64())})
    path = tmp_path_factory.mktemp("vec") / "pool.parquet"
    pq.write_table(t, path, row_group_size=1500)
    con = oracle_connection()
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{path}')")
    return dict(path=path, vecs=vecs, null=null_rows, episode=episode, robot=robot, con=con)


def query_vectors(seed):
    rng = np.random.default_rng(seed)
    return rng.integers(-3, 4, size=D).astype(np.float32)


def duck(pool, sql, q):
    return [list(r) for r in pool["con"].execute(sql, [q.astype(np.float64).tolist()]).fetchall()]


ROW_CASES = [
    # (engine SQL, DuckDB SQL), $1 is the query vector in DuckDB
    ("SELECT id, dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 10",
     "SELECT id, list_dot_product(v, $1::FLOAT[]) AS s FROM t WHERE v IS NOT NULL ORDER BY s DESC, id LIMIT 10"),
    ("SELECT id, robot, dot(v, ?) AS s FROM t WHERE robot = 'koch' AND w < 60 ORDER BY s DESC LIMIT 25",
     "SELECT id, robot, list_dot_product(v, $1::FLOAT[]) AS s FROM t WHERE robot = 'koch' AND w < 60 AND v IS NOT NULL ORDER BY s DESC, id LIMIT 25"),
    ("SELECT id FROM t WHERE episode BETWEEN 10 AND 40 ORDER BY dot(v, ?) DESC LIMIT 1",
     "SELECT id FROM t WHERE episode BETWEEN 10 AND 40 AND v IS NOT NULL ORDER BY list_dot_product(v, $1::FLOAT[]) DESC, id LIMIT 1"),
    ("SELECT id, w * 2 + 1 AS ww, 1 - dot(v, ?) AS dist FROM t WHERE id % 3 <> 0 ORDER BY dot(v, ?) DESC LIMIT 512",
     "SELECT id, w * 2 + 1 AS ww, 1 - list_dot_product(v, $1::FLOAT[]) AS dist FROM t WHERE id % 3 <> 0 AND v IS NOT NULL ORDER BY list_dot_product(v, $1::FLOAT[]) DESC, id LIMIT 512"),
    ("SELECT id, dot(v, ?) FROM t ORDER BY 2 DESC LIMIT 7 OFFSET 5",
     "SELECT id, list_dot_product(v, $1::FLOAT[]) FROM t WHERE v IS NOT NULL ORDER BY 2 DESC, id LIMIT 7 OFFSET 5"),
    ("SELECT id FROM t WHERE robot = 'nobody' ORDER BY dot(v, ?) DESC LIMIT 5",
     "SELECT id FROM t WHERE robot = 'nobody' ORDER BY list_dot_product(v, $1::FLOAT[]) DESC LIMIT 5"),
]


def same_rows(got, want):
    assert len(got) == len(want), (len(got), len(want))
    for g, w in zip(got, want):
        assert len(g) == len(w)
        for a, b in zip(g, w):
            if isinstance(b, float):
                assert a == pytest.approx(b, abs=1e-6), (got[:5], want[:5])
            else:
                assert a == b, (g, w)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", range(len(ROW_CASES)))
def test_rows_equal_duckdb(probe, pool, case, device):
    sql, oracle = ROW_CASES[case]
    for seed in (1, 2):
        q = query_vectors(seed)
        nq = sql.count("?")
        out = run(probe, sql, pool["path"], [q] * nq, device)
        same_rows(values(out), duck(pool, oracle, q))
        notes = " ".join(out["notes"])
        assert ("nearest-k on the GPU" if device != "cpu" else "nearest-k on the CPU") in notes, notes


GROUP_CASES = [
    ("SELECT episode, max(dot(v, ?)) AS s FROM t GROUP BY episode ORDER BY s DESC LIMIT 5",
     "SELECT episode, max(list_dot_product(v, $1::FLOAT[])) AS s FROM t WHERE v IS NOT NULL GROUP BY episode ORDER BY s DESC, episode LIMIT 5"),
    ("SELECT ep_name, max(dot(v, ?)) AS s FROM t WHERE robot <> 'aloha' GROUP BY ep_name ORDER BY s DESC LIMIT 40",
     "SELECT ep_name, max(list_dot_product(v, $1::FLOAT[])) AS s FROM t WHERE robot <> 'aloha' AND v IS NOT NULL GROUP BY ep_name ORDER BY s DESC, ep_name LIMIT 40"),
    ("SELECT max(dot(v, ?)) AS best, episode FROM t WHERE w >= 50 GROUP BY episode ORDER BY best DESC LIMIT 200",
     "SELECT max(list_dot_product(v, $1::FLOAT[])) AS best, episode FROM t WHERE w >= 50 AND v IS NOT NULL GROUP BY episode ORDER BY best DESC, episode LIMIT 200"),
]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("case", range(len(GROUP_CASES)))
def test_best_row_per_group_equals_duckdb(probe, pool, case, device):
    sql, oracle = GROUP_CASES[case]
    for seed in (3, 4):
        q = query_vectors(seed)
        out = run(probe, sql, pool["path"], [q], device)
        same_rows(values(out), duck(pool, oracle, q))


def brute(pool, q, k, keep):
    s = pool["vecs"] @ q
    ids = [i for i in range(N) if keep(i) and i not in pool["null"]]
    ids.sort(key=lambda i: (-s[i], i))
    return [[i, float(s[i])] for i in ids[:k]]


@pytest.mark.parametrize("device", DEVICES)
def test_ties_go_to_the_lower_row_like_a_brute_force(probe, pool, device):
    q = np.zeros(D, np.float32)
    q[0] = 1.0                                                      # scores -3..3: thousands of ties
    out = run(probe, "SELECT id, dot(v, ?) AS s FROM t WHERE robot = 'so100' ORDER BY s DESC LIMIT 300", pool["path"], [q], device)
    assert values(out) == brute(pool, q, 300, lambda i: pool["robot"][i] == "so100")


@pytest.mark.parametrize("device", DEVICES)
def test_vector_column_in_the_select_list_comes_back(probe, pool, device):
    q = query_vectors(9)
    out = run(probe, "SELECT id, v, dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 4", pool["path"], [q], device)
    assert [c["kind"] for c in out["columns"]] == ["INT", "VECTOR", "FLOAT"]
    assert [c["name"] for c in out["columns"]] == ["id", "v", "s"]
    for r in out["rows"]:
        assert r[1] == pool["vecs"][r[0]].astype(np.float64).tolist()
    star = run(probe, "SELECT * FROM t ORDER BY dot(v, ?) DESC LIMIT 4", pool["path"], [q], device)
    assert [c["name"] for c in star["columns"]] == ["id", "episode", "ep_name", "robot", "v", "w"]
    assert [r[0] for r in star["rows"]] == [r[0] for r in out["rows"]]


def test_explain_says_which_path_runs(probe, pool):
    q = query_vectors(5)
    out = run(probe, "EXPLAIN SELECT id FROM t WHERE robot = 'koch' ORDER BY dot(v, ?) DESC LIMIT 3", pool["path"], [q], "cpu")
    plan = out["explain"]
    assert "Nearest-k (F-225)" in plan and "VEC_ROWS" in plan and "search: CPU" in plan and "WHERE robot = 'koch'" in plan, plan
    out = run(probe, "EXPLAIN SELECT episode, max(dot(v, ?)) s FROM t GROUP BY episode ORDER BY s DESC LIMIT 3", pool["path"], [q], "cpu")
    assert "VEC_GROUP_MAX" in out["explain"] and "groups of `episode`" in out["explain"]
    if HAS_GPU:
        out = run(probe, "EXPLAIN SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 3", pool["path"], [q], "attach")
        assert "search: GPU" in out["explain"] and "attached DeviceTable" in out["explain"], out["explain"]
        out = run(probe, "EXPLAIN SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 3", pool["path"], [q], "auto")
        assert "search: CPU" in out["explain"] and "AUTO" in out["explain"], out["explain"]     # 5,000 rows, nothing attached


REFUSALS = [
    ("SELECT id FROM t ORDER BY dot(v, ?) ASC LIMIT 3", 1, "DESC"),
    ("SELECT id FROM t ORDER BY dot(v, ?) DESC", 1, "LIMIT k"),
    ("SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 513", 1, "at most 512"),
    ("SELECT id FROM t ORDER BY dot(w, ?) DESC LIMIT 3", 1, "not a VECTOR"),
    ("SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 3", 0, "has no value"),
    ("SELECT id, dot(v, ?) FROM t WHERE dot(v, ?) > 1 ORDER BY 2 DESC LIMIT 3", 2, "dot(v, ?) is read only by nearest-k"),
    ("SELECT id, count(*) FROM t ORDER BY dot(v, ?) DESC LIMIT 3", 1, "not aggregates"),
    ("SELECT episode, count(*), max(dot(v, ?)) s FROM t GROUP BY episode ORDER BY s DESC LIMIT 3", 1, "other aggregates"),
    ("SELECT id, dot(v, ?) FROM t ORDER BY id LIMIT 3", 1, "dot(v, ?) is read only by nearest-k"),
    ("SELECT v FROM t WHERE id < 3", 0, "column `v` is a VECTOR"),
    ("SELECT id FROM t WHERE v IS NULL ORDER BY dot(v, ?) DESC LIMIT 3", 1, "column `v` is a VECTOR"),
    ("SELECT a.id FROM t a JOIN t b ON a.id = b.id ORDER BY dot(a.v, ?) DESC LIMIT 3", 1, "one table"),
    # F-224 review: join and IN keys are bound without value(); a VECTOR key was refused only because K_NULL shared VECTOR's number
    ("SELECT a.id FROM t a JOIN t b ON a.v = b.id", 0, "column `v` is a VECTOR"),
    ("SELECT a.id FROM t a JOIN t b USING (v)", 0, "column `v` is a VECTOR"),
    ("SELECT id FROM t WHERE id IN (SELECT v FROM t)", 0, "column `v` is a VECTOR"),
    ("SELECT id, dot(x.v, ?) AS s FROM t ORDER BY s DESC LIMIT 3", 1, "no table `x`"),
    ("SELECT id AS s, dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 3", 1, "ambiguous"),
]


@pytest.mark.parametrize("sql,nparams,words", REFUSALS)
def test_refusals_say_what_is_supported(probe, pool, sql, nparams, words):
    out = run(probe, sql, pool["path"], [query_vectors(1)] * nparams, "cpu", expect_error=True)
    assert words in out["error"], out["error"]


def test_a_query_vector_of_the_wrong_size_is_refused(probe, pool):
    out = run(probe, "SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 3", pool["path"], [np.ones(D + 1, np.float32)], "cpu", expect_error=True)
    assert "has 25 values" in out["error"] and "VECTOR of 24" in out["error"], out["error"]


def test_a_qualified_dot_column_names_its_table(probe, pool):
    q = query_vectors(2)
    a = run(probe, "SELECT id, dot(t.v, ?) AS s FROM t ORDER BY s DESC LIMIT 5", pool["path"], [q], "cpu")
    b = run(probe, "SELECT id, dot(x.v, ?) AS s FROM t x ORDER BY s DESC LIMIT 5", pool["path"], [q], "cpu")
    c = run(probe, "SELECT id, dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 5", pool["path"], [q], "cpu")
    assert values(a) == values(b) == values(c)


def test_exists_reads_no_vector(probe, pool):
    """EXISTS asks only whether rows come back: `SELECT *` over a table with a VECTOR is not read (DuckDB accepts it)."""
    out = run(probe, "SELECT id FROM t WHERE EXISTS (SELECT * FROM t u) ORDER BY id LIMIT 3", pool["path"])
    assert values(out) == [[0], [1], [2]]
    out = run(probe, "SELECT id FROM t WHERE NOT EXISTS (SELECT * FROM t u WHERE u.id < 0) ORDER BY id LIMIT 2", pool["path"])
    assert values(out) == [[0], [1]]


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_query_vector_holding_nan_or_infinity_is_refused(probe, pool, bad):
    q = query_vectors(1).astype(np.float64)
    q[3] = bad
    out = run(probe, "SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 3", pool["path"], [q], "cpu", expect_error=True)
    assert ("NaN" if bad != bad else "infinity") in out["error"], out["error"]


@pytest.fixture(scope="module")
def specials(tmp_path_factory):
    inf, nan = float("inf"), float("nan")
    rows = [[1, 0], [nan, 1], [inf, 0], [-inf, 0], [inf, -inf], [0, 1], [2, -1]]
    t = pa.table({"id": pa.array(range(len(rows)), pa.int64()), "g": pa.array([0, 0, 1, 1, 2, 2, 3], pa.int64()),
                  "v": pa.array(rows, pa.list_(pa.float32(), 2))})
    path = tmp_path_factory.mktemp("vec") / "specials.parquet"
    pq.write_table(t, path)
    return path


@pytest.mark.parametrize("device", DEVICES)
def test_nan_and_minus_infinity_scores_never_answer(probe, specials, device):
    """Documented (docs §8d): a row whose score is NaN (a NaN in its vector, or inf - inf) or -inf never answers, on every device; +inf ranks
    first. DuckDB would rank NaN first and -inf last: the engine leaves both out (-inf is also the mark of a row filtered out)."""
    out = run(probe, "SELECT id, dot(v, ?) AS s FROM t ORDER BY s DESC LIMIT 10", specials, [[1.0, 1.0]], device)
    assert values(out) == [[2, float("inf")], [0, 1.0], [5, 1.0], [6, 1.0]]
    out = run(probe, "SELECT g, max(dot(v, ?)) AS s FROM t GROUP BY g ORDER BY s DESC LIMIT 10", specials, [[1.0, 1.0]], device)
    assert values(out) == [[1, float("inf")], [0, 1.0], [2, 1.0], [3, 1.0]]


def test_explain_says_which_rows_never_answer(probe, pool):
    out = run(probe, "EXPLAIN SELECT id FROM t ORDER BY dot(v, ?) DESC LIMIT 3", pool["path"], [query_vectors(1)], "cpu")
    assert "NULL vector never answer" in out["explain"] and "NaN or -inf" in out["explain"], out["explain"]


@pytest.mark.parametrize("device", DEVICES)
def test_a_second_per_group_query_answers_the_same(probe, pool, device):
    """The group layout is kept with the table after the first per-group query (and on the DeviceTable): the repeats answer the same."""
    q = query_vectors(4)
    sql = "SELECT episode, max(dot(v, ?)) AS s FROM t WHERE w < 70 GROUP BY episode ORDER BY s DESC LIMIT 20"
    once = run(probe, sql, pool["path"], [q], device)
    cmd = [str(probe), "--mode", "table", "--param", ",".join(repr(float(x)) for x in q)]
    cmd += ["--device", "gpu", "--attach"] if device == "attach" else ["--device", device]
    p = subprocess.run(cmd + ["--repeat", "3", sql, f"t={pool['path']}"], capture_output=True)
    again = json.loads(p.stdout.decode("utf-8"))
    assert values(again) == values(once)


# ---- F-273: the WHERE of a nearest-k query runs on the GPU when its table is attached there -----------------------------------------

BIG = 300_011                                            # past the GPU filter's 262,144 rows, and not a whole number of bitmap words


@pytest.fixture(scope="module")
def big(tmp_path_factory):
    import datetime
    from decimal import Decimal
    rng = np.random.default_rng(5)
    vecs = rng.integers(-9, 10, size=(BIG, 4)).astype(np.float32)
    n10 = rng.random(BIG) < 0.1
    day0 = datetime.date(2020, 1, 1)
    t = pa.table({
        "id": pa.array(np.arange(BIG), pa.int64()),
        "g": pa.array(np.arange(BIG) // 50, pa.int64()),
        "i": pa.array(rng.integers(-50, 50, BIG), pa.int64(), mask=n10),
        "huge": pa.array(rng.integers(3 * 10**9, 4 * 10**9, BIG), pa.int64()),
        "m": pa.array([Decimal(int(x)) / 100 for x in rng.integers(-5000, 5000, BIG)], pa.decimal128(9, 2)),
        "day": pa.array([day0 + datetime.timedelta(days=int(x)) for x in rng.integers(0, 900, BIG)], pa.date32()),
        "word": pa.array(np.array(["aloha", "koch", "so100", "Koch"])[rng.integers(0, 4, BIG)], mask=n10),
        "f": pa.array(rng.random(BIG)),
        "v": pa.array([None if r % 101 == 3 else x for r, x in enumerate(vecs.tolist())], pa.list_(pa.float32()))})
    path = tmp_path_factory.mktemp("vecbig") / "big.parquet"
    pq.write_table(t, path)
    con = oracle_connection()
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_parquet('{path}')")
    return dict(path=path, con=con)


BIG_WHERE = [                                            # (condition, runs on the GPU: None when it does not matter)
    ("i = 7", True), ("i < 0 AND m >= 1.25", True), ("i IS NULL OR id >= 299990", True), ("i IS NOT NULL AND NOT (i % 3 = 0)", True),
    ("day BETWEEN DATE '2020-03-01' AND DATE '2020-03-09'", True), ("word = 'koch'", None), ("word IN ('aloha', 'so100') AND i > 45", None),
    ("f < 0.001", False), ("id = 300010", True), ("id < 0", True), ("id >= 0", True)]


@pytest.mark.parametrize("where,on_gpu", BIG_WHERE)
def test_a_where_on_the_gpu_keeps_the_rows_duckdb_keeps(probe, big, where, on_gpu):  # noqa: F811
    q = np.array([3, -1, 2, 5], dtype=np.float32)
    want = [list(r) for r in big["con"].execute(
        f"SELECT id, list_dot_product(v, $1::FLOAT[]) AS s FROM t WHERE ({where}) AND v IS NOT NULL ORDER BY s DESC, id LIMIT 300", [q.tolist()]).fetchall()]
    kept = big["con"].execute(f"SELECT count(*) FROM t WHERE ({where}) AND v IS NOT NULL").fetchone()[0]
    for device in DEVICES:
        out = run(probe, f"SELECT id, dot(v, ?) AS s FROM t WHERE {where} ORDER BY s DESC LIMIT 300", big["path"], [q], device)
        same_rows(values(out), want)
        assert any(f"{kept:,} of {BIG:,} rows searchable" in n for n in out["notes"]), out["notes"]
        ran = [n for n in out["notes"] if n.startswith("filter: ran on the ")]
        assert len(ran) == 1 and not any(n.startswith("filter: device") for n in out["notes"]), out["notes"]
        if device != "attach":
            assert "on the CPU" in ran[0]
        elif on_gpu is not None:
            assert ("on the GPU" in ran[0]) == on_gpu, ran


@pytest.mark.skipif(not HAS_GPU, reason="needs a GPU")
def test_a_where_on_the_gpu_in_the_group_units_and_past_int64(probe, big):  # noqa: F811
    q = np.array([3, -1, 2, 5], dtype=np.float32)
    for sql in ("SELECT g, max(dot(v, ?)) AS s FROM t WHERE i = 7 GROUP BY g ORDER BY s DESC LIMIT 40",
                "SELECT g, dot(mean_by(v, g), ?) AS s FROM t WHERE i > 20 ORDER BY s DESC LIMIT 40"):
        cpu, gpu = (run(probe, sql, big["path"], [q], d) for d in ("cpu", "attach"))
        assert any("filter: ran on the GPU" in n for n in gpu["notes"])
        same_rows(values(gpu), values(cpu))
    sql = "SELECT id FROM t WHERE huge * huge > 5 ORDER BY dot(v, ?) DESC LIMIT 3"
    cpu, gpu = (run(probe, sql, big["path"], [q], d, expect_error=True)["error"] for d in ("cpu", "attach"))
    assert cpu == gpu, "a value past 64 bits is the same error on both"
    for first in ("id < 0", "id = 5", "i = 7", "id >= 0 AND i > 48"):          # only rows an earlier AND ruled out overflow: the CPU has the last word
        sql = f"SELECT id FROM t WHERE {first} AND huge * id * 10000 > 5 ORDER BY dot(v, ?) DESC LIMIT 3"
        cpu, gpu = (run_any(probe, sql, big["path"], q, d) for d in ("cpu", "attach"))
        assert cpu == gpu, first


@pytest.mark.skipif(not HAS_GPU, reason="needs a GPU")
def test_explain_says_where_the_filter_runs(probe, big, pool):  # noqa: F811
    """On the GPU only for a table that is attached and large enough; the run's note agrees."""
    may = "on the GPU when its programs run the condition"
    for data, cond, device, gpu in ((big, "i = 7", "attach", True), (big, "i = 7", "gpu", False), (big, "i = 7", "cpu", False), (pool, "w = 7", "attach", False)):
        q = [np.ones(4 if data is big else D, dtype=np.float32)]
        sql = f"SELECT id FROM t WHERE {cond} ORDER BY dot(v, ?) DESC LIMIT 3"
        assert (may in run(probe, "EXPLAIN " + sql, data["path"], q, device)["explain"]) == gpu, (cond, device)
        assert any("filter: ran on the GPU" in n for n in run(probe, sql, data["path"], q, device)["notes"]) == gpu, (cond, device)
