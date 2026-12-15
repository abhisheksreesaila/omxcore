"""F-191: `mx sql --device cpu|gpu|auto` and the JSON `device` field. DuckDB is the oracle for the values; the notes and `device` say which device ran.

AUTO (the default) answers on the CPU unless the table has `--gpu-min-rows` rows (1,000,000 by default); `--device cpu` never touches the GPU;
`--device gpu` runs the single-table integer / DECIMAL aggregates the GPU programs run and says why anything else ran on the CPU. The tables are tiny
(the GPUs are shared): the threshold is lowered with `--gpu-min-rows 0` instead of building a big table. The GPU checks skip when the machine has no GPU.
"""
import duckdb
import pytest

from mx_oracle import check, mx_binary, run_mx


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = tmp_path_factory.mktemp("f191") / "t.csv"
    rows = ["region,qty,price,f"]
    s = 12345
    for i in range(400):
        s = (s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        v = (s >> 33) % 1000
        qty = "" if i % 13 == 4 else str(v % 11 - 3)
        rows.append(f"{['west', 'east', 'north', 'south'][(s >> 20) % 4]},{qty},{v * 7 - 2000},{v / 3 + 0.123456789012}")
    path.write_text("\n".join(rows) + "\n")
    con = duckdb.connect()
    con.execute(f"CREATE TABLE t AS SELECT * FROM read_csv('{path}')")
    return path, con


AGG = "SELECT region, sum(qty), count(*), min(price), max(price) FROM t WHERE qty > 1 GROUP BY region ORDER BY region"


def notes_of(res):
    return "\n".join(res["notes"])


@pytest.fixture(scope="module")
def has_gpu(mx, data):
    res = run_mx(mx, ["sql", "--device", "gpu", "SELECT sum(price) FROM t"], files={"t": data[0]})
    return res["device"] == "gpu"


def test_default_is_auto_and_a_small_table_runs_on_the_cpu_saying_why(mx, data):
    path, con = data
    res = check(mx, AGG, con, files={"t": path}, ordered=True)
    assert res["device"] == "cpu"
    assert "device: CPU (AUTO: the table has 400 rows, under the 1000000 AUTO runs on the GPU)" in res["notes"]


def test_device_cpu_never_touches_the_gpu(mx, data):
    """Checks the answer, `device` and the note. It cannot prove that no GPU context was created (there is no counter for that); the code path is that
    `_pick_device` returns before anything GPU-side when the device is CPU."""
    path, con = data
    res = check(mx, AGG, con, files={"t": path}, ordered=True, extra=("--device", "cpu", "--gpu-min-rows", "0"))
    assert res["device"] == "cpu"
    assert "device: CPU (device CPU was asked for)" in res["notes"]


import platform
import sys

IS_APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"


def test_device_gpu_runs_the_aggregates_and_equals_duckdb(mx, data, has_gpu):
    if not has_gpu:
        pytest.skip("no GPU on this machine")
    path, con = data
    for sql in [AGG,
                "SELECT sum(price * qty), count(qty), count(*) FROM t",
                "SELECT region, sum(CASE WHEN qty > 4 THEN price ELSE 0 END), max(qty) FROM t GROUP BY region ORDER BY region",
                "SELECT qty, sum(price) FROM t WHERE price BETWEEN 0 AND 3000 AND region <> 'west' GROUP BY qty ORDER BY qty"]:
        res = check(mx, sql, con, files={"t": path}, ordered=True, extra=("--device", "gpu"))
        assert res["device"] == "gpu", notes_of(res)
        if IS_APPLE_SILICON:
            assert (
                "device: GPU (GPU asked for, unified memory zero-copy)" in res["notes"]
                or "device: GPU (GPU asked for, the table uploaded for this query)" in res["notes"]
            ), notes_of(res)
        else:
            assert "device: GPU (GPU asked for, the table uploaded for this query)" in res["notes"]


def test_auto_stays_on_the_cpu_without_a_resident_table(mx, data, has_gpu):
    """On discrete GPUs, uploading per query is slower than CPU, so AUTO stays on CPU without an attached DeviceTable.
    On Apple Silicon unified memory, Metal JIT reads host tables zero-copy directly on the GPU."""
    path, con = data
    res = check(mx, AGG, con, files={"t": path}, ordered=True, extra=("--gpu-min-rows", "0"))
    if IS_APPLE_SILICON and has_gpu:
        assert res["device"] == "gpu", notes_of(res)
        assert "device: GPU (AUTO, unified memory zero-copy)" in res["notes"], notes_of(res)
    else:
        assert res["device"] == "cpu"
        assert any(n.startswith("device: CPU (AUTO: no table resident on the GPU") for n in res["notes"]), notes_of(res)


def test_what_the_gpu_programs_do_not_run_stays_on_the_cpu_with_the_reason(mx, data):
    path, con = data
    res = check(mx, "SELECT region, max(f) FROM t GROUP BY region ORDER BY region", con, files={"t": path}, ordered=True, extra=("--device", "gpu"))
    assert res["device"] == "cpu"
    assert any(n.startswith("device: CPU (GPU asked for; a FLOAT") for n in res["notes"]), notes_of(res)
    res = check(mx, AGG, con, files={"t": path}, ordered=True, extra=("--device", "gpu", "--group", "hashed"))
    assert res["device"] == "cpu"
    assert any(n.startswith("device: CPU (GPU asked for; hashed groups") for n in res["notes"]), notes_of(res)


# ---- F-216: a forced GPU pays only for what runs on the GPU, and says what did ----------------------------------------------------------------------

@pytest.fixture(scope="module")
def star(tmp_path_factory):
    """A fact table of 200,000 rows (past the 65,536 rows that make a filtered join side counted first) and a 25-row dimension, as Parquet."""
    d = tmp_path_factory.mktemp("f216")
    con = duckdb.connect()
    con.execute("CREATE TABLE f AS SELECT i AS id, i % 25 AS k, (i * 7919) % 1000 AS v FROM range(200000) r(i)")
    con.execute("CREATE TABLE d AS SELECT i AS k, 'n' || i AS name FROM range(25) r(i)")
    files = {}
    for t in ("f", "d"):
        files[t] = d / f"{t}.parquet"
        con.execute(f"COPY {t} TO '{files[t]}' (FORMAT parquet)")
    return files, con


def best_ms(mx, sql, files, device):
    return min(float(run_mx(mx, ["sql", "--max-rows", "0", "--stream", "never", "--device", device, sql], files=files)["ms"]) for _ in range(3))


def test_a_forced_gpu_join_costs_what_the_cpu_costs(mx, star, has_gpu):
    """A join runs on the CPU, so `--device gpu` must not upload its sides to the GPU to count or filter them (the 2026-11-12 night run: SF1 r17,
    customer JOIN nation, 167 ms against 1.1 ms on the CPU device). The sides' sub-queries plan as AUTO: the GPU only for a table already on it."""
    if not has_gpu:
        pytest.skip("no GPU")
    files, con = star
    q = "SELECT DISTINCT name FROM f JOIN d ON f.k = d.k WHERE v < 600 ORDER BY name"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "gpu"))
    assert "device: CPU (GPU asked for; a join runs on the CPU)" in res["notes"], notes_of(res)
    cpu, gpu = best_ms(mx, q, files, "cpu"), best_ms(mx, q, files, "gpu")
    assert gpu <= 3 * cpu + 30, f"forced GPU {gpu:.1f} ms against the CPU's {cpu:.1f} ms: the join's sides went to the GPU"


def test_a_forced_gpu_says_which_earlier_steps_ran_on_the_gpu(mx, star, has_gpu):
    """A CTE read twice is materialized: its aggregate runs on the GPU when the GPU is forced, and the join that reads it runs on the CPU. The device note
    used to describe only the last stage ("device: CPU"), hiding the GPU work and its upload (TPC-H Q15 in the night run)."""
    if not has_gpu:
        pytest.skip("no GPU")
    files, con = star
    q = "WITH r AS (SELECT k, sum(v) AS s FROM f GROUP BY k) SELECT a.k, a.s FROM r a JOIN r b ON a.k = b.k WHERE b.s > 0 ORDER BY a.k"
    res = check(mx, q, con, files=files, ordered=True, extra=("--device", "gpu"))
    dev = [n for n in res["notes"] if n.startswith("device: ")]
    assert len(dev) == 1 and dev[0].startswith("device: CPU (GPU asked for; ") and dev[0].endswith("); 1 earlier step ran on the GPU"), notes_of(res)
    cpu = check(mx, q, con, files=files, ordered=True, extra=("--device", "cpu"))
    assert [n for n in cpu["notes"] if n.startswith("device: ")] == ["device: CPU (device CPU was asked for)"]
