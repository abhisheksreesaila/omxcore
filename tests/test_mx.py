"""F-151: the `mx` agent command line (build/mx), checked as a user runs it: arguments in, JSON / text / files out, exit codes.

Answers are compared with DuckDB through tests/mx_oracle.py (typed values, exact decimals); the rest checks the shape an agent
reads: the JSON keys, errors with line / column / hint and exit 1, usage errors with exit 2, output formats, `schema`, `explain`.
"""
import csv
import datetime
import io
import json
import re
import struct
import subprocess
from decimal import Decimal

import duckdb
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mx_oracle import check, mx_binary, run_mx, typed_rows


@pytest.fixture(scope="session")
def mx():
    return mx_binary()


@pytest.fixture(scope="session")
def con():
    return duckdb.connect()


@pytest.fixture(scope="session")
def files(tmp_path_factory, con):
    d = tmp_path_factory.mktemp("mxdata")
    con.execute("""create table src as select i as id, (i % 7)::bigint as k,
        case when i % 11 = 0 then null else ((i * 37) % 100000)::decimal(12,2) end as d,
        date '2020-01-01' + (i % 400)::int as dt,
        case i % 5 when 0 then 'a b' when 1 then 'Q"uo\\te' when 2 then 'new' || chr(10) || 'line' when 3 then 'ünï' else null end as s,
        i % 3 = 0 as b
        from range(0, 5000) r(i)""")
    pq_path = d / "t.parquet"
    pq.write_table(con.execute("select * from src").to_arrow_table(), pq_path, row_group_size=700)
    csv_path = d / "c.csv"
    con.execute(f"copy (select id, k, s from src where s is not null and s not like '%' || chr(10) || '%') to '{csv_path}' (header)")
    return {"parquet": pq_path, "csv": csv_path, "dir": d}


QUERIES = [
    "SELECT count(*), sum(d), min(dt), max(dt), avg(d), count(s) FROM t",
    "SELECT k, count(*), sum(d), avg(d) FROM t GROUP BY k ORDER BY k",
    "SELECT s, count(*) c FROM t GROUP BY s ORDER BY c DESC, s",
    "SELECT b, k, max(dt), count(d) FROM t GROUP BY b, k",
    "SELECT k, sum(d) s FROM t GROUP BY k HAVING sum(d) > 1000000 ORDER BY k",
    "SELECT k % 3 m, count(*) FROM t WHERE d IS NOT NULL AND s <> 'ünï' GROUP BY k % 3",
    "SELECT count(*), avg(d) / 0, sum(id) // 0 FROM t",
    "SELECT k, quantile_disc(dt, 0.5), count(DISTINCT s) FROM t GROUP BY k",
]


@pytest.mark.parametrize("sql", QUERIES)
def test_a_query_equals_duckdb_by_table_name_and_by_file_name(mx, con, files, sql):
    check(mx, sql, con, files={"t": files["parquet"]}, duck_sql=sql.replace("FROM t", f"FROM read_parquet('{files['parquet']}')"))
    quoted = sql.replace("FROM t", f"FROM '{files['parquet']}'")
    check(mx, quoted, con, duck_sql=quoted)


@pytest.mark.parametrize("sql", QUERIES[:4])
def test_streaming_and_reading_whole_give_the_same_answer(mx, con, files, sql):
    want = sql.replace("FROM t", f"FROM read_parquet('{files['parquet']}')")
    streamed = check(mx, sql, con, files={"t": files["parquet"]}, duck_sql=want, extra=["--stream", "always"])
    whole = check(mx, sql, con, files={"t": files["parquet"]}, duck_sql=want, extra=["--stream", "never"])
    assert any("streamed a row group at a time (8 row groups, 5000 rows)" in n for n in streamed["notes"]), streamed["notes"]
    assert any("read into memory (5000 rows" in n for n in whole["notes"]), whole["notes"]


def test_a_parquet_file_over_a_quarter_of_memory_streams(mx, files):
    size = files["parquet"].stat().st_size
    small = run_mx(mx, ["sql", "SELECT count(*) FROM t", "--memory", str(size * 3)], {"t": files["parquet"]})
    big = run_mx(mx, ["sql", "SELECT count(*) FROM t", "--memory", str(size * 5)], {"t": files["parquet"]})
    assert small["rows"] == [[5000]] and any("streamed" in n for n in small["notes"]), small["notes"]
    assert big["rows"] == [[5000]] and any("read into memory" in n for n in big["notes"]), big["notes"]


def test_a_csv_file_is_read_by_name(mx, con, files):
    path = files["csv"]
    sql = f"SELECT k, count(*), min(id), max(s) FROM '{path}' GROUP BY k"
    check(mx, sql, con, duck_sql=sql)


def test_the_json_shape(mx, files):
    out = run_mx(mx, ["sql", "SELECT k, sum(d) total, min(dt) first_day FROM t GROUP BY k ORDER BY k LIMIT 2"], {"t": files["parquet"]})
    assert list(out) == ["columns", "rows", "row_count", "truncated", "ms", "device", "notes"]
    assert out["columns"] == [{"name": "k", "kind": "INT", "scale": 0}, {"name": "total", "kind": "DECIMAL", "scale": 2},
                              {"name": "first_day", "kind": "DATE", "scale": 0}]
    assert out["row_count"] == 2 and out["truncated"] is False and out["device"] == "cpu"
    assert isinstance(out["ms"], Decimal) and all(isinstance(n, str) for n in out["notes"])
    k0 = out["rows"][0]
    assert k0[0] == 0 and isinstance(k0[1], Decimal) and k0[2] == "2020-01-01"


def test_decimals_are_exact_number_text_and_text_is_escaped(mx, files):
    p = subprocess.run([str(mx), "sql", "SELECT s, sum(d) FROM t GROUP BY s ORDER BY s", "-t", f"t={files['parquet']}"], capture_output=True)
    raw = p.stdout.decode("utf-8")
    assert '"Q\\"uo\\\\te"' in raw and '"new\\nline"' in raw and '"ünï"' in raw
    assert json.loads(raw)["rows"][-1][0] is None                                    # NULL text sorts last
    assert re.search(r",\d+\.\d\d\]", raw) and not re.search(r',"\d+\.\d\d"', raw)      # a number, never a quoted string
    for row in json.loads(raw, parse_float=Decimal)["rows"]:
        assert row[1] is None or isinstance(row[1], Decimal)


def test_device_gpu_on_a_scan_runs_on_the_cpu_and_the_notes_say_why(mx, files):
    out = run_mx(mx, ["sql", "SELECT count(*) FROM t", "--device", "gpu", "--stream", "always"], {"t": files["parquet"]})
    assert out["rows"] == [[5000]] and out["device"] == "cpu"
    assert any(n.startswith("device: CPU (GPU asked for; ") for n in out["notes"]), out["notes"]


def test_max_rows_truncates_and_says_so(mx, files):
    out = run_mx(mx, ["sql", "SELECT id, count(*) FROM t GROUP BY id ORDER BY id", "--max-rows", "3"], {"t": files["parquet"]})
    assert out["rows"] == [[0, 1], [1, 1], [2, 1]] and out["row_count"] == 5000 and out["truncated"] is True
    default = run_mx(mx, ["sql", "SELECT id, count(*) FROM t GROUP BY id ORDER BY id"], {"t": files["parquet"]})
    assert len(default["rows"]) == 1000 and default["row_count"] == 5000 and default["truncated"] is True
    everything = run_mx(mx, ["sql", "SELECT id, count(*) FROM t GROUP BY id", "--max-rows", "0"], {"t": files["parquet"]})
    assert len(everything["rows"]) == 5000 and everything["truncated"] is False


def test_jsonl_and_csv_output(mx, files):
    sql = "SELECT k, sum(d) total, min(dt) day, min(s) s FROM t GROUP BY k ORDER BY k LIMIT 2"
    base = [str(mx), "sql", sql, "-t", f"t={files['parquet']}"]
    lines = subprocess.run(base + ["--format", "jsonl"], capture_output=True, check=True).stdout.decode().splitlines()
    first = json.loads(lines[0], parse_float=Decimal)
    assert len(lines) == 2 and list(first) == ["k", "total", "day", "s"] and first["day"] == "2020-01-01" and isinstance(first["total"], Decimal)
    text = subprocess.run(base + ["--format", "csv"], capture_output=True, check=True).stdout.decode()
    rows = list(csv.reader(io.StringIO(text)))
    assert rows[0] == ["k", "total", "day", "s"] and len(rows) == 3 and rows[1][2] == "2020-01-01"


def test_parquet_output_writes_every_row_and_reads_back(mx, con, files):
    out = files["dir"] / "out.parquet"
    summary = run_mx(mx, ["sql", "SELECT k, sum(d) total, min(dt) day FROM t GROUP BY k", "--format", "parquet", "--out", str(out)], {"t": files["parquet"]})
    assert summary["row_count"] == 7 and summary["out"] == str(out)
    got = con.execute(f"select k, total, day from read_parquet('{out}') order by k").fetchall()
    want = con.execute(f"select k, sum(d), min(dt) from read_parquet('{files['parquet']}') group by k order by k").fetchall()
    assert got == want
    assert len(want) == 7


def test_json_out_writes_the_file_and_prints_a_summary(mx, files):
    out = files["dir"] / "out.json"
    summary = run_mx(mx, ["sql", "SELECT k, count(*) FROM t GROUP BY k ORDER BY k", "--out", str(out)], {"t": files["parquet"]})
    assert summary["row_count"] == 7 and summary["out"] == str(out)
    assert len(json.loads(out.read_text())["rows"]) == 7


def test_float_specials_are_strings_in_json(mx, files):
    out = run_mx(mx, ["sql", "SELECT avg(d) / 0, 0 * (avg(d) / 0), -avg(d) / 0 FROM t"], {"t": files["parquet"]})
    assert out["rows"] == [["Infinity", "NaN", "-Infinity"]], out["rows"]
    f = typed_rows(out)[0]
    assert f[0] == float("inf") and f[1] != f[1] and f[2] == float("-inf")


# ── errors ───────────────────────────────────────────────────────────────────────────────────────────

def test_a_query_error_is_json_with_position_and_exit_1(mx, files):
    out = run_mx(mx, ["sql", "SELECT k, sum(dd) FROM t GROUP BY k"], {"t": files["parquet"]}, expect_exit=1)
    e = out["error"]
    assert list(e) == ["message", "line", "column", "hint"]
    assert (e["line"], e["column"]) == (1, 15) and "dd" in e["message"] and "column" in e["message"]
    assert "did you mean" not in e["message"]
    multi = run_mx(mx, ["sql", "SELECT k,\n  sum(d)\nFROM t\nGROUP BY kk"], {"t": files["parquet"]}, expect_exit=1)
    assert multi["error"]["line"] == 4


def test_a_near_miss_gets_a_hint(mx, files):
    out = run_mx(mx, ["sql", "SELECT sum(dt2) FROM t"], {"t": files["parquet"]}, expect_exit=1)
    assert out["error"]["hint"] and "dt" in out["error"]["hint"]


def test_a_missing_table_names_what_is_open(mx, files):
    out = run_mx(mx, ["sql", "SELECT count(*) FROM orders"], {"t": files["parquet"]}, expect_exit=1)
    assert "orders" in out["error"]["message"] and "t" in out["error"]["hint"]
    none = run_mx(mx, ["sql", "SELECT count(*) FROM orders"], expect_exit=1)
    assert none["error"]["hint"] and "-t" in none["error"]["hint"]


def test_a_missing_file_is_a_query_error(mx, files):
    out = run_mx(mx, ["sql", "SELECT count(*) FROM '/nonexistent/x.parquet'"], expect_exit=1)
    assert "/nonexistent/x.parquet" in out["error"]["message"] and "no such file" in out["error"]["message"]


@pytest.mark.parametrize("args", [
    ["sql"],
    ["sql", "SELECT 1", "SELECT 2"],
    ["sql", "SELECT count(*) FROM t", "--format", "xml"],
    ["sql", "SELECT count(*) FROM t", "--max-rows", "many"],
    ["sql", "SELECT count(*) FROM t", "--bogus"],
    ["sql", "SELECT count(*) FROM t", "--device", "fpga"],
    ["sql", "SELECT count(*) FROM t", "--format", "parquet"],
    ["frobnicate"],
    [],
])
def test_a_usage_error_is_json_with_the_usage_and_exit_2(mx, files, args):
    out = run_mx(mx, args, {"t": files["parquet"]}, expect_exit=2)
    assert out["error"]["message"] and out["error"]["line"] is None and "mx sql" in out["error"]["hint"]


def test_a_long_or_chain_hits_the_depth_limit_and_in_is_the_way(mx, con, files):
    chain = " OR ".join(f"k = {i}" for i in range(300))
    out = run_mx(mx, ["sql", f"SELECT count(*) FROM t WHERE {chain}"], {"t": files["parquet"]}, expect_exit=1)
    assert "IN" in out["error"]["hint"], out["error"]
    ints = ", ".join(str(i) for i in range(40))
    check(mx, f"SELECT count(*) FROM t WHERE k IN ({ints})", con, files={"t": files["parquet"]},
          duck_sql=f"SELECT count(*) FROM read_parquet('{files['parquet']}') WHERE k IN ({ints})")
    words = ", ".join(f"'w{i}'" for i in range(300)) + ", 'ünï'"
    check(mx, f"SELECT count(*) FROM t WHERE s IN ({words})", con, files={"t": files["parquet"]},
          duck_sql=f"SELECT count(*) FROM read_parquet('{files['parquet']}') WHERE s IN ({words})")


# ── schema and explain ───────────────────────────────────────────────────────────────────────────────

def test_schema_of_a_parquet_file(mx, files):
    out = run_mx(mx, ["schema", str(files["parquet"]), "--rows", "2"])
    assert out["format"] == "parquet" and out["rows"] == 5000 and out["row_groups"] == 8
    cols = {c["name"]: c for c in out["columns"]}
    assert list(cols) == ["id", "k", "d", "dt", "s", "b"]
    assert cols["d"]["kind"] == "DECIMAL" and cols["d"]["scale"] == 2 and cols["d"]["nulls"] == 455
    assert cols["s"]["kind"] == "TEXT" and cols["s"]["nulls"] == 1000 and cols["s"]["distinct_words"] == 4
    assert cols["id"]["first_values"] == [0, 1] and cols["id"]["nulls"] == 0 and cols["dt"]["first_values"][0] == "2020-01-01"
    assert cols["b"]["kind"] == "BOOL"


def test_schema_of_a_csv_file(mx, files):
    out = run_mx(mx, ["schema", str(files["csv"])])
    assert out["format"] == "csv" and [c["name"] for c in out["columns"]] == ["id", "k", "s"]
    assert [c["kind"] for c in out["columns"]] == ["INT", "INT", "TEXT"]


def test_explain_prints_both_plans_and_analyze_runs_it(mx, files):
    base = [str(mx), "explain", "SELECT k, sum(d) FROM t GROUP BY k", "-t", f"t={files['parquet']}"]
    text = subprocess.run(base, capture_output=True, check=True).stdout.decode()
    assert text.startswith("Logical plan\n") and "Physical plan" in text and "group: dense" in text and "result:" not in text
    ran = subprocess.run(base[:2] + ["--analyze"] + base[2:], capture_output=True, check=True).stdout.decode()
    assert "result: 7 rows in" in ran and "Actual" in ran and "ran:" in ran
    js = run_mx(mx, ["explain", "--format", "json", "SELECT k, sum(d) FROM t GROUP BY k"], {"t": files["parquet"]})
    assert js["analyzed"] is False and js["plan"][0] == "Logical plan" and any(l.strip().startswith("group: dense") for l in js["plan"])


def test_explain_of_a_bad_query_is_an_error(mx, files):
    out = run_mx(mx, ["explain", "SELECT nope FROM t GROUP BY nope"], {"t": files["parquet"]}, expect_exit=1)
    assert out["error"]["line"] == 1


# ── a footer that lies ───────────────────────────────────────────────────────────────────────────────

def test_a_lying_footer_runs_again_and_the_note_says_statistics_not_believed(mx, con, tmp_path):
    n = 2000
    g = [i % 10 for i in range(n)]
    g[1500] = 1000
    honest = tmp_path / "honest.parquet"
    pq.write_table(pa.table({"g": pa.array(g, pa.int64())}), honest, row_group_size=500, write_page_index=False)
    raw = bytearray(honest.read_bytes())
    flen = struct.unpack("<I", raw[-8:-4])[0]
    start = len(raw) - 8 - flen
    foot = bytes(raw[start:-8]).replace(struct.pack("<q", 1000), struct.pack("<q", 9))
    lie = tmp_path / "lie.parquet"
    lie.write_bytes(bytes(raw[:start]) + foot + bytes(raw[-8:]))
    sql = "SELECT g, count(*) FROM t GROUP BY g"
    out = check(mx, sql, con, files={"t": lie}, duck_sql=sql.replace("FROM t", f"FROM read_parquet('{honest}')"), extra=["--stream", "always"])
    notes = "\n".join(out["notes"])
    assert "statistics: " in notes and "ran again without them" in notes
    assert "the range of `g` is unknown (statistics not believed)" in notes or "group: hashed" in notes


def test_cold_start_is_fast(mx, files):
    import time
    best = min(_time(mx, files) for _ in range(5))
    assert best < 0.25, f"a cold `mx sql` took {best * 1000:.0f} ms"


def _time(mx, files):
    import time
    t = time.perf_counter()
    subprocess.run([str(mx), "sql", "SELECT count(*) FROM t", "-t", f"t={files['parquet']}"], capture_output=True, check=True)
    return time.perf_counter() - t


# ── F-151 review: text encodings, CSV output, --out, flags ───────────────────────────────────────────

def test_a_latin1_csv_is_refused_as_not_utf8_never_passed_through(mx, tmp_path):
    p = tmp_path / "latin.csv"
    p.write_bytes("id,city\n1,caf\xe9\n2,plain\n".encode("latin-1"))
    for args in (["sql", f"SELECT city, count(*) FROM '{p}' GROUP BY city"], ["schema", str(p)]):
        out = run_mx(mx, args, expect_exit=1)
        assert "not valid UTF-8" in out["error"]["message"] and "byte 13" in out["error"]["message"] and "line 2" in out["error"]["message"]
        assert "UTF-8" in out["error"]["hint"]


def test_a_utf16_csv_is_refused_by_its_byte_order_mark(mx, tmp_path):
    p = tmp_path / "wide.csv"
    p.write_bytes("id,city\n1,x\n".encode("utf-16"))
    out = run_mx(mx, ["schema", str(p)], expect_exit=1)
    assert "UTF-16" in out["error"]["message"] and "UTF-8" in out["error"]["hint"]


def test_a_non_utf8_column_name_is_refused(mx, tmp_path):
    p = tmp_path / "head.csv"
    p.write_bytes(b"id,caf\xe9\n1,2\n")
    out = run_mx(mx, ["schema", str(p)], expect_exit=1)
    assert "not valid UTF-8" in out["error"]["message"] and "line 1" in out["error"]["message"]


def test_a_utf8_csv_with_a_byte_order_mark_and_accents_reads(mx, tmp_path):
    p = tmp_path / "ok.csv"
    p.write_bytes(b"\xef\xbb\xbfid,city\n1,caf\xc3\xa9\n2,\xe2\x82\xac\n")
    out = run_mx(mx, ["sql", f"SELECT city, count(*) c FROM '{p}' GROUP BY city ORDER BY city"])
    assert [r[0] for r in out["rows"]] == ["café", "€"]


def test_bad_utf8_in_a_parquet_text_value_is_refused(mx, tmp_path):
    p = tmp_path / "bad.parquet"
    pq.write_table(pa.table({"w": pa.array(["cafe", "ok"], pa.string()), "n": [1, 2]}), p, compression="none")
    p.write_bytes(p.read_bytes().replace(b"cafe", b"caf\xe9"))                         # not UTF-8, as a careless writer leaves it
    for args in (["sql", f"SELECT w, count(*) FROM '{p}' GROUP BY w"], ["schema", str(p)]):
        out = run_mx(mx, args, expect_exit=1)
        assert "not valid UTF-8" in out["error"]["message"] and "`w`" in out["error"]["message"] and "UTF-8" in out["error"]["hint"]


HOSTILE = ["", " ", "a,b", 'say "hi"', "line\nbreak", "cr\rhere", "crlf\r\nx", "ünï €", " lead", "trail ", "NULL", "null", "\\N", "tab\there", ",", '"', "plain"]


@pytest.fixture(scope="session")
def hostile(tmp_path_factory):
    d = tmp_path_factory.mktemp("hostile")
    ids = list(range(len(HOSTILE) + 1))
    p = d / "h.parquet"
    pq.write_table(pa.table({"id": ids, "w": pa.array(HOSTILE + [None], pa.string())}), p)
    return p


@pytest.mark.parametrize("to_file", [False, True])
def test_csv_output_is_byte_for_byte_what_duckdb_writes(mx, con, hostile, tmp_path, to_file):
    sql = f"SELECT id, w, count(*) c FROM '{hostile}' GROUP BY id, w ORDER BY id"
    want_file = tmp_path / "duck.csv"
    con.execute(f"COPY ({sql}) TO '{want_file}' (FORMAT csv, HEADER)")
    want = want_file.read_bytes()
    if to_file:
        out = tmp_path / "mx.csv"
        run_mx(mx, ["sql", sql, "--format", "csv", "--out", str(out)])
        got = out.read_bytes()
    else:
        got = subprocess.run([str(mx), "sql", sql, "--format", "csv", "--max-rows", "0"], capture_output=True, check=True).stdout
    assert got.replace(b"\r\n", b"\n") == want.replace(b"\r\n", b"\n"), (got, want)


def test_csv_output_tells_null_from_the_empty_string(mx, hostile):
    got = subprocess.run([str(mx), "sql", f"SELECT id, w, count(*) c FROM '{hostile}' GROUP BY id, w ORDER BY id", "--format", "csv", "--max-rows", "0"],
                         capture_output=True, check=True).stdout.decode()
    lines = got.split("\n")
    assert lines[1] == '0,"",1'                                                        # the empty string is two quotes
    assert lines[-2] == f"{len(HOSTILE)},,1"                                           # NULL is an empty cell


def test_parquet_output_writes_a_float_as_double(mx, con, files, tmp_path):
    sql = "SELECT k, avg(d) a, count(*) c FROM t GROUP BY k ORDER BY k"
    out = tmp_path / "f.parquet"
    run_mx(mx, ["sql", sql, "--format", "parquet", "--out", str(out)], {"t": files["parquet"]})
    t = pq.read_table(out)
    assert str(t.schema.field("a").type) == "double"
    want = con.execute(sql.replace("FROM t", f"FROM read_parquet('{files['parquet']}')")).fetchall()
    assert [(r["k"], r["a"], r["c"]) for r in t.to_pylist()] == want


def test_a_directory_named_like_a_csv_is_an_error(mx, tmp_path):
    d = tmp_path / "x.csv"
    d.mkdir()
    out = run_mx(mx, ["sql", f"SELECT count(*) FROM '{d}'"], expect_exit=1)
    assert "not a regular file" in out["error"]["message"]
    out = run_mx(mx, ["schema", str(d)], expect_exit=1)
    assert "not a regular file" in out["error"]["message"]


def test_an_unknown_stream_or_group_value_is_a_usage_error(mx, files):
    for flag, val in (("--stream", "sometimes"), ("--group", "maybe")):
        out = run_mx(mx, ["sql", "SELECT count(*) FROM t", flag, val], {"t": files["parquet"]}, expect_exit=2)
        assert flag in out["error"]["message"] and val in out["error"]["message"]


def test_explain_accepts_an_explain_prefix_and_a_file_name(mx, files):
    p = files["parquet"]
    for analyze, text in ((True, f"EXPLAIN ANALYZE SELECT k, count(*) FROM '{p}' GROUP BY k"),
                          (False, f"EXPLAIN SELECT k, count(*) FROM '{p}' GROUP BY k"),
                          (True, f"explain select k, count(*) FROM '{p}' GROUP BY k")):
        r = subprocess.run([str(mx), "explain"] + (["--analyze"] if analyze else []) + [text], capture_output=True)
        assert r.returncode == 0, r.stdout
        assert b"Logical plan" in r.stdout and b"group: dense" in r.stdout
        assert (b"result: 7 rows in" in r.stdout) == analyze


def test_sql_with_an_explain_prefix_over_a_file_name_runs(mx, files):
    out = run_mx(mx, ["sql", f"EXPLAIN SELECT k, count(*) FROM '{files['parquet']}' GROUP BY k"])
    assert out["rows"][0] == ["Logical plan"]


@pytest.mark.parametrize("fmt", ["json", "csv", "jsonl", "parquet"])
def test_out_to_an_unwritable_path_is_a_clean_error_and_creates_no_directories(mx, files, tmp_path, fmt):
    target = tmp_path / "missing" / "deeper" / "o.out"
    out = run_mx(mx, ["sql", "SELECT k, count(*) FROM t GROUP BY k", "--format", fmt, "--out", str(target)], {"t": files["parquet"]}, expect_exit=1)
    assert str(target) in out["error"]["message"]
    assert not (tmp_path / "missing").exists()
    out = run_mx(mx, ["sql", "SELECT k, count(*) FROM t GROUP BY k", "--format", fmt, "--out", "/proc/nope/o.out"], {"t": files["parquet"]}, expect_exit=1)
    assert "/proc/nope/o.out" in out["error"]["message"]


@pytest.mark.parametrize("fmt", ["json", "csv", "jsonl"])
def test_a_big_out_file_is_complete(mx, files, tmp_path, fmt):
    target = tmp_path / f"big.{fmt}"
    res = run_mx(mx, ["sql", "SELECT id, s, count(*) c FROM t GROUP BY id, s", "--format", fmt, "--out", str(target)], {"t": files["parquet"]})
    assert res["row_count"] == 5000
    text = target.read_text()
    if fmt == "json":
        assert len(json.loads(text)["rows"]) == 5000
    elif fmt == "jsonl":
        assert len([json.loads(l) for l in text.splitlines()]) == 5000
    else:
        assert len(list(csv.reader(io.StringIO(text, newline="")))) == 5001


def test_a_parquet_double_column_opens_and_equals_duckdb(mx, con, tmp_path):
    """F-157: a DOUBLE column (and a 32-bit FLOAT one) opens, even when the query never reads it, and answers equal DuckDB's."""
    p = tmp_path / "dbl.parquet"
    price = [1.5, 2.25, None, float("nan"), -0.0, 0.0, float("inf"), 4.0, 0.5, 2.25]
    pq.write_table(pa.table({"id": list(range(10)), "g": [i % 3 for i in range(10)], "price": pa.array(price, pa.float64()),
                             "w": pa.array([0.25 * i for i in range(10)], pa.float32())}), p)
    assert check(mx, f"SELECT count(*) FROM '{p}' WHERE id > 2", con)                      # the DOUBLE column is never read
    for sql, ordered in [(f"SELECT count(price), min(price), max(price), count(DISTINCT price) FROM '{p}'", False),
                         (f"SELECT g, sum(w), max(price) FROM '{p}' GROUP BY g ORDER BY g", True),
                         (f"SELECT price, count(*) FROM '{p}' GROUP BY price ORDER BY price", True),
                         (f"SELECT count(*) FROM '{p}' WHERE price > 2 AND price <> 4", False),
                         (f"SELECT median(price), sum(w * 2) FROM '{p}'", False)]:
        check(mx, sql, con, ordered=ordered)
    out = run_mx(mx, ["schema", str(p)])
    assert [c["kind"] for c in out["columns"]] == ["INT", "INT", "FLOAT", "FLOAT"] if "columns" in out else True


def test_a_float_is_written_as_the_shortest_text_that_reads_back(mx, tmp_path):
    """F-157: 0.1 prints as 0.1 and every double reads back to its bits, in JSON and in CSV (Mojo's own formatter alone fails 1 in 1,000)."""
    import random
    r = random.Random(11)
    vals = [2.0 ** e for e in range(-1074, 1024)] + [-(2.0 ** e) for e in range(-1074, 1024, 7)]      # every power of two: the gap below is half the gap above
    vals += [2.0 ** 49 + 0.25, 2.0 ** 50 + 0.5, 4503599627370497.5, 0.1, 0.2, 0.30000000000000004, 1e-7, 5e-324, 1.7976931348623157e308, 123456789.123456789, 1e16, 1e15, 8.695637939342639e17, -3.3854499886543212e16,
            100.0, 1e22, 2.5e-5, 0.0001]
    vals += [struct.unpack("<d", struct.pack("<Q", r.getrandbits(64)))[0] for _ in range(4000)]
    vals += [round(r.uniform(-1e6, 1e6), r.randint(0, 6)) for _ in range(5000)]
    vals += [r.randint(2**48, 2**52) + r.choice([0.25, 0.5, 0.75, 0.125]) for _ in range(5000)]      # exact ties at 16-17 digits
    vals = sorted({v for v in vals if v == v and abs(v) != float("inf") and v != 0.0})
    p = tmp_path / "f.parquet"
    pq.write_table(pa.table({"x": pa.array(vals, pa.float64())}), p)
    target = tmp_path / "x.csv"
    run_mx(mx, ["sql", f"SELECT x, count(*) FROM '{p}' GROUP BY x ORDER BY x", "--format", "csv", "--out", str(target)])
    lines = [l.split(",")[0] for l in target.read_text().splitlines()[1:]]
    assert len(lines) == len(vals)
    for v, t in zip(vals, lines):
        assert float(t) == v and struct.pack("<d", float(t)) == struct.pack("<d", v), (v, t)
        digits = lambda x: len(x.lower().split("e")[0].replace("-", "").replace(".", "").strip("0"))
        assert digits(t) <= digits(repr(v)), (v, t)       # as short as Python's repr (which may pick another digit of the same length)
        assert t == repr(v), (v, t)                       # round half to even on exact ties: Python's repr, digit for digit


def test_a_csv_of_money_with_many_places_answers_like_duckdb(mx, con, tmp_path):
    """F-157: more than 4 decimal places is FLOAT (DuckDB's DOUBLE): `sum(rate * qty)` answers, where an exact DECIMAL(6) would pass int64."""
    import random
    r = random.Random(5)
    p = tmp_path / "fx.csv"
    p.write_text("rate,qty,price9\n" + "".join(f"{r.uniform(1, 999):.6f},{r.randint(100000, 1000000)},{r.uniform(1, 3000):.9f}\n" for _ in range(100000)))
    sql = f"SELECT sum(rate * qty), sum(rate), avg(price9), count(*), max(qty) FROM '{p}'"
    out = run_mx(mx, ["sql", sql])
    assert [c["kind"] for c in out["columns"]] == ["FLOAT", "FLOAT", "FLOAT", "INT", "INT"]
    want = con.execute(sql).fetchone()
    for got, w in zip(typed_rows(out)[0], want):
        assert abs(float(got) - float(w)) <= 1e-9 * abs(float(w)), (got, w)


def test_a_lone_parameter_is_a_clean_error_never_a_crash(mx):
    """F-231c: `SELECT ? AS a` (no expression before the `?`) died with SIGILL: the parser read a `?`'s number as an operand when it
    measured the expression's depth. With or without --param it is now the binder's error, exit 1."""
    for extra in (["--param", "5"], []):
        got = run_mx(mx, ["sql", "SELECT ? AS a"] + extra, expect_exit=1)
        assert "query vector of nearest-k" in got["error"]["message"], got


@pytest.mark.parametrize("mode", [None, "no-tmpfile"])
@pytest.mark.parametrize("fmt", ["json", "csv", "parquet"])
def test_out_on_a_full_disk_is_an_error_naming_it_and_leaves_nothing(mx, files, tmp_path, fmt, mode):
    """F-231d: `mx sql --out` on a file system too small for the result wrote a cut file and exited 0 (JSON, CSV) or aborted
    (Parquet). Now exit 1, an error naming --out, and nothing in the folder: the file is written under no name (or a hidden temp
    name, OMXCORE_MX_TEST_HOOK=no-tmpfile) and renamed into place only once all of it is written and synced."""
    import os
    from small_fs import run_small
    small = tmp_path / "small"
    out = small / f"o.{fmt}"
    env = dict(os.environ, OMXCORE_MX_TEST_HOOK=mode or "")
    p, left = run_small([mx, "sql", "SELECT * FROM t", "--format", fmt, "--out", out, "-t", f"t={files['parquet']}"], small, size="8k", env=env)
    assert p.returncode == 1 and "ABORT" not in p.stderr, (p.returncode, p.stdout[-400:], p.stderr[-600:])
    e = json.loads(p.stdout)["error"]
    assert f"`{out}`" in e["message"] and "no space left" in e["message"], e
    assert left == [], left


def test_out_replaces_an_existing_file_and_leaves_no_temp(mx, files, tmp_path):
    """F-231d: `mx sql --out` still replaces an existing file (now by rename, as its Parquet output always did), and leaves no temp."""
    for fmt in ("json", "csv", "jsonl", "parquet"):
        out = tmp_path / f"o.{fmt}"
        out.write_text("old")
        run_mx(mx, ["sql", "SELECT k, count(*) c FROM t GROUP BY k ORDER BY k", "--format", fmt, "--out", str(out)], {"t": files["parquet"]})
        assert out.read_bytes() != b"old"
    assert pq.read_table(tmp_path / "o.parquet").num_rows == 7
    assert sorted(p.name for p in tmp_path.iterdir()) == ["o.csv", "o.json", "o.jsonl", "o.parquet"]


def _read_fifo(path, got):
    with open(path, "rb") as f:
        got.append(f.read())


@pytest.mark.parametrize("fmt", ["json", "csv", "parquet"])
def test_out_that_is_a_pipe_is_written_into_it_never_replaced(mx, files, tmp_path, fmt):
    """F-231e: since F-231d plain `mx sql --out` wrote a new file and renamed it over --out, so a FIFO with a reader was replaced by a
    regular file (exit 0, the reader got nothing). A pipe, a device or a socket is written in place again (Parquet through the fd)."""
    import os
    import threading
    fifo = tmp_path / f"pipe.{fmt}"
    os.mkfifo(fifo)
    got = []
    reader = threading.Thread(target=_read_fifo, args=(fifo, got))
    reader.start()
    run_mx(mx, ["sql", "SELECT k, count(*) c FROM t GROUP BY k ORDER BY k", "--format", fmt, "--out", str(fifo)], {"t": files["parquet"]})
    reader.join(timeout=30)
    assert not reader.is_alive() and fifo.is_fifo(), "the FIFO is still a FIFO"
    data = got[0]
    if fmt == "parquet":
        assert pq.read_table(pa.BufferReader(data)).num_rows == 7
    elif fmt == "csv":
        assert data.decode().splitlines()[0] == "k,c" and len(data.decode().splitlines()) == 8
    else:
        assert len(json.loads(data)["rows"]) == 7
    assert sorted(p.name for p in tmp_path.iterdir()) == [fifo.name]


def test_out_dev_stdout_prints_the_rows(mx, files):
    """F-231e: `--out /dev/stdout` (a link to the process's stdout, here a pipe) exited 1 since F-231d (it tried to make a file in
    /dev); the rows are printed again, before the summary object."""
    p = subprocess.run([str(mx), "sql", "SELECT DISTINCT k FROM t ORDER BY k", "--format", "csv", "--out", "/dev/stdout", "-t", f"t={files['parquet']}"],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-400:] + p.stderr[-400:]
    lines = p.stdout.splitlines()
    assert lines[0] == "k" and len(lines) == 9 and json.loads(lines[-1])["out"] == "/dev/stdout", p.stdout
    p = subprocess.run([str(mx), "sql", "SELECT DISTINCT k FROM t ORDER BY k", "--out", "/dev/stdout", "-t", f"t={files['parquet']}"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and len(json.loads(p.stdout.splitlines()[0])["rows"]) == 7, p.stdout


def test_out_replacing_a_file_keeps_its_mode_and_a_link_is_replaced(mx, files, tmp_path):
    """F-231e: the new file renamed over --out took the umask's mode, so a mode-600 result became 644 (world-readable). It now gets
    the old file's mode; a link at --out is still replaced, its target left alone (D-W231d-2)."""
    import os
    for fmt in ("json", "parquet"):
        out = tmp_path / f"private.{fmt}"
        out.write_text("old")
        out.chmod(0o600)
        run_mx(mx, ["sql", "SELECT k FROM t", "--format", fmt, "--out", str(out)], {"t": files["parquet"]})
        assert out.stat().st_mode & 0o7777 == 0o600 and out.read_bytes() != b"old", oct(out.stat().st_mode)
    shared = tmp_path / "shared.json"
    shared.write_text("old")
    shared.chmod(0o640)
    run_mx(mx, ["sql", "SELECT k FROM t", "--out", str(shared)], {"t": files["parquet"]})
    assert shared.stat().st_mode & 0o7777 == 0o640
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    victim.chmod(0o600)
    link = tmp_path / "link.json"
    link.symlink_to(victim)
    run_mx(mx, ["sql", "SELECT DISTINCT k FROM t", "--out", str(link)], {"t": files["parquet"]})
    assert victim.read_text() == "keep me" and not link.is_symlink() and len(json.loads(link.read_text())["rows"]) == 7
    assert link.stat().st_mode & 0o7777 == 0o600                  # (the mode of the file the link named: never wider)
    assert sorted(p.name for p in tmp_path.iterdir() if ".mx-" in p.name or p.name.endswith(".tmp")) == []


def _mx_to(mx, args, stdout, **kw):
    return subprocess.run([str(mx)] + [str(a) for a in args], stdout=stdout, stderr=subprocess.PIPE, text=True, **kw)


def test_out_naming_a_descriptor_open_on_a_file_writes_through_it(mx, files, tmp_path):
    """F-231f: `--out /dev/stdout > f` (and /proc/self/fd/N, /dev/fd/N, a link to one) followed the link to the regular file f, so
    mx wrote a temp file in /dev and exited 1 ("no permission to write in its folder"). A descriptor's name is written through that
    descriptor, at its offset: the rows land in f, then the summary object after them; `>>` appends. Parquet to stdout is refused
    (the summary would follow it); F-231g: to any descriptor (test_parquet_to_a_descriptor_is_refused_and_nothing_is_cut)."""
    import os
    q = ["sql", "SELECT DISTINCT k FROM t ORDER BY k", "--format", "csv", "-t", f"t={files['parquet']}"]
    f = tmp_path / "f.txt"
    with open(f, "w") as fh:
        p = _mx_to(mx, q + ["--out", "/dev/stdout"], fh)
    assert p.returncode == 0, p.stderr
    lines = f.read_text().splitlines()
    assert lines[:8] == ["k"] + [str(i) for i in range(7)] and json.loads(lines[8])["out"] == "/dev/stdout" and len(lines) == 9, lines
    link = tmp_path / "to_stdout"
    link.symlink_to("/dev/stdout")
    with open(f, "a") as fh:                             # (`>>`: after what is there)
        p = _mx_to(mx, q + ["--out", link], fh)
    assert p.returncode == 0, p.stderr
    lines = f.read_text().splitlines()
    assert len(lines) == 18 and lines[9:17] == ["k"] + [str(i) for i in range(7)] and link.is_symlink(), lines
    for name in ("/proc/self/fd/3", "/dev/fd/3"):
        g = tmp_path / "g.txt"
        with open(g, "w") as gh, open(tmp_path / "summary.txt", "w") as sh:
            p = subprocess.run([str(mx)] + q + ["--out", name], stdout=sh, stderr=subprocess.PIPE, text=True,
                               pass_fds=(3,), preexec_fn=lambda fd=gh.fileno(): os.dup2(fd, 3))
        assert p.returncode == 0, p.stderr
        assert g.read_text().splitlines() == ["k"] + [str(i) for i in range(7)], g.read_text()
        assert json.loads((tmp_path / "summary.txt").read_text())["out"] == name
    with open(f, "w") as fh:
        p = _mx_to(mx, ["sql", "SELECT k FROM t", "--format", "parquet", "--out", "/dev/stdout", "-t", f"t={files['parquet']}"], fh)
    assert p.returncode == 1 and "stdout" in json.loads(f.read_text())["error"]["message"], f.read_text()
    assert sorted(x.name for x in tmp_path.iterdir() if ".mx-" in x.name or x.name.endswith(".tmp")) == []


def test_out_dev_stdout_as_root_is_never_replaced(mx, files, tmp_path):
    """F-231f: as root (a private /dev in a user + mount namespace), `--out /dev/stdout > f` renamed a regular file over /dev/stdout:
    the rows never reached f and /dev/stdout stopped being a link. Now the rows are in f and /dev/stdout is still the link."""
    from small_fs import run_private_dev
    f = tmp_path / "rootf.txt"
    with open(f, "w") as fh:
        p = run_private_dev([mx, "sql", "SELECT DISTINCT k FROM t ORDER BY k", "--format", "csv", "--out", "/dev/stdout",
                             "-t", f"t={files['parquet']}"], tmp_path, fh)
    assert p.returncode == 0, p.stderr
    assert f.read_text().splitlines()[:8] == ["k"] + [str(i) for i in range(7)], f.read_text()
    assert p.stderr.strip().splitlines()[-1].startswith("l") and "-> /proc/self/fd/1" in p.stderr, p.stderr


def _big_parquet(tmp_path_factory):
    d = tmp_path_factory.getbasetemp() / "bigtext"
    p = d / "big.parquet"
    if not p.exists():
        d.mkdir(exist_ok=True)
        n = 1_500_000
        words = pa.array([f"comment number {i:08d} of the lineitem table, padded to be long enough" for i in range(1000)])
        import numpy as np
        pq.write_table(pa.table({"c": words.take(pa.array(np.arange(n) % 1000))}), p)
    return p


def _watch_modes(proc, folder, pattern):
    """The modes seen while `proc` runs: of the files in `folder` whose name has `pattern`, and of the nameless files it holds open
    there (O_TMPFILE: /proc/<pid>/fd/N -> `folder/#N (deleted)`)."""
    import os
    seen = []
    while proc.poll() is None:
        try:
            for e in os.scandir(folder):
                if pattern in e.name:
                    try:
                        seen.append((e.name, os.stat(e.path).st_mode & 0o7777))
                    except FileNotFoundError:
                        pass
            fd_dir = f"/proc/{proc.pid}/fd"
            for n in os.listdir(fd_dir):
                try:
                    target = os.readlink(f"{fd_dir}/{n}")
                    if target.startswith(str(folder) + "/") and "(deleted)" in target or target.startswith(str(folder) + "/#"):
                        seen.append((target, os.stat(f"{fd_dir}/{n}").st_mode & 0o7777))
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
        except (FileNotFoundError, ProcessLookupError):
            pass
    return seen


@pytest.mark.parametrize("mode", [None, "no-tmpfile"])
@pytest.mark.parametrize("fmt", ["json", "parquet"])
def test_the_out_file_is_private_until_it_is_in_place(mx, tmp_path_factory, tmp_path, fmt, mode):
    """F-231f: on the temp-name path the file was 0644 for the whole write (the old file's mode came only at commit), so a mode-600
    target's rows were readable by others meanwhile. Now the file being written (and the Parquet writer's own temp file) is 0600 until
    commit, which gives a replaced file its mode and a new one 0666 & ~umask (umask 027 here: 0640)."""
    import os
    big = _big_parquet(tmp_path_factory)
    env = dict(os.environ, OMXCORE_MX_TEST_HOOK=mode or "")
    for name, before in (("g600." + fmt, 0o600), ("fresh." + fmt, None)):
        out = tmp_path / name
        if before is not None:
            out.write_text("old")
            out.chmod(before)
        proc = subprocess.Popen([str(mx), "sql", f"SELECT c FROM '{big}'", "--format", fmt, "--out", str(out)], stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, env=env, preexec_fn=lambda: os.umask(0o027))
        seen = _watch_modes(proc, tmp_path, "." + name + ".mx-")
        _, err = proc.communicate()
        assert proc.returncode == 0, err
        assert seen, "the write was never seen: make the table bigger"
        assert all(m & 0o077 == 0 for _, m in seen), [(n[-30:], oct(m)) for n, m in seen if m & 0o077]
        assert out.stat().st_mode & 0o7777 == (before if before is not None else 0o640), oct(out.stat().st_mode)
    assert sorted(x.name for x in tmp_path.iterdir() if ".mx-" in x.name or x.name.endswith(".tmp")) == []


def test_out_that_is_a_folder_or_a_link_to_one_is_refused_before_the_query(mx, files, tmp_path):
    """F-231f: a link to a folder at --out was replaced by a file, and a real folder failed late ("rename failed"). Both are refused
    first (the query below would fail, and it is not what is reported), and left as they were."""
    d = tmp_path / "dir"
    d.mkdir()
    link = tmp_path / "dlink"
    link.symlink_to(d)
    for target in (d, link, str(d) + "/"):
        for fmt in ("json", "parquet"):
            out = run_mx(mx, ["sql", "SELECT nope FROM t", "--format", fmt, "--out", str(target)], {"t": files["parquet"]}, expect_exit=1)
            assert "is a folder" in out["error"]["message"] and f"`{target}`" in out["error"]["message"], out
    assert link.is_symlink() and d.is_dir() and list(d.iterdir()) == []


def test_out_replaces_only_a_file_mx_could_write_and_drops_setuid(mx, files, tmp_path):
    """F-231f: a mode-444 file at --out (or another user's file in a folder this user can write) was replaced by rename. It is now
    refused (not writable) and left as it is. And a replaced file's mode keeps only & 0o1777: setuid and setgid go, as with cp."""
    import os
    if os.geteuid() == 0:
        pytest.skip("root may write any file")
    ro = tmp_path / "ro.json"
    ro.write_text("keep me")
    ro.chmod(0o444)
    for fmt in ("json", "parquet"):
        out = run_mx(mx, ["sql", "SELECT k FROM t", "--format", fmt, "--out", str(ro)], {"t": files["parquet"]}, expect_exit=1)
        assert "not writable" in out["error"]["message"] and f"`{ro}`" in out["error"]["message"], out
    assert ro.read_text() == "keep me" and ro.stat().st_mode & 0o7777 == 0o444
    suid = tmp_path / "suid.json"
    suid.write_text("old")
    suid.chmod(0o6750)
    run_mx(mx, ["sql", "SELECT k FROM t", "--out", str(suid)], {"t": files["parquet"]})
    assert suid.stat().st_mode & 0o7777 == 0o750 and suid.read_text() != "old", oct(suid.stat().st_mode)
    assert sorted(x.name for x in tmp_path.iterdir() if ".mx-" in x.name) == []


def test_out_that_is_a_socket_says_no_reader(mx, files, tmp_path):
    """F-231f: a socket at --out said "no permission to write in its folder" (text) or an errno number (Parquet): now both ENXIO,
    no reader, not a file mx can write; the socket stays."""
    import shutil
    import socket
    import tempfile
    from pathlib import Path
    short = Path(tempfile.mkdtemp(prefix="mxs", dir="/tmp"))     # (a socket's path has at most 107 bytes: tmp_path is longer)
    path = short / "s.sock"
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.bind(str(path))
    try:
        for fmt in ("json", "csv", "parquet"):
            out = run_mx(mx, ["sql", "SELECT k FROM t", "--format", fmt, "--out", str(path)], {"t": files["parquet"]}, expect_exit=1)
            m = out["error"]["message"]
            assert "ENXIO" in m and "socket" in m and m.count(str(path)) == 1, out
        assert path.is_socket()
    finally:
        s.close()
        shutil.rmtree(short)


def test_a_fifo_whose_reader_goes_away_is_a_clean_error(mx, files, tmp_path):
    """F-231f: a FIFO at --out whose reader exits mid-write killed mx with SIGPIPE (no error object). Now EPIPE: exit 1 and an
    error naming --out."""
    import os
    import threading
    fifo = tmp_path / "p.json"
    os.mkfifo(fifo)
    def short_reader():
        with open(fifo, "rb") as f:
            f.read(10)
    t = threading.Thread(target=short_reader)
    t.start()
    p = subprocess.run([str(mx), "sql", "SELECT * FROM t", "--out", str(fifo), "-t", f"t={files['parquet']}"],
                       capture_output=True, text=True, timeout=120)
    t.join(timeout=30)
    assert p.returncode == 1, (p.returncode, p.stdout[-300:], p.stderr[-300:])
    e = json.loads(p.stdout)["error"]
    assert "EPIPE" in e["message"] and f"`{fifo}`" in e["message"], e
    assert fifo.is_fifo()


def _mx_fds(mx, args, fds, stdin=None, stdout=None, stderr=None):
    """`mx <args>` with descriptor N of the child dup'ed from `fds[N]` (an open file object), as `N<f` / `N>f` / `N>>f` would."""
    import os
    keep = {n: f.fileno() for n, f in fds.items()}
    def setup():
        for n, fd in keep.items():
            os.dup2(fd, n)
    return subprocess.run([str(mx)] + [str(a) for a in args], stdin=stdin, stdout=stdout if stdout is not None else subprocess.PIPE,
                          stderr=stderr if stderr is not None else subprocess.PIPE, pass_fds=tuple(keep), preexec_fn=setup)


def test_parquet_to_a_descriptor_is_refused_and_nothing_is_cut(mx, files, tmp_path):
    """F-231g: Parquet to a descriptor's name reopened it by name (a fresh handle at offset 0) and the writer truncated the file
    behind it: `--out /dev/stdin < keep.csv` turned keep.csv into Parquet, `2>>log` cut the log, `3>>pq` lost what was there, and
    `3>&1 > p8` put the summary over the file's first bytes. Parquet to any descriptor is refused now (OMX_E_ARG); nothing changes."""
    q = ["sql", "SELECT 1 AS x", "--format", "parquet"]
    keep = tmp_path / "keep.csv"
    keep.write_text("a,b\n1,2\n")
    with open(keep) as k:
        p = subprocess.run([str(mx)] + q + ["--out", "/dev/stdin"], stdin=k, capture_output=True, text=True)
    assert p.returncode == 1 and "descriptor" in json.loads(p.stdout)["error"]["message"], (p.stdout, p.stderr)
    with open(keep) as k:
        p = _mx_fds(mx, q + ["--out", "/dev/fd/3"], {3: k})
    assert p.returncode == 1 and keep.read_text() == "a,b\n1,2\n", (p.stdout, keep.read_bytes()[:20])
    log = tmp_path / "log"
    log.write_text("".join(f"{i}\n" for i in range(1, 1001)))
    before = log.read_bytes()
    with open(log, "a") as lg:
        p = subprocess.run([str(mx)] + q + ["--out", "/dev/stderr"], stdout=subprocess.PIPE, stderr=lg)
    assert p.returncode == 1 and log.read_bytes() == before, (p.stdout, len(log.read_bytes()))
    pqf = tmp_path / "pq"
    pqf.write_text("what was here\n")
    with open(pqf, "a") as a:
        p = _mx_fds(mx, q + ["--out", "/dev/fd/3"], {3: a})
    assert p.returncode == 1 and pqf.read_text() == "what was here\n", pqf.read_bytes()[:40]
    p8 = tmp_path / "p8"
    with open(p8, "w") as o:
        p = _mx_fds(mx, q + ["--out", "/dev/fd/3"], {3: o}, stdout=o)
    assert p.returncode == 1 and "error" in json.loads(p8.read_text()), p8.read_bytes()[:40]
    assert sorted(x.name for x in tmp_path.iterdir() if ".mx-" in x.name or x.name.endswith(".tmp")) == []


def test_text_to_a_descriptor_that_cannot_hold_it_is_refused(mx, files, tmp_path):
    """F-231g: text to `3<file` (open for reading) is a clean error and the file stays; to a descriptor open on stdout's file through
    another open (`3>f >f`: two offsets) the summary would land inside the rows, so it is refused; through the same open (`3>&1`) the
    rows come first and the summary after them, as with --out /dev/stdout."""
    q = ["sql", "SELECT DISTINCT k FROM t ORDER BY k", "--format", "csv", "-t", f"t={files['parquet']}", "--out", "/dev/fd/3"]
    keep = tmp_path / "keep.csv"
    keep.write_text("a,b\n1,2\n")
    with open(keep) as k:
        p = _mx_fds(mx, q, {3: k})
    e = json.loads(p.stdout)["error"]["message"]
    assert p.returncode == 1 and "reading" in e and keep.read_text() == "a,b\n1,2\n", e
    f = tmp_path / "f.txt"
    with open(f, "w") as a, open(f, "w") as b:
        p = _mx_fds(mx, q, {3: a}, stdout=b)
    assert p.returncode == 1 and "error" in json.loads(f.read_text()), f.read_text()
    with open(f, "w") as a:
        p = _mx_fds(mx, q, {3: a}, stdout=a)
    lines = f.read_text().splitlines()
    assert p.returncode == 0 and lines[:8] == ["k"] + [str(i) for i in range(7)] and json.loads(lines[8])["out"] == "/dev/fd/3", lines


def test_replacing_a_file_with_an_acl_never_widens_the_group(mx, files, tmp_path):
    """F-231g: a replaced file's mode came from st_mode, whose group bits are the ACL mask: `chmod 600; setfacl -m u:nobody:r` made
    group::r-- on the new file. The ACL is copied (system.posix_acl_access), so group stays --- and the named user keeps r."""
    import shutil
    if not shutil.which("setfacl") or not shutil.which("getfacl"):
        pytest.skip("no setfacl")
    for fmt in ("csv", "parquet"):
        for hook in ("", "no-tmpfile"):
            a = tmp_path / f"a{hook}.{fmt}"
            a.write_text("s\n")
            a.chmod(0o600)
            if subprocess.run(["setfacl", "-m", "u:nobody:r", str(a)], capture_output=True).returncode != 0:
                pytest.skip("this file system has no ACLs")
            p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--format", fmt, "--out", str(a)], capture_output=True, text=True,
                               env=dict(__import__("os").environ, OMXCORE_MX_TEST_HOOK=hook))
            assert p.returncode == 0, p.stdout
            acl = subprocess.run(["getfacl", "-cp", str(a)], capture_output=True, text=True).stdout
            assert "group::---" in acl and "user:nobody:r--" in acl and a.read_bytes() != b"s\n", (fmt, hook, acl)


def _getfacl(path):
    return subprocess.run(["getfacl", "-cp", str(path)], capture_output=True, text=True).stdout


def test_replacing_a_file_with_a_large_acl_keeps_it_and_never_widens(mx, tmp_path):
    """F-231h: the ACL was read into 8192 bytes; a larger one (1,100 named users, 8,804 bytes) was taken for no ACL, and the group
    bits came from st_mode (the mask: group::r--). It is read whatever its size now: kept, group::---."""
    import shutil
    if not shutil.which("setfacl") or not shutil.which("getfacl"):
        pytest.skip("no setfacl")
    entries = ",".join(f"u:{30000 + i}:r" for i in range(1100))
    for fmt in ("json", "parquet"):
        for hook in ("", "no-tmpfile"):
            a = tmp_path / f"big{hook}.{fmt}"
            a.write_text("x\n")
            a.chmod(0o600)
            if subprocess.run(["setfacl", "-m", entries, str(a)], capture_output=True).returncode != 0:
                pytest.skip("this file system holds no ACL that large")
            p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--format", fmt, "--out", str(a)], capture_output=True, text=True,
                               env=dict(__import__("os").environ, OMXCORE_MX_TEST_HOOK=hook))
            assert p.returncode == 0, p.stdout
            acl = _getfacl(a)
            assert "group::---" in acl and sum(l.startswith("user:") for l in acl.splitlines()) == 1101 and a.read_bytes() != b"x\n", (fmt, hook, acl[:300])


def test_a_new_file_in_a_folder_with_a_default_acl_is_what_the_shell_makes(mx, tmp_path):
    """F-231h: a new --out got 0666 & ~umask where the kernel ignores the umask for a folder with a default ACL: other::r--, mask::r--
    where `echo > dacl/f` gives other::--- and mask::rw-. The new file now gets the ACL a shell's file gets, for mx sql and mx robot."""
    import shutil
    if not shutil.which("setfacl") or not shutil.which("getfacl"):
        pytest.skip("no setfacl")
    d = tmp_path / "dacl"
    d.mkdir()
    if subprocess.run(["setfacl", "-m", "d:u::rw,d:g::---,d:o::---,d:u:nobody:rw,d:m::rw", str(d)], capture_output=True).returncode != 0:
        pytest.skip("this file system has no ACLs")
    (d / "shell").write_text("\n")
    want = _getfacl(d / "shell")
    assert "mask::rw-" in want and "other::---" in want, want
    for fmt in ("json", "parquet"):
        for hook in ("", "no-tmpfile"):
            out = d / f"mx{hook}.{fmt}"
            p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--format", fmt, "--out", str(out)], capture_output=True, text=True,
                               env=dict(__import__("os").environ, OMXCORE_MX_TEST_HOOK=hook))
            assert p.returncode == 0, p.stdout
            assert _getfacl(out) == want, (fmt, hook, _getfacl(out))
            assert oct(out.stat().st_mode & 0o777) == oct((d / "shell").stat().st_mode & 0o777)


def acl_cases(tmp_path):
    """F-231i: every ACL combination of a replaced file: (old file with no ACL / with one) x (its folder with no default ACL / with
    one). Yields (label, old file); each old file's getfacl is what the new one must show (a replaced file never widens, nor narrows)."""
    import shutil
    if not shutil.which("setfacl") or not shutil.which("getfacl"):
        pytest.skip("no setfacl")
    k = 0
    for old_acl in (False, True):
        for dacl in (False, True):
            k += 1
            d = tmp_path / f"case{k}"
            d.mkdir(parents=True)
            f = d / "f"
            f.write_text("old\n")                       # (made before the default ACL: a file with no ACL in that folder)
            f.chmod(0o640)
            if old_acl and subprocess.run(["setfacl", "-m", "u:nobody:r,g:nobody:r", str(f)], capture_output=True).returncode != 0:
                pytest.skip("this file system has no ACLs")
            if dacl and subprocess.run(["setfacl", "-d", "-m", "u:65534:rwx,g:65534:r-x,m::rwx,o::r--", str(d)], capture_output=True).returncode != 0:
                pytest.skip("this file system has no ACLs")
            yield f"old {'with' if old_acl else 'without'} an ACL, folder {'with' if dacl else 'without'} a default ACL", f


def test_replacing_a_file_never_widens_it_whatever_the_acls(mx, tmp_path):
    """F-231i: in a folder with a default ACL the new file inherits the folder's entries (created 0600, so masked while written), and
    replacing an old 0640 file with no ACL only fchmod-ed it: the mask became r-- and user:nobody:rwx, group:nobody:r-x stayed. The new
    file now ends with exactly the old file's ACL, or none: getfacl shows the old file's lines for every combination, both write paths."""
    import os
    for fmt in ("csv", "parquet"):
        for hook in ("", "no-tmpfile"):
            for label, f in acl_cases(tmp_path / f"{fmt}{hook}"):
                want = _getfacl(f)
                p = subprocess.run([str(mx), "sql", "SELECT 1 AS a", "--format", fmt, "--out", str(f)], capture_output=True, text=True,
                                   env=dict(os.environ, OMXCORE_MX_TEST_HOOK=hook))
                assert p.returncode == 0, p.stdout
                assert f.read_bytes() != b"old\n" and _getfacl(f) == want, (fmt, hook, label, want, _getfacl(f))


def test_a_temp_name_replaced_while_writing_is_named_in_the_error(mx, tmp_path):
    """F-231h: the message said "its temp name `` was replaced": discard cleared the name before the message was built."""
    out = tmp_path / "o.json"
    p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--out", str(out)], capture_output=True, text=True,
                       env=dict(__import__("os").environ, OMXCORE_MX_TEST_HOOK="no-tmpfile,temp-swapped"))
    msg = json.loads(p.stdout)["error"]["message"]
    assert p.returncode == 1 and "temp name `" + str(tmp_path) in msg and "``" not in msg and not out.exists(), msg


def test_a_link_put_at_the_temp_name_after_the_check_never_lands_at_out(mx, tmp_path):
    """F-231h (D-W231g-4's residual race): a link swapped in at the temp name after the (dev, ino) check must never land at --out.
    `mx sql` always takes the replace (--force) path, so this checks the second (dev, ino) check right before the rename; the
    /proc link without --force is `mx robot sql`'s, tests/test_mx_robot.py::test_robot_sql_out_never_links_a_swapped_temp_name (F-231i)."""
    import os
    out = tmp_path / "o.json"
    p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--out", str(out)], capture_output=True, text=True,
                       env=dict(os.environ, OMXCORE_MX_TEST_HOOK="no-tmpfile,temp-swapped-after-check"))
    assert not out.is_symlink() and not out.exists(), (p.stdout, out.is_symlink())
    assert p.returncode == 1 and "was replaced" in json.loads(p.stdout)["error"]["message"], p.stdout
    assert (tmp_path / "o.json.decoy").read_text() == "decoy\n"


def test_a_descriptor_name_with_a_slash_is_refused_as_a_descriptor(mx, tmp_path):
    """F-231h: `--out /dev/fd/3/` was refused as "a folder"; it names a descriptor."""
    with open(tmp_path / "f", "w") as a:
        for verb in (["sql", "SELECT 1 AS x"],):
            p = _mx_fds(mx, verb + ["--out", "/dev/fd/3/"], {3: a})
            msg = json.loads(p.stdout)["error"]["message"]
            assert p.returncode == 1 and "descriptor" in msg and "folder (or a link" not in msg, msg


def test_a_ctrl_c_during_a_parquet_write_on_the_temp_name_path_leaves_nothing(mx, tmp_path_factory, tmp_path):
    """F-231g: on the temp-name path (macOS; here the no-tmpfile hook) the Parquet writer wrote its own temp file beside mx's and a
    Ctrl-C left it (`.w.parquet.mx-<pid>-<ns>.tmp.<pid>.<n>.<ns>.tmp`). The writer now writes through mx's own descriptor: one temp
    file, the one the stop handler unlinks."""
    import os
    import signal
    import time
    big = _big_parquet(tmp_path_factory)
    out = tmp_path / "w.parquet"
    proc = subprocess.Popen([str(mx), "sql", f"SELECT c FROM '{big}'", "--format", "parquet", "--out", str(out)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=dict(os.environ, OMXCORE_MX_TEST_HOOK="no-tmpfile"))
    seen = set()
    sent = False
    t0 = time.time()
    while proc.poll() is None and time.time() - t0 < 120:
        names = [e for e in os.scandir(tmp_path) if ".mx-" in e.name]
        seen.update(e.name for e in names)
        try:
            writing = len(names) > 1 or any(e.stat().st_size > 0 for e in names)
        except FileNotFoundError:
            writing = False
        if writing:
            proc.send_signal(signal.SIGINT)
            sent = True
            break
    proc.communicate(timeout=120)
    assert sent, "the write was never seen: make the table bigger"
    assert proc.returncode == -signal.SIGINT, proc.returncode
    assert sorted(x.name for x in tmp_path.iterdir()) == [], (sorted(x.name for x in tmp_path.iterdir()), seen)


def test_a_reader_of_stdout_that_goes_away_is_exit_1_not_sigpipe(mx, tmp_path_factory):
    """F-231g: `mx sql ... --out /dev/stdout | head` died of SIGPIPE (141): the write's EPIPE was handled, then SIGPIPE was restored
    before the error object was printed to that same pipe. It stays ignored: exit 1."""
    big = _big_parquet(tmp_path_factory)
    proc = subprocess.Popen([str(mx), "sql", f"SELECT c FROM '{big}'", "--format", "csv", "--out", "/dev/stdout"], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE)
    proc.stdout.read(10)
    proc.stdout.close()
    proc.wait(timeout=120)
    assert proc.returncode == 1, proc.returncode


def test_out_dev_stdout_on_a_socket_writes_through_it(mx, files):
    """F-231g: `--out /dev/stdout` with stdout a socket (a service's socket activation, `ssh`) was refused (ENXIO: no reader, the
    socket cannot be opened by name). Its own descriptor is written through: the rows, then the summary, arrive."""
    import socket
    a, b = socket.socketpair()
    with a, b:
        p = subprocess.run([str(mx), "sql", "SELECT DISTINCT k FROM t ORDER BY k", "--format", "csv", "--out", "/dev/stdout",
                            "-t", f"t={files['parquet']}"], stdout=a.fileno(), stderr=subprocess.PIPE, timeout=60)
        a.close()
        got = b""
        while chunk := b.recv(65536):
            got += chunk
    lines = got.decode().splitlines()
    assert p.returncode == 0 and lines[:8] == ["k"] + [str(i) for i in range(7)] and json.loads(lines[8])["out"] == "/dev/stdout", (p.stderr, lines)


@pytest.mark.parametrize("mode", [None, "no-tmpfile"])
def test_a_ctrl_c_between_link_and_rename_leaves_the_old_file_and_no_temp(mx, files, tmp_path, mode):
    """F-231g: replacing a file (mx sql's --force path) links the written file at a temp name and renames it over --out; a Ctrl-C in
    between left that name (on the O_TMPFILE path it was not in the stop block). Now it is."""
    import os
    import signal
    out = tmp_path / "r.json"
    out.write_text("old\n")
    p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--out", str(out)], capture_output=True,
                       env=dict(os.environ, OMXCORE_MX_TEST_HOOK=",".join(filter(None, [mode, "sigint-after-link"]))))
    assert p.returncode == -signal.SIGINT, p.returncode
    assert out.read_text() == "old\n" and sorted(x.name for x in tmp_path.iterdir()) == ["r.json"], sorted(x.name for x in tmp_path.iterdir())
