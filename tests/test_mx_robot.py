"""F-231: `mx robot` (mojo/cli/mx.mojo), run as an agent runs it, against the cached LeRobot datasets and build/robotics/index.parquet.

Each verb's answer equals the Python CLI's (`python -m omxcore.robot ... --json`: describe, export, search; since F-243 the
Python CLI runs the engine too, so search also equals the torch reference's, tests/reference/robot_ref/cli.py through the
robotics env) or the native C API's (`omxcore.robot.native` over libomxcore_robot.so: sql with `?`
vectors, decode, export); search also equals a NumPy brute force. Every error path answers `{"error": {code, message, hint}}`
on stdout with --json and nothing on stderr, one line on stderr without it, exit 1 (2 for usage and OMX_E_MISMATCH).
`mx sql --vector` binds `?` as sql_params does. Skips cleanly when a dataset is not in the Hugging Face cache.
"""
import csv
import glob
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from mx_oracle import mx_binary

ROOT = Path(__file__).resolve().parent.parent
HUB = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
INDEX = ROOT / "build" / "robotics" / "index.parquet"
SO100 = "lerobot/svla_so100_pickplace"
DATASETS = ["lerobot/svla_so100_pickplace", "lerobot/svla_so100_sorting", "lerobot/svla_so100_stacking", "lerobot/libero"]
ROBOTICS_PY = ROOT / ".pixi" / "envs" / "robotics" / "bin" / "python"
KEYS = json.loads((ROOT / "tests" / "fixtures" / "robot_json_keys.json").read_text())   # F-231b: both CLIs' JSON keys


def snapshot(repo):
    snaps = sorted(glob.glob(str(HUB / ("datasets--" + repo.replace("/", "--")) / "snapshots" / "*")))
    if not snaps or not (Path(snaps[-1]) / "meta" / "info.json").exists():
        pytest.skip(f"{repo} is not in the Hugging Face cache")
    return Path(snaps[-1])


def has_videos(repo):
    return (snapshot(repo) / "videos").exists()


@pytest.fixture(scope="session")
def mx():
    return mx_binary()


def run(mx, args, code=0, env=None):
    """`mx <args>`: (parsed JSON of stdout or None, stdout text, stderr text), the exit status checked."""
    p = subprocess.run([str(mx)] + [str(a) for a in args], capture_output=True, text=True, env=env)
    assert p.returncode == code, f"mx {' '.join(map(str, args))} exited {p.returncode}, wanted {code}: {p.stdout[-600:]!r} {p.stderr[-600:]!r}"
    out = json.loads(p.stdout) if p.stdout.strip().startswith("{") else None
    return out, p.stdout, p.stderr


def error(mx, args, code, status=1):
    """An error with --json: the error object on stdout (one line), nothing on stderr; and without --json, one line on stderr only."""
    out, text, err = run(mx, list(args) + ["--json"], status)
    assert err == "", err
    assert text.count("\n") == 1 and set(out) == {"error"} and set(out["error"]) == {"code", "message", "hint"}, text
    assert out["error"]["code"] == code, out
    plain = [a for a in args if a != "--json"]
    _, text2, err2 = run(mx, plain, status)
    assert text2 == "" and err2.count("\n") == 1 and err2.startswith("mx robot: error: " + out["error"]["message"]), (text2, err2)
    return out["error"]


def shim():
    """The folder holding the `omxcore` link to this checkout (tests/conftest.py makes it)."""
    import omxcore
    return str(Path(omxcore.__path__[0]).parent)


def py_cli(args, python=None, code=0):
    """`python -m omxcore.robot <args>` (this checkout, offline): its parsed stdout."""
    env = dict(os.environ, PYTHONPATH=shim(), HF_HUB_OFFLINE="1")
    p = subprocess.run([str(python or sys.executable), "-m", "omxcore.robot"] + [str(a) for a in args], capture_output=True, text=True, env=env,
                       cwd=ROOT)
    assert p.returncode == code, p.stdout[-800:] + p.stderr[-2000:]
    return json.loads(p.stdout)


def ref_cli(args):
    """The torch reference's search (tests/reference/robot_ref/cli.py, the oracle) in the robotics env: its parsed stdout."""
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([shim(), str(ROOT / "tests" / "reference")]), HF_HUB_OFFLINE="1")
    p = subprocess.run([str(ROBOTICS_PY), "-m", "robot_ref.cli"] + [str(a) for a in args], capture_output=True, text=True,
                       env=env, cwd=ROOT)
    assert p.returncode == 0, p.stdout[-800:] + p.stderr[-2000:]
    return json.loads(p.stdout)


@pytest.fixture(scope="module")
def native():
    from capi_common import build_lib
    build_lib()
    from omxcore.robot import _lib as native
    return native


# ---- describe ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("repo", DATASETS)
def test_describe_equals_the_python_cli(mx, repo):
    root = snapshot(repo)
    for name in (repo, root):                          # a cached repo id, and the snapshot folder itself
        got, _, _ = run(mx, ["robot", "describe", name, "--json"])
        want = py_cli(["describe", name, "--json"])
        if name == root:                               # F-231b: mx names a snapshot folder by its repo id (the reference by its last part)
            assert got["repo"] == repo
            want["repo"] = repo
        assert {k: got[k] for k in want} == want, (got, want)
        assert list(want) == KEYS["describe"] and list(got) == KEYS["describe"] + KEYS["describe_mx"]
        assert got["root"] == str(root) and got["reader"] == "lerobot"
        assert list(got["tables"]) == ["episodes", "frames", "tasks"]
        for t in got["tables"].values():
            assert list(t) == KEYS["describe_table"] and all({"name", "kind"} <= set(c) for c in t["columns"])


def test_describe_errors(mx, tmp_path):
    e = error(mx, ["robot", "describe", tmp_path / "nope"], "OMX_E_IO")
    assert "is not a folder" in e["message"]
    e = error(mx, ["robot", "describe", "lerobot/omx_not_in_the_cache"], "OMX_E_IO")
    assert "mx never downloads" in e["message"]
    assert "huggingface-cli download --repo-type dataset lerobot/omx_not_in_the_cache" in e["hint"]
    assert "`hf download --repo-type dataset lerobot/omx_not_in_the_cache`" in e["hint"]      # (F-231b: the current CLI's name too)
    (tmp_path / "empty").mkdir()
    e = error(mx, ["robot", "describe", tmp_path / "empty"], "OMX_E_IO")
    assert "has no meta/info.json" in e["message"]
    bad = tmp_path / "bad" / "meta"
    bad.mkdir(parents=True)
    (bad / "info.json").write_text("{not json")
    assert error(mx, ["robot", "describe", tmp_path / "bad"], "OMX_E_FORMAT")["message"]


def test_a_repo_id_resolves_through_hf_hub_cache(mx, tmp_path):
    """HF_HUB_CACHE is honoured, refs/main names the snapshot (over the last by name), and a repo the cache lacks names the cache."""
    import shutil
    root = snapshot(SO100)
    repo = tmp_path / "hub" / "datasets--lerobot--svla_so100_pickplace"
    for part in ("meta", "data"):                      # a real copy: a snapshot linking outside the hub's blobs is refused (FileTrust)
        shutil.copytree(root / part, repo / "snapshots" / "abc" / part)
    (repo / "snapshots" / "zzz").mkdir()               # the last by name, but not refs/main's
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text("abc\n")
    env = dict(os.environ, HF_HUB_CACHE=str(tmp_path / "hub"))
    got, _, _ = run(mx, ["robot", "describe", SO100], env=env)
    assert got["episodes"] == 50 and got["repo"] == SO100 and got["root"] == str(repo / "snapshots" / "abc")
    env = dict(os.environ, HF_HUB_CACHE=str(tmp_path / "other"))
    p = subprocess.run([str(mx), "robot", "describe", SO100, "--json"], capture_output=True, text=True, env=env)
    assert p.returncode == 1 and json.loads(p.stdout)["error"]["code"] == "OMX_E_IO" and str(tmp_path / "other") in p.stdout


# ---- usage --------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("args", [
    ["robot"],
    ["robot", "fly"],
    ["robot", "describe"],
    ["robot", "describe", SO100, "--bogus"],
    ["robot", "describe", SO100, SO100],
    ["robot", "sql", SO100],
    ["robot", "sql", SO100, "SELECT 1", "--format", "xml"],
    ["robot", "sql", SO100, "SELECT 1", "--csv", "--format", "jsonl"],
    ["robot", "decode", SO100, "--times", "0"],
    ["robot", "decode", SO100, "--episode", "x", "--times", "0", "--out", "f.npy"],
    ["robot", "decode", SO100, "--episode", "1", "--times", "0,abc", "--out", "f.npy"],
    ["robot", "decode", SO100, "--episode", "1", "--times", "0"],
    ["robot", "search", "idx.parquet"],
    ["robot", "search", "idx.parquet", "--like", "a:1", "--param", "1,2"],
    ["robot", "search", "idx.parquet", "--like", "a:1", "--unit", "row"],
    ["robot", "search", "idx.parquet", "--like", "a:1", "-k", "0"],
    ["robot", "search", "idx.parquet", "--like", "a:1", "-k", "513"],
    ["robot", "search", "idx.parquet", "--like", "a:1", "--device", "tpu"],
    ["robot", "export", SO100, "--episodes", "1"],
    ["robot", "export", SO100, "--out", "x"],
    ["robot", "export", SO100, "--out", "x", "--episodes", "1", "--ranges", "1:0:1"],
    ["robot", "export", SO100, "--out", "x", "--ranges", "1:0"],
    ["robot", "export", SO100, "--out", "x", "--episodes", "1,a"],
    ["robot", "sql", SO100, "SELECT 1", "--max-rows", "--json"],                       # F-231b: a value that is an option (argparse's rule)
    ["robot", "decode", SO100, "--episode", "1", "--times", "0", "--out", "f.npy", "--gpu-budget", "99999999999999T"],   # overflow
    ["robot", "decode", SO100, "--rows", "1:0,2", "--out", "f.npy"],
    ["robot", "decode", SO100, "--rows", "1:0", "--episode", "1", "--times", "0", "--out", "f.npy"],
    ["robot", "plugins", "--plugin-path", "relative/dir"],
    ["robot", "plugins", "--kind", "codec"],
    ["robot", "sql", SO100, "SELECT 1", "--force"],
])
def test_usage_errors_exit_2_with_the_arg_code(mx, args):
    e = error(mx, args, "OMX_E_ARG", status=2)
    assert e["hint"] == "`mx robot help`" and e["message"]


def test_help(mx):
    for h in ("help", "--help"):
        p = subprocess.run([str(mx), "robot", h], capture_output=True, text=True)
        assert p.returncode == 0 and "mx robot describe <dataset>" in p.stdout and "mx robot search" in p.stdout
        assert "mx robot <verb> --help" in p.stdout
    p = subprocess.run([str(mx), "help"], capture_output=True, text=True)
    assert "mx robot" in p.stdout and "--vector" in p.stdout


@pytest.mark.parametrize("verb", ["describe", "sql", "decode", "search", "export", "embed", "plugins"])
def test_each_verb_has_help_with_an_example(mx, verb):
    """F-231b: `mx robot <verb> --help` (and -h, and `mx robot help <verb>`) prints the verb's options and one example, exit 0, even
    with the verb's required arguments missing."""
    outs = []
    for args in (["robot", verb, "--help"], ["robot", verb, "-h"], ["robot", "help", verb], ["robot", verb, "x", "--json", "--help"]):
        p = subprocess.run([str(mx)] + args, capture_output=True, text=True)
        assert p.returncode == 0 and p.stderr == "", (args, p.stderr)
        outs.append(p.stdout)
    assert len(set(outs)) == 1
    text = outs[0]
    assert text.startswith(f"usage: mx robot {verb}") and "--plugin-path" in text
    examples = [l for l in text.splitlines() if l.startswith("example: ")]
    assert len(examples) == 1 and examples[0].startswith(f"example: mx robot {verb} ")


# ---- sql ----------------------------------------------------------------------------------------------------------

SQL = ["SELECT task, count(*) AS n, sum(length) AS frames FROM episodes GROUP BY task ORDER BY task",
       "SELECT episode_index, length, seconds, robot FROM episodes WHERE seconds > 13 ORDER BY episode_index",
       "SELECT count(*), min(timestamp), max(\"index\") FROM frames",
       "SELECT * FROM tasks"]


def rows_of(arrow):
    return [list(r.values()) for r in arrow.to_pylist()]


@pytest.mark.parametrize("query", SQL)
def test_sql_equals_the_c_api(mx, native, query):
    root = snapshot(SO100)
    got, _, _ = run(mx, ["robot", "sql", SO100, query, "--json"])
    assert list(got) == KEYS["sql"]                                         # F-231c: the keys fixture's sql object
    with native.Dataset(str(root)) as ds:
        want = ds.sql(query)
    assert [c["name"] for c in got["columns"]] == want.column_names
    assert got["rows"] == rows_of(want) and got["row_count"] == want.num_rows and got["truncated"] is False
    assert any("dataset lerobot/svla_so100_pickplace: tables episodes (50 rows)" in n for n in got["notes"])
    p = subprocess.run([str(mx), "robot", "sql", SO100, query, "--csv"], capture_output=True, text=True, check=True)
    lines = list(csv.reader(io.StringIO(p.stdout)))
    assert lines[0] == want.column_names and len(lines) == want.num_rows + 1


def test_sql_with_query_vectors_equals_sql_params(mx, native, tmp_path):
    root = snapshot(SO100)
    q = np.array([0.5, -1.0, 2.0, 0.25, 1.0, -0.5], np.float32)
    f32 = tmp_path / "q.f32"
    q.astype("<f4").tofile(f32)
    npy = tmp_path / "q.npy"
    np.save(npy, q)
    queries = ['SELECT episode_index, frame_index, dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 7',
               'SELECT episode_index, max(dot("observation.state", ?)) AS s FROM frames GROUP BY episode_index ORDER BY s DESC LIMIT 5',
               'SELECT frame_index, dot(action, ?) AS s FROM frames WHERE episode_index = 3 ORDER BY s DESC LIMIT 4']
    with native.Dataset(str(root)) as ds:
        for query in queries:
            want = rows_of(ds.sql(query, [q]))
            for flag in (["--vector", f32], ["--vector", npy], ["--param", ",".join(str(float(x)) for x in q)]):
                got, _, _ = run(mx, ["robot", "sql", SO100, query] + flag)
                assert got["rows"] == want, (query, flag)
    e = error(mx, ["robot", "sql", SO100, queries[0]], "OMX_E_ARG")      # no vector for the `?`
    assert e["message"]
    e = error(mx, ["robot", "sql", SO100, queries[0], "--vector", tmp_path / "missing.f32"], "OMX_E_IO")
    assert "missing.f32" in e["message"]
    (tmp_path / "odd.f32").write_bytes(b"\x00\x00\x80?\x00")
    assert error(mx, ["robot", "sql", SO100, queries[0], "--vector", tmp_path / "odd.f32"], "OMX_E_FORMAT")


def test_sql_errors(mx):
    snapshot(SO100)
    e = error(mx, ["robot", "sql", SO100, "SELECT nope FROM episodes"], "OMX_E_ARG")
    assert e["message"].startswith("SQL error at line 1, column 8") and "nope" in e["message"]
    # F-231b: a name sql does not find lists the tables and columns it can name (describe shows the same)
    assert e["hint"].startswith("the tables and columns sql sees: episodes (") and "frames (" in e["hint"] and "tasks (" in e["hint"]
    assert '"observation.state"' in e["hint"] and "episode_index" in e["hint"]
    d, _, _ = run(mx, ["robot", "describe", SO100])
    for name, t in d["tables"].items():
        assert all((c["name"] if c["name"].replace("_", "").isalnum() and c["name"].islower() else f'"{c["name"]}"') in e["hint"]
                   for c in t["columns"]), name
    error(mx, ["robot", "sql", "lerobot/omx_not_in_the_cache", "SELECT 1"], "OMX_E_IO")


def test_data_files_without_a_timestamp_are_refused(mx, tmp_path):
    """`mx` says so in one line (`open_dataset`'s refusal; `open_lerobot`'s own is in mojo/tests/test_lerobot.mojo)."""
    import test_robot_dataset_paths as paths
    root = paths.make(snapshot(SO100), tmp_path / "x", data=False, videos=False)
    cut = lambda t: t.drop_columns(["timestamp"])
    paths.many_files(snapshot(SO100), root, 2, {0: cut, 1: cut})
    assert "no timestamp" in error(mx, ["robot", "sql", str(root), "SELECT count(*) FROM frames"], "OMX_E_FORMAT")["message"]


def test_sql_refuses_bad_params_and_a_missing_gpu(mx, tmp_path):
    """F-231b nits: `--param 1,,2` (an empty value), more --vector / --param than the query's `?`s, and `--device gpu` without a GPU
    (CUDA_VISIBLE_DEVICES="" here; it ran on the CPU before) are refused, in mx robot sql and mx sql alike."""
    snapshot(SO100)
    q = 'SELECT frame_index, dot("observation.state", ?) AS s FROM frames ORDER BY s DESC LIMIT 2'
    e = error(mx, ["robot", "sql", SO100, q, "--param", "1,,2,3,4,5,6"], "OMX_E_ARG")
    assert "empty value" in e["message"]
    error(mx, ["robot", "sql", SO100, q, "--param", "1,2,3,4,5,6,"], "OMX_E_ARG")
    e = error(mx, ["robot", "sql", SO100, q, "--param", "1,2,3,4,5,6", "--param", "1,2,3,4,5,6"], "OMX_E_ARG")
    assert e["message"] == "2 query vectors given (--vector / --param) but the query has 1 `?`: each binds one `?`, in the order written"
    e = error(mx, ["robot", "sql", SO100, "SELECT '?' AS q, \"?\" FROM tasks -- ?", "--param", "1"], "OMX_E_ARG")
    assert "the query has 0 `?`s" in e["message"]                        # a `?` in a string, a name or a comment is no placeholder
    p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--param", "1,2"], capture_output=True, text=True)
    assert p.returncode == 1 and "but the query has 0 `?`s" in json.loads(p.stdout)["error"]["message"]
    p = subprocess.run([str(mx), "sql", "SELECT 1 AS x", "--param", "1,,2"], capture_output=True, text=True)
    assert p.returncode == 1 and "empty value" in json.loads(p.stdout)["error"]["message"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    p = subprocess.run([str(mx), "robot", "sql", SO100, "SELECT count(*) FROM frames", "--device", "gpu", "--json"], capture_output=True,
                       text=True, env=env)
    assert p.returncode == 1 and p.stderr == "" and json.loads(p.stdout)["error"]["code"] == "OMX_E_NO_GPU", p.stdout


def test_sql_out_is_fresh_or_forced_and_never_written_through_a_link(mx, tmp_path):
    """F-231b: `--out` refuses an existing path (a file, a link, a dangling link) without --force; with --force the new file is written
    under a temporary name and renamed into place, so a link is replaced and its target left alone; parent folders are made, as
    export makes its own."""
    snapshot(SO100)
    q = "SELECT episode_index, length FROM episodes ORDER BY episode_index LIMIT 3"
    out = tmp_path / "new" / "deeper" / "rows.json"                     # the folders do not exist yet
    got, _, _ = run(mx, ["robot", "sql", SO100, q, "--out", out])
    assert got["out"] == str(out)
    rows = json.loads(out.read_text())["rows"]
    assert len(rows) == 3 and "wrote 3 rows to" in " ".join(got["notes"])
    e = error(mx, ["robot", "sql", SO100, q, "--out", out], "OMX_E_ARG")
    assert "already exists" in e["message"] and "--force" in e["hint"]
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    link = tmp_path / "link.json"
    link.symlink_to(victim)
    error(mx, ["robot", "sql", SO100, q, "--out", link], "OMX_E_ARG")
    dangling = tmp_path / "dangling.json"
    dangling.symlink_to(tmp_path / "nowhere.json")
    error(mx, ["robot", "sql", SO100, q, "--out", dangling], "OMX_E_ARG")
    assert not (tmp_path / "nowhere.json").exists()
    run(mx, ["robot", "sql", SO100, q, "--out", link, "--force"])
    assert victim.read_text() == "keep me" and not link.is_symlink() and len(json.loads(link.read_text())["rows"]) == 3
    run(mx, ["robot", "sql", SO100, q, "--csv", "--out", dangling, "--force"])
    assert not dangling.is_symlink() and dangling.read_text().startswith("episode_index,length") and not (tmp_path / "nowhere.json").exists()
    run(mx, ["robot", "sql", SO100, q, "--format", "parquet", "--out", tmp_path / "p" / "r.parquet"])
    assert pq.read_table(tmp_path / "p" / "r.parquet").num_rows == 3
    error(mx, ["robot", "sql", SO100, q, "--format", "parquet", "--out", tmp_path / "p" / "r.parquet"], "OMX_E_ARG")
    run(mx, ["robot", "sql", SO100, q, "--format", "parquet", "--out", tmp_path / "p" / "r.parquet", "--force"])
    error(mx, ["robot", "sql", SO100, q, "--out", tmp_path], "OMX_E_ARG")                     # a folder: never
    assert sorted(p.name for p in tmp_path.rglob("*") if ".mx-" in p.name) == []          # no temporary file left behind


def _getfacl(path):
    return subprocess.run(["getfacl", "-cp", str(path)], capture_output=True, text=True).stdout


def test_robot_sql_out_replacing_a_file_never_widens_it_whatever_the_acls(mx, tmp_path):
    """F-231i: `mx robot sql --out f --force` over every ACL combination (old file with / without an ACL, folder with / without a default
    ACL): the new file's getfacl is the old file's (the folder's inherited entries are removed when the old file had none)."""
    from test_mx import acl_cases
    snapshot(SO100)
    q = "SELECT episode_index FROM episodes ORDER BY episode_index LIMIT 2"
    for hook in ("", "no-tmpfile"):
        for label, f in acl_cases(tmp_path / f"h{hook}"):
            want = _getfacl(f)
            run(mx, ["robot", "sql", SO100, q, "--csv", "--out", f, "--force"], env=dict(os.environ, OMXCORE_MX_TEST_HOOK=hook))
            assert f.read_text().startswith("episode_index") and _getfacl(f) == want, (hook, label, want, _getfacl(f))


@pytest.mark.parametrize("hooks", ["no-tmpfile,temp-swapped-after-check", "no-tmpfile,no-proc-link,temp-swapped-after-check",
                                   "no-tmpfile,no-proc-link,temp-swapped-at-link"])
def test_robot_sql_out_never_links_a_swapped_temp_name(mx, tmp_path, hooks):
    """F-231h / F-231i: `mx robot sql --out` without --force links the temp-name file into place (`mx sql` replaces, so it never takes
    this path). A link swapped in at the temp name after the (dev, ino) check must never land at --out: on Linux the open file is
    linked through /proc/self/fd/N (the file lost its name: ENOENT, refused); with no /proc (`no-proc-link`) the temp name is checked
    again right before the by-name link, and a swap between that check and the link (`temp-swapped-at-link`) is seen at --out after
    it, taken back and refused. Nothing at --out, the decoy untouched."""
    snapshot(SO100)
    out = tmp_path / "o.json"
    p = subprocess.run([str(mx), "robot", "sql", SO100, "SELECT 1 AS x", "--out", str(out), "--json"], capture_output=True, text=True,
                       env=dict(os.environ, OMXCORE_MX_TEST_HOOK=hooks))
    assert not out.is_symlink() and not out.exists(), (p.stdout, out.is_symlink())
    assert p.returncode == 1 and "was replaced" in json.loads(p.stdout)["error"]["message"], p.stdout
    assert (tmp_path / "o.json.decoy").read_text() == "decoy\n"
    assert sorted(x.name for x in tmp_path.iterdir()) == ["o.json.decoy"], sorted(x.name for x in tmp_path.iterdir())


def test_robot_sql_out_whose_folder_goes_away_is_not_called_a_replaced_temp_name(mx, tmp_path):
    """F-231i: ENOENT from the link because --out's folder was removed (renamed away here, with the temp name in it) said "its temp
    name ... was replaced while mx was writing"; it says the folder now."""
    snapshot(SO100)
    d = tmp_path / "d"
    d.mkdir()
    for hooks in ("no-tmpfile,out-folder-moved", "no-tmpfile,no-proc-link,out-folder-moved"):
        p = subprocess.run([str(mx), "robot", "sql", SO100, "SELECT 1 AS x", "--out", str(d / "o.json"), "--json"], capture_output=True,
                           text=True, env=dict(os.environ, OMXCORE_MX_TEST_HOOK=hooks))
        msg = json.loads(p.stdout)["error"]["message"]
        assert p.returncode == 1 and "was replaced" not in msg and "folder" in msg, (hooks, msg)
        (tmp_path / "d.moved").rename(d)
        for x in d.iterdir():
            x.unlink()


@pytest.fixture(scope="module")
def pool():
    if not INDEX.exists():
        pytest.skip("no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
    t = pq.read_table(INDEX)
    v = t["vector"].combine_chunks()
    vec = v.values.to_numpy(zero_copy_only=False).reshape(len(t), v.type.list_size).astype(np.float32)
    return t, vec


def test_mx_sql_binds_vectors_over_an_index_file(mx, pool, tmp_path):
    t, vec = pool
    q = vec[1234] * 0.6 + vec[20000] * 0.4
    q = (q / np.linalg.norm(q)).astype(np.float32)
    f = tmp_path / "q.f32"
    q.tofile(f)
    query = "SELECT episode, t, dot(vector, ?) AS s FROM idx ORDER BY s DESC LIMIT 10"       # nearest-k reads a registered table (-t)
    reg = ["-t", f"idx={INDEX}"]
    p = subprocess.run([str(mx), "sql", query, "--vector", str(f)] + reg, capture_output=True, text=True)
    assert p.returncode == 0, p.stdout + p.stderr
    got = json.loads(p.stdout)
    assert any("it holds a VECTOR column" in n for n in got["notes"])
    s = vec @ q
    order = np.argsort(-s, kind="stable")[:10]
    assert np.allclose([r[2] for r in got["rows"]], s[order], atol=1e-5)
    assert [r[0] for r in got["rows"]][:3] == t["episode"].to_numpy()[order][:3].tolist()
    p2 = subprocess.run([str(mx), "sql", query, "--param", ",".join(repr(float(x)) for x in q)] + reg, capture_output=True, text=True)
    assert json.loads(p2.stdout)["rows"] == got["rows"]
    bad = subprocess.run([str(mx), "sql", query, "--vector", str(tmp_path / "none.f32")] + reg, capture_output=True, text=True)
    assert bad.returncode == 1 and "none.f32" in json.loads(bad.stdout)["error"]["message"]
    # F-231b: the index file named in FROM works too (mx reads it whole and runs the query on it as a registered table)
    for named in (f"FROM '{INDEX}'", f"from   '{INDEX}' AS i"):
        q2 = f"SELECT episode, t, dot(vector, ?) AS s {named} ORDER BY s DESC LIMIT 10"
        p3 = subprocess.run([str(mx), "sql", q2, "--vector", str(f)], capture_output=True, text=True)
        assert p3.returncode == 0, p3.stdout + p3.stderr
        assert json.loads(p3.stdout)["rows"] == got["rows"], named
    p4 = subprocess.run([str(mx), "sql", f"SELECT count(*) AS n FROM '{INDEX}' WHERE task <> '{INDEX}'"], capture_output=True, text=True)
    assert p4.returncode == 0 and json.loads(p4.stdout)["rows"] == [[len(t)]], p4.stdout      # (a literal elsewhere is left alone)


def test_robot_sql_attaches_an_index_as_moments(mx, pool):
    """F-231b (the design's `mx robot sql --index`): the index's rows of this dataset as table `moments`, `?` vectors over them."""
    t, vec = pool
    snapshot(SO100)
    mine = np.array(t["dataset"].to_pylist()) == SO100
    got, _, _ = run(mx, ["robot", "sql", SO100, "SELECT count(*) AS n, count(DISTINCT episode) AS e FROM moments", "--index", INDEX])
    assert got["rows"] == [[int(mine.sum()), len(set(np.array(t["episode"].to_pylist())[mine]))]]
    assert any(n.startswith(f"index {INDEX}: table moments (") for n in got["notes"])
    q = vec[np.flatnonzero(mine)[5]]
    query = "SELECT episode, max(dot(vector, ?)) AS s FROM moments GROUP BY episode ORDER BY s DESC LIMIT 5"
    got, _, _ = run(mx, ["robot", "sql", SO100, query, "--index", INDEX, "--param", ",".join(repr(float(x)) for x in q)])
    s = vec[mine] @ q
    eps = np.array(t["episode"].to_pylist())[mine]
    best = {}
    for e, v in zip(eps, s):
        best[e] = max(best.get(e, -np.inf), v)
    want = sorted(best.items(), key=lambda x: -x[1])[:5]
    assert [r[0] for r in got["rows"]][:2] == [w[0] for w in want][:2]
    assert np.allclose([r[1] for r in got["rows"]], [w[1] for w in want], atol=1e-5)
    e = error(mx, ["robot", "sql", SO100, "SELECT nope FROM moments", "--index", INDEX], "OMX_E_ARG")
    assert "moments (dataset, robot, episode, t, task, seconds, vector)" in e["hint"]
    e = error(mx, ["robot", "sql", SO100, "SELECT 1", "--index", "/nonexistent/idx.parquet"], "OMX_E_IO")


# ---- search -------------------------------------------------------------------------------------------------------

def reference(t, vec, like=None, q=None, where=None, k=10, unit="episode"):
    """NumPy brute force of robot/search.py `Index.search` (the oracle): episodes in first-seen order, like = the mean of the examples'
    normalised mean vectors (examples left out), a vector = each episode's best moment; ties to the lower row."""
    keys = list(zip(t["dataset"].to_pylist(), t["episode"].to_pylist()))
    pos, ep_of = {}, np.empty(len(keys), np.int64)
    for i, key in enumerate(keys):
        ep_of[i] = pos.setdefault(key, len(pos))
    G = len(pos)
    sums = np.zeros((G, vec.shape[1]), np.float64)
    np.add.at(sums, ep_of, vec)
    ep_v = sums / np.linalg.norm(sums, axis=1, keepdims=True)
    first = np.unique(ep_of, return_index=True)[1]
    exclude = []
    if like is not None:
        exclude = [pos[x] for x in like]
        qq = ep_v[exclude].mean(0)
        qq /= np.linalg.norm(qq)
        s = vec @ qq if unit == "moment" else ep_v @ qq
    else:
        s = vec.astype(np.float64) @ q.astype(np.float64)
        if unit == "episode":
            m = np.full(G, -np.inf)
            np.maximum.at(m, ep_of, s)
            s = m
    rows = np.arange(len(t)) if unit == "moment" else first
    if where is not None:
        s = np.where(where(rows), s, -np.inf)
    for g in exclude:
        if unit == "moment":
            s = np.where(ep_of == g, -np.inf, s)
        else:
            s[g] = -np.inf
    order = np.argsort(-s, kind="stable")
    order = order[np.isfinite(s[order])][:k]
    return [{"row": int(i), "score": float(s[i]), "dataset": keys[rows[i]][0], "episode": keys[rows[i]][1]} for i in order]


def agree(got, want, label):
    """Same scores in order (float sums in another order differ by ~1e-6), the same rows wherever the gap to the neighbours is clear."""
    assert len(got) == len(want), (label, len(got), len(want))
    ws = [w["score"] for w in want]
    assert np.allclose([g["score"] for g in got], ws, atol=2e-4), label
    for i, (g, w) in enumerate(zip(got, want)):
        near = [abs(ws[i] - ws[j]) < 2e-4 for j in (i - 1, i + 1) if 0 <= j < len(ws)]
        if not any(near):
            assert (g["row"], g["dataset"], g["episode"]) == (w["row"], w["dataset"], w["episode"]), (label, i, g, w)


@pytest.fixture(scope="module")
def query_vector(pool, tmp_path_factory):
    t, vec = pool
    q = vec[1234] * 0.6 + vec[20000] * 0.4
    q = (q / np.linalg.norm(q)).astype(np.float32)
    f = tmp_path_factory.mktemp("q") / "q.f32"
    q.tofile(f)
    return q, f


def search_cases(t, q_file):
    robot = np.array(t["robot"].to_pylist())
    seconds = t["seconds"].to_numpy()
    tt = t["t"].to_numpy()
    lib, so = "lerobot/libero", SO100
    return [
        ("one example", ["--like", f"{lib}:7", "-k", "24"], dict(like=[(lib, 7)], k=24)),
        ("example, panda, long", ["--like", f"{lib}:7", "--where", "robot = 'panda' AND seconds > 10", "-k", "12"],
         dict(like=[(lib, 7)], k=12, where=lambda r: (robot[r] == "panda") & (seconds[r] > 10))),
        ("two examples", ["--like", f"{lib}:7,{so}:3", "-k", "15"], dict(like=[(lib, 7), (so, 3)], k=15)),
        ("two examples, repeated flag", ["--like", f"{so}:3", "--like", f"{so}:5", "-k", "8"], dict(like=[(so, 3), (so, 5)], k=8)),
        ("example, moments", ["--like", f"{so}:3", "--unit", "moment", "--where", "t >= 2", "-k", "30"],
         dict(like=[(so, 3)], unit="moment", k=30, where=lambda r: tt[r] >= 2)),
        ("vector, best moment", ["--vector", q_file, "-k", "10"], dict(k=10)),
        ("vector, best moment, so100", ["--vector", q_file, "--where", "robot = 'so100'", "-k", "10"],
         dict(k=10, where=lambda r: robot[r] == "so100")),
        ("vector, moments", ["--vector", q_file, "--unit", "moment", "-k", "50"], dict(unit="moment", k=50)),
    ]


def test_search_equals_a_numpy_brute_force(mx, pool, query_vector):
    t, vec = pool
    q, f = query_vector
    for label, flags, kw in search_cases(t, f):
        got, _, _ = run(mx, ["robot", "search", INDEX] + flags + ["--json"])
        assert list(got) == KEYS["search"] and list(got["index"]) == KEYS["search_index"], got.keys()
        assert got["index"]["moments"] == len(t) and got["index"]["dim"] == vec.shape[1]
        want = reference(t, vec, q=q if "like" not in kw else None, **kw)
        agree(got["hits"], want, label)
        for h in got["hits"]:
            assert list(h) == KEYS["search_hit_moment" if kw.get("unit") == "moment" else "search_hit"]


@pytest.mark.skipif(not ROBOTICS_PY.exists(), reason="no robotics env (the Python search reference needs torch)")
def test_search_equals_the_python_cli(mx, pool, query_vector, tmp_path):
    t, vec = pool
    q, f = query_vector
    for label, flags, kw in search_cases(t, f):
        if "--vector" in flags:
            continue                                           # the Python CLI has no --vector: the brute force covers it
        py_flags = []
        for i in range(0, len(flags), 2):                      # the Python CLI takes one dataset:episode per --like
            if flags[i] == "--like":
                for x in flags[i + 1].split(","):
                    py_flags += ["--like", x]
            else:
                py_flags += flags[i:i + 2]
        got, _, _ = run(mx, ["robot", "search", INDEX] + flags + ["--json"])
        for answer in (py_cli(["search", "--index", INDEX] + py_flags + ["--json"], python=ROBOTICS_PY),   # the Python CLI
                       ref_cli(["search", "--index", INDEX] + py_flags + ["--json"])):                      # the oracle
            assert list(answer) == KEYS["search"] and list(answer["index"]) == KEYS["search_index"]  # F-231b: mx's object (D-W13)
            want = answer["hits"]
            assert answer["index"] == {k: v for k, v in got["index"].items()} | {"path": str(INDEX)}
            agree(got["hits"], want, label)
            assert all(g["task"] == w["task"] and g["robot"] == w["robot"] for g, w in zip(got["hits"], want)), label
            if len(got["hits"]) == len(want) and all(abs(g["score"] - w["score"]) < 5e-5 for g, w in zip(got["hits"], want)):
                assert [g["row"] for g in got["hits"]][:3] == [w["row"] for w in want][:3], label


def test_search_limited_to_a_dataset(mx, pool):
    t, vec = pool
    snapshot(SO100)
    got, _, _ = run(mx, ["robot", "search", SO100, "--index", INDEX, "--like", "3", "-k", "60", "--json"])
    assert len(got["hits"]) == 49 and {h["dataset"] for h in got["hits"]} == {SO100}
    dsname = np.array(t["dataset"].to_pylist())
    want = reference(t, vec, like=[(SO100, 3)], k=60, where=lambda r: dsname[r] == SO100)
    agree(got["hits"], want, "dataset-limited")
    assert "limited to dataset lerobot/svla_so100_pickplace" in got["notes"]


def test_search_on_the_gpu_equals_the_cpu(mx, pool, query_vector):
    from omxcore.robot import _lib as native
    q, f = query_vector
    try:
        if not native.gpu_available():
            pytest.skip("no GPU")
    except OSError:
        pytest.skip("no libomxcore_robot.so")
    for flags in (["--like", "lerobot/libero:7"], ["--vector", f], ["--vector", f, "--unit", "moment"]):
        a, _, _ = run(mx, ["robot", "search", INDEX, "-k", "20", "--device", "cpu"] + flags)
        b, _, _ = run(mx, ["robot", "search", INDEX, "-k", "20", "--device", "gpu"] + flags)
        assert a["device"] == "cpu" and b["device"] == "gpu"
        agree(b["hits"], a["hits"], str(flags))


def test_search_errors(mx, pool, tmp_path):
    t, vec = pool
    np.ones(5, np.float32).tofile(tmp_path / "short.f32")
    e = error(mx, ["robot", "search", INDEX, "--vector", tmp_path / "short.f32"], "OMX_E_MISMATCH", status=2)
    assert e["message"] == "a query vector of shape (5,); the pool holds 768-wide vectors"
    e = error(mx, ["robot", "search", INDEX, "--like", "lerobot/libero:99999"], "OMX_E_ARG")
    assert "no episode 99999 of dataset `lerobot/libero`" in e["message"]
    # F-231b: a --where error points at the user's text (the hidden SELECT taken off) and names the columns it may use
    e = error(mx, ["robot", "search", INDEX, "--like", "lerobot/libero:7", "--where", "nope > 1"], "OMX_E_ARG")
    assert e["message"] == "--where: SQL error at line 1, column 1: column `nope` not found in table `moments`", e
    assert e["hint"] == "--where may name dataset, robot, episode, task, seconds (and t with --unit moment)"
    e = error(mx, ["robot", "search", INDEX, "--like", "lerobot/libero:7", "--unit", "moment", "--where", "seconds > 1 AND bogus"], "OMX_E_ARG")
    assert e["message"].startswith("--where: SQL error at line 1, column 17: ") and "bogus" in e["message"], e
    assert e["hint"] == "--where may name dataset, robot, episode, t, task, seconds"
    e = error(mx, ["robot", "search", INDEX, "--phrase", "pick up the cube"], "OMX_E_PLUGIN")
    assert "records none" in e["message"]                                 # the pool predates the recorded embedder
    assert "python -m omxcore.robot search" in e["hint"] and "--vector" in e["hint"] and "--embedder NAME" in e["hint"]
    error(mx, ["robot", "search", INDEX, "--like", "lerobot/libero:7", "--embedder", "embeddinggemma"], "OMX_E_PLUGIN")
    e = error(mx, ["robot", "search", tmp_path / "none.parquet", "--like", "a:1"], "OMX_E_IO")
    assert "none.parquet" in e["message"]
    snapshot(SO100)
    e = error(mx, ["robot", "search", SO100, "--like", "3"], "OMX_E_STATE")
    assert "--index" in e["hint"]
    (tmp_path / "junk.parquet").write_bytes(b"PAR1 not really")
    error(mx, ["robot", "search", tmp_path / "junk.parquet", "--like", "a:1"], "OMX_E_FORMAT")
    pq.write_table(t.select(["dataset", "episode"]).slice(0, 10), tmp_path / "thin.parquet")
    e = error(mx, ["robot", "search", tmp_path / "thin.parquet", "--like", "a:1"], "OMX_E_FORMAT")
    assert "no TEXT column `robot`" in e["message"]


# ---- decode -------------------------------------------------------------------------------------------------------

def test_decode_equals_the_c_api(mx, native, tmp_path):
    root = snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    if not native.nvdec_available():
        from omxcore.robot import plugins
        if "dav1d" in [p.name for p in plugins.list("decoder")]:
            pytest.skip("no NVDEC: decode runs on dav1d here (tests/test_robot_decoders.py::test_mx_decode_with_dav1d)")
        e = error(mx, ["robot", "decode", SO100, "--episode", "3", "--times", "0", "--out", tmp_path / "f.npy"], "OMX_E_NO_GPU")
        assert e["hint"]
        return
    times = [0.0, 0.5, 1.0, 2.25, 99.0]
    with native.Dataset(str(root)) as ds:
        cams = ds.cameras
        want = ds.frames(3, times)
        want_wrist = ds.frames(7, times[:2], cams[1])
    got, _, err = run(mx, ["robot", "decode", SO100, "--episode", "3", "--times", ",".join(map(str, times)), "--out", tmp_path / "f.npy", "--json"])
    assert err == ""
    assert got["shape"] == list(want.shape) and got["camera"] == cams[0] and got["decoder"] == "nvdec" and got["sidecar"] is None
    assert got["times"] == times and got["episode"] == 3 and got["dataset"] == SO100
    a = np.load(tmp_path / "f.npy")
    assert a.dtype == np.uint8 and np.array_equal(a, want)
    got, _, _ = run(mx, ["robot", "decode", root, "--episode", "7", "--times", "0,0.5", "--camera", cams[1], "--out", tmp_path / "w.raw"])
    raw = np.fromfile(tmp_path / "w.raw", np.uint8)
    side = json.loads((tmp_path / "w.raw.json").read_text())
    assert got["sidecar"] == str(tmp_path / "w.raw.json") and side["shape"] == list(want_wrist.shape) and side["layout"] == "NCHW"
    assert np.array_equal(raw.reshape(side["shape"]), want_wrist)


def test_decode_errors(mx, native, tmp_path):
    snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    out = tmp_path / "f.npy"
    e = error(mx, ["robot", "decode", SO100, "--episode", "999", "--times", "0", "--out", out], "OMX_E_ARG")
    assert "no episode 999" in e["message"]
    e = error(mx, ["robot", "decode", SO100, "--episode", "1", "--times", "0", "--camera", "nope", "--out", out], "OMX_E_ARG")
    assert "has no camera `nope`" in e["message"]
    e = error(mx, ["robot", "decode", SO100, "--episode", "1", "--times", "0", "--decoder", "no_such_decoder", "--out", out], "OMX_E_PLUGIN")
    assert "no decoder `no_such_decoder`" in e["message"] and "plugins/dav1d" in e["hint"]   # dav1d itself: tests/test_robot_decoders.py
    e = error(mx, ["robot", "decode", SO100, "--episode", "1", "--times", "0", "--device", "tpu", "--out", out], "OMX_E_ARG", status=2)
    assert "--device is auto, gpu or cpu" in e["message"]
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    got, _, _ = run(mx, ["robot", "decode", SO100, "--episode", "1", "--times", "0", "--out", tmp_path / "no" / "f.npy"])   # F-231b: as export,
    assert got["out"] == str(tmp_path / "no" / "f.npy") and np.load(tmp_path / "no" / "f.npy").shape[0] == 1          # folders are made
    e = error(mx, ["robot", "decode", SO100, "--episode", "1", "--times", "0", "--out", tmp_path / "no" / "f.npy"], "OMX_E_ARG")
    assert "already exists" in e["message"] and "--force" in e["hint"]
    e = error(mx, ["robot", "decode", SO100, "--episode", "1", "--times", "0,0.5,1", "--gpu-budget", "1M", "--out", out], "OMX_E_BUDGET")
    assert "need 2.6 MB of device memory, 1.0 MB can be used" in e["message"] and e["hint"]
    assert not out.exists()                                    # refused before anything was decoded or written


# ---- export -------------------------------------------------------------------------------------------------------

def files_of(d):
    return sorted(str(p.relative_to(d)) for p in Path(d).rglob("*"))


def same_bytes(a, b):
    """Every file equal: byte for byte, except a Parquet file, whose tables must be equal (the C library and mx may link
    different zstd builds, so the compressed pages can differ in size while holding the same values)."""
    for rel in files_of(a):
        pa_, pb = Path(a) / rel, Path(b) / rel
        if not pa_.is_file():
            continue
        if rel.endswith(".parquet"):
            ta, tb = pq.read_table(pa_), pq.read_table(pb)
            assert ta.equals(tb) and ta.schema.metadata == tb.schema.metadata, rel
        else:
            assert pa_.read_bytes() == pb.read_bytes(), rel


def test_export_equals_the_python_cli_and_the_c_api(mx, native, tmp_path):
    root = snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    got, _, _ = run(mx, ["robot", "export", SO100, "--episodes", "3,1,7", "--out", tmp_path / "mx", "--json"])
    want = py_cli(["export", SO100, "--episodes", "3,1,7", "--out", tmp_path / "py", "--json"])
    assert list(want) == KEYS["export"] and list(got) == KEYS["export"] + KEYS["export_mx"]      # F-231c: the keys fixture
    assert {k: got[k] for k in want} == want | {"out": str(tmp_path / "mx")}
    assert got["episodes"] == 3 and got["videos_linked"] + got["videos_copied"] == 2 and got["frames"] > 0
    assert files_of(tmp_path / "mx") == files_of(tmp_path / "py")
    for rel in files_of(tmp_path / "mx"):
        if rel.endswith(".parquet") and rel.startswith("data/"):
            a, b = pq.read_table(tmp_path / "mx" / rel), pq.read_table(tmp_path / "py" / rel)
            assert a.num_rows == b.num_rows == got["frames"]
            for c in ("episode_index", "frame_index", "index", "timestamp"):
                assert a[c].to_pylist() == b[c].to_pylist(), c
    with native.Dataset(str(root)) as ds:
        ds.export(str(tmp_path / "c"), episodes=[3, 1, 7])
        ds.export(str(tmp_path / "c2"), ranges=[(3, 1.5, 4.0), (1, 0.0, 2.0)])
    same_bytes(tmp_path / "mx", tmp_path / "c")
    got2, _, _ = run(mx, ["robot", "export", root, "--ranges", "3:1.5:4.0,1:0:2", "--out", tmp_path / "mx2"])
    assert got2["episodes"] == 2 and files_of(tmp_path / "mx2") == files_of(tmp_path / "c2")
    same_bytes(tmp_path / "mx2", tmp_path / "c2")


def test_export_from_search(mx, pool, tmp_path):
    snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    got, text, _ = run(mx, ["robot", "search", INDEX, "--like", f"{SO100}:3", "--like", "lerobot/libero:7", "-k", "40"])
    (tmp_path / "hits.json").write_text(text)
    mine = list(dict.fromkeys(h["episode"] for h in got["hits"] if h["dataset"] == SO100))
    assert mine
    out, _, _ = run(mx, ["robot", "export", SO100, "--from-search", tmp_path / "hits.json", "--out", tmp_path / "a"])
    assert out["episodes"] == len(mine)
    (tmp_path / "bare.json").write_text(json.dumps(got["hits"]))          # the Python CLI's bare list (before D-W13)
    out2, _, _ = run(mx, ["robot", "export", SO100, "--from-search", tmp_path / "bare.json", "--out", tmp_path / "b"])
    assert out2["episodes"] == len(mine)
    same_bytes(tmp_path / "a", tmp_path / "b")
    (tmp_path / "none.json").write_text(json.dumps({"hits": [h for h in got["hits"] if h["dataset"] != SO100]}))
    e = error(mx, ["robot", "export", SO100, "--from-search", tmp_path / "none.json", "--out", tmp_path / "c"], "OMX_E_ARG")
    assert "holds no hits of dataset `lerobot/svla_so100_pickplace`" in e["message"]
    (tmp_path / "junk.json").write_text("[1, 2")
    e = error(mx, ["robot", "export", SO100, "--from-search", tmp_path / "junk.json", "--out", tmp_path / "c"], "OMX_E_FORMAT")
    assert f"`{tmp_path / 'junk.json'}` is not JSON" in e["message"]                     # F-231b: the error names the file
    for bad in (2.7, 1e300, -1, 2 ** 41):                                                   # F-231b: not read as 2, nor overflowed
        (tmp_path / "bad.json").write_text(json.dumps({"hits": [{"dataset": SO100, "episode": bad}]}))
        e = error(mx, ["robot", "export", SO100, "--from-search", tmp_path / "bad.json", "--out", tmp_path / "c"], "OMX_E_FORMAT")
        assert "an episode is a whole number 0 .. 2^40 - 1" in e["message"], bad
    assert not (tmp_path / "c").exists()
    error(mx, ["robot", "export", SO100, "--from-search", tmp_path / "missing.json", "--out", tmp_path / "c"], "OMX_E_IO")


def test_export_errors(mx, tmp_path):
    snapshot(SO100)
    (tmp_path / "full").mkdir()
    (tmp_path / "full" / "x").write_text("x")
    e = error(mx, ["robot", "export", SO100, "--episodes", "1", "--out", tmp_path / "full"], "OMX_E_ARG")
    assert "is not empty" in e["message"]
    e = error(mx, ["robot", "export", SO100, "--episodes", "1,999", "--out", tmp_path / "o"], "OMX_E_ARG")
    assert "999" in e["message"]
    error(mx, ["robot", "export", SO100, "--episodes", "1,1", "--out", tmp_path / "o"], "OMX_E_ARG")
    error(mx, ["robot", "export", SO100, "--ranges", "1:2:1", "--out", tmp_path / "o"], "OMX_E_ARG")
    assert not (tmp_path / "o").exists() or not any((tmp_path / "o").iterdir())


# ---- embed, plugins -----------------------------------------------------------------------------------------------

def _meancolor():
    r = subprocess.run(["bash", str(ROOT / "plugins" / "meancolor" / "build.sh")], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_embed_through_a_native_plugin(mx, tmp_path):
    """F-239: `mx robot embed` runs the engine's pipeline through meancolor (found in this checkout's plugins/*/build/): one
    index over two datasets, the embedder recorded, searchable by mx (tests/test_robot_embed.py compares it with C and Python)."""
    snapshot(SO100), snapshot("lerobot/svla_so100_stacking")
    _meancolor()
    out = tmp_path / "i.parquet"
    got, _, err = run(mx, ["robot", "embed", SO100, "lerobot/svla_so100_stacking", "--embedder", "meancolor", "--per-task", "3",
                           "--fps", "0.5", "--out", out, "--json"])
    assert err == ""
    assert got["embedder"] == {"plugin": "meancolor", "model_id": "omxcore/meancolor-grid4@1", "dim": 48, "normalized": True}
    assert list(got["per_dataset"]) == [SO100, "lerobot/svla_so100_stacking"] and got["index"] == str(out)
    t = pq.read_table(out)
    assert len(t) == got["moments"] == sum(d["frames"] for d in got["per_dataset"].values())
    assert set(t["dataset"].to_pylist()) == {SO100, "lerobot/svla_so100_stacking"}
    assert json.loads(pq.read_schema(out).metadata[b"omxcore.embedder"])["plugin"] == "meancolor"
    hits, _, _ = run(mx, ["robot", "search", out, "--like", f"{SO100}:0", "-k", "3", "--json"])
    assert len(hits["hits"]) == 3


def test_embed_refuses_a_python_or_missing_plugin(mx, tmp_path):
    snapshot(SO100)
    _meancolor()
    e = error(mx, ["robot", "embed", SO100, "--embedder", "embeddinggemma", "--out", tmp_path / "i.parquet"], "OMX_E_PLUGIN")
    assert "no embedder plugin `embeddinggemma`" in e["message"] and "native embedder plugins only" in e["message"]
    assert "python -m omxcore.robot embed" in e["hint"]
    assert not (tmp_path / "i.parquet").exists()
    error(mx, ["robot", "embed", SO100, "--out", tmp_path / "i.parquet"], "OMX_E_ARG", 2)                  # no --embedder
    error(mx, ["robot", "embed", SO100, "--embedder", "meancolor"], "OMX_E_ARG", 2)                          # no --out
    error(mx, ["robot", "embed", SO100, "--embedder", "meancolor", "--device", "tpu", "--out", tmp_path / "i.parquet"], "OMX_E_ARG", 2)
    e = error(mx, ["robot", "embed", SO100, "--embedder", "meancolor", "--device", "gpu", "--out", tmp_path / "i.parquet"],
              "OMX_E_PLUGIN")
    assert "host frames only" in e["message"]
    e = error(mx, ["robot", "embed", SO100, "--embedder", "meancolor", "--episodes", "4242", "--out", tmp_path / "i.parquet"],
              "OMX_E_ARG")
    assert "4242" in e["message"] and not (tmp_path / "i.parquet").exists()


def _cc():
    import shutil
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    return cc


@pytest.fixture(scope="module")
def fixture_plugins(tmp_path_factory):
    """tests/c/plugin_fixture.c built as one library (embedder `fixture_embedder`: dim 4, normalised, with embed_text), in a folder
    with a file that is no library (refused): what --plugin-path points at."""
    d = tmp_path_factory.mktemp("mxplugins")
    r = subprocess.run([_cc(), "-std=c11", "-O1", "-fPIC", "-shared", "-I", str(ROOT / "include"), str(ROOT / "tests/c/plugin_fixture.c"),
                        "-o", str(d / "libfixture.so"), "-lm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    (d / "libgarbage.so").write_text("not a shared library\n")
    return d


def test_plugins_lists_the_registry(mx, fixture_plugins):
    """F-231b: `mx robot plugins` is omx_plugin_registry_json: the built-ins, this checkout's native plugins (meancolor), what
    --plugin-path adds, and every refusal with its reason; --kind filters."""
    _meancolor()
    got, _, _ = run(mx, ["robot", "plugins", "--json"])
    assert list(got) == KEYS["plugins"] and "native plugins only" in got["notes"][0]
    names = {(p["kind"], p["name"]) for p in got["plugins"]}
    assert {("reader", "lerobot"), ("decoder", "nvdec"), ("embedder", "meancolor")} <= names, names
    for p in got["plugins"]:
        assert list(p)[:len(KEYS["plugin"])] == KEYS["plugin"], p
    mc = [p for p in got["plugins"] if p["name"] == "meancolor"][0]
    assert mc["source"] == "library" and mc["path"].endswith(".so") and mc["dim"] == 48 and "host_input" in " ".join(mc["caps"]).lower()
    got2, _, _ = run(mx, ["robot", "plugins", "--plugin-path", fixture_plugins, "--kind", "embedder"])
    assert {p["kind"] for p in got2["plugins"]} == {"embedder"}
    fx = [p for p in got2["plugins"] if p["name"] == "fixture_embedder"]
    assert fx and fx[0]["path"] == str(fixture_plugins / "libfixture.so") and fx[0]["model_id"] == "example/fixture-mean@1"
    assert str(fixture_plugins) == got2["search_path"][0]                    # searched first
    every, _, _ = run(mx, ["robot", "plugins", "--plugin-path", fixture_plugins])
    refused = [r for r in every["refused"] if (r["path"] or "").endswith("libgarbage.so")]
    assert len(refused) == 1 and list(refused[0]) == KEYS["refusal"] and refused[0]["reason"], every["refused"]
    assert {"fixture_reader", "fixture_decoder"} <= {p["name"] for p in every["plugins"]}
    e = error(mx, ["robot", "plugins", "--plugin-path", fixture_plugins / "nope"], "OMX_E_IO")
    assert "is not a folder" in e["message"]
    e = error(mx, ["robot", "plugins", "--plugin-path", "rel/dir"], "OMX_E_ARG", 2)
    assert "absolute" in e["message"]


@pytest.mark.parametrize("name,data,word", [
    ("v2_short.npy", b"\x93NUMPY\x02\x00\x10\x00", "truncated"),                      # F-231 review: crashed mx (SIGILL)
    ("v1_short.npy", b"\x93NUMPY\x01\x00\xff\x00", "truncated"),
    ("v1_2d.npy", None, "one-dimensional"),                                            # (1, 768) was read as one flat vector
    ("v1_nonascii.npy", b"\x93NUMPY\x01\x00\x04\x00\xff\xfe\xfd\n", "not ASCII"),
])
def test_malformed_npy_vectors_are_refused_never_crash(mx, tmp_path, name, data, word):
    """A malformed --vector .npy exits 1 with the error, as a subprocess: never a signal."""
    if not INDEX.exists():
        pytest.skip("no build/robotics/index.parquet (scripts/robotics/build_index.sh)")
    import numpy as np
    f = tmp_path / name
    if data is None:
        np.save(f, np.ones((1, 8), np.float32))
    else:
        f.write_bytes(data)
    for args in (["robot", "search", INDEX, "--vector", f, "--json"], ["sql", "SELECT 1 AS x", "--vector", f]):
        p = subprocess.run([str(mx)] + [str(a) for a in args], capture_output=True, text=True)
        assert p.returncode in (1, 2), (args, p.returncode, p.stderr[-400:])
        assert p.stderr == "" and word in p.stdout, (args, p.stdout[-400:])


# ---- F-231b: the recorded embedder, --phrase, the JSON keys without data ---------------------------------------------

def synthetic_index(path, vecs, record=None):
    """A small moments index written by pyarrow (no dataset needed): two datasets, episodes of 3 moments, the vectors given."""
    n, dim = vecs.shape
    t = pa.table({"dataset": [("org/a" if i < n // 2 else "org/b") for i in range(n)], "robot": ["so100"] * n,
                  "episode": pa.array([i // 3 for i in range(n)], pa.int64()), "t": pa.array([float(i % 3) for i in range(n)], pa.float64()),
                  "task": [f"task {i // 6}" for i in range(n)], "seconds": pa.array([3.0] * n, pa.float64()),
                  "vector": pa.FixedSizeListArray.from_arrays(pa.array(vecs.astype(np.float32).ravel(), pa.float32()), dim)})
    if record is not None:
        t = t.replace_schema_metadata({"omxcore.embedder": json.dumps(record)})
    pq.write_table(t, path)
    return t


def unit_rows(n, dim, seed=7):
    v = np.random.default_rng(seed).normal(size=(n, dim)).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


FIXTURE_RECORD = {"model_id": "example/fixture-mean@1", "dim": 4, "normalized": True, "plugin": "fixture_embedder"}


def test_search_reads_the_recorded_embedder_and_embeds_a_phrase(mx, tmp_path, fixture_plugins):
    """F-231b: search reads the index's `omxcore.embedder` natively (index.embedder), and --phrase runs the plugin it names (here the
    test plugin's embed_text: (len, 0, 0, 1) normalised) through --plugin-path; the hits equal a NumPy brute force."""
    vecs = unit_rows(24, 4)
    path = tmp_path / "fx.parquet"
    synthetic_index(path, vecs, FIXTURE_RECORD)
    phrase = "pick up the cube"
    q = np.array([len(phrase), 0, 0, 1], np.float64)
    q /= np.linalg.norm(q)
    for extra in ([], ["--embedder", "fixture_embedder"]):
        got, _, err = run(mx, ["robot", "search", path, "--phrase", phrase, "--unit", "moment", "-k", "5", "--plugin-path", fixture_plugins,
                               "--json"] + extra)
        assert err == ""
        assert got["index"]["embedder"] == FIXTURE_RECORD
        want = np.argsort(-(vecs.astype(np.float64) @ q), kind="stable")[:5]
        assert [h["row"] for h in got["hits"]] == want.tolist()
        assert np.allclose([h["score"] for h in got["hits"]], (vecs @ q)[want], atol=1e-4)
        assert "phrase embedded by native plugin fixture_embedder" in got["notes"]
    e = error(mx, ["robot", "search", path, "--phrase", phrase], "OMX_E_PLUGIN")            # the plugin is not on the path
    assert "no embedder plugin `fixture_embedder`" in e["message"] and "python -m omxcore.robot search" in e["hint"]


def test_search_refuses_another_model(mx, tmp_path, fixture_plugins):
    """F-231b: --embedder of another model than the index records is OMX_E_MISMATCH, exit 2 (the Python CLI's rule), for --phrase and
    --like alike; an index whose record is not as wide as its vectors is OMX_E_FORMAT."""
    path = tmp_path / "other.parquet"
    synthetic_index(path, unit_rows(12, 4), {"model_id": "example/another@2", "dim": 4, "normalized": True, "plugin": "another"})
    for q in (["--phrase", "open the drawer"], ["--like", "org/a:0"]):
        e = error(mx, ["robot", "search", path, "--embedder", "fixture_embedder", "--plugin-path", fixture_plugins] + q, "OMX_E_MISMATCH", status=2)
        assert e["message"].startswith("the index was embedded by example/another@2 (4-d, normalised); the embedder example/fixture-mean@1")
    wide = tmp_path / "wide.parquet"
    synthetic_index(wide, unit_rows(12, 8), FIXTURE_RECORD)
    e = error(mx, ["robot", "search", wide, "--like", "org/a:0"], "OMX_E_FORMAT")
    assert "records example/fixture-mean@1 (4-d, normalised) but holds 8-wide vectors" in e["message"]


def test_phrase_through_meancolor_has_no_text_side(mx, tmp_path):
    """F-231b: meancolor (the native example embedder) has no embed_text: --phrase over its index is a clear OMX_E_PLUGIN, and the index
    still searches by example."""
    _meancolor()
    path = tmp_path / "mc.parquet"
    synthetic_index(path, unit_rows(12, 48), {"model_id": "omxcore/meancolor-grid4@1", "dim": 48, "normalized": True, "plugin": "meancolor"})
    e = error(mx, ["robot", "search", path, "--phrase", "a red cube"], "OMX_E_PLUGIN")
    assert e["message"].startswith("embedder plugin `meancolor` has no text side") and "--like" in e["hint"]
    got, _, _ = run(mx, ["robot", "search", path, "--like", "org/a:0", "-k", "2"])
    assert len(got["hits"]) == 2 and got["index"]["embedder"]["plugin"] == "meancolor"


def test_json_keys_without_data(mx, tmp_path):
    """F-231b: the shared keys fixture, asserted with no dataset or pool: mx's error object, search over a synthetic index (both units),
    plugins; and the Python CLI's error object (its search over the same index in the robotics env, whose reference needs torch)."""
    path = tmp_path / "keys.parquet"
    synthetic_index(path, unit_rows(12, 4))
    for unit, hit in (("episode", "search_hit"), ("moment", "search_hit_moment")):
        got, _, _ = run(mx, ["robot", "search", path, "--like", "org/a:0", "--unit", unit])
        assert list(got) == KEYS["search"] and list(got["index"]) == KEYS["search_index"] and got["index"]["embedder"] is None
        assert got["hits"] and all(list(h) == KEYS[hit] for h in got["hits"])
    e = error(mx, ["robot", "search", tmp_path / "none.parquet", "--like", "a:1"], "OMX_E_IO")
    assert list(e) == KEYS["error_object"]
    got, _, _ = run(mx, ["robot", "plugins"])
    assert list(got) == KEYS["plugins"]
    out = py_cli(["search", "--index", tmp_path / "none.parquet", "--like", "a:1", "--json"], code=1)
    assert list(out) == KEYS["error"] and list(out["error"]) == KEYS["error_object"]
    if ROBOTICS_PY.exists():
        for unit, hit in (("episode", "search_hit"), ("moment", "search_hit_moment")):
            got, _, _ = run(mx, ["robot", "search", path, "--like", "org/a:0", "--unit", unit])
            args = ["search", "--index", path, "--like", "org/a:0", "--unit", unit, "--json"]
            for want in (py_cli(args, python=ROBOTICS_PY), ref_cli(args)):          # the Python CLI, then the oracle
                assert list(want) == KEYS["search"] and list(want["index"]) == KEYS["search_index"]
                assert all(list(h) == KEYS[hit] for h in want["hits"])
                assert [(h["dataset"], h["episode"], h["row"]) for h in want["hits"]] == [(h["dataset"], h["episode"], h["row"]) for h in got["hits"]]
                assert want["index"] == got["index"]


def test_a_snapshot_folder_is_named_by_its_repo_id(mx):
    """F-231b: `.../datasets--org--name/snapshots/<rev>` opened as a folder is `org/name` (the index's name for it), so search
    and export by folder match hits by repo id."""
    root = snapshot(SO100)
    got, _, _ = run(mx, ["robot", "describe", root])
    assert got["repo"] == SO100
    got, _, _ = run(mx, ["robot", "sql", str(root) + "/", "SELECT count(*) FROM tasks"])
    assert got["notes"][0].startswith(f"dataset {SO100}: tables episodes (50 rows), frames (") and got["notes"][0].endswith("tasks (1 row)")


def test_decode_rows_and_steps_equal_the_c_api(mx, native, tmp_path):
    """F-231b: `decode --rows e:t,...` (any episodes) equals the C API's frames for those rows; a request past one step's host bytes
    (256 MB) is decoded and written in steps, the file equal to one decode; --out is refused when it exists, unless --force."""
    root = snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    if not native.nvdec_available():
        pytest.skip("no NVDEC (dav1d: tests/test_robot_decoders.py)")
    rows = [(3, 0.0), (7, 1.5), (3, 2.0), (12, 0.25)]
    spec = ",".join(f"{e}:{t}" for e, t in rows)
    got, _, _ = run(mx, ["robot", "decode", SO100, "--rows", spec, "--out", tmp_path / "r.npy"])
    assert list(got) == KEYS["decode"] and got["episode"] is None and got["episodes"] == [e for e, _ in rows] and got["steps"] == 1
    with native.Dataset(str(root)) as ds:
        want = np.concatenate([ds.frames(e, [t]) for e, t in rows])
    assert np.array_equal(np.load(tmp_path / "r.npy"), want)
    one, _, _ = run(mx, ["robot", "decode", SO100, "--episode", "3", "--times", "0", "--out", tmp_path / "o.raw"])
    assert one["episode"] == 3 and one["episodes"] == [3] and json.loads((tmp_path / "o.raw.json").read_text())["episodes"] == [3]
    e = error(mx, ["robot", "decode", SO100, "--episode", "3", "--times", "0", "--out", tmp_path / "o.raw"], "OMX_E_ARG")
    assert "already exists" in e["message"]
    (tmp_path / "o.raw").unlink()
    error(mx, ["robot", "decode", SO100, "--episode", "3", "--times", "0", "--out", tmp_path / "o.raw"], "OMX_E_ARG")   # the sidecar exists
    run(mx, ["robot", "decode", SO100, "--episode", "3", "--times", "0", "--out", tmp_path / "o.raw", "--force"])
    h, w = want.shape[2:]
    n = (256 << 20) // (3 * h * w) + 3                                     # just past one step
    times = ",".join(str(round(i * 0.05, 2)) for i in range(n))
    big, _, _ = run(mx, ["robot", "decode", SO100, "--episode", "3", "--times", times, "--out", tmp_path / "big.npy"])
    assert big["steps"] == 2 and big["shape"] == [n, 3, h, w]
    with native.Dataset(str(root)) as ds:
        assert np.array_equal(np.load(tmp_path / "big.npy", mmap_mode="r"), ds.frames(3, [i * 0.05 for i in range(n)]))


def test_embed_out_is_fresh_or_forced(mx, tmp_path):
    snapshot(SO100)
    _meancolor()
    out = tmp_path / "sub" / "i.parquet"
    args = ["robot", "embed", SO100, "--embedder", "meancolor", "--episodes", "0", "--fps", "0.5", "--out", out]
    got, _, _ = run(mx, args)
    assert list(got) == KEYS["embed"] and list(got["embedder"]) == KEYS["embed_embedder"]
    assert all(list(v) == KEYS["embed_per_dataset"] for v in got["per_dataset"].values())
    e = error(mx, args, "OMX_E_ARG")
    assert "already exists" in e["message"]
    run(mx, args + ["--force"])
    assert pq.read_table(out).num_rows == got["moments"]


# ---- F-231c: the F-231b review's findings ----------------------------------------------------------------------------

def _fixture_variant(tmp_path, define):
    """tests/c/plugin_fixture.c built with -D<define>, alone in a folder (what --plugin-path names)."""
    d = tmp_path / ("plugins_" + define.lower())
    d.mkdir()
    r = subprocess.run([_cc(), "-std=c11", "-O1", "-fPIC", "-shared", "-I", str(ROOT / "include"), "-D" + define,
                        str(ROOT / "tests/c/plugin_fixture.c"), "-o", str(d / "libfixture.so"), "-lm"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return d


def test_phrase_refuses_a_row_the_plugin_never_wrote(mx, tmp_path):
    """F-231c: an embed_text that returns OMX_OK and writes nothing (a plugin not declaring normalized, so no length check) is refused:
    the row starts as NaN, as the embed pipeline's does; it was a finite guard value, and the search ranked by scores of 1e15."""
    plugins = _fixture_variant(tmp_path, "FIXTURE_SILENT_TEXT")
    path = tmp_path / "silent.parquet"
    synthetic_index(path, unit_rows(12, 4), {"model_id": "example/silent@1", "dim": 4, "normalized": False, "plugin": "silent_text"})
    e = error(mx, ["robot", "search", path, "--phrase", "pick up the cube", "--plugin-path", plugins], "OMX_E_PLUGIN")
    assert "gave a row with a NaN or an infinity (or did not write it)" in e["message"], e


def _no_temp_left(folder):
    return sorted(p.name for p in Path(folder).rglob("*") if ".mx-" in p.name)


MODES = [None, "no-tmpfile"]      # Linux's O_TMPFILE, and the fallback (a hidden temp name, unlinked by a signal handler)


@pytest.mark.parametrize("mode", MODES)
def test_an_out_that_appears_while_writing_is_never_replaced(mx, tmp_path, mode):
    """F-231c: without --force, a file created at --out after the check and before the file is put in place is left alone (linkat /
    link refuse a name that exists: OMX_E_ARG); with --force it is replaced. OMXCORE_MX_TEST_HOOK=out-appears makes that file."""
    snapshot(SO100)
    q = "SELECT episode_index FROM episodes ORDER BY episode_index LIMIT 2"
    hook = "out-appears" + ("," + mode if mode else "")
    env = dict(os.environ, OMXCORE_MX_TEST_HOOK=hook)
    out = tmp_path / "rows.json"
    got, _, err = run(mx, ["robot", "sql", SO100, q, "--out", out, "--json"], 1, env=env)
    assert err == "" and got["error"]["code"] == "OMX_E_ARG" and "appeared while mx was writing" in got["error"]["message"], got
    assert out.read_text() == "appeared\n" and _no_temp_left(tmp_path) == []
    out.unlink()
    run(mx, ["robot", "sql", SO100, q, "--out", out, "--force"], env=env)
    assert len(json.loads(out.read_text())["rows"]) == 2 and _no_temp_left(tmp_path) == []
    pqo = tmp_path / "p" / "r.parquet"                                        # a Parquet --out (the writer's own temp file is not used)
    run(mx, ["robot", "sql", SO100, q, "--format", "parquet", "--out", pqo], env=dict(os.environ, OMXCORE_MX_TEST_HOOK=mode or ""))
    assert pq.read_table(pqo).num_rows == 2 and _no_temp_left(tmp_path) == []


def _writing(proc, folder, mode):
    """Whether `proc` is writing its --out by now (some bytes written): an O_TMPFILE file of `folder` among its fds, or (fallback)
    the temp file in it."""
    try:
        if mode:
            return any(p.stat().st_size > 0 for p in Path(folder).iterdir() if ".mx-" in p.name)
        for fd in os.listdir(f"/proc/{proc.pid}/fd"):
            f = f"/proc/{proc.pid}/fd/{fd}"
            if os.readlink(f).startswith(str(folder) + "/#") and os.stat(f).st_size > 0:
                return True
    except OSError:
        pass
    return False


@pytest.mark.parametrize("mode", MODES)
def test_ctrl_c_mid_decode_leaves_nothing(mx, native, tmp_path, mode):
    """F-231c: SIGINT (and SIGTERM) during a long decode leave no file in --out's folder: the O_TMPFILE file has no name, the
    fallback's temp name is unlinked by the handler. (F-231b left a hidden 536 MB `.X.mx-<pid>-<ns>.tmp`.)"""
    import signal
    import time
    snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    if not native.nvdec_available():
        pytest.skip("no NVDEC (dav1d: tests/test_robot_decoders.py)")
    times = ",".join(str(round(i * 0.05, 2)) for i in range(2400))           # several 256 MB steps
    for sig in (signal.SIGINT, signal.SIGTERM):
        folder = tmp_path / f"out_{sig.name}"
        folder.mkdir()
        env = dict(os.environ, OMXCORE_MX_TEST_HOOK=mode or "")
        p = subprocess.Popen([str(mx), "robot", "decode", SO100, "--episode", "3", "--times", times, "--out", str(folder / "f.raw")],
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
        t0 = time.time()
        while not _writing(p, folder, mode) and p.poll() is None and time.time() - t0 < 60:
            time.sleep(0.01)
        assert p.poll() is None, ("decode ended before the signal", p.returncode, p.stderr.read()[-400:])
        p.send_signal(sig)
        p.wait(timeout=60)
        assert p.returncode == -sig, (p.returncode, p.stderr.read()[-400:])
        assert sorted(x.name for x in folder.iterdir()) == [], sig


def test_file_literal_in_a_string_is_not_rewritten(mx, tmp_path):
    """F-231c: `FROM 'idx.parquet'` is read as the registered name (nearest-k needs one), and the same text in a string elsewhere (an
    IN list, a comparison) stays a string: it was rewritten too, and the IN list was refused ("IN lists must hold literals")."""
    synthetic_index(tmp_path / "n.parquet", unit_rows(12, 4))
    q = "SELECT count(*) AS c FROM 'n.parquet' WHERE task IN ('task 0', 'n.parquet') OR robot = 'n.parquet'"
    p = subprocess.run([str(mx), "sql", q], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(p.stdout)["rows"] == [[6]]
    q2 = "SELECT episode FROM 'n.parquet' WHERE task <> 'n.parquet' ORDER BY dot(vector, ?) DESC LIMIT 1"
    p = subprocess.run([str(mx), "sql", q2, "--param", "1,0,0,0"], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0 and json.loads(p.stdout)["row_count"] == 1, p.stdout + p.stderr


def test_plugins_kind_keeps_a_folders_refusal(mx, tmp_path):
    """F-231c: a folder's refusal names no kind (a world-writable folder): it is listed under any --kind, not dropped."""
    d = tmp_path / "open"
    d.mkdir()
    os.chmod(d, 0o777)
    for kind in ("embedder", "reader", "decoder", None):
        got, _, _ = run(mx, ["robot", "plugins", "--plugin-path", d] + (["--kind", kind] if kind else []))
        mine = [r for r in got["refused"] if r["path"] == str(d)]
        assert len(mine) == 1 and mine[0]["kind"] is None and "writable by group or others" in mine[0]["reason"], (kind, got["refused"])


def test_plugin_path_with_a_colon_is_a_usage_error(mx, tmp_path):
    """F-231c: OMXCORE_PLUGIN_PATH separates folders with `:`, so a --plugin-path holding one would be read as two folders."""
    d = tmp_path / "a:b"
    d.mkdir()
    e = error(mx, ["robot", "plugins", "--plugin-path", d], "OMX_E_ARG", 2)
    assert "holds a `:`" in e["message"]


def test_robot_usage_nits(mx, tmp_path):
    """F-231c: `help bogus` is a usage error; --out ending in `/` is refused before any folder is made; a folder that cannot be made
    is one clean line naming it once; a value with a space is a value even when it starts with `-` (argparse's rule)."""
    error(mx, ["robot", "help", "bogus"], "OMX_E_ARG", 2)
    got, text, _ = run(mx, ["robot", "help", "sql"])
    assert text.startswith("usage: mx robot sql") and "--repo-id" in text
    snapshot(SO100)
    e = error(mx, ["robot", "sql", SO100, "SELECT 1 AS a", "--out", str(tmp_path / "newdir") + "/"], "OMX_E_ARG")
    assert "is a folder" in e["message"] and not (tmp_path / "newdir").exists()
    (tmp_path / "afile").write_text("x")
    e = error(mx, ["robot", "sql", SO100, "SELECT 1 AS a", "--out", tmp_path / "afile" / "x" / "y.json"], "OMX_E_IO")
    assert "\n" not in e["message"] and e["message"].count(str(tmp_path / "afile")) == 1, e
    path = tmp_path / "i.parquet"
    synthetic_index(path, unit_rows(12, 4))
    e = error(mx, ["robot", "search", path, "--phrase", "-- a b"], "OMX_E_PLUGIN")              # read as the phrase (no plugin)
    assert "needs a value" not in e["message"]


def test_robot_sql_index_names_and_errors(mx, pool, tmp_path):
    """F-231c: `--repo-id` reads the index's rows of the dataset under another name (the engine's "attach it under the name the index
    uses", actionable from mx); an index error names its file once."""
    snapshot(SO100)
    got, _, _ = run(mx, ["robot", "sql", SO100, "SELECT count(*) AS n FROM moments", "--index", INDEX, "--repo-id", "lerobot/libero"])
    t, _ = pool
    assert got["rows"] == [[sum(1 for d in t["dataset"].to_pylist() if d == "lerobot/libero")]]
    e = error(mx, ["robot", "sql", SO100, "SELECT 1 AS a", "--index", INDEX, "--repo-id", "org/none"], "OMX_E_ARG")
    assert "holds no moments of `org/none`" in e["message"] and "--repo-id" in e["hint"]
    error(mx, ["robot", "sql", SO100, "SELECT 1 AS a", "--repo-id", "org/none"], "OMX_E_ARG", 2)       # --repo-id without --index
    junk = tmp_path / "junk.parquet"
    junk.write_text("not parquet")
    e = error(mx, ["robot", "sql", SO100, "SELECT 1 AS a", "--index", junk], "OMX_E_FORMAT")
    assert e["message"].count(str(junk)) == 1, e


def test_huge_scores_print_as_they_are(mx, tmp_path):
    """F-231c: a score past 2^63 / 10^4 printed rounded to 4 places as Python's round does (the value), not saturated at 9.2e14."""
    v = np.zeros((6, 4), np.float32)
    v[:, 0] = [1e10, 2e10, 3e10, 4e10, 5e10, 6e10]
    path = tmp_path / "big.parquet"
    synthetic_index(path, v)
    got, _, _ = run(mx, ["robot", "search", path, "--param", "1e10,0,0,0", "--unit", "moment", "-k", "2"])
    want = (v.astype(np.float32)[:, 0] * np.float32(1e10)).astype(np.float64)
    assert [h["score"] for h in got["hits"]] == pytest.approx([want[5], want[4]], rel=1e-6)


def test_python_cli_embed_keys_and_fresh_out(tmp_path):
    """F-231c: the Python CLI's embed answer has the keys fixture's keys, and its --out, like mx's, refuses an existing file unless
    --force."""
    snapshot(SO100)
    _meancolor()
    out = tmp_path / "i.parquet"
    args = ["embed", SO100, "--embedder", "meancolor", "--episodes", "0", "--fps", "0.5", "--out", out, "--json"]
    got = py_cli(args)
    assert list(got) == KEYS["embed"] and list(got["embedder"]) == KEYS["embed_embedder"]
    assert all(list(v) == KEYS["embed_per_dataset"] for v in got["per_dataset"].values())
    before = out.read_bytes()
    e = py_cli(args, code=1)
    assert e["error"]["code"] == "OMX_E_ARG" and "already exists" in e["error"]["message"] and "--force" in e["error"]["hint"]
    assert out.read_bytes() == before
    again = py_cli(args + ["--force"])
    assert again["moments"] == got["moments"]


# ---- F-231d: a full disk, no /proc ------------------------------------------------------------------------------------

FULL_Q = "SELECT index, episode_index, timestamp, frame_index FROM frames"        # 19,631 rows: more than a 16 KB file system holds


def _io_error(p, out):
    """A clean --out failure with --json: exit 1, one OMX_E_IO error line naming --out (no abort, no stack trace)."""
    assert p.returncode == 1, (p.returncode, p.stdout[-400:], p.stderr[-800:])
    assert "ABORT" not in p.stderr and p.stdout.count("\n") == 1, (p.stdout, p.stderr)
    e = json.loads(p.stdout)["error"]
    assert e["code"] == "OMX_E_IO" and f"`{out}`" in e["message"] and "no space left" in e["message"], e
    return e


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("fmt", ["json", "csv", "parquet"])
def test_robot_sql_out_on_a_full_disk_is_an_io_error_and_leaves_nothing(mx, tmp_path, fmt, mode):
    """F-231d: a --out the file system cannot hold was linked in cut (28,672 bytes of JSON, 0 bytes of CSV) and the command said
    "wrote 19631 rows", exit 0; Parquet aborted. Now OMX_E_IO naming --out, exit 1, and nothing in the folder: not the file, not a
    temp name, not the folder mx made for it (`new/`)."""
    from small_fs import run_small
    snapshot(SO100)
    small = tmp_path / "small"
    out = small / "new" / f"o.{fmt}"
    env = dict(os.environ, OMXCORE_MX_TEST_HOOK=mode or "")
    p, left = run_small([mx, "robot", "sql", SO100, FULL_Q, "--format", fmt, "--out", out, "--json"], small, env=env)
    _io_error(p, out)
    assert p.stderr == "" and left == [], (p.stderr, left)


def test_export_on_a_full_disk_is_an_io_error_and_leaves_nothing(mx, tmp_path):
    """F-231e: `mx robot export --out` copied a video with FileHandle.write_bytes, which aborted on a full disk (ABORT, SIGILL, exit
    132) and left o/.omx-export-tmp/.../file-000.mp4.omx-part. Now OMX_E_IO naming the file in --out, exit 1, and nothing left: not
    the staging folder, not --out (which the export made)."""
    from small_fs import run_small
    snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    small = tmp_path / "small"
    out = small / "o"
    p, left = run_small([mx, "robot", "export", SO100, "--episodes", "0", "--out", out, "--json"], small, size="512k")
    assert p.returncode == 1 and "ABORT" not in p.stderr, (p.returncode, p.stdout[-400:], p.stderr[-600:])
    e = json.loads(p.stdout)["error"]
    assert e["code"] == "OMX_E_IO" and f"`{out}/" in e["message"] and "no space left" in e["message"] and ".omx-export-tmp" not in e["message"], e
    assert p.stderr == "" and left == [], (p.stderr, left)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("ext", ["npy", "raw"])
def test_decode_out_on_a_full_disk_is_an_io_error_and_leaves_nothing(mx, native, tmp_path, ext, mode):
    """F-231d: decode on a full disk aborted (`ABORT: file.mojo write() syscall failed`, a stack trace) and the fallback left
    `.f.npy.mx-<pid>-<ns>.tmp`. Now OMX_E_IO naming --out, exit 1, no data file, no sidecar, no temp name."""
    from small_fs import run_small
    snapshot(SO100)
    if not has_videos(SO100):
        pytest.skip("no SO-100 videos in the cache")
    if not native.nvdec_available():
        pytest.skip("no NVDEC (dav1d: tests/test_robot_decoders.py)")
    small = tmp_path / "small"
    out = small / f"f.{ext}"
    env = dict(os.environ, OMXCORE_MX_TEST_HOOK=mode or "")
    p, left = run_small([mx, "robot", "decode", SO100, "--episode", "0", "--times", "0,0.1", "--out", out, "--json"], small, size="64k", env=env)
    _io_error(p, out)
    assert p.stderr == "" and left == [], (p.stderr, left)


@pytest.mark.parametrize("fmt", ["json", "parquet"])
def test_robot_out_without_proc_falls_back_to_a_temp_name(mx, tmp_path, fmt):
    """F-231d: with no /proc (a container or chroot), openat(O_TMPFILE) works but /proc/self/fd/N does not open: every robot --out
    failed (Parquet as OMX_E_FAILED "couldn't write /proc/self/fd/3"). Now the fd is closed and the hidden temp name used: the file is
    written; on a full disk it is OMX_E_IO naming --out and nothing is left. (The engine's own "Can't read /proc/cpuinfo" goes to stderr.)"""
    from small_fs import run_small
    snapshot(SO100)
    small = tmp_path / "small"
    out = small / f"o.{fmt}"
    p, left = run_small([mx, "robot", "sql", SO100, "SELECT episode_index FROM episodes ORDER BY episode_index LIMIT 3", "--format", fmt,
                         "--out", out, "--json"], small, size="1m", hide_proc=True)
    assert p.returncode == 0, (p.stdout[-400:], p.stderr[-400:])
    assert json.loads(p.stdout)["out"] == str(out) and left == [f"o.{fmt}"], left
    p, left = run_small([mx, "robot", "sql", SO100, FULL_Q, "--format", fmt, "--out", out, "--json"], small, hide_proc=True)
    _io_error(p, out)
    assert left == [], left


def test_a_failing_command_leaves_no_folder_it_made(mx, tmp_path):
    """F-231d: --out's folders are made before the query runs (a Parquet result streams into the file); a query that fails, or an
    embedder that is not there, now removes the folders it made (only those, and only while empty)."""
    snapshot(SO100)
    e = error(mx, ["robot", "sql", SO100, "SELECT nope FROM episodes", "--out", tmp_path / "a" / "b" / "o.json"], "OMX_E_ARG")
    assert "nope" in e["message"] and not (tmp_path / "a").exists()
    error(mx, ["robot", "sql", SO100, "SELECT nope FROM episodes", "--format", "parquet", "--out", tmp_path / "p" / "o.parquet"], "OMX_E_ARG")
    assert not (tmp_path / "p").exists()
    (tmp_path / "kept").mkdir()                                              # a folder that was there stays
    error(mx, ["robot", "sql", SO100, "SELECT nope FROM episodes", "--out", tmp_path / "kept" / "c" / "o.json"], "OMX_E_ARG")
    assert (tmp_path / "kept").is_dir() and list((tmp_path / "kept").iterdir()) == []
    error(mx, ["robot", "embed", SO100, "--embedder", "no_such_embedder", "--out", tmp_path / "e" / "i.parquet"], "OMX_E_PLUGIN")
    assert not (tmp_path / "e").exists()
    assert _no_temp_left(tmp_path) == []


def test_a_file_after_a_joins_on_condition_is_a_from_item(mx, tmp_path):
    """F-231d: `JOIN b ON a.x = b.x, 'f.parquet' c`: the comma after an ON condition starts the next FROM item (file_as_name read the
    file literal there as a value)."""
    synthetic_index(tmp_path / "n.parquet", unit_rows(12, 4))
    q = "SELECT count(*) AS c FROM 'n.parquet' a JOIN 'n.parquet' b ON a.episode = b.episode, 'n.parquet' c WHERE c.episode = a.episode"
    p = subprocess.run([str(mx), "sql", q], capture_output=True, text=True, cwd=tmp_path)
    assert p.returncode == 0, p.stdout + p.stderr
    assert json.loads(p.stdout)["rows"] == [[4 * 3 * 3 * 3]]                 # 4 episodes of 3 moments, joined three ways


def test_robot_out_refuses_a_pipe_or_a_device_and_keeps_a_replaced_files_mode(mx, tmp_path):
    """F-231e: `mx robot --out` is a new file or, with --force, a replaced one: a pipe, a device or a socket at --out (through a link
    too: /dev/stdout) is refused even with --force (it was replaced by a regular file; as root, /dev/null would be), and a regular file
    replaced with --force keeps its mode (a mode-600 result became 644). A link is still replaced, its target left alone."""
    import threading
    snapshot(SO100)
    q = "SELECT episode_index FROM episodes ORDER BY episode_index LIMIT 3"
    fifo = tmp_path / "pipe.json"
    os.mkfifo(fifo)
    for extra in ([], ["--force"]):
        e = error(mx, ["robot", "sql", SO100, q, "--out", fifo] + extra, "OMX_E_ARG")
        assert "not a regular file" in e["message"] and "stdout" in e["hint"], e
        e = error(mx, ["robot", "sql", SO100, q, "--out", "/dev/stdout"] + extra, "OMX_E_ARG")
        assert "not a regular file" in e["message"], e
    assert fifo.is_fifo()
    got = []
    def drain():                                         # (a reader, so a write into the FIFO would not block the test)
        with open(fifo, "rb") as f:
            got.append(f.read())
    t = threading.Thread(target=drain, daemon=True)
    t.start()
    error(mx, ["robot", "sql", SO100, q, "--out", fifo, "--force"], "OMX_E_ARG")
    with open(fifo, "wb"):
        pass
    t.join(timeout=30)
    assert got == [b""] and fifo.is_fifo()
    for fmt in ("json", "parquet"):
        out = tmp_path / f"private.{fmt}"
        out.write_text("old")
        out.chmod(0o600)
        run(mx, ["robot", "sql", SO100, q, "--format", fmt, "--out", out, "--force"])
        assert out.stat().st_mode & 0o7777 == 0o600 and out.read_bytes() != b"old", oct(out.stat().st_mode)
    victim = tmp_path / "victim.txt"
    victim.write_text("keep me")
    victim.chmod(0o600)
    link = tmp_path / "link.json"
    link.symlink_to(victim)
    run(mx, ["robot", "sql", SO100, q, "--out", link, "--force"])
    assert victim.read_text() == "keep me" and not link.is_symlink() and link.stat().st_mode & 0o7777 == 0o600
    assert _no_temp_left(tmp_path) == []


def test_cleanup_lists_from_the_environment_are_ignored(mx, tmp_path):
    """F-231e: robot_exit unlinked the files named by OMXCORE_MX_TMP_0/1 and removed the empty folders in OMXCORE_MX_MADE as it found
    them in the environment, so `OMXCORE_MX_TMP_0=precious.txt mx robot sql <ds> "SELECT nope ..."` deleted the file. mx unsets them
    at startup: they only ever hold what this process made."""
    snapshot(SO100)
    precious = tmp_path / "precious.txt"
    precious.write_text("keep me")
    empty = tmp_path / "empty"
    empty.mkdir()
    env = dict(os.environ, OMXCORE_MX_TMP_0=str(precious), OMXCORE_MX_TMP_1=str(precious), OMXCORE_MX_MADE=str(empty) + "\n")
    got, _, _ = run(mx, ["robot", "sql", SO100, "SELECT nope FROM episodes", "--json"], 1, env=env)
    assert got["error"]["code"] == "OMX_E_ARG"
    got, _, _ = run(mx, ["robot", "sql", SO100, "SELECT nope FROM episodes", "--out", tmp_path / "a" / "o.json", "--json"], 1, env=env)
    assert got["error"]["code"] == "OMX_E_ARG"
    assert precious.read_text() == "keep me" and empty.is_dir() and not (tmp_path / "a").exists()


@pytest.mark.parametrize("mode", MODES)
def test_a_ctrl_c_removes_the_folders_mx_made(mx, tmp_path, mode):
    """F-231e: a Ctrl-C (SIGINT) after --out's folders were made left them behind (the handler only unlinked a fallback temp name,
    and was not set at all on the O_TMPFILE path). OMXCORE_MX_TEST_HOOK=sigint-before-commit raises SIGINT with the file written:
    the process dies of the signal and nothing is left, folders included; a folder that was there stays."""
    snapshot(SO100)
    (tmp_path / "kept").mkdir()
    env = dict(os.environ, OMXCORE_MX_TEST_HOOK="sigint-before-commit" + ("," + mode if mode else ""))
    p = subprocess.run([str(mx), "robot", "sql", SO100, "SELECT 1 AS a", "--out", tmp_path / "kept" / "a" / "b" / "o.json", "--json"],
                       capture_output=True, text=True, env=env)
    assert p.returncode == -2, (p.returncode, p.stdout[-300:], p.stderr[-300:])
    assert sorted(x.name for x in tmp_path.rglob("*")) == ["kept"]


def test_robot_out_refuses_a_descriptor_open_on_a_file(mx, tmp_path):
    """F-231f: `mx robot sql --out /dev/stdout > f` (stdout a regular file) followed the link to f and wrote a temp file in /dev (exit
    1, "no permission"; as root, /dev/stdout replaced). A descriptor's name (/dev/stdout, /dev/fd/N, /proc/self/fd/N, a link to one)
    is refused like a pipe, with or without --force, and the file it is open on is left alone."""
    snapshot(SO100)
    q = "SELECT episode_index FROM episodes ORDER BY episode_index LIMIT 3"
    f = tmp_path / "f.txt"
    link = tmp_path / "to_stdout"
    link.symlink_to("/dev/stdout")
    for name in ("/dev/stdout", "/dev/fd/1", "/proc/self/fd/1", link):
        for extra in ([], ["--force"]):
            f.write_text("keep me\n")
            with open(f, "a") as fh:
                p = subprocess.run([str(mx), "robot", "sql", SO100, q, "--out", str(name), "--json"] + extra, stdout=fh,
                                   stderr=subprocess.PIPE, text=True)
            assert p.returncode == 1 and p.stderr == "", (p.returncode, p.stderr)
            text = f.read_text()
            assert text.startswith("keep me\n"), text
            e = json.loads(text.splitlines()[1])["error"]
            assert e["code"] == "OMX_E_ARG" and "descriptor" in e["message"] and "not a regular file" in e["message"], e
    assert link.is_symlink() and _no_temp_left(tmp_path) == []


def test_robot_out_force_refuses_a_folder_link_and_a_file_it_cannot_write(mx, tmp_path):
    """F-231f: `--force` replaced a link to a folder with a file, and replaced a mode-444 file. A folder (a link to one too) is
    OMX_E_ARG, a file this user cannot write OMX_E_IO (not writable); both are left as they were. A new --out file gets
    0666 & ~umask (umask 027: 0640)."""
    snapshot(SO100)
    q = "SELECT episode_index FROM episodes ORDER BY episode_index LIMIT 3"
    d = tmp_path / "dir"
    d.mkdir()
    link = tmp_path / "dlink"
    link.symlink_to(d)
    for target in (d, link):
        e = error(mx, ["robot", "sql", SO100, q, "--out", target, "--force"], "OMX_E_ARG")
        assert "is a folder" in e["message"], e
    assert link.is_symlink() and list(d.iterdir()) == []
    if os.geteuid() != 0:
        ro = tmp_path / "ro.json"
        ro.write_text("keep me")
        ro.chmod(0o444)
        e = error(mx, ["robot", "sql", SO100, q, "--out", ro, "--force"], "OMX_E_IO")
        assert "not writable" in e["message"] and f"`{ro}`" in e["message"], e
        assert ro.read_text() == "keep me" and ro.stat().st_mode & 0o7777 == 0o444
    for fmt in ("json", "parquet"):
        out = tmp_path / f"new.{fmt}"
        p = subprocess.run([str(mx), "robot", "sql", SO100, q, "--format", fmt, "--out", str(out)], capture_output=True, text=True,
                           preexec_fn=lambda: os.umask(0o027))
        assert p.returncode == 0, p.stderr
        assert out.stat().st_mode & 0o7777 == 0o640, oct(out.stat().st_mode)
    assert _no_temp_left(tmp_path) == []


def test_export_parquet_error_names_the_file_once(mx, tmp_path):
    """F-231f: a full disk while export wrote a Parquet file said "writing `X`: couldn't write `X`: no space left": the writer's message
    already names the file, so it is said once. (A copy of SO-100 without its video features, so the data file is written first.)"""
    import shutil
    from small_fs import run_small
    snap = snapshot(SO100)
    ds = tmp_path / "novideo"
    for part in ("meta", "data"):
        shutil.copytree(snap / part, ds / part, symlinks=False)
    info = json.loads((ds / "meta" / "info.json").read_text())
    info["features"] = {k: v for k, v in info["features"].items() if v.get("dtype") != "video"}
    (ds / "meta" / "info.json").write_text(json.dumps(info))
    small = tmp_path / "small"
    out = small / "o"
    p, left = run_small([mx, "robot", "export", ds, "--episodes", "0", "--out", out, "--json"], small, size="8k")
    assert p.returncode == 1, (p.returncode, p.stdout[-400:], p.stderr[-400:])
    e = json.loads(p.stdout)["error"]
    bad = str(out / "data" / "chunk-000" / "file-000.parquet")
    assert e["code"] == "OMX_E_IO" and "no space left" in e["message"] and e["message"].count(bad) == 1, e
    assert left == [], left
