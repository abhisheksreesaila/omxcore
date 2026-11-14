"""F-242: the robot quick starts (examples/robot/, docs/design/robot-api.md section 0) and the docstring examples of every
public name of omxcore.robot.

- examples/robot/quickstart.py, quickstart.c and quickstart.sh each run on lerobot/svla_so100_pickplace from the Hugging Face
  cache, writing their export into tmp: what they print is checked (the dataset's facts, the SQL answer, the frames' shape, the
  hits), the three front ends find the same episodes like episode 3, and each export opens as a LeRobot v3 dataset holding
  those episodes with their source lengths. Skipped cleanly without the dataset or a GPU.
- every docstring example (`>>>`) of the names in `omxcore.robot.__all__`, their public members and `robot.plugins`' functions
  runs as a doctest against the same dataset (`ds`), in tmp; examples that need torch run in the robotics env only.

Runs in both environments (`pixi run test`, `pixi run -e robotics pytest`): the builds go through the default env
(examples/robot/build.sh: the library, mx, meancolor, the C program).
"""
import doctest
import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import pytest

from capi_common import ROOT, so100_root

SO100 = "lerobot/svla_so100_pickplace"
QUICK = ROOT / "examples" / "robot"
LIKE3 = None          # the episodes like episode 3 the Python quick start finds (the other two must find the same)


def _gpu() -> bool:
    try:
        import omxcore.robot._lib as L
        return L.gpu_available()
    except Exception:
        return False


@pytest.fixture(scope="module")
def built():
    """The library, mx, meancolor and the C quick start, built once through the default env (each step skips when up to date)."""
    if so100_root() is None:
        pytest.skip("lerobot/svla_so100_pickplace is not in the Hugging Face cache")
    if shutil.which("pixi"):
        r = subprocess.run(["pixi", "run", "-e", "default", "bash", str(QUICK / "build.sh")], cwd=ROOT, capture_output=True,
                           text=True, timeout=3600)
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    for p in ("build/libomxcore_robot.so", "build/mx", "build/quickstart/quickstart_c"):
        if not (ROOT / p).exists():
            pytest.skip(f"no pixi to build {p} with (examples/robot/build.sh)")
    if not _gpu():
        pytest.skip("no GPU the engine can use (the quick starts decode with NVDEC)")
    return ROOT


def _run(cmd, **kw):
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=900, **kw)
    assert r.returncode == 0, f"{cmd} exited {r.returncode}:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def _check_export(out: Path, episodes: list[int]):
    """The export opens as a LeRobot v3 dataset of exactly those episodes, renumbered 0..n-1, each its source's length."""
    import omxcore.robot as robot
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["total_episodes"] == len(episodes)
    with robot.open(SO100) as src, robot.open(out) as got:
        assert got.episodes.column("episode_index").to_pylist() == list(range(len(episodes)))
        assert got.episodes.column("length").to_pylist() == [src.episode(e)["length"] for e in episodes]
        assert got.frames.num_rows == sum(src.episode(e)["length"] for e in episodes)


@pytest.fixture(scope="module")
def py_run(built, tmp_path_factory):
    out = tmp_path_factory.mktemp("quickstart-py") / "picked"
    return _run([sys.executable, str(QUICK / "quickstart.py"), str(out)]), out


def _py_hits(stdout: str) -> list[int]:
    hits = [int(e) for e in re.findall(r"^episode +(\d+)  score [\d.]+  \S", stdout, re.M)]
    assert hits, stdout
    return hits


def test_python_quick_start(py_run):
    stdout, out = py_run
    assert re.search(r"^<Dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, 19631 frames, cameras "
                     r"observation\.images\.top, observation\.images\.wrist>$", stdout, re.M), stdout
    assert re.search(r"^  50 episodes  Pick up the cube and place it in the box\.$", stdout, re.M), stdout
    assert re.search(r"^<Frames \(3, 3, 480, 640\) uint8 on cuda:0>$", stdout, re.M), stdout
    hits = _py_hits(stdout)
    assert len(hits) == 5 and 3 not in hits                   # the example is left out of the answer
    assert stdout.rstrip().splitlines()[-1] == str(out)       # export returns the folder
    _check_export(out, hits)


def test_c_quick_start(built, py_run, tmp_path):
    out = tmp_path / "picked"
    stdout = _run([str(ROOT / "build/quickstart/quickstart_c"), str(so100_root()), str(out)])
    lines = stdout.splitlines()
    assert lines[0] == ("dataset lerobot/svla_so100_pickplace: so100, 30 fps, 50 episodes, 19631 frames, camera "
                        "observation.images.top (of 2)"), stdout
    assert lines[1:3] == ["task\tn", "Pick up the cube and place it in the box.\t50"], stdout
    assert re.fullmatch(r"frames \(3, 3, 480, 640\) uint8, mean \d+\.\d\d", lines[3]), stdout
    assert re.fullmatch(r"index: \d+ moments of 50 episodes, 48-d", lines[4]), stdout
    assert lines[5] == "dataset\tepisode\ttask\trobot\tscore\trow", stdout
    rows = [ln.split("\t") for ln in lines[6:11]]
    assert all(r[0] == SO100 and r[3] == "so100" for r in rows), stdout
    hits = [int(r[1]) for r in rows]
    assert hits == _py_hits(py_run[0])                        # the same answer as Python's
    assert lines[11] == f"exported 5 episodes to {out}", stdout
    _check_export(out, hits)


def test_c_quick_start_reports_a_failure(built, tmp_path):
    """A failing call prints its name, the code's name, the message and the hint, and exits 1 (not a crash)."""
    r = subprocess.run([str(ROOT / "build/quickstart/quickstart_c"), str(tmp_path / "missing"), str(tmp_path / "o")],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 1 and r.stdout == ""
    assert r.stderr.startswith("omx_dataset_open(argv[1], &d): OMX_E_IO: "), r.stderr


def test_shell_quick_start(built, py_run, tmp_path):
    out = tmp_path / "sh"
    stdout = _run(["bash", str(QUICK / "quickstart.sh"), str(out), str(ROOT / "build/mx")])
    answers = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    describe, sql, decode, embed, search, export = answers
    assert (describe["repo"], describe["robot"], describe["episodes"], describe["frames"]) == (SO100, "so100", 50, 19631)
    assert sql["rows"] == [["Pick up the cube and place it in the box.", 50]]
    assert decode["shape"] == [3, 3, 480, 640] and (out / "frames.npy").is_file()
    assert embed["embedder"]["plugin"] == "meancolor" and (out / "idx.parquet").is_file()
    hits = [h["episode"] for h in search["hits"]]
    assert hits == _py_hits(py_run[0])                        # the same answer as Python's and C's
    assert json.loads((out / "hits.json").read_text()) == search
    assert export["episodes"] == 5 and Path(export["out"]) == out / "picked"
    _check_export(out / "picked", hits)


def test_frames_agree_across_front_ends(built, tmp_path):
    """mx's frames.npy equals Python's decode of the same moments (one engine behind both)."""
    import numpy as np
    import omxcore.robot as robot
    out = tmp_path / "f.npy"
    _run([str(ROOT / "build/mx"), "robot", "decode", SO100, "--episode", "3", "--times", "0,0.5,1", "--out", str(out)])
    with robot.open(SO100) as ds:
        assert np.array_equal(np.load(out), ds.decode(3, [0.0, 0.5, 1.0], device="cpu").numpy())


def test_pixi_tasks_are_declared():
    """`pixi run robot-quickstart-py|c|sh` exist and build first (pixi.toml)."""
    text = (ROOT / "pixi.toml").read_text()
    for lang, script in (("py", "quickstart.py"), ("c", "quickstart_c"), ("sh", "quickstart.sh")):
        line = next((ln for ln in text.splitlines() if ln.startswith(f"robot-quickstart-{lang} ")), None)
        assert line is not None and script in line and 'depends-on = ["robot-quickstart-build"]' in line, lang
    assert 'robot-quickstart-build = "bash examples/robot/build.sh"' in text


def test_quick_start_is_the_designs():
    """examples/robot/quickstart.py holds the verbs of docs/design/robot-api.md section 0, in order, in at most ten statements
    (the imports and the output folder from argv aside)."""
    import ast
    src = (QUICK / "quickstart.py").read_text()
    body = [n for n in ast.parse(src).body[1:] if not isinstance(n, (ast.Import, ast.ImportFrom))
            and not (isinstance(n, ast.Assign) and n.targets[0].id == "out")]
    code = [ast.get_source_segment(src, n) for n in body]
    verbs = ["robot.open(", "print(ds)", "ds.sql(", "ds.decode(", "ds.embed(", "ds.search(like=3", "ds.export("]
    where = [next(i for i, ln in enumerate(code) if v in ln) for v in verbs]
    assert where == sorted(where) and len(code) <= 10, code


# ---- docstring examples ---------------------------------------------------------------------------------------------------

def public_objects():
    """(qualified name, object) for every public name of omxcore.robot (`__all__`), the public members of its classes and the
    public functions of `robot.plugins`: what F-242 says carries a docstring with an example."""
    import omxcore.robot as robot
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for name in robot.__all__:
            obj = getattr(robot, name)
            out.append((f"robot.{name}", obj))
            if inspect.ismodule(obj):
                for m in obj.__all__:
                    f = getattr(obj, m)
                    if (inspect.isfunction(f) and f.__module__ == obj.__name__) or inspect.isclass(f):
                        out.append((f"robot.{name}.{m}", f))
            elif inspect.isclass(obj) and not issubclass(obj, BaseException):
                out += [(f"robot.{name}.{m}", v) for m, v in public_members(obj)]
    return out


def public_members(cls):
    """(name, function or property) of a class's own public members, `__init__` included when it has its own docstring."""
    out = []
    for m, v in vars(cls).items():
        if m.startswith("_") and m != "__init__":
            continue
        if isinstance(v, (staticmethod, classmethod)):
            v = v.__func__
        if isinstance(v, property) or inspect.isfunction(v):
            if m == "__init__" and not v.__doc__:
                continue
            out.append((m, v))
    return out


def _doc(obj) -> str:
    return (obj.fget if isinstance(obj, property) else obj).__doc__ or ""


def _needs_torch(text: str) -> bool:
    return "torch" in "".join(ln for ln in text.splitlines() if ln.strip().startswith((">>>", "...")))


@pytest.fixture(scope="module")
def doctest_globs(built, tmp_path_factory):
    import numpy as np
    import pyarrow as pa
    import omxcore.robot as robot
    ds = robot.open(SO100)
    yield {"robot": robot, "ds": ds, "np": np, "pa": pa}
    ds.close()


_FLAGS = doctest.ELLIPSIS | doctest.NORMALIZE_WHITESPACE


@pytest.mark.parametrize("name", [n for n, o in public_objects() if ">>>" in _doc(o)])
def test_docstring_example_runs(name, doctest_globs, tmp_path, monkeypatch):
    text = _doc(dict(public_objects())[name])
    if _needs_torch(text):
        pytest.importorskip("torch", reason="the example uses torch (robotics env)")
    monkeypatch.chdir(tmp_path)                                   # files the examples write land in tmp
    test = doctest.DocTestParser().get_doctest(text, dict(doctest_globs), name, None, 0)
    runner = doctest.DocTestRunner(optionflags=_FLAGS)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)      # the deprecated names' own examples
        out = []
        runner.run(test, out=out.append)
    assert runner.failures == 0, "".join(out)


def _hints_missing(obj) -> list[str]:
    f = obj.fget if isinstance(obj, property) else obj
    if inspect.ismodule(f):
        return []
    if inspect.isclass(f):
        init = vars(f).get("__init__")
        if init is None or getattr(init, "__module__", None) != f.__module__:      # inherited, or made by typing / dataclass
            return []
        f = init
    sig = inspect.signature(f)
    miss = [p for p, v in sig.parameters.items() if p not in ("self", "cls") and v.annotation is inspect.Parameter.empty]
    if sig.return_annotation is inspect.Signature.empty and f.__name__ != "__init__":
        miss.append("return")
    return miss


def test_every_public_name_has_hints_and_an_example():
    bad = []
    for name, obj in public_objects():
        doc = _doc(obj)
        if not doc.strip():
            bad.append(f"{name}: no docstring")
            continue
        if ">>>" not in doc and not isinstance(obj, property):     # a property: its class's example shows it
            bad.append(f"{name}: no example (>>>)")
        miss = _hints_missing(obj)
        if miss:
            bad.append(f"{name}: no type hint for {', '.join(miss)}")
    assert not bad, "\n".join(bad)


def test_old_embed_once_the_registry_holds_the_plugin(doctest_globs):
    """F-242 (found by plugins.embed's docstring example): the deprecated `robot.plugins.embed(ds, episodes)` made a fresh
    EmbeddingGemma, which the registry refused as a duplicate once `plugins.list()` had registered one (PluginError)."""
    pytest.importorskip("torch", reason="EmbeddingGemma runs in the robotics env")
    robot, ds = doctest_globs["robot"], doctest_globs["ds"]
    assert "embeddinggemma" in [p.name for p in robot.plugins.list("embedder")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        table, stats = robot.plugins.embed(ds, episodes=[3], log=None)
        table2, _ = robot.embed(ds, [3], log=None)                      # the F-230 form of robot.embed goes the same way
    assert table.num_rows == table2.num_rows == stats["frames"] == 13


def test_help_lists_the_verbs():
    import pydoc
    import omxcore.robot as robot
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)          # pydoc reads the deprecated names too
        text = pydoc.render_doc(robot, renderer=pydoc.plaintext)
    for verb in ("open", "decode", "sql", "search", "export", "embed", "load_index", "describe", "plugins"):
        assert re.search(rf"\b{verb}\b", text), verb
    assert "DATA" in text or "FUNCTIONS" in text


def test_py_typed_is_shipped():
    assert (ROOT / "robot" / "py.typed").is_file()
    text = (ROOT / "setup.py").read_text() + (ROOT / "pyproject.toml").read_text() + (ROOT / "MANIFEST.in").read_text()
    assert "py.typed" in text
