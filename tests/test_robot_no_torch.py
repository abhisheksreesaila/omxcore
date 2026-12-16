"""F-243: `omxcore.robot` imports no torch, torchcodec or DuckDB, anywhere.

- every module of the package (the deprecated aliases and the CLI included) imports, and open / sql / decode / search / export
  run, in a fresh interpreter whose `sys.meta_path` refuses those three (a finder raising ImportError), as an installed package
  without them would; the CLI's describe / search / export too, and the deprecated `Index` / `export` names;
- an AST scan of robot/ finds no import of them (an `import` statement or an `importlib.import_module` / `__import__` call with
  that name), except `Frames.torch()` and `BatchTensor.torch()`, the conversions a caller asks for by name (D-W243-3, F-251).
The reference that needed them is the tests' oracle (tests/reference/robot_ref/), not part of the package (pyproject's packages).
"""
import ast
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from capi_common import ROOT, build_lib, so100_root

BLOCKED = ("torch", "torchcodec", "duckdb")
ALLOWED = {
    ("python/omxcore/robot/pixels.py", "torch", "torch"),
    ("python/omxcore/robot/loader.py", "torch", "torch"),
}  # (file, enclosing function, module): Frames.torch() / BatchTensor.torch() import torch on request

BLOCK = f"""
import importlib.abc, sys
class Block(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] in {BLOCKED!r}:
            raise ImportError(f"blocked: {{name}}")
sys.meta_path.insert(0, Block())
"""


def _shim_path() -> str:
    import omxcore
    return str(Path(omxcore.__file__).parent.parent)


def _run(code: str, *args, timeout=600):
    env = dict(os.environ, HF_HUB_OFFLINE="1")
    env["PYTHONPATH"] = os.pathsep.join([_shim_path(), env.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, "-c", code, *[str(a) for a in args]], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=timeout)


def _modules() -> list[str]:
    return sorted("omxcore.robot" + ("" if p.stem == "__init__" else "." + p.stem) for p in (ROOT / "python" / "omxcore" / "robot").glob("*.py"))


def test_the_blocker_blocks():
    r = _run(BLOCK + "import duckdb\n")
    assert r.returncode != 0 and "blocked: duckdb" in r.stderr


def test_every_module_imports_with_them_blocked():
    code = BLOCK + f"""
import importlib, warnings
warnings.simplefilter("ignore", DeprecationWarning)
for m in {_modules()!r}:
    importlib.import_module(m)
assert not {{n.split(".")[0] for n in sys.modules}} & {set(BLOCKED)!r}
print("imported", len({_modules()!r}))
"""
    r = _run(code)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.strip() == f"imported {len(_modules())}"
    assert "omxcore.robot.search" in _modules() and "omxcore.robot.__main__" in _modules()


VERBS_BODY = """
import json, sys, warnings
from pathlib import Path
import numpy as np
import omxcore.robot as robot
from omxcore.robot import _lib
root, out = Path(sys.argv[1]), Path(sys.argv[2])
done = []
with robot.open(root) as ds:
    t = ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")
    assert t.column("n").to_pylist() == [50]
    done.append("sql")
    if _lib.nvdec_available():
        px = ds.decode(3, [0.0, 0.5], device="cpu").numpy()
        assert px.shape == (2, 3, 480, 640) and px.dtype == np.uint8 and px.any()
        with ds.loader(batch_size=2, episodes=[3], resize=(64, 64), prefetch=0, device="cpu") as ldr:
            b = ldr.next()
            assert b.frames.numpy().shape == (2, 1, 3, 64, 64)
        done.append("decode")
    with ds.loader(batch_size=2, cameras=[], episodes=[3], prefetch=0, device="cpu") as ldr:
        b = ldr.next()
        assert b.state.numpy().shape[0] == 2 and b.action.numpy().shape[0] == 2
    done.append("loader")
    v = np.eye(4, dtype=np.float32)[[0, 0, 1, 2, 3]]
    idx = robot.MomentIndex(dim=4).add(ds, [1, 1, 2, 3, 4], [0.0, 1.0, 0.0, 0.0, 0.0], v)
    hits = ds.use_index(idx).search(like=1, k=2)
    assert hits.num_rows == 2 and 1 not in hits.column("episode").to_pylist()
    hits = ds.search(vector=v[2], k=1)
    assert hits.column("episode").to_pylist() == [2]
    idx.save(out / "pool.parquet")
    class Stub:                                     # a phrase query without a model (the embedder is the caller's)
        model_id, dim, normalized = "stub/m", 4, True
        def embed_text(self, texts):
            return np.stack([v[4]] * len(texts))
    assert ds.search(phrase="a cube", embedder=Stub(), k=1).column("episode").to_pylist() == [4]
    assert ds.episode_frames(3).num_rows == ds.episode(3)["length"] and ds.video_path(3).is_file()
    done.append("search")
    assert ds.export(out / "exp", episodes=[2, 4]) == out / "exp"
    assert json.loads((out / "exp/meta/info.json").read_text())["total_episodes"] == 2
    done.append("export")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        old = robot.Index.load(out / "pool.parquet")
        like = old.search((ds.repo, 1), k=2)
        assert len(like) == 2 and 1 not in [h["episode"] for h in like]
        assert old.search(v[3], k=1)[0]["episode"] == 3
        assert robot.export(ds, [3], out / "old") == out / "old"
        assert robot.describe(ds)["episodes"] == 50
        with robot.open_lerobot(root) as leg:
            assert leg.task_of(3) == leg.episode(3)["task"] and isinstance(leg.tasks, dict) and leg.data_files()
    done.append("deprecated")
assert not {n.split(".")[0] for n in sys.modules} & {"torch", "torchcodec", "duckdb"}, sorted(sys.modules)
print(" ".join(done))
"""
VERBS = BLOCK + VERBS_BODY

CLI = BLOCK + """
import runpy, sys
sys.argv = ["omxcore.robot"] + sys.argv[1:]
try:
    runpy.run_module("omxcore.robot", run_name="__main__", alter_sys=True)
except SystemExit as e:
    if e.code:
        raise
assert not {n.split(".")[0] for n in sys.modules} & {"torch", "torchcodec", "duckdb"}, sorted(sys.modules)
"""


def test_open_sql_decode_search_export_with_them_blocked(tmp_path):
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    build_lib()
    r = _run(VERBS, root, tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    from omxcore.robot import _lib
    want = "sql decode loader search export deprecated" if _lib.nvdec_available() else "sql loader search export deprecated"
    assert r.stdout.strip().splitlines()[-1] == want
    # the CLI, the same way: describe, search over the pool just saved, export of its hits
    d = _run(CLI, "describe", root, "--json")
    assert d.returncode == 0, d.stderr[-3000:]
    assert json.loads(d.stdout)["episodes"] == 50
    s = _run(CLI, "search", "--index", tmp_path / "pool.parquet", "--like", "lerobot/svla_so100_pickplace:1", "-k", "2", "--json")
    assert s.returncode == 0, s.stderr[-3000:]
    answer = json.loads(s.stdout)
    assert len(answer["hits"]) == 2 and answer["index"]["moments"] == 5
    (tmp_path / "hits.json").write_text(json.dumps(answer))
    x = _run(CLI, "export", root, "--from-search", tmp_path / "hits.json", "--out", tmp_path / "cli", "--json")
    assert x.returncode == 0, x.stderr[-3000:]
    assert json.loads(x.stdout)["episodes"] == 2


def _torch_installed() -> bool:
    import importlib.util
    return importlib.util.find_spec("torch") is not None


def test_nothing_imports_them_when_they_are_installed(tmp_path):
    """F-243b: the same modules and verbs with nothing blocked, where torch is installed (the robotics env): none of the three
    is imported on its own (the block test proves the package does not need them; this proves it does not load them)."""
    if not _torch_installed():
        pytest.skip("torch is not installed in this environment (the robotics env has it)")
    code = f"""
import importlib, sys, warnings
warnings.simplefilter("ignore", DeprecationWarning)
for m in {_modules()!r}:
    importlib.import_module(m)
loaded = {{n.split(".")[0] for n in sys.modules}} & {set(BLOCKED)!r}
assert not loaded, sorted(loaded)
print("imported", len({_modules()!r}))
"""
    r = _run(code)
    assert r.returncode == 0, r.stderr[-3000:]
    assert r.stdout.strip() == f"imported {len(_modules())}"
    root = so100_root()
    if root is None:
        pytest.skip("SO-100 pick-place is not in the Hugging Face cache")
    build_lib()
    r = _run(VERBS_BODY, root, tmp_path)
    assert r.returncode == 0, r.stderr[-3000:]
    from omxcore.robot import _lib
    want = "sql decode loader search export deprecated" if _lib.nvdec_available() else "sql loader search export deprecated"
    assert r.stdout.strip().splitlines()[-1] == want
    for cmd in (["describe", root, "--json"],
                ["search", "--index", tmp_path / "pool.parquet", "--like", "lerobot/svla_so100_pickplace:1", "-k", "2", "--json"]):
        c = _run(CLI.replace(BLOCK, ""), *cmd)
        assert c.returncode == 0, c.stderr[-3000:]


def _blocked_imports(path: Path) -> list[tuple[str, str, int]]:
    """(enclosing function, module, line) for every import of a blocked module in one file."""
    tree = ast.parse(path.read_text(), str(path))
    found = []

    def visit(node, fn):
        for child in ast.iter_child_nodes(node):
            name = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else fn
            mods = []
            if isinstance(child, ast.Import):
                mods = [a.name for a in child.names]
            elif isinstance(child, ast.ImportFrom) and child.level == 0 and child.module:
                mods = [child.module]
            elif isinstance(child, ast.Call) and child.args and isinstance(child.args[0], ast.Constant) \
                    and isinstance(child.args[0].value, str):
                f = child.func
                called = f.attr if isinstance(f, ast.Attribute) else getattr(f, "id", "")
                if called in ("import_module", "__import__"):
                    mods = [child.args[0].value]
            for m in mods:
                if m.split(".")[0] in BLOCKED:
                    found.append((fn, m.split(".")[0], child.lineno))
            visit(child, name)

    visit(tree, "")
    return found


def test_no_module_of_the_package_imports_them():
    files = sorted((ROOT / "python" / "omxcore" / "robot").rglob("*.py"))
    assert len(files) >= 10
    bad, allowed = [], []
    for f in files:
        rel = str(f.relative_to(ROOT))
        for fn, mod, line in _blocked_imports(f):
            (allowed if (rel, fn, mod) in ALLOWED else bad).append(f"{rel}:{line} {fn or '<module>'} imports {mod}")
    assert not bad, bad
    assert len(allowed) == len(ALLOWED), allowed            # the allowance is still needed (else remove it)


def test_the_scan_finds_what_it_must(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("import os\nimport torch.nn as nn\nfrom duckdb import connect\n\ndef f():\n    import torchcodec.decoders\n"
                 "    importlib.import_module('torch')\n    from . import torch_like\n")
    assert _blocked_imports(p) == [("", "torch", 2), ("", "duckdb", 3), ("f", "torchcodec", 6), ("f", "torch", 7)]


def test_the_reference_is_not_packaged():
    assert not (ROOT / "python" / "omxcore" / "robot" / "_ref").exists()
    text = (ROOT / "pyproject.toml").read_text()
    assert "omxcore.robot._ref" not in text and "tests.reference" not in text
