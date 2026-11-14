"""M5: the verbs for people and agents. Python (describe, search, frames, export) and the CLI (`python -m omxcore.robot`,
JSON out) over the real pool: find clips like one example, export them, and lerobot loads the result."""
import json
import os
import subprocess
import sys

import pytest

from robot_common import INDEX, ROOT, SO100, torch
from omxcore import robot

pytestmark = [pytest.mark.skipif(not INDEX.exists(), reason="no build/robotics/index.parquet (scripts/robotics/build_index.sh)"),
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")]


def cli(*args):
    shim = [p for p in sys.path if p.endswith("omxcore-shim") or "omxcore-shim-" in p]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(shim + [os.environ.get("PYTHONPATH", "")]))
    p = subprocess.run([sys.executable, "-m", "omxcore.robot", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    return json.loads(p.stdout.strip().splitlines()[-1])


def test_python_verbs():
    ds = robot.open_lerobot(SO100)
    d = robot.describe(ds)
    assert d["episodes"] == 50
    idx = robot.Index.load(INDEX)
    hits = idx.search((SO100, 3), k=5, where=f"dataset = '{SO100}'")
    assert len(hits) == 5 and all(h["dataset"] == SO100 and h["episode"] != 3 for h in hits)
    x = robot.frames(ds, hits[0]["episode"], [0.0, 1.0])
    assert x.shape[:2] == (2, 3)


def test_cli_describe_search_export(tmp_path):
    d = cli("describe", "lerobot/libero", "--json")
    assert d["episodes"] == 1693 and len(d["tasks"]) == 40
    answer = cli("search", "--index", str(INDEX), "--like", "lerobot/libero:7", "-k", "8", "--where", "robot = 'panda'", "--json")
    hits = answer["hits"]                                   # F-231b (D-W13): mx robot search's object, not a bare list
    assert len(hits) == 8 and all(h["robot"] == "panda" for h in hits)
    (tmp_path / "hits.json").write_text(json.dumps(answer))
    out = cli("export", "lerobot/libero", "--from-search", str(tmp_path / "hits.json"), "--out", str(tmp_path / "set"), "--json")
    assert out["episodes"] == 8
    (tmp_path / "bare.json").write_text(json.dumps(hits))   # --from-search still reads the bare list
    out2 = cli("export", "lerobot/libero", "--from-search", str(tmp_path / "bare.json"), "--out", str(tmp_path / "set2"), "--json")
    assert out2["episodes"] == 8
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    got = LeRobotDataset("local/set", root=tmp_path / "set")
    assert got.num_episodes == 8
    moments = cli("search", "--index", str(INDEX), "--phrase", "a robot puts a mug in the microwave", "--unit", "moment", "-k", "3", "--json")["hits"]
    assert len(moments) == 3 and all("t" in m for m in moments)
