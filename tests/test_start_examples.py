"""The Get started page and llms.txt (docs/site/start.html): each program there is a file in examples/, run here, and prints what
examples/*/output/<file>.txt records (the page shows it). Re-record on purpose with OMX_RECORD_EXAMPLES=1."""
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from capi_common import ROOT, so100_root

START, ROBOT, SITE = ROOT / "examples" / "start", ROOT / "examples" / "robot", ROOT / "docs" / "site"


def _run(path: Path, cwd: Path, *args: str) -> str:
    r = subprocess.run([sys.executable, str(path), *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _recorded(path: Path, got: str):
    want = path.parent / "output" / f"{path.name}.txt"
    if os.environ.get("OMX_RECORD_EXAMPLES") == "1":
        want.write_text(got)
    assert got == want.read_text(), f"{path.name} no longer prints what {want.name} records (the site shows it)"


def test_first_query(tmp_path):
    _recorded(START / "first_query.py", _run(START / "first_query.py", tmp_path))


def test_first_run(tmp_path):
    import omxcore.robot as robot
    if so100_root() is None:
        pytest.skip("lerobot/svla_so100_pickplace is not in the Hugging Face cache")
    if not robot._lib.gpu_available():
        pytest.skip("no GPU the engine can use (first_run.py decodes with NVDEC)")
    _recorded(ROBOT / "first_run.py", _run(ROBOT / "first_run.py", tmp_path))
    assert robot.open(tmp_path / "picked").episodes.num_rows == 5


def test_install_lines_and_the_agent_prompt():
    """install.sh, install_robot.sh and agent_prompt.txt: the package and the extra exist, and the prompt names a page the site has."""
    import tomllib
    proj = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    where = " -f https://omxlabs.tech/omxcore/wheels/"      # until PyPI has it: the page below, which lists this version's two files
    wheels = (SITE / "wheels" / "index.html").read_text()
    assert len(re.findall(rf'href="https://github\.com/\S+/v{proj["version"]}/{proj["name"]}-{proj["version"]}-py3-none-\w+\.whl#sha256=[0-9a-f]{{64}}"', wheels)) == 2
    assert (START / "install.sh").read_text() == f"pip install {proj['name']}{where}\n"
    assert (START / "install_robot.sh").read_text() == f'pip install "{proj["name"]}[robot]"{where}\n' and "robot" in proj["optional-dependencies"]
    url = re.search(r"https://omxlabs\.tech/omxcore/(\S+)", (START / "agent_prompt.txt").read_text()).group(1)
    assert (SITE / url).is_file()


def test_every_call_llms_txt_names_exists():
    """An agent believes this file, so a renamed function must fail here."""
    import omxcore
    import omxcore.robot as robot
    text = (SITE / "llms.txt").read_text()
    owners = {"omxcore": omxcore, "robot": robot, "ds": robot.Dataset, "conn": omxcore.Connection, "r": omxcore.Result}
    seen = set()
    for owner, name in re.findall(r"\b(omxcore|robot|ds|conn|r)\.([a-z_]+)\b(?!\.(?:html|md|txt))", text):
        if (owner, name) in {("omxcore", "robot"), ("omxcore", "tech")}:
            continue
        assert hasattr(owners[owner], name), f"llms.txt names {owner}.{name}, which does not exist"
        seen.add((owner, name))
    assert len(seen) >= 20, seen
    for name in re.findall(r"\b([A-Z]\w+Error)\b", text):
        assert hasattr(omxcore, name) or name == "NotImplementedError", name
    for link in re.findall(r"https://omxlabs\.tech/omxcore/(\S+)", text):
        assert (SITE / link).is_file() or (link.rstrip("`").endswith("/") and (SITE / link.rstrip("`") / "index.html").is_file()), link
    for link in re.findall(r"https://github\.com/abhisheksreesaila/omxcore/blob/main/(\S+)", text):
        assert (ROOT / link).is_file(), link


def test_every_python_example_in_the_reference_runs(tmp_path, monkeypatch):
    """docs/reference.md: its ```python blocks run top to bottom in one session, and a line ending in `# -> value` gives that value."""
    pytest.importorskip("polars")
    monkeypatch.chdir(tmp_path)
    ns, checked = {}, 0
    every = re.findall(r"^```python\n(.*?)^```$", (ROOT / "docs" / "reference.md").read_text(), re.M | re.S)
    robot_blocks = [b for b in every if "robot" in b or "ds." in b]
    can = so100_root() is not None and __import__("omxcore").gpu_available()     # the robot part decodes video
    blocks = every if can else [b for b in every if b not in robot_blocks]
    want = sum(len(re.findall(r"^\S.*?\s+# -> ", b, re.M)) for b in blocks)
    for block in blocks:
        for line in block.splitlines():
            m = re.match(r"^(\S.*?)\s+# -> (.*)$", line)
            if m:
                exec(block[:block.index(line)], ns)
                assert repr(eval(m.group(1), ns)) == m.group(2), line
                block = block[block.index(line) + len(line):]
                checked += 1
        exec(block, ns)
    assert len(every) >= 5 and len(robot_blocks) == 2 and checked == want >= 5
