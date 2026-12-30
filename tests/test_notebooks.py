"""The lesson notebooks (notebooks/src/*.py): every cell runs against the local build, and its output says what the text around it claims."""
import re
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from nbclient import NotebookClient

from capi_common import ROOT

NB = ROOT / "notebooks"
CACHE = Path.home() / ".cache" / "omxcore-learn"      # the city's files, so a test run doesn't download them
FILES = {"taxi.parquet": "yellow_tripdata_2024-01.parquet", "zones.csv": "taxi_zone_lookup.csv"}
MONTHS = {f"taxi_{m:02}.parquet": f"yellow_tripdata_2024-{m:02}.parquet" for m in range(1, 7)}      # lesson 3's
NAMES = sorted(p.stem for p in (NB / "src").glob("*.py"))


def test_notebooks_are_built_from_their_sources():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebooks.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr + "run scripts/build_notebooks.py"


def _run(name, folder, extra=(), files=FILES):
    """The notebook's cells run in `folder`, then `extra` ones that print its variables: (number of cells, [each code cell's output text], number of charts)."""
    for want, have in files.items():
        if not (CACHE / have).is_file():
            pytest.skip(f"{have} is not in {CACHE}")
        (folder / want).symlink_to(CACHE / have)
    nb = nbformat.read(NB / f"{name}.ipynb", 4)
    n = len(nb.cells)
    nb.cells += [nbformat.v4.new_code_cell(e) for e in extra]
    for c in nb.cells:
        c.source = re.sub(r"^%pip .*(?:\n|$)", "", c.source, flags=re.M)      # the local build, not PyPI's
    NotebookClient(nb, timeout=120, resources={"metadata": {"path": str(folder)}}).execute()
    said = ["".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) for o in c.outputs) for c in nb.cells if c.cell_type == "code"]
    charts = sum("image/png" in o.get("data", {}) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    return n, said, charts


def _output(said, word):
    return next(s for s in said if word in s)


def test_lesson_1(tmp_path):
    """Each assertion is a sentence of the lesson."""
    n, said, charts = _run("01_start_here", tmp_path, (
        "print('HOURS', by_hour.sort_values('rides').hour.astype(int).tolist())",
        "t = tips.to_pandas().set_index('miles').average_tip; print('TIPS', t[1], t[15])",
        "print('ITEMS', omxcore.sql(\"SELECT region, SUM(qty) AS q FROM 'orders.csv' GROUP BY region ORDER BY q DESC, region\").fetchall())"))
    assert n < 20 and charts == 2
    assert re.search(r"0 +East +34\.00", _output(said, "total"))                       # East made the most
    assert "('East', 8), ('West', 8), ('North', 4)" in _output(said, "ITEMS")          # two regions tie
    assert "2964624" in _output(said, "rides")                                         # nearly three million
    hours = [int(h) for h in re.findall(r"\d+", _output(said, "HOURS"))]
    assert hours[-1] == 18 and hours[0] in (3, 4, 5)                                   # quiet before dawn, busiest at 6 pm
    zones = _output(said, "neighbourhood").splitlines()
    assert len(zones) == 6 and "JFK Airport" in zones[1]                               # five rows, JFK first
    one, fifteen = map(float, _output(said, "TIPS").split()[1:])
    assert fifteen > 3 * one                                                           # several times the tip
    assert "(3 of 19)" in _output(said, "columns read") and "device: CPU" in _output(said, "columns read")


def test_every_lesson_has_a_test():
    here = Path(__file__).read_text()
    assert NAMES and all(f'_run("{n}"' in here for n in NAMES)


def test_lesson_2(tmp_path):
    """All four tools agree, and each idea shows: the loop is far slower for the same sum, one column is quicker to read than nineteen, many cores beat one."""
    n, said, _ = _run("02_why_is_it_fast", tmp_path, (
        "print('MS', python_ms, omxcore_ms, one_column, all_columns, one_core, all_cores)", "print('TABLE', table.shape, (table > 0).all().all())",
        "print('NOTES', *[omxcore.sql(f\"SELECT {c} FROM 'taxi.parquet'\").notes for c in ('total_amount', '*')])",
        "print('ANSWERS', omx.sql(race['Average tip by payment type'][0]).fetchall()[1], omx.sql(race['The ten biggest tips'][0]).fetchall()[0], sum(r[0] for r in omx.sql('SELECT COUNT(*) AS n FROM taxi GROUP BY payment_type').fetchall()))"))
    assert n < 20
    python, ours = re.search(r"Python says (\S+) +omxcore says (\S+)", _output(said, "Python says")).groups()
    assert float(python.replace(",", "")) == pytest.approx(float(ours.replace(",", "")), abs=0.011)
    agree = _output(said, "same answer")
    assert agree.count("same answer") == 6 and "DIFFERENT" not in agree
    assert [int(x) for x in re.findall(r"(\d+) rows", agree)] == [1, 1, 5, 24, 26335, 10]
    assert "(1 of 19)" in _output(said, "NOTES") and "(19 of 19)" in _output(said, "NOTES")
    loop, omx, one, every, core1, cores = map(float, _output(said, "MS ").split()[1:])
    assert loop > 5 * omx and every > 2 * one and core1 > cores
    assert "TABLE (6, 4) True" in _output(said, "TABLE")
    assert "2964624" in _output(said, "ANSWERS")


def test_lesson_3(tmp_path):
    """The GPU answers the four questions faster than the CPU, and the hard one faster than the CPU and DuckDB by more and more; it does not win on 1,000 rows."""
    import omxcore
    if not omxcore.gpu_available():
        pytest.skip("no GPU here")
    n, said, charts = _run("03_meet_the_gpu", tmp_path, (
        "print('SMALL', small_cpu, small_gpu, db.sql(small, device='gpu').device)",
        "print('TABLE', *table.to_numpy().ravel())"), MONTHS)
    assert n < 20 and charts == 1
    four = re.findall(r"CPU +([\d.]+) ms   GPU +([\d.]+) ms   the GPU is ([\d.]+) times as fast", _output(said, "times as fast"))
    assert len(four) == 4 and all(float(cpu) > float(gpu) for cpu, gpu, _ in four), four
    small_cpu, small_gpu, where = _output(said, "SMALL").split()[1:]
    assert float(small_cpu) < float(small_gpu) and where == "gpu"
    chosen = _output(said, "Left to choose")
    assert "Adding up floats: device: CPU" in chosen and "1,000 rides on the cpu, three million on the gpu" in chosen
    ms = [float(x) for x in _output(said, "TABLE").split()[1:]]
    duck, cpu, gpu = ms[0::3], ms[1::3], ms[2::3]
    assert len(ms) == 9 and all(g < min(d, c) for d, c, g in zip(duck, cpu, gpu)), ms
    assert cpu[2] - gpu[2] > cpu[0] - gpu[0]      # the more rides, the wider the gap (the ends: a busy machine shuffles the middle)
