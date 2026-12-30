"""The lesson notebooks (notebooks/src/*.py): every cell runs against the local build, and says what its text claims."""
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
# what a lesson's text says about its data, as it must appear in that lesson's outputs
SAYS = {"01_start_here": ["2964624", "columns read: payment_type, tip_amount (2 of 19)", "device: CPU"]}
NAMES = sorted(p.stem for p in (NB / "src").glob("*.py"))


def test_notebooks_are_built_from_their_sources():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "build_notebooks.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + "run scripts/build_notebooks.py"


@pytest.mark.parametrize("name", NAMES)
def test_notebook_runs(name, tmp_path):
    for want, have in FILES.items():
        if not (CACHE / have).is_file():
            pytest.skip(f"{have} is not in {CACHE}")
        (tmp_path / want).symlink_to(CACHE / have)
    nb = nbformat.read(NB / f"{name}.ipynb", 4)
    for c in nb.cells:
        c.source = re.sub(r"^%pip .*\n", "", c.source, flags=re.M)      # the local build, not PyPI's
    NotebookClient(nb, timeout=120, resources={"metadata": {"path": str(tmp_path)}}).execute()
    said = "\n".join(str(o.get("text", "")) + str(o.get("data", {}).get("text/plain", "")) for c in nb.cells if c.cell_type == "code" for o in c.outputs)
    if "-s" in sys.argv:
        print(said)
    for s in SAYS[name]:
        assert s in said, s


def test_what_lesson_1_says_about_the_data():
    """The sentences between the cells: East and West tie on items, six in the evening is the busiest hour, tips rise in dollars and fall in share."""
    import csv
    import omxcore
    rows = list(csv.DictReader(re.search(r'"""(region.*?)"""', (NB / "src" / "01_start_here.py").read_text(), re.S).group(1).splitlines()))
    qty = {}
    for r in rows:
        qty[r["region"]] = qty.get(r["region"], 0) + int(r["qty"])
    assert sorted(k for k, v in qty.items() if v == max(qty.values())) == ["East", "West"]
    taxi = CACHE / FILES["taxi.parquet"]
    if not taxi.is_file():
        pytest.skip(f"{taxi} is not here")
    hours = omxcore.sql(f"SELECT EXTRACT(HOUR FROM tpep_pickup_datetime) AS h, COUNT(*) AS n FROM '{taxi}' GROUP BY h").fetchall()
    assert max(hours, key=lambda r: r[1])[0] == 18 and min(hours, key=lambda r: r[1])[0] in (3, 4, 5)
    tips = omxcore.sql(f"SELECT CASE WHEN trip_distance < 2 THEN 1 WHEN trip_distance < 10 THEN 2 ELSE 3 END AS r, AVG(tip_amount) AS a, SUM(tip_amount) / SUM(fare_amount) AS s "
                       f"FROM '{taxi}' WHERE payment_type = 1 AND fare_amount > 0 GROUP BY r ORDER BY r").fetchall()
    assert tips[0][1] < tips[1][1] < tips[2][1] and tips[0][2] > tips[1][2] > tips[2][2]
