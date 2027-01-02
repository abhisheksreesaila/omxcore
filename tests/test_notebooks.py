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
TAXI = {"taxi.parquet": "yellow_tripdata_2024-01.parquet"}
QUARTER = {k: v for k, v in MONTHS.items() if k < "taxi_04"}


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
    assert n > len(extra) and not [o for c in nb.cells for o in c.get("outputs", []) if o.get("name") == "stderr" and "Warning" in o.text and "IProgress" not in o.text]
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
    paid = _output(said, "worked out on the")      # the question of the first video, by DuckDB too
    import duckdb
    want = duckdb.sql(f"""SELECT CASE payment_type WHEN 1 THEN 'card' WHEN 2 THEN 'cash' ELSE 'other' END AS paid_by, SUM(CAST(total_amount AS DECIMAL(10, 2))) AS money
        FROM '{tmp_path / "taxi_01.parquet"}' WHERE CAST(trip_distance AS DECIMAL(10, 2)) >= 1 GROUP BY 1 ORDER BY 2 DESC""").fetchall()
    assert "worked out on the gpu" in paid and re.findall(r"(card|cash|other) +([\d.]+)", paid) == [(k, str(v)) for k, v in want]
    small_cpu, small_gpu, where = _output(said, "SMALL").split()[1:]
    assert float(small_cpu) < float(small_gpu) and where == "gpu"
    chosen = _output(said, "Left to choose")
    assert "Adding up floats: device: CPU" in chosen and "1,000 rides on the cpu, three million on the gpu" in chosen
    ms = [float(x) for x in _output(said, "TABLE").split()[1:]]
    duck, cpu, gpu = ms[0::3], ms[1::3], ms[2::3]
    assert len(ms) == 9 and all(g < min(d, c) for d, c, g in zip(duck, cpu, gpu)), ms
    assert cpu[2] - gpu[2] > cpu[0] - gpu[0]      # the more rides, the wider the gap (the ends: a busy machine shuffles the middle)


@pytest.mark.parametrize("name", [n for n in NAMES if n >= "04"])
def test_small_lessons_stay_small(name):
    """docs/goals/lessons/GOAL.md: at most 14 cells and 90 lines of code, a Colab button, an install line that asks for a version that has it all, and something to try."""
    nb = nbformat.read(NB / f"{name}.ipynb", 4)
    code = [line for c in nb.cells if c.cell_type == "code" for line in c.source.splitlines() if line.strip()]
    text = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")
    assert len(nb.cells) <= 14 and len(code) <= 90, (len(nb.cells), len(code))
    assert "colab-badge" in nb.cells[0].source and re.match(r'%pip install -q "omxcore>=1\.0\.[12]"', code[0])
    assert "Your turn" in text or "Your own data" in text
    assert "WHAT_TO" not in text and "TODO" not in text


def test_lesson_4(tmp_path):
    """Every kind of source gives the same three cities; the flowers arrive from Hugging Face; a nested column is refused by name and flatten() helps."""
    n, said, _ = _run("04_bring_your_data", tmp_path, (
        "print('IRIS', db.sql('SELECT COUNT(*) AS n FROM iris').fetchall())",
        "for kind in (['x'], [1]):\n    try: db.register('l', pa.table({'a': [kind]}).flatten()); print('NOW WORKS')\n    except omxcore.OmxError as e: print('LIST', e)"), {})
    six, files = _output(said, "SQLite"), _output(said, "a folder")
    assert six.count("[(3, 17500)]") == 6 and files.count("[(3, 17500)]") == 4
    assert "[(150,)]" in _output(said, "IRIS") and _output(said, "Species").count(" 50 ") == 3
    assert "column `place`" in _output(said, "Norway")
    assert _output(said, "LIST").count("is not imported") == 2


def test_lesson_5(tmp_path):
    n, said, _ = _run("05_take_your_answer", tmp_path, (
        "print('KINDS', type(in_pandas).__name__, type(in_polars).__name__, in_polars.shape, type(in_arrow).__name__, in_arrow.shape)",
        "print('FEW', db.sql('SELECT item FROM by_item WHERE cups < 5').fetchall())"), {})
    assert "coffee sold 7 cups for 22.40" in _output(said, "coffee sold") and "Decimal('22.40')" in _output(said, "coffee sold")
    assert "KINDS DataFrame DataFrame (3, 3) Table (3, 3)" in _output(said, "KINDS")
    assert "float64 (5, 2)" in _output(said, "float64")
    assert _output(said, "item,cups,money").rstrip().endswith("True")
    assert _output(said, "DuckDB:").count("[('coffee',), ('tea',)]") == 2
    assert "[('cocoa',)]" in _output(said, "FEW")


def test_lesson_6(tmp_path):
    n, said, _ = _run("06_sql_basics", tmp_path, (
        "try: omxcore.sql(\"SELECT id, qty * price AS paid FROM 'orders.csv' WHERE paid >= 10\"); print('NOW WORKS')\nexcept omxcore.OmxError as e: print('LATER', e)",
        "print('ANA', omxcore.sql(\"SELECT id FROM 'orders.csv' WHERE customer != 'Ana' ORDER BY id\").fetchall())",
        "print('NOT', omxcore.sql(\"SELECT id FROM 'orders.csv' WHERE customer != NULL\").fetchall())",
        "print('SPENT', omxcore.sql(\"SELECT customer, SUM(qty * price) AS spent FROM 'orders.csv' WHERE customer IS NOT NULL GROUP BY customer ORDER BY spent DESC LIMIT 1\").fetchall())",
        "print('TOP', omxcore.sql(\"SELECT id FROM 'orders.csv' ORDER BY qty * price DESC LIMIT 1\").fetchall(), 'PILES', omxcore.sql(\"SELECT item FROM 'orders.csv' GROUP BY item HAVING COUNT(*) > 1 ORDER BY item\").fetchall())"), {})
    assert "('Bo', Decimal('42.00'))" in _output(said, "SPENT") and "Bo, with 42" in (NB / "src" / "06_sql_basics.py").read_text()
    assert "[(2,), (4,), (6,)]" in _output(said, "ANA")
    assert "`paid` not found" in _output(said, "LATER") and "NOT []" in _output(said, "NOT ")
    assert "[(6,)]" in _output(said, "TOP") and "[('mug',), ('tea',)]" in _output(said, "PILES")      # the teapot is gone
    nulls = _output(said, "= NULL finds")
    assert "= NULL finds  0 rows" in nulls and "IS NULL finds 1 row" in nulls and nulls.count("someone") == 1


def test_lesson_7(tmp_path):
    n, said, _ = _run("07_joining_tables", tmp_path, (
        "db.register('early', pd.DataFrame({'at': clock(['08:00', '09:01']), 'pieces': [9, 1]}))",
        "print('EARLY', db.sql('SELECT pieces, price FROM early ASOF JOIN prices ON early.at >= prices.since').fetchall())",
        "print('ASOF', db.sql('SELECT price FROM sales ASOF JOIN prices ON sales.at >= prices.since ORDER BY at').fetchall())",
        "print('SPENT', db.sql('SELECT name, SUM(paid) AS spent FROM customers LEFT JOIN orders ON customers.name = orders.customer GROUP BY name ORDER BY name').fetchall())",
        "for kind in ('RIGHT', 'FULL'):\n    try: db.sql(f'SELECT id FROM orders {kind} JOIN customers ON customer = name'); print('NOW WORKS')\n    except omxcore.OmxError as e: print('REFUSED', e)"), {})
    inner, left = [s for s in said if "town" in s and "paid" in s][:2]
    assert "Cy" not in inner and "Cy" in left and "Dee" not in left
    ordered = _output(said, "Never ordered")
    assert "[('Ana',), ('Bo',)]" in ordered and "[('Dee',)]" in ordered
    twice = _output(said, "careless [")
    assert "customers [(39,)]" in twice and "careless [(56,)]" in twice
    assert "SPENT [('Ana', 17), ('Bo', 12), ('Dee', None)]" in _output(said, "SPENT")
    assert "[(1, 100)]" in _output(said, "EARLY")                                      # a sale before the first price disappears
    assert "[(100,), (101,), (99,)]" in _output(said, "ASOF")
    assert sum("REFUSED" in s and "not supported" in s for s in said) == 1 and not any("NOW WORKS" in s for s in said)


def test_lesson_8(tmp_path):
    n, said, charts = _run("08_windows_and_steps", tmp_path, (
        "print('RUN', db.sql('SELECT SUM(money) OVER (PARTITION BY shop ORDER BY day) AS s FROM sales ORDER BY shop, day').fetchall())",
        "print('BEST', db.sql('SELECT shop, day FROM sales QUALIFY ROW_NUMBER() OVER (PARTITION BY shop ORDER BY money DESC) = 1 ORDER BY shop').fetchall())",
        "print('DIPS', days.set_index('day').rides.groupby(lambda d: d.dayofweek).mean().sort_values().index[:2].tolist(), len(days))"), TAXI)
    assert charts == 1 and "[(10,), (40,), (60,), (40,), (60,), (120,)]" in _output(said, "RUN")
    assert "[('North', 2), ('South', 3)]" in _output(said, "BEST")
    assert "DIPS [0, 6] 31" in _output(said, "DIPS") or "DIPS [6, 0] 31" in _output(said, "DIPS")      # Mondays and Sundays are the quiet days
    assert re.search(r"0 +3 +80", next(s for s in said if "money" in s and "shop" not in s))            # only day 3 beat the average


def test_lesson_9(tmp_path):
    """And the same visits from a CSV file keep their hours (F-305)."""
    n, said, _ = _run("09_dates_text_money", tmp_path, (
        "print('WEEKEND', db.sql('SELECT name FROM visits WHERE EXTRACT(DOW FROM arrived) IN (0, 6) ORDER BY name').fetchall())",
        "print('STAY', db.sql(\"SELECT EXTRACT(EPOCH FROM left_at - arrived) / 60 AS m, DATE_DIFF('day', arrived, left_at) AS d FROM visits WHERE name = 'Bo Lind'\").fetchall())",
        "try: db.sql('SELECT left_at - arrived FROM visits'); print('NOW WORKS')\nexcept omxcore.OmxError as e: print('MINUS', e)",
        "print('HALF', db.sql('SELECT ROUND(paid, 1) AS r FROM visits').fetchall()[0], db.sql(\"SELECT name FROM visits WHERE UPPER(name) LIKE '%R%' ORDER BY name\").fetchall())",
        "visits.to_csv('v.csv', index=False)\nprint('CSV', omxcore.sql(\"SELECT EXTRACT(HOUR FROM arrived) AS h FROM 'v.csv'\").fetchall())"), {})
    assert "(Decimal('0.3'), 0.30000000000000004)" in _output(said, "0.30000000000000004") and "Decimal('60.70')" in _output(said, "0.30000000000000004")
    assert "[('Bo Lind',), ('Cy Adler',)]" in _output(said, "WEEKEND")
    assert "[(30.0, 1)]" in _output(said, "STAY")
    assert "HALF (Decimal('12.4'),) [('Ana Ruiz',), ('Cy Adler',)]" in _output(said, "HALF")
    assert "INTERVAL" in _output(said, "MINUS")
    assert "CSV [(9,), (23,), (14,)]" in _output(said, "CSV [")
    assert "CY ADLER" in _output(said, "shout") and "LIND" not in _output(said, "shout") and "RUIZ" not in _output(said, "shout")


def test_lesson_10(tmp_path):
    n, said, _ = _run("10_read_the_plan", tmp_path, (
        "plan('SELECT * FROM taxi WHERE trip_distance > 100')", "plan('WITH s AS (SELECT payment_type, COUNT(*) AS n FROM taxi GROUP BY payment_type) SELECT SUM(n) FROM s')", "plan('SELECT fare_amount FROM taxi WHERE trip_distance > 100')"), FILES)
    plans = [s for s in said if s.startswith("Logical plan")]
    assert "(2 of 19)" in plans[0] and "Actual" not in plans[0]
    order = [plans[1].index(w) for w in ("Join (inner)", "Filter taxi.trip_distance", "Scan taxi", "Filter zones.Borough", "Scan zones")]
    assert order == sorted(order)                                                       # each filter above its table, below the join
    assert "join order: taxi > start > finish" in plans[2]
    assert "result: 3 rows in" in plans[3]
    assert "columns read: payment_type, tip_amount (2 of 19)" in said[-4]
    assert "(19 of 19)" in plans[4] and "(2 of 19)" in plans[5]
    assert any(s.startswith("Steps (they ran first") for s in said)


def test_lesson_11(tmp_path):
    n, said, _ = _run("11_bigger_than_memory", tmp_path, (), QUARTER)
    opened = _output(said, "Scan rows=")
    assert "<Scan rows=9554778 columns=19>" in opened and int(re.search(r"file: (\d+)", opened)[1]) >= 19
    assert "(2 of 19)" in _output(said, "row groups read")
    rows = re.findall(r"(\d+) questions? +(load it all|piece by piece) +(\d+) MB of memory +(\d+) ms", _output(said, "MB of memory"))
    mem, ms = {(q, w): int(m) for q, w, m, _ in rows}, {(q, w): int(t) for q, w, _, t in rows}
    assert len(rows) == 4 and all(mem[q, "piece by piece"] * 4 < mem[q, "load it all"] for q in ("1", "50"))
    assert ms["1", "piece by piece"] < ms["1", "load it all"] and ms["50", "piece by piece"] > ms["50", "load it all"]


def _gpu():
    import omxcore
    if not omxcore.gpu_available():
        pytest.skip("no GPU here")


def test_lesson_12(tmp_path):
    _gpu()
    n, said, _ = _run("12_auto_mode", tmp_path, (), TAXI)
    one, two, three = [s for s in said if s.startswith("device:")][:3]
    assert re.findall(r"device: (\w+)", one) == ["CPU", "GPU", "CPU"] and "1000 rows, under the 1000000" in one
    assert re.findall(r"device: (\w+)", two) == ["CPU", "CPU"] and "FLOAT" in two and "without aggregates" in two
    assert re.findall(r"device: (\w+)", three) == ["GPU", "CPU"]
    assert re.findall(r"auto picked the (\w+)", _output(said, "auto picked")) == ["GPU", "GPU", "CPU"]


def test_lesson_13(tmp_path):
    _gpu()
    n, said, _ = _run("13_to_the_gpu_and_back", tmp_path, (
        "print('BIG', db.sql('SELECT PULocationID, tip, COUNT(*) AS n FROM rides GROUP BY PULocationID, tip').rows)",
        "Path('s.py').write_text(\"import omxcore\\nr = omxcore.scan_parquet('rides.parquet').pin()\\ndb = omxcore.connect()\\ndb.register('rides', r)\\nprint('SCAN', r.is_resident, db.sql('SELECT SUM(tip) AS t FROM rides', device='gpu').device)\")\n"
        "print(subprocess.run([sys.executable, 's.py'], env={**os.environ, 'MXFRAME_GPU_MEM_BUDGET': '20M'}, capture_output=True, text=True, check=True).stdout)"), TAXI)
    trip = _output(said, "went over")
    assert "2,964,624 rows" in trip and "came back:  5 rows, worked out on the GPU" in trip
    each, there = (float(re.search(w + r" +([\d.]+) ms", _output(said, "GPU, copied"))[1]) for w in ("each question:", "already there:"))
    assert each > 2 * there
    assert "pinned:   True gpu" in _output(said, "unpinned") and "unpinned: False cpu" in _output(said, "unpinned")
    assert "same answer: True" in _output(said, "same answer")
    real, small = _output(said, "stays on the GPU").splitlines()
    assert "GPU: True | worked out on the GPU" in real and "GPU: False | worked out on the GPU" in small and real.split("|")[-1] == small.split("|")[-1]
    assert int(_output(said, "BIG").split()[1]) > 10_000
    assert "SCAN False cpu" in _output(said, "SCAN")                                   # a file too big for the GPU is read on the CPU


def test_lesson_14(tmp_path):
    """Every tool gives the same answers (the notebook asserts it) and all five race; who wins is the computer's business."""
    _gpu()
    n, said, charts = _run("14_the_big_race", tmp_path, ("print('SHAPES', small.shape, medium.shape, large.shape, large.isna().sum().to_dict())", "print('LARGE', large['omxcore GPU'].dropna().index.tolist())"), {**QUARTER, "zones.csv": "taxi_zone_lookup.csv"})
    assert charts == 1 and "9,554,778 rides" in _output(said, "rides")
    assert "SHAPES (5, 5) (5, 5) (5, 5)" in _output(said, "SHAPES")
    assert "'omxcore GPU': 1" in _output(said, "SHAPES") and "ten biggest tips" not in _output(said, "LARGE")
