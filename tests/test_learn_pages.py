"""The Learn section (F-297): its programs run and print what the pages show, its lessons exist, and its real numbers are the taxi file's."""
import html
import re

import pytest

from capi_common import ROOT
from test_notebooks import CACHE, FILES
from test_start_examples import _recorded, _run

LEARN, SITE = ROOT / "examples" / "learn", ROOT / "docs" / "site"
PAGES = ["learn.html", "learn-query-engine.html", "learn-columns.html", "learn-exact-numbers.html"]


@pytest.mark.parametrize("name", ["question.py", "coins.py"])
def test_programs(name, tmp_path):
    _recorded(LEARN / name, _run(LEARN / name, tmp_path))


def test_pages_show_the_files_and_link_the_lessons():
    shown = 0
    for page in PAGES:
        text = (SITE / page).read_text()
        for src, body in re.findall(r'<pre class="[^"]*" data-src="([^"]+)">(.*?)</pre>', text, re.S):
            assert html.unescape(re.sub(r"<[^>]+>", "", body)) == (ROOT / src).read_text(), (page, src)
            shown += 1
    assert shown == 4
    links = [u for p in [*(SITE / page for page in PAGES), ROOT / "README.md"] for u in re.findall(r"https://colab\.research[^\s\")]+", p.read_text())]
    assert len(links) == 20      # nine for lessons 1 to 3, each small lesson from the Learn page (which the README links)
    for u in links:
        repo = "https://colab.research.google.com/github/abhisheksreesaila/omxcore/blob/main/"
        assert u.startswith(repo) and (ROOT / u.removeprefix(repo)).is_file(), u
    first = (SITE / PAGES[0]).read_text()
    lessons = re.findall(r"blob/main/(notebooks/\w+\.ipynb)", first)
    assert lessons == sorted(str(p.relative_to(ROOT)) for p in (ROOT / "notebooks").glob("*.ipynb"))      # all of them, in order
    assert "Windows" in first


def test_the_taxi_numbers_are_the_files():
    pq = pytest.importorskip("pyarrow.parquet")
    file = CACHE / FILES["taxi.parquet"]
    if not file.is_file():
        pytest.skip("the taxi month isn't downloaded (test_notebooks.py says how)")
    meta = pq.ParquetFile(file).metadata
    size = {}
    for g in range(meta.num_row_groups):
        for c in range(meta.num_columns):
            col = meta.row_group(g).column(c)
            size[col.path_in_schema] = size.get(col.path_in_schema, 0) + col.total_compressed_size
    text = (SITE / "learn-columns.html").read_text()
    for name, mb in re.findall(r"<code>(\w+)</code></td><td class=\"r\">([\d.]+) MB", text):
        assert float(mb) == round(size[name] / 1e6, 2 if size[name] < 1e5 else 1), name
    assert f"{meta.num_rows:,}" in text and f"{sum(size.values()) / 1e6:.1f} MB" in text
    money = pq.read_table(file, columns=["total_amount"])["total_amount"].to_pylist()
    text = (SITE / "learn-exact-numbers.html").read_text()
    for order in (money, money[::-1], sorted(money)):
        total = 0.0
        for x in order:
            total += x
        assert f"{total:,}" in text
    assert f"{sum(round(x * 100) for x in money) / 100:,.2f}" in text
