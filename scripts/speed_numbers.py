"""Writes the speed numbers of README.md and the front page from the measured files (F-315: they once came from a program nobody else could run).
speed_numbers.py writes, speed_numbers.py --check fails when a page says something else. Each block sits between <!-- speed:NAME --> and <!-- /speed -->."""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "docs/bench/2026-12-31-reproduce"
WORDS = "no one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty".split()


def blocks() -> dict[str, str]:
    m4, l4 = (json.loads((BENCH / f"{n}-sf10.json").read_text()) for n in ("m4", "l4"))
    sec = lambda d, m: f"{d[f'sum_{m}_ms'] / 1000:.2f} s"
    ratio = lambda d, m: d["sum_duck_ms"] / d[f"sum_{m}_ms"]
    version, duck = m4["omxcore_version"], m4["duckdb_version"]
    assert min(ratio(m4, "gpu"), ratio(l4, "gpu")) > 1.05, "the lede says faster on both"
    assert (version, duck) == (l4["omxcore_version"], l4["duckdb_version"])
    assert 2 <= len([q for q in m4["queries"].values() if q["gpu"] >= q["duck"]]) <= 20, "the front page's sentence about the losses needs rewriting"
    names = {"m4": "Apple M4 laptop", "l4": "NVIDIA L4 on Colab"}
    rows = [(names[k], chip, d, m) for k, d in (("m4", m4), ("l4", l4)) for chip, m in (("tables on the GPU", "gpu"), ("CPU only", "cpu"))]
    table = "\n".join(f"| {n}, {c} | {'**' + sec(d, m) + '**' if ratio(d, m) > 1 else sec(d, m)} | {sec(d, 'duck')} | {ratio(d, m):.1f}× | {d[m + '_wins']} / 22 |" for n, c, d, m in rows)
    lost = [q for q in m4["queries"] if m4["queries"][q]["gpu"] >= m4["queries"][q]["duck"]]
    html_rows = "\n".join(f"<tr><td>{n}<small>{c}, {m_wins} of 22 won</small></td><td>{sec(d, 'duck')}</td><td>{sec(d, m)}</td><td>{ratio(d, m):.1f}×</td></tr>"
                          for n, c, d, m in rows for m_wins in [d[m + "_wins"]])
    return {
        "lede": f"With the tables already on the GPU, it answers the 22 TPC-H queries faster than DuckDB in total, at 60 million rows: **{ratio(l4, 'gpu'):.1f} times** on an NVIDIA L4 "
                f"and **{ratio(m4, 'gpu'):.1f} times** on an Apple M4 laptop. On the laptop it loses {WORDS[len(lost)]} of the 22: [see all the numbers](#how-fast).",
        "table": "| Machine | omxcore | DuckDB | Speedup | Queries won |\n|---|---:|---:|---:|---:|\n" + table,
        "versions": f"omxcore {version} against DuckDB {duck}, measured on {l4['measured']} (L4) and {m4['measured']} (laptop).",
        "site-result": f"<p>On a laptop, DuckDB answers all 22 questions in {sec(m4, 'duck')[:-2]} seconds. omxcore, with the tables on the GPU, takes <strong>{sec(m4, 'gpu')[:-2]} seconds</strong>. "
                       f"Every answer was checked against DuckDB’s.</p><p>It doesn’t win them all. On the laptop it won {WORDS[m4['gpu_wins']] if m4['gpu_wins'] <= 20 else m4['gpu_wins']} and lost {WORDS[len(lost)]}: "
                       f"questions {', '.join(q[1:] for q in lost[:-1])} and {lost[-1][1:]}.</p>",
        "site-table": html_rows,
        "site-versions": f"omxcore {version} and DuckDB {duck}, both with their default number of threads.",
    }


def main() -> int:
    made, check, stale = blocks(), "--check" in sys.argv, []
    for page, names in ((ROOT / "README.md", ["lede", "table", "versions"]), (ROOT / "docs/site/index.html", ["site-result", "site-table", "site-versions"])):
        old = page.read_text()
        assert re.findall(r"<!-- speed:([\w-]+) -->.*?<!-- /speed -->", old, flags=re.S) == names, f"{page.name}: a speed block is missing"
        new = re.sub(r"(<!-- speed:([\w-]+) -->)(\n?).*?(\n?)(<!-- /speed -->)", lambda m: m[1] + m[3] + made[m[2]] + m[4] + m[5], old, flags=re.S)
        if new != old:
            stale.append(page.name)
            if not check:
                page.write_text(new)
    print(("stale: " if check else "wrote: ") + (", ".join(stale) or "nothing"))
    return 1 if check and stale else 0


if __name__ == "__main__":
    sys.exit(main())
