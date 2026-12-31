"""F-165: `scripts/build_mojo_pkg.sh` builds `build/omxcore.mojoc` (and compatibility `build/mxframe.mojoc`),
and engine source checks track both `mojo/omxcore/` and `mojo/omxcore/kernels/`."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"

PROGRAM = """from std.sys import argv
from {pkg} import read_csv, CsvOptions, Query, col, sum, CPU
from {pkg}.kernels._fpenv import core_count


def main() raises:
    var csv = read_csv(String(argv()[1]), CsvOptions())
    var t = csv.take_table().share()
    var out = Query(t).agg(sum(col("qty"))).compute(CPU)
    print("sum", out.values(0)[0], "cores>0", core_count() > 0)
"""


@pytest.mark.parametrize("pkg", ["omxcore", "mxframe"])
def test_mojo_program_compiles_and_runs_against_each_package_name(pkg, tmp_path):
    csv = tmp_path / "q.csv"
    csv.write_text("qty\n3\n5\n")
    src = tmp_path / f"prog_{pkg}.mojo"
    src.write_text(PROGRAM.format(pkg=pkg))
    exe = tmp_path / f"prog_{pkg}"
    subprocess.run(["bash", str(ROOT / "scripts/mojo_build.sh"), str(src), str(exe)], check=True, capture_output=True, text=True,
                   env={**os.environ, "OMX_BUNDLE": "1"})
    assert (BUILD / f"{pkg}.mojoc").is_file()
    out = subprocess.run([str(exe), str(csv)], check=True, capture_output=True, text=True).stdout
    assert out.strip() == "sum 8 cores>0 True"


def test_rebuild_checks_see_the_engine_sources():
    """The probes rebuild when an engine source is newer; a moved package directory must fail loudly, not match nothing."""
    sys.path.insert(0, str(Path(__file__).parent))
    from engine_sources import engine_sources
    src = engine_sources()
    assert any(p.parent.name == "omxcore" for p in src) and any(p.parent.name == "kernels" for p in src)
    for f in ["mx_oracle.py", "test_mojo_sql.py", "test_mojo_range.py", "test_mojo_cast_fuzz.py"]:
        text = (Path(__file__).parent / f).read_text()
        assert "engine_sources(" in text and "mojo/mxframe" not in text, f
