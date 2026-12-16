"""The robot surface line-up check (F-242): docs/design/robot-api.md section 2.3 against the code (verbs and Python names both ways).

    pixi run python scripts/check_robot_surface.py [--mx build/mx]      (exit 0: every check holds; 1: each failure printed)

What it checks:
1. every row of the verb table (2.3) exists on every side it names:
   - Python: `robot.X` is in `omxcore.robot.__all__` (and resolves), `robot.plugins.X` / `ds.X` / `index.X` are members of
     the plugins module / `Dataset` / `MomentIndex`, a bare `Name` (`Frames`, `OmxError`) is in `__all__`, and `kw=` in a
     call form is a parameter of that function;
   - C: every `omx_*` name (`_suffix` shorthand continues the last noun: `omx_index_open` / `_save`; `omx_frames_*` any
     function of the noun) is a function or a typedef in include/omxcore_robot.h. Names after `planned:` in a cell are the
     design's gaps: each must be *absent* from the header (when one lands, the table moves it out of `planned:`);
   - `mx robot`: the cell's verb is a verb of `mx robot --help` and its flags are in that verb's usage line (a cell with no
     verb: anywhere in the help);
   - the Mojo row: every name of `from omxcore.robot import ...` is imported or defined by mojo/omxcore/robot/__init__.mojo;
2. the other way: every verb of `mx robot --help` is a row's CLI verb, and every public name in `__all__` (deprecated names
   and the OmxError classes aside) is named by a row;
3. every `omx_*` function the header declares is named in docs/c-api.md.

What it does not check (F-242 review): a header function need not be named by a table row (only by docs/c-api.md), and
flags are checked only where a row's cell names them (a renamed flag no row names passes). Verbs and Python names go both
ways; C functions and flags one way.

`mx robot --help` comes from the binary when `--mx` (default build/mx) exists, else from the ROBOT_USAGE text in
mojo/cli/mx.mojo (the same text: no build needed). tests/test_robot_surface.py runs it.
"""
from __future__ import annotations

import argparse
import inspect
import re
import subprocess
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESIGN = ROOT / "docs/design/robot-api.md"
HEADER = ROOT / "include/omxcore_robot.h"
CAPI_DOC = ROOT / "docs/c-api.md"
MX_SOURCE = ROOT / "mojo/cli/mx.mojo"
MOJO_ROBOT = ROOT / "mojo/omxcore/robot/__init__.mojo"
COLUMNS = ("verb", "python", "c", "cli", "sql")


def table_rows(text: str) -> list[dict]:
    """The rows of section 2.3's table, each a dict of its five cells."""
    m = re.search(r"^### 2\.3 .*?$(.*?)^(?:---|## |### )", text, re.S | re.M)
    if not m:
        raise SystemExit("docs/design/robot-api.md has no section 2.3")
    rows = []
    for line in m.group(1).splitlines():
        if not line.startswith("|") or set(line) <= set("|- "):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if cells[0] == "verb":
            continue
        if len(cells) != len(COLUMNS):
            raise SystemExit(f"section 2.3: a row of {len(cells)} cells, not 5: {line}")
        rows.append(dict(zip(COLUMNS, cells)))
    return rows


def ticked(cell: str) -> list[str]:
    return re.findall(r"`([^`]*)`", cell)


# ---- C --------------------------------------------------------------------------------------------------------------------

def header_names(text: str) -> tuple[set, set]:
    """(functions, typedef names) the header declares, comments left out."""
    code = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
    funcs = set(re.findall(r"\b(omx_\w+)\s*\(", code)) - set(re.findall(r"\(\s*\*\s*(omx_\w+)\s*\)", code))
    types = set(re.findall(r"\b(omx_\w+)\s*;", code)) & set(re.findall(r"typedef[^;]*?\b(omx_\w+)\s*;", code, re.S))
    types |= set(re.findall(r"typedef\s+\w+\s+(omx_\w+)\s*;", code))
    return funcs, types


def c_names(cell: str) -> tuple[list[str], list[str]]:
    """(names that must exist, planned names that must not yet) of a C cell, shorthand expanded."""
    have, planned = [], []
    now, noun = have, None
    for part in re.split(r"(planned:)", cell):
        if part == "planned:":
            now = planned
            continue
        for tok in ticked(part):
            for name in re.findall(r"(?<![\w])(omx_\w+\*?|_\w+\*?)", tok):
                if name.startswith("omx_"):
                    noun = "_".join(name.split("_")[:2])
                    now.append(name)
                elif noun:                                   # `_open_with` after `omx_dataset_open`
                    now.append(noun + name)
    return have, planned


def check_c(rows, funcs, types) -> list[str]:
    errs = []
    for r in rows:
        have, planned = c_names(r["c"])
        for n in have:
            if n.endswith("*"):
                if not any(f.startswith(n[:-1]) for f in funcs):
                    errs.append(f"{r['verb']}: C `{n}` names no function of include/omxcore_robot.h")
            elif n not in funcs and n not in types:
                errs.append(f"{r['verb']}: C `{n}` is not in include/omxcore_robot.h")
        for n in planned:
            if n in funcs:
                errs.append(f"{r['verb']}: C `{n}` is in the header now: move it out of `planned:` in docs/design/robot-api.md 2.3")
    return errs


def check_c_docs(funcs, doc: str) -> list[str]:
    return [f"docs/c-api.md does not name `{f}` (include/omxcore_robot.h declares it)"
            for f in sorted(funcs) if not re.search(r"(?<![\w])" + re.escape(f) + r"(?![\w])", doc)]


# ---- mx robot -------------------------------------------------------------------------------------------------------------

def mx_help(mx: Path | None) -> tuple[str, str]:
    """(`mx robot --help` text, where it came from)."""
    if mx is not None and mx.exists():
        p = subprocess.run([str(mx), "robot", "--help"], capture_output=True, text=True, timeout=60)
        if p.returncode == 0 and p.stdout.strip():
            return p.stdout, str(mx)
    src = MX_SOURCE.read_text()
    m = re.search(r"comptime ROBOT_USAGE = \((.*?)\)\n", src, re.S)
    if not m:
        raise SystemExit("mojo/cli/mx.mojo has no ROBOT_USAGE")
    parts = re.findall(r'"((?:[^"\\]|\\.)*)"', m.group(1))
    return "".join(parts).encode().decode("unicode_escape"), "mojo/cli/mx.mojo ROBOT_USAGE"


def mx_verbs(help_text: str) -> dict:
    """{verb: its usage line}."""
    out = {}
    for line in help_text.splitlines():
        m = re.match(r"\s*(?:usage:\s*)?mx robot ([a-z]+)\b", line)
        if m:
            out.setdefault(m.group(1), line)
    return out


def check_cli(rows, help_text: str) -> list[str]:
    errs, verbs, named = [], mx_verbs(help_text), set()
    for r in rows:
        for tok in ticked(r["cli"]):
            if tok.startswith("{"):                          # the error object: not a verb or a flag
                continue
            first = tok.split()[0] if tok.split() else ""
            scope = help_text
            if re.fullmatch(r"[a-z]+", first):
                if first not in verbs:
                    errs.append(f"{r['verb']}: `mx robot {first}` is not a verb of `mx robot --help`")
                    continue
                named.add(first)
                scope = verbs[first]
            if "<dataset>" in tok and "<dataset>" not in help_text:
                errs.append(f"{r['verb']}: `mx robot --help` takes no <dataset> argument")
            for flag in re.findall(r"(?<![\w-])(--[a-z][a-z-]*|-k)\b", tok):
                if not re.search(r"(?<![\w-])" + re.escape(flag) + r"(?![\w-])", scope):
                    errs.append(f"{r['verb']}: `{flag}` is not in " + (f"`mx robot {first}`'s usage" if scope is not help_text
                                                                         else "`mx robot --help`"))
    for v in sorted(set(verbs) - named):
        errs.append(f"`mx robot {v}` (in --help) is no row's CLI verb in docs/design/robot-api.md 2.3")
    return errs


# ---- Python ---------------------------------------------------------------------------------------------------------------

def python_refs(cell: str) -> list[tuple[str, str, list[str]]]:
    """(owner, name, keyword parameters) of a Python cell: owner robot / robot.plugins / ds / index / bare; `a / b` shorthand
    continues the last owner."""
    out = []
    for tok in ticked(cell):
        owner = None
        for part in re.split(r"\s*/\s*", tok):
            kws = re.findall(r"(\w+)=", part)
            m = re.match(r"\s*((?:robot\.plugins|robot|ds|index))\.(\w+)", part)
            if m:
                owner = m.group(1)
                out.append((owner, m.group(2), kws))
                continue
            m = re.match(r"\s*([A-Za-z_]\w*)\s*(?:\(|$|\s)", part)
            if m and owner is not None and m.group(1)[0].islower():
                out.append((owner, m.group(1), kws))           # `index.save` / `_open`-like shorthand: `get` after robot.plugins.list
            elif m and m.group(1)[0].isupper():
                out.append(("robot", m.group(1), kws))
            elif kws and out:                                  # `ds.export(out, episodes= / ranges=)`: ranges= of the same call
                o, n, k = out[-1]
                out[-1] = (o, n, k + kws)
    return out


def check_python(rows, robot) -> tuple[list[str], set]:
    errs, used = [], set()
    owners = {"robot": robot, "ds": robot.Dataset, "index": robot.MomentIndex}
    for r in rows:
        if r["verb"] == "Mojo":
            continue
        for owner, name, kws in python_refs(r["python"]):
            if owner == "robot.plugins":
                used.add("plugins")
                target = robot.plugins
            else:
                target = owners[owner]
                if owner == "ds":
                    used.add("Dataset")
                elif owner == "index":
                    used.add("MomentIndex")
            if owner == "robot":
                if name not in robot.__all__:
                    errs.append(f"{r['verb']}: Python `robot.{name}` is not in omxcore.robot.__all__")
                    continue
                used.add(name)
            if not hasattr(target, name):
                errs.append(f"{r['verb']}: Python `{owner}.{name}` does not exist")
                continue
            obj = getattr(target, name)
            if kws and callable(obj):
                params = inspect.signature(obj).parameters
                for k in kws:
                    if k not in params:
                        errs.append(f"{r['verb']}: Python `{owner}.{name}` has no parameter `{k}`")
    return errs, used


def check_python_coverage(robot, used: set) -> list[str]:
    errs = []
    for name in robot.__all__:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            obj = getattr(robot, name)
        if (inspect.getdoc(obj) or "").startswith("Deprecated") or name in robot._DEPRECATED_ATTRS:
            continue
        if inspect.isclass(obj) and issubclass(obj, robot.OmxError):
            continue
        if name not in used:
            errs.append(f"omxcore.robot.{name} (in __all__) is named by no row of docs/design/robot-api.md 2.3")
    return errs


def check_mojo(rows) -> list[str]:
    errs = []
    src = MOJO_ROBOT.read_text()
    for r in rows:
        if r["verb"] != "Mojo":
            continue
        for tok in ticked(r["python"]):
            m = re.match(r"from omxcore\.robot import (.*)", tok)
            if not m:
                continue
            for name in re.findall(r"\w+", m.group(1)):
                if not re.search(r"(?:import [^\n]*\b|(?:fn|def|struct) )" + name + r"\b", src):
                    errs.append(f"Mojo: `{name}` is not imported or defined by mojo/omxcore/robot/__init__.mojo")
    return errs


def run(mx: Path | None = None) -> tuple[list[str], dict]:
    """Every failure (empty: the line-up holds) and a few counts for the report."""
    import omxcore.robot as robot
    rows = table_rows(DESIGN.read_text())
    core_header = ROOT / "include/omxcore.h"
    header_text = (core_header.read_text() + "\n" if core_header.exists() else "") + HEADER.read_text()
    funcs, types = header_names(header_text)
    help_text, source = mx_help(mx)
    errs = check_c(rows, funcs, types)
    errs += check_c_docs(funcs, CAPI_DOC.read_text())
    errs += check_cli(rows, help_text)
    py_errs, used = check_python(rows, robot)
    errs += py_errs + check_python_coverage(robot, used) + check_mojo(rows)
    planned = sorted({n for r in rows for n in c_names(r["c"])[1]})
    return errs, {"rows": len(rows), "header functions": len(funcs), "mx verbs": len(mx_verbs(help_text)),
                  "python names": len(robot.__all__), "planned C": planned, "help from": source}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mx", type=Path, default=ROOT / "build" / "mx", help="the mx binary (default build/mx; else the source's text)")
    a = ap.parse_args(argv)
    errs, facts = run(a.mx)
    for e in errs:
        print("FAIL", e)
    print(f"robot surface: {facts['rows']} rows, {facts['header functions']} header functions, {facts['mx verbs']} mx verbs, "
          f"{facts['python names']} Python names (help from {facts['help from']}); planned C: {', '.join(facts['planned C']) or 'none'}")
    print("OK" if not errs else f"{len(errs)} failure(s)")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
