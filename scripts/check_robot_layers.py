"""F-233: the robot subpackage's imports point down docs/design/robot-api.md 3.1's diagram.

Rules (each import of a `.mojo` module under mojo/omxcore/robot/, and every core module's imports of robot/):
  - a module imports only modules of a lower layer (LAYERS below, top of the diagram first) or the core;
  - the core (mojo/omxcore/*.mojo but __init__.mojo) never imports robot/, except robot/json.mojo (the design allows it);
  - `dataset.mojo` never imports a reader; a reader never imports `video/` (readers hand back reference columns).
An import the design forbids but today's code still needs is listed in PENDING with the ticket that removes it; an entry that
is no longer needed fails the check too, so the list only shrinks.

Usage: python3 scripts/check_robot_layers.py [package_root]     (default: mojo/omxcore). Exit 1 with one line per problem.
"""
import os
import re
import sys

# layer of each robot module (path below robot/, without .mojo); a higher number sits higher in the diagram
LAYERS = {
    "__init__": 9,
    "embed": 7, "export": 7, "loader": 7,
    "index": 6,
    "readers/__init__": 5, "readers/reader": 5, "readers/lerobot": 5,   # a reader fills a Dataset: it imports dataset.mojo
    "readers/mcap": 4.5,              # F-250: built-in ROS 2 MCAP reader & shredder (probed by reader.mojo, opened by readers/__init__.mojo)
    "dataset": 4,
    "video/__init__": 4, "video/decode": 4,
    "video/decoder": 3.5,             # F-240: the one decode path, over nvdec or a decoder plugin
    "video/nvdec": 3,
    "video/plan": 2.5,                # the plan every decoder runs (over mp4's sample table)
    "video/colour": 2.4,              # the colour a stream states (F-240, F-253): AV1 sequence headers, H.264 / HEVC parameter sets
    "video/av1": 2.25, "video/h26x": 2.25, "video/bits": 1.5,
    "video/mp4": 2, "video/convert": 2,
    "plugins": 1,
    "json": 0, "trust": 0,
    "errors": -1,                     # below everything: every robot module raises through it
}
# (importer, imported) the design forbids, still needed by today's code: the ticket that removes each
PENDING = {}        # empty since F-233b (the reader -> video/nvdec import went with the Dataset / reader split)
CORE_MAY_IMPORT = {"json"}

# relative `from .x import`, absolute `from omxcore[.robot[.x]] import`, bare `import omxcore.robot[.x]`; group "names" is what follows import
IMPORT = re.compile(r"^\s*from\s+(?P<dots>\.+)(?P<rel>[\w.]*)\s+import\s+(?P<names>.*)"
                    r"|^\s*from\s+omxcore(?P<robot>\.robot(?:\.(?P<abs>[\w.]+))?)?\s+import\s+(?P<anames>.*)"
                    r"|^\s*import\s+omxcore\.robot(?:\.(?P<bare>[\w.]+))?\b")


def _resolve(pkg_root, here_dir, dots, rest):
    """The module (path below pkg_root, no .mojo) a relative import names, or None outside pkg_root."""
    base = here_dir
    for _ in range(len(dots) - 1):
        base = os.path.dirname(base)
    target = os.path.join(base, *rest.split(".")) if rest else base
    rel = os.path.normpath(os.path.relpath(target, pkg_root))
    if rel.startswith(".."):
        return None
    if os.path.isdir(os.path.join(pkg_root, rel)):
        rel = os.path.join(rel, "__init__")
    elif not os.path.isfile(os.path.join(pkg_root, rel + ".mojo")):
        # `from .video.nvdec import X` names a module; `from .mp4 import open_mp4_video` too; `from . import x` a member
        parent = os.path.dirname(rel)
        if os.path.isfile(os.path.join(pkg_root, parent + ".mojo")):
            rel = parent
    return os.path.normpath(rel).replace(os.sep, "/")   # "./__init__" (the package root) -> "__init__"


def imports(pkg_root, path):
    here = os.path.dirname(path)
    out = []
    for n, line in enumerate(open(path).read().split("\n"), 1):
        m = IMPORT.match(line)
        if not m:
            continue
        if m.group("dots"):
            mod = _resolve(pkg_root, here, m.group("dots"), m.group("rel"))
            names = m.group("names")
        elif m.group("anames") is not None and not m.group("robot"):
            mod, names = "__init__", m.group("anames")           # `from omxcore import X`: the package root
        elif m.group("anames") is not None:
            mod, names = _resolve(pkg_root, os.path.join(pkg_root, "robot"), ".", m.group("abs") or ""), ""
        else:
            mod, names = _resolve(pkg_root, os.path.join(pkg_root, "robot"), ".", m.group("bare") or ""), ""
        if mod == "__init__" and re.search(r"\brobot\b", names or ""):
            mod = "robot/__init__"                               # `from . import robot` (or `from omxcore import robot`)
        if mod is not None:
            out.append((n, mod))
    return out


def check(pkg_root):
    pkg_root = os.path.abspath(pkg_root)
    robot = os.path.join(pkg_root, "robot")
    problems = []
    used = set()
    for dirpath, _, files in os.walk(pkg_root):
        for f in sorted(files):
            if not f.endswith(".mojo"):
                continue
            path = os.path.join(dirpath, f)
            me = os.path.relpath(path, pkg_root)[:-5].replace(os.sep, "/")
            in_robot = me.startswith("robot/")
            if in_robot and me[len("robot/"):] not in LAYERS:   # every robot module needs a layer, whatever it imports
                problems.append(f"{os.path.relpath(path)}: robot/{me[len('robot/'):]}.mojo has no layer in scripts/check_robot_layers.py (add it from the design's diagram)")
                continue
            for line, mod in imports(pkg_root, path):
                if mod == "__init__" and me != "__init__":            # robot/ or core: the package root re-exports robot/
                    problems.append(f"{os.path.relpath(path)}:{line}: {me}.mojo imports the package root, which re-exports robot/ (import the module itself)")
                    continue
                if not mod.startswith("robot/") and mod != "robot":
                    continue                                        # the core: anyone may import it
                target = mod[len("robot/"):] if mod != "robot" else "__init__"
                where = f"{os.path.relpath(path)}:{line}"
                if not in_robot:
                    if me != "__init__" and target not in CORE_MAY_IMPORT:
                        problems.append(f"{where}: core module {me}.mojo imports robot/{target}.mojo (the core sits below robot/)")
                    continue
                src = me[len("robot/"):]
                if target not in LAYERS:                              # src is layered: checked above, before its imports
                    problems.append(f"{where}: robot/{target}.mojo has no layer in scripts/check_robot_layers.py (add it from the design's diagram)")
                    continue
                forbidden = (src == "dataset" and target.startswith("readers/")) or \
                            (src.startswith("readers/") and target.startswith("video/"))
                if (src, target) in PENDING and (forbidden or LAYERS[target] >= LAYERS[src]):
                    used.add((src, target))
                    continue
                if forbidden:
                    problems.append(f"{where}: robot/{src}.mojo imports robot/{target}.mojo, which the design forbids")
                elif LAYERS[target] >= LAYERS[src] and not (src.endswith("__init__") and target.startswith(src[:-len("__init__")])):
                    problems.append(f"{where}: robot/{src}.mojo (layer {LAYERS[src]}) imports robot/{target}.mojo (layer {LAYERS[target]}): imports point down")
    for pair, ticket in PENDING.items():
        if pair not in used:
            problems.append(f"PENDING entry robot/{pair[0]}.mojo -> robot/{pair[1]}.mojo is no longer needed ({ticket}): remove it")
    if not os.path.isdir(robot):
        problems.append(f"{robot}: no robot subpackage")
    return problems


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    pkg_root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "mojo", "omxcore")
    problems = check(pkg_root)
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
