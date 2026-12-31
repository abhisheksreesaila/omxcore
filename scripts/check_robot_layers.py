"""F-233, F-309: the core knows no field. Imports between the core and the robot package point one way: robot/ imports the core.

Rules (every `.mojo` module under mojo/omxcore/):
  - the core (everything outside robot/) never imports robot/; only the package's front page (__init__.mojo) re-exports its names;
  - the modules in LAYERS (robot/, video/, and the plugin registry, json and trust under them) import only lower layers, or core
    modules with no layer;
  - `dataset.mojo` never imports a reader; a reader never imports `video/` (readers hand back reference columns).
An import the design forbids but today's code still needs is listed in PENDING with the ticket that removes it; an entry that
is no longer needed fails the check too, so the list only shrinks.

Usage: python3 scripts/check_robot_layers.py [package_root]     (default: mojo/omxcore). Exit 1 with one line per problem.
"""
import os
import re
import sys

# layer of each module (path below mojo/omxcore/, without .mojo); a higher number sits higher in the diagram
LAYERS = {
    "robot/__init__": 9,
    "robot/embed": 7, "robot/export": 7, "robot/loader": 7,
    "robot/index": 6,
    "robot/readers/__init__": 5, "robot/readers/reader": 5, "robot/readers/lerobot": 5,   # a reader fills a Dataset: it imports dataset.mojo
    "robot/readers/mcap": 4.5,        # F-250: built-in ROS 2 MCAP reader & shredder (probed by reader.mojo, opened by readers/__init__.mojo)
    "robot/dataset": 4,
    "robot/errors": -1,               # the old name of the core's errors.mojo: imports nothing else
    # the core's side
    "video/__init__": 4, "video/decode": 4,      # not for dataset.mojo, which sits beside them
    "video/decoder": 3.5,             # F-240: the one decode path, over nvdec or a decoder plugin
    "video/nvdec": 3,
    "video/plan": 2.5,                # the plan every decoder runs (over mp4's sample table)
    "video/colour": 2.4,              # the colour a stream states (F-240, F-253): AV1 sequence headers, H.264 / HEVC parameter sets
    "video/av1": 2.25, "video/h26x": 2.25, "video/bits": 1.5,
    "video/mp4": 2, "video/convert": 2,
    "plugins": 1,
    "json": 0, "trust": 0,
}
LAYERED_FOLDERS = ("robot/", "video/")      # every module in these needs a layer
# (importer, imported) the design forbids, still needed by today's code: the ticket that removes each
PENDING = {}        # empty since F-233b (the reader -> video/nvdec import went with the Dataset / reader split)

# relative `from .x import`, absolute `from omxcore[.x] import`, bare `import omxcore.x`; group "names" is what follows import
IMPORT = re.compile(r"^\s*from\s+(?P<dots>\.+)(?P<rel>[\w.]*)\s+import\s+(?P<names>.*)"
                    r"|^\s*from\s+omxcore(?:\.(?P<abs>[\w.]+))?\s+import\s+(?P<anames>.*)"
                    r"|^\s*import\s+omxcore(?:\.(?P<bare>[\w.]+)|(?P<root>)\b(?!\.))")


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
        elif m.group("anames") is not None and not m.group("abs"):
            mod, names = "__init__", m.group("anames")           # `from omxcore import X`: the package root
        elif m.group("root") is not None:
            mod, names = "__init__", ""                          # `import omxcore`
        else:
            mod, names = _resolve(pkg_root, pkg_root, ".", m.group("abs") or m.group("bare")), ""
        if mod == "__init__" and re.search(r"\brobot\b", names or ""):
            mod = "robot/__init__"                               # `from . import robot` (or `from omxcore import robot`)
        if mod is not None:
            out.append((n, mod))
    return out


def check(pkg_root):
    pkg_root = os.path.abspath(pkg_root)
    problems = []
    used = set()
    for dirpath, _, files in os.walk(pkg_root):
        for f in sorted(files):
            if not f.endswith(".mojo"):
                continue
            path = os.path.join(dirpath, f)
            me = os.path.relpath(path, pkg_root)[:-5].replace(os.sep, "/")
            if me.startswith(LAYERED_FOLDERS) and me not in LAYERS:      # whatever it imports
                problems.append(f"{os.path.relpath(path)}: {me}.mojo has no layer in scripts/check_robot_layers.py")
                continue
            if me == "__init__":                                          # the front page: re-exports only
                continue
            for line, mod in imports(pkg_root, path):
                where = f"{os.path.relpath(path)}:{line}"
                if mod == "__init__":
                    problems.append(f"{where}: {me}.mojo imports the package root, which re-exports robot/ (import the module itself)")
                    continue
                target = "robot/__init__" if mod == "robot" else mod
                if target.startswith("robot/") and not me.startswith("robot/"):
                    problems.append(f"{where}: core module {me}.mojo imports {target}.mojo (the core sits below robot/)")
                    continue
                if target.startswith(LAYERED_FOLDERS) and target not in LAYERS:
                    problems.append(f"{where}: {target}.mojo has no layer in scripts/check_robot_layers.py")
                    continue
                if me not in LAYERS or target not in LAYERS:
                    continue                                              # a plain core module: robot/ and video/ may import it
                forbidden = (me == "robot/dataset" and target.startswith("robot/readers/")) or \
                            (me.startswith("robot/readers/") and target.startswith("video/"))
                up = LAYERS[target] >= LAYERS[me] and not (me.endswith("__init__") and target.startswith(me[:-len("__init__")]))
                if (me, target) in PENDING and (forbidden or up):
                    used.add((me, target))
                elif forbidden:
                    problems.append(f"{where}: {me}.mojo imports {target}.mojo, which the design forbids")
                elif up:
                    problems.append(f"{where}: {me}.mojo (layer {LAYERS[me]}) imports {target}.mojo (layer {LAYERS[target]}): imports point down")
    for pair, ticket in PENDING.items():
        if pair not in used:
            problems.append(f"PENDING entry {pair[0]}.mojo -> {pair[1]}.mojo is no longer needed ({ticket}): remove it")
    if not os.path.isdir(os.path.join(pkg_root, "robot")):
        problems.append(f"{os.path.join(pkg_root, 'robot')}: no robot subpackage")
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
