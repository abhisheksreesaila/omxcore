"""F-233, F-309, F-311: the core knows no field. Robotics is its own package on top; imports point one way.

Rules (every `.mojo` module under mojo/omxcore/ and mojo/omxcore_robot/; a robot module is written robot/<module> below):
  - the core never imports omxcore_robot (nor omxcore.robot, its name in the one-release bundle);
  - robotics uses the core's public names: no module and no name that starts with an underscore, and never the package root;
  - robotics writes `from omxcore.x import ...`, never `import omxcore.x`: the bundle (scripts/build_mojo_pkg.sh) rewrites only the first;
  - the modules in LAYERS (robot/, video/, and the plugin registry, json and trust under them) import only lower layers, or core
    modules with no layer;
  - `dataset.mojo` never imports a reader; a reader never imports `video/` (readers hand back reference columns).
An import the design forbids but today's code still needs is listed in PENDING with the ticket that removes it; an entry that
is no longer needed fails the check too, so the list only shrinks.

Usage: python3 scripts/check_robot_layers.py [folder holding both packages]     (default: mojo). Exit 1 with one line per problem.
"""
import os
import re
import sys

# layer of each module (path below its package, without .mojo; robotics under robot/); a higher number sits higher in the diagram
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

PACKAGES = {"omxcore": "", "omxcore_robot": "robot/"}      # package folder -> the prefix of its module ids

# `from <where> import <names>` (names may run over lines in parentheses), or bare `import <where>`
FROM = re.compile(r"^[ \t]*from[ \t]+(?P<where>[\w.]+)(?:[ \t]|\\\n)+import(?:[ \t]|\\\n)*(?P<names>\([^)]*\)|(?:[^\n\\]|\\\n)*)", re.M)
BARE = re.compile(r"^[ \t]*import[ \t]+(?P<where>omxcore\w*(?:\.\w+)*)", re.M)


def _module(root, dotted):
    """The module id a dotted path below `root` names ("omxcore.video.mp4" -> "video/mp4"), or None when it is no module of ours."""
    parts = dotted.split(".")
    if parts[0] not in PACKAGES:
        return None
    if parts[:2] == ["omxcore", "robot"]:                        # the bundle's name of the robot package
        parts = ["omxcore_robot"] + parts[2:]
    prefix, rest = PACKAGES[parts[0]], parts[1:]
    here = os.path.join(root, parts[0], *rest)
    if not rest or os.path.isdir(here):
        rest = rest + ["__init__"]
    return prefix + "/".join(rest)


def imports(root, package, path):
    """(line, module id, names, dotted path, bare `import x`?) of every import of one of our packages in a file."""
    text = re.sub(r"#[^\n]*", "", open(path).read())             # a comment may hold a `)`
    folder = os.path.relpath(os.path.dirname(path), os.path.join(root, package))
    here = [package] + ([] if folder == "." else folder.split(os.sep))
    out = []
    for m in list(FROM.finditer(text)) + list(BARE.finditer(text)):
        where, names = m.group("where"), m.groupdict().get("names") or ""
        line = text.count("\n", 0, m.start() + len(m.group(0)) - len(m.group(0).lstrip())) + 1
        names = [n.split(" as ")[0].strip() for n in names.replace("\\", " ").replace("\n", " ").strip("() ").split(",")]
        dots = len(where) - len(where.lstrip("."))
        if dots:
            if dots > len(here):
                continue
            where = ".".join(here[:len(here) - dots + 1] + [p for p in where[dots:].split(".") if p])
        if where == "omxcore" and "robot" in names:
            where = "omxcore.robot"                              # `from . import robot`, `from omxcore import robot`
        mod = _module(root, where)
        if mod is not None:
            out.append((line, mod, names, where, "names" not in m.groupdict()))
    return sorted(out, key=lambda x: x[0])


def _problem(me, mod, names, where, bare):
    """Why module `me` may not make this import, or None. The layer rules of PENDING are the last two."""
    robot = me.startswith("robot/")
    if mod.startswith("robot/") and not robot:
        return f"core module {me}.mojo imports {mod}.mojo (the core sits below robotics)", False
    if mod == "__init__":
        return f"{me}.mojo imports the package root (import the module itself)", False
    if robot and not mod.startswith("robot/"):
        private = [p for p in where.split(".") + names if p.startswith("_")]
        if private:
            return f"{me}.mojo imports the core's private {private[0]} (give it a public name in the core)", False
        if bare:
            return f"{me}.mojo writes `import {where}`: write `from {where} import ...` (the bundle rewrites only that form)", False
    if mod.startswith(LAYERED_FOLDERS) and mod not in LAYERS:
        return f"{mod}.mojo has no layer in scripts/check_robot_layers.py", False
    if me not in LAYERS or mod not in LAYERS:
        return None                                              # a plain core module: robot/ and video/ may import it
    if (me == "robot/dataset" and mod.startswith("robot/readers/")) or (me.startswith("robot/readers/") and mod.startswith("video/")):
        return f"{me}.mojo imports {mod}.mojo, which the design forbids", True
    if LAYERS[mod] >= LAYERS[me] and not (me.endswith("__init__") and mod.startswith(me[:-len("__init__")])):
        return f"{me}.mojo (layer {LAYERS[me]}) imports {mod}.mojo (layer {LAYERS[mod]}): imports point down", True
    return None


def check(root):
    root = os.path.abspath(root)
    problems, used = [], set()
    for package, prefix in PACKAGES.items():
        base = os.path.join(root, package)
        found = [os.path.join(d, f) for d, _, files in os.walk(base) for f in sorted(files) if f.endswith(".mojo")]
        if not found:
            problems.append(f"{base}: no package")
        for path in found:
            me = prefix + os.path.relpath(path, base)[:-5].replace(os.sep, "/")
            if package == "omxcore" and (me + "/").startswith("robot/"):
                problems.append(f"{os.path.relpath(path)}: robot code belongs in mojo/omxcore_robot")
                continue
            if me.startswith(LAYERED_FOLDERS) and me not in LAYERS:      # whatever it imports
                problems.append(f"{os.path.relpath(path)}: {me}.mojo has no layer in scripts/check_robot_layers.py")
                continue
            for line, mod, names, where, bare in imports(root, package, path):
                p = _problem(me, mod, names, where, bare)
                if p is None:
                    continue
                if p[1] and (me, mod) in PENDING:
                    used.add((me, mod))
                else:
                    problems.append(f"{os.path.relpath(path)}:{line}: {p[0]}")
    for pair, ticket in PENDING.items():
        if pair not in used:
            problems.append(f"PENDING entry {pair[0]}.mojo -> {pair[1]}.mojo is no longer needed ({ticket}): remove it")
    return problems


def main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    problems = check(sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "mojo"))
    for p in problems:
        print(p)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
