"""The engine sources a test binary is built from, for the rebuild-when-newer checks. One place, so a renamed or moved
package directory can't leave a check comparing against nothing (F-165 review)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def engine_sources(*extra):
    """Every Mojo source of the core (with kernels/) and of robotics, plus `extra` paths; raises if a directory matched nothing."""
    pkg = sorted((ROOT / "mojo/omxcore").rglob("*.mojo"))
    robot = sorted((ROOT / "mojo/omxcore_robot").rglob("*.mojo"))
    if not robot or not pkg or not any(p.parent.name == "kernels" for p in pkg):
        raise RuntimeError("engine_sources: mojo/omxcore, mojo/omxcore/kernels or mojo/omxcore_robot has no .mojo files; was the package moved?")
    return pkg + robot + [Path(p) for p in extra]
