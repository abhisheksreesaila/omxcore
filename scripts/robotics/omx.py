"""Make `import omxcore` resolve to this checkout from a robotics script (the same shim tests/conftest.py builds)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import scratch  # noqa: E402

_shim = scratch.shim_dir(ROOT, "omxcore-shim")
if not (_shim / "omxcore").exists():
    (_shim / "omxcore").symlink_to(ROOT)
sys.path.insert(0, str(_shim))
