"""Import this before `huggingface_hub` in a test that compares file paths with the reference: the engine names a dataset's files by their
real path, the reference by the path it was given. When ~/.cache/huggingface is a link (here since 2026-12-17) one file then has two
names; this gives huggingface_hub the real folder. Not for every test: the recorded examples print the usual path, so the variable
is put back here, and conftest.py's `_real_hub_path` sets it while such a file's tests run (left set, it failed five tests of other files
in the same process)."""
import os

REAL = os.path.realpath(os.environ.get("HF_HUB_CACHE") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
_before = os.environ.get("HF_HUB_CACHE")
os.environ["HF_HUB_CACHE"] = REAL
try:
    import huggingface_hub.constants  # noqa: F401  (reads the variable once, here)
except ImportError:
    pass
finally:
    if _before is None:
        del os.environ["HF_HUB_CACHE"]
    else:
        os.environ["HF_HUB_CACHE"] = _before
