"""Shared pytest setup: make `import omxcore` resolve to `python/omxcore` in this checkout (works in git worktrees)."""
import atexit
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "python"))
sys.path.insert(0, str(_ROOT / "scripts"))
sys.path.insert(0, str(_ROOT / "tests" / "reference"))   # F-243: the robot reference (the oracle) is `robot_ref`, not in the package
import scratch  # noqa: E402

scratch.use_for_tempfile()   # F-194: tempfile, pytest's tmp_path and child processes use ~/.cache, never the shared /tmp

TPCH_DATA = Path(os.environ.get("MXFRAME_TPCH_DATA", "/home/abhisheksreesaila/Projects/mxframe/data"))


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: needs TPC-H Parquet data on disk / runs long")


_litter_before = scratch.litter()


def pytest_sessionfinish(session, exitstatus):
    """A run that leaves a new /tmp/mxframe-* or /tmp/omxcore-* entry fails (the controller only, not xdist workers)."""
    if hasattr(session.config, "workerinput"):
        return
    new = scratch.litter() - _litter_before
    mine = scratch.owned(new, _ROOT)
    if new - mine:
        print(f"\nF-194 warning: new entries in /tmp that belong to another process (not this run's pid or checkout): {sorted(new - mine)}")
    if mine and os.environ.get("MXFRAME_LITTER_CHECK") != "0":
        print(f"\nF-194: this run left entries in /tmp: {sorted(mine)} (switch the check off with MXFRAME_LITTER_CHECK=0)")
        session.exitstatus = 1


import pytest  # noqa: E402


def oracle_connection(*args, **kw):
    """A DuckDB connection for a test oracle, on ONE thread. DuckDB 1.5.1 with threads > 1 can stall for good inside a streaming
    `execute(...).fetchall()` on a loaded machine: the main thread spins in StreamQueryResult::WaitForTask while every worker sleeps
    (F-198, seen in test_mojo_window.py). Drop the pin here, in one place, when DuckDB fixes it."""
    import duckdb
    return duckdb.connect(*args, config={**kw.pop("config", {}), "threads": 1}, **kw)


@pytest.fixture(autouse=True, scope="module")
def _real_hub_path(request):
    """A file that imports tests/real_hub_path.py runs with HF_HUB_CACHE at the cache's real folder; the next file does not."""
    helper = getattr(request.module, "real_hub_path", None)
    if helper is None:
        yield
        return
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("HF_HUB_CACHE", helper.REAL)
        yield


def _mx_env():
    return {k: v for k, v in os.environ.items() if k.startswith("MXFRAME_")}


@pytest.fixture(autouse=True)
def _no_env_leaks():
    """A test that leaves an MXFRAME_* variable changed fails here, and the variable is put back."""
    before = _mx_env()
    yield
    after = _mx_env()
    if after != before:
        for k in after.keys() - before.keys():
            del os.environ[k]
        os.environ.update(before)
        changed = sorted(k for k in before.keys() | after.keys() if before.get(k) != after.get(k))
        pytest.fail(f"the test left environment variables changed: {changed} "
                    f"(was {[before.get(k) for k in changed]}, now {[after.get(k) for k in changed]})")
