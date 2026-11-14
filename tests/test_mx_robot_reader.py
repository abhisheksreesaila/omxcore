"""F-241: `mx robot ... --reader NAME` (describe, sql, decode, export): "auto" (the default), "lerobot", or a native reader
plugin; mx links no Python, so a Python reader's name (plugins/aloha_hdf5) is OMX_E_PLUGIN there, naming the readers it has.
"""
import json
import subprocess

import pytest

from mx_oracle import mx_binary
from test_mx_robot import SO100, error, run, snapshot


@pytest.fixture(scope="session")
def mx():
    return mx_binary()


def test_reader_lerobot_and_auto_equal_the_default(mx):
    root = snapshot(SO100)
    plain, _, _ = run(mx, ["robot", "describe", root, "--json"])
    for reader in ("lerobot", "auto"):
        got, _, _ = run(mx, ["robot", "describe", root, "--reader", reader, "--json"])
        assert got == plain and got["reader"] == "lerobot"
    q = "SELECT count(*) AS n FROM frames"
    a, _, _ = run(mx, ["robot", "sql", root, q, "--json"])
    b, _, _ = run(mx, ["robot", "sql", root, q, "--reader", "lerobot", "--json"])
    drop = {"ms", "notes"}                                  # timings
    assert {k: v for k, v in a.items() if k not in drop} == {k: v for k, v in b.items() if k not in drop}


def test_an_unknown_or_python_reader_is_a_plugin_error(mx, tmp_path):
    root = snapshot(SO100)
    e = error(mx, ["robot", "describe", root, "--reader", "aloha_hdf5"], "OMX_E_PLUGIN")
    assert "no reader plugin `aloha_hdf5`" in e["message"] and "lerobot" in e["message"]
    e = error(mx, ["robot", "sql", root, "SELECT 1 AS x FROM tasks", "--reader", "nope"], "OMX_E_PLUGIN")
    assert "no reader plugin `nope`" in e["message"]


def test_reader_needs_a_value(mx):
    p = subprocess.run([str(mx), "robot", "describe", "x", "--reader"], capture_output=True, text=True)
    assert p.returncode == 2 and "--reader needs a value" in p.stderr
