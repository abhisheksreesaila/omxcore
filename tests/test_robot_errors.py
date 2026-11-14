"""F-234: one error model (docs/design/robot-api.md 1.4): C status codes, `omxcore.robot.errors`, the CLI's error shape.

- the hierarchy: one class per status, each also its builtin; `.status`, `.code`, `.message`, `.hint`; the old names;
- every status reachable from C raised by a real failing call through the ctypes layer (a subprocess, so the budget
  variable and a hidden GPU stay out of other tests), with nothing printed on stderr;
- the C binding maps errors by their code prefix only (no classification by message words is left in the capi file);
- `python -m omxcore.robot`: `{"error": {code, message, hint}}` with --json (stderr empty), one line otherwise, exit 1 / 2.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from capi_common import ROOT, build_lib, so100_root

CAPI = ROOT / "mojo" / "capi" / "omxcore_robot.mojo"


def _shim_path() -> str:
    """The folder that holds this checkout as `omxcore` (run_tests.sh's shim), for a subprocess to import it."""
    import omxcore
    return str(Path(omxcore.__file__).parent.parent)


def _run(code: str, env=None, args=(), timeout=300):
    e = dict(os.environ, **(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([_shim_path(), e.get("PYTHONPATH", "")])
    return subprocess.run([sys.executable, *(["-c", code] if code else []), *args], cwd=ROOT, env=e, capture_output=True,
                          text=True, timeout=timeout)


# ---- the hierarchy -------------------------------------------------------------------------------------------------

def test_one_class_per_status_each_also_its_builtin():
    from omxcore.robot import errors as E
    want = {-1: ("ArgError", ValueError), -2: ("ClosedError", ValueError), -3: ("StateError", RuntimeError),
            -4: ("NoGPUError", RuntimeError), -5: ("FileError", FileNotFoundError), -6: ("FormatError", ValueError),
            -7: ("UnsupportedError", NotImplementedError), -8: ("InternalError", RuntimeError),
            -9: ("BudgetError", MemoryError), -10: ("EmbedderMismatch", ValueError), -11: ("PluginError", LookupError)}
    for status, (name, builtin) in want.items():
        e = E.from_status(status, "the message", "the hint")
        assert type(e).__name__ == name and isinstance(e, E.OmxError) and isinstance(e, builtin), (status, type(e))
        assert e.status == status and e.code == E.STATUS[status] and e.message == "the message" and e.hint == "the hint"
        assert str(e) == f"{E.STATUS[status]}: the message\nhint: the hint"
        assert e.to_json() == {"error": {"code": E.STATUS[status], "message": "the message", "hint": "the hint"}}
    assert str(E.ArgError("no hint")) == "OMX_E_ARG: no hint"
    assert issubclass(E.NoIndexError, E.StateError) and E.NoIndexError("x").status == -3
    b = E.from_status(-9, "too big", needed=100, available=40, max_frames=2)
    assert (b.needed, b.available, b.max_frames) == (100, 40, 2)
    assert E.from_status(-42, "odd").status == -42 and isinstance(E.from_status(-42, "odd"), E.InternalError)
    # the plugin errors keep the builtin each was before F-234
    assert isinstance(E.PluginNotFoundError("x"), ModuleNotFoundError) and isinstance(E.PluginContractError("x"), TypeError)


def test_old_names_still_work():
    from omxcore.robot import errors as E, native
    assert native.EngineError is E.OmxError is E.EngineError and native.NoGPUError is E.NoGPUError
    assert native.ClosedError is E.ClosedError and native.STATUS is E.STATUS
    old = native.EngineError(-6, "bad file")                      # the pre-F-234 constructor
    assert old.status == -6 and str(old) == "OMX_E_FORMAT: bad file"
    import omxcore.robot as R
    assert R.OmxError is E.OmxError and R.BudgetError is E.BudgetError


def test_errors_module_is_light():
    """robot/errors.py imports nothing (an exception handler must not pull in torch or the C library)."""
    src = (ROOT / "robot" / "errors.py").read_text()
    assert re.findall(r"^(?:import|from)\s+(\S+)", src, flags=re.M) == ["__future__"]
    r = _run("import sys; import omxcore.robot.errors; print('torch' in sys.modules)")
    assert r.returncode == 0 and r.stdout.strip() == "False", r.stdout + r.stderr


def test_as_omx_maps_foreign_exceptions():
    from omxcore.robot.errors import as_omx, ArgError
    assert as_omx(FileNotFoundError("gone")).code == "OMX_E_IO"
    assert as_omx(NotImplementedError("later")).code == "OMX_E_UNSUPPORTED"
    assert as_omx(KeyError("no episode 3")).message == "no episode 3" and as_omx(KeyError("k")).code == "OMX_E_ARG"
    assert as_omx(ZeroDivisionError("x")).code == "OMX_E_FAILED" and "ZeroDivisionError" in as_omx(ZeroDivisionError("x")).message
    e = ArgError("same")
    assert as_omx(e) is e


# ---- every status from a real call, nothing on stderr ----------------------------------------------------------------

CALLS = r'''
import json, os, sys
import numpy as np
from omxcore.robot import native, errors, plugins
out = []
def case(name, f):
    try:
        f()
        out.append({"case": name, "ok": True})
    except errors.OmxError as e:
        rec = {"case": name, "cls": type(e).__name__, "status": e.status, "code": e.code, "message": e.message, "hint": e.hint,
               "bases": [b.__name__ for b in type(e).__mro__]}
        if isinstance(e, errors.BudgetError):
            rec.update(needed=e.needed, available=e.available, max_frames=e.max_frames)
        out.append(rec)
tmp, so = sys.argv[1], sys.argv[2]
def built():
    i = native.VectorIndex(4); i.add_rows(np.eye(4, dtype=np.float32)); i.build(gpu=False); return i
case("arg", lambda: built().search([1, 0, 0, 0], k=0))
case("handle_c", lambda: native._check(native.lib().omx_vec_build(None, 0)))
def closed():
    i = native.VectorIndex(4); i.close(); len(i)
case("handle_closed", closed)
def state():
    i = native.VectorIndex(4); i.add_rows(np.eye(4, dtype=np.float32)); i.search([1, 0, 0, 0])
case("state", state)
case("io", lambda: native.Video(os.path.join(tmp, "missing.mp4")))
open(os.path.join(tmp, "garbage.mp4"), "wb").write(b"\0" * 64)
case("format", lambda: native.Video(os.path.join(tmp, "garbage.mp4")))
os.makedirs(os.path.join(tmp, "v21", "meta"))
open(os.path.join(tmp, "v21", "meta", "info.json"), "w").write(json.dumps({"codebase_version": "v2.1", "fps": 30}))
case("unsupported", lambda: native.Dataset(os.path.join(tmp, "v21")))
def mismatch():
    native.VectorIndex(4).set_embedder("example/m@1", 8, False)
case("mismatch", mismatch)
case("plugin", lambda: plugins.load_embedder("no-such-plugin-f234"))
case("gpu_search", lambda: built().search([1, 0, 0, 0], device="gpu"))
if so != "-":
    ds = native.Dataset(so)
    case("failed", lambda: ds.sql("SELECT CAST(task AS INTEGER) AS x FROM tasks"))
    case("sql_arg", lambda: ds.sql("SELECT nosuch FROM tasks"))
    case("no_camera", lambda: ds.frames_at([(0, 0.0)], camera="nope"))
    if native.nvdec_available():
        os.environ["MXFRAME_GPU_MEM_BUDGET"] = "1000000"          # a 1 MB device: 3 frames of 640x480 do not fit
        case("budget", lambda: ds.frames_at([(0, 0.0), (1, 0.0), (2, 0.0)]))
        mp4 = sorted(__import__("glob").glob(os.path.join(so, "videos", "*", "chunk-000", "file-000.mp4")))[0]
        v = native.Video(mp4)
        case("budget_video", lambda: v.frames_device(np.zeros(16)))
        del os.environ["MXFRAME_GPU_MEM_BUDGET"]
    case("nvdec", lambda: native.Video(sorted(__import__("glob").glob(os.path.join(so, "videos", "*", "chunk-000", "file-000.mp4")))[0]))
print(json.dumps(out))
'''


def _cases(tmp_path, env=None):
    build_lib()
    so = so100_root()
    r = _run(CALLS, env=env, args=[str(tmp_path), str(so) if so else "-"])
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    # the header: "Nothing is printed" -- every failing call above, C and Python, writes nothing to stderr
    assert r.stderr == "", r.stderr[-3000:]
    return {c["case"]: c for c in json.loads(r.stdout.strip().splitlines()[-1])}, so


def test_every_status_from_a_real_call(tmp_path):
    got, so = _cases(tmp_path)

    def is_(case, cls, status, builtin, word, hint=None):
        c = got[case]
        assert c.get("cls") == cls and c["status"] == status, c
        assert builtin in c["bases"], c
        assert word in c["message"], c
        assert not c["message"].startswith("OMX_E_"), c       # the code is the status, not part of the message
        if hint is not None:
            assert hint in c["hint"], c

    is_("arg", "ArgError", -1, "ValueError", "k is 1 .. 512", hint="")
    is_("handle_c", "ClosedError", -2, "ValueError", "NULL handle")
    is_("handle_closed", "ClosedError", -2, "ValueError", "this VectorIndex is closed")
    is_("state", "StateError", -3, "RuntimeError", "build")
    is_("io", "FileError", -5, "FileNotFoundError", "cannot be opened")
    is_("format", "FormatError", -6, "ValueError", "not an MP4 file")
    is_("unsupported", "UnsupportedError", -7, "NotImplementedError", "is not v3", hint="convert_dataset_v21_to_v30")
    is_("mismatch", "EmbedderMismatch", -10, "ValueError", "8-wide vectors, the index holds 4", hint="omx_vec_create(8")
    is_("plugin", "PluginNotFoundError", -11, "ModuleNotFoundError", "no embedder plugin `no-such-plugin-f234`")
    if got["gpu_search"]["status"] == -3:                     # a GPU here: the index was built for the CPU
        is_("gpu_search", "StateError", -3, "RuntimeError", "not on the GPU", hint="OMX_DEVICE_CPU")
    else:
        is_("gpu_search", "NoGPUError", -4, "RuntimeError", "no GPU", hint="OMX_DEVICE_CPU")
    if so is None:
        pytest.skip("LeRobot SO-100 is not in the Hugging Face cache: FAILED and BUDGET need its files")
    is_("failed", "InternalError", -8, "RuntimeError", "could not be converted")
    is_("sql_arg", "ArgError", -1, "ValueError", "SQL error at line 1, column 8")
    is_("no_camera", "ArgError", -1, "ValueError", "has no camera `nope`")
    if "budget" not in got:
        pytest.skip("no NVDEC: the budget refusals need a decoder")
    for case, n in (("budget", 3), ("budget_video", 16)):
        is_(case, "BudgetError", -9, "MemoryError", "ask for fewer frames a call")
        c = got[case]
        assert c["needed"] > c["available"] >= 0 and 0 <= c["max_frames"] < n, c
        assert ("ask for at most" if c["max_frames"] > 0 else "not even one frame") in c["hint"], c


def test_no_gpu_from_a_real_call(tmp_path):
    """With the GPU hidden, asking for it is OMX_E_NO_GPU, with the hint to use the CPU (and NVDEC's hint)."""
    got, so = _cases(tmp_path, env={"CUDA_VISIBLE_DEVICES": ""})
    c = got["gpu_search"]
    assert c["cls"] == "NoGPUError" and c["status"] == -4 and "RuntimeError" in c["bases"], c
    assert "no GPU" in c["message"] and "OMX_DEVICE_CPU" in c["hint"], c
    if so is not None:
        c = got["nvdec"]
        assert c["cls"] == "NoGPUError" and "NVDEC" in c["message"] and "omx_nvdec_available" in c["hint"], c


# ---- the C binding maps by the code prefix only ----------------------------------------------------------------------

def test_capi_maps_errors_by_prefix_only():
    """F-234: no status is chosen from a message's words in the C binding (robot/errors.mojo's `fail` writes the code in
    front; `failure` reads it). Error text may be built there, never tested."""
    src = CAPI.read_text()
    code = re.sub(r'"""(.|\n)*?"""', "", src)                                  # docstrings, then comments
    code = "\n".join(re.sub(r"#.*$", "", ln) for ln in code.splitlines())
    bad = [m.group(0) for m in re.finditer(r'"[^"\n]*"\s+in\s+\w+|\bNO_NVDEC_MESSAGE\s+in\b|\.startswith\(|\.find\(|\.endswith\(', code)]
    assert bad == [], bad
    assert "_fail(e, " in src and "from omxcore.robot.errors import" in src


# ---- the CLI ---------------------------------------------------------------------------------------------------------

def _cli(*args):
    return _run("", args=["-m", "omxcore.robot", *args], timeout=120)


def test_cli_json_error_shape(tmp_path):
    (tmp_path / "v21" / "meta").mkdir(parents=True)
    (tmp_path / "v21" / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.1", "fps": 30}))
    r = _cli("describe", str(tmp_path / "v21"), "--json")
    assert r.returncode == 1 and r.stderr == "", (r.returncode, r.stderr)
    err = json.loads(r.stdout)["error"]
    assert set(err) == {"code", "message", "hint"} and err["code"] == "OMX_E_UNSUPPORTED", err
    assert "is not v3" in err["message"] and "convert_dataset_v21_to_v30" in err["hint"], err
    r = _cli("describe", str(tmp_path), "--json")                     # a folder without meta/info.json
    assert r.returncode == 1 and r.stderr == "" and json.loads(r.stdout)["error"]["code"] == "OMX_E_IO", r.stdout


def test_cli_one_line_without_json(tmp_path):
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v2.0"}))
    r = _cli("describe", str(tmp_path))
    assert r.returncode == 1 and r.stdout == "", (r.returncode, r.stdout)
    assert "Traceback" not in r.stderr and len(r.stderr.strip().splitlines()) == 1, r.stderr
    assert r.stderr.startswith("python -m omxcore.robot: error: ") and "is not v3 (hint: convert it" in r.stderr, r.stderr


def test_cli_usage_errors_exit_2():
    r = _cli("describe", "--json")                                     # the dataset is missing
    assert r.returncode == 2 and r.stderr == "", (r.returncode, r.stderr)
    err = json.loads(r.stdout)["error"]
    assert err["code"] == "OMX_E_ARG" and "dataset" in err["message"] and "--help" in err["hint"], err
    r = _cli("describe")
    assert r.returncode == 2 and "usage:" in r.stderr and r.stdout == "", r
