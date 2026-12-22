"""F-230: the robot C interface (include/omxcore_robot.h, build/libomxcore_robot.so) the way a third party uses it.

- the header and the library agree: every declared function is exported, nothing else named omx_ is;
- no Python in the library (an embedder links it from C, C++, Rust ...);
- tests/c/test_robot_capi.c, compiled with the system C compiler against the header, runs every function and its error
  paths (bad k, wrong dimension, missing file, truncated MP4 ...) and must print PASS;
- the ctypes layer (omxcore.robot._lib) equals a NumPy brute force on small exact data.
The comparisons with the torch reference and PyAV on real data are in tests/test_robot_native_capi.py (robotics env).
"""
import re
import shutil
import subprocess

import numpy as np
import pytest

from capi_common import HEADER, ROOT, build_lib, libero_mp4, so100_root


@pytest.fixture(scope="module")
def lib():
    return build_lib()


def declared():
    core_header = ROOT / "include" / "omxcore.h"
    raw = "\n".join(p.read_text() for p in (core_header, HEADER) if p.exists())
    text = re.sub(r"/\*.*?\*/", "", raw, flags=re.S)
    # a function pointer in a struct (`omx_status (*open)(...)`, F-238's plugin tables) is a type followed by `(*`, not a declaration
    return sorted(set(re.findall(r"\b(omx_\w+)\s*\((?!\*)", text)))


def exported(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", str(lib)], capture_output=True, text=True, check=True).stdout
    return sorted(ln.split()[-1] for ln in out.splitlines() if ln.split()[-1].startswith("omx_") and " T " in ln)


def test_header_and_library_agree(lib):
    names = declared()
    assert len(names) == 162, names          # 131 (F-230..V1-001) + 30 unified core C-ABI functions (V1-002) + decoders_made (F-263)
    assert exported(lib) == names


def test_result_device_and_notes(lib, tmp_path):
    import ctypes
    c = ctypes.CDLL(str(lib))
    c.omx_sql_device.argtypes = [
        ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    c.omx_sql_device.restype = ctypes.c_int32
    c.omx_result_device.argtypes = [ctypes.c_void_p]
    c.omx_result_device.restype = ctypes.c_int32
    c.omx_result_notes.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int64]
    c.omx_result_notes.restype = ctypes.c_int64
    c.omx_result_free.argtypes = [ctypes.c_void_p]

    # NULL handles return OMX_E_HANDLE (-2)
    assert c.omx_result_device(None) == -2
    assert c.omx_result_notes(None, None, 0) == -2

    res = ctypes.c_void_p()
    rc = c.omx_sql_device(
        b"SELECT SUM(x) FROM (SELECT 40 AS x UNION ALL SELECT 2 AS x) t",
        None, None, 0, None, None, 0, 0, ctypes.byref(res),
    )
    assert rc == 0 and res.value
    try:
        assert c.omx_result_device(res) == 0
        need = c.omx_result_notes(res, None, 0)
        assert need > 1

        # Too-small and negative dst_bytes must return `need` without touching `dst`
        sentinel = (ctypes.c_char * (need + 4))(*([b"Z"] * (need + 4)))
        assert c.omx_result_notes(res, sentinel, need - 1) == need
        assert bytes(sentinel) == b"Z" * (need + 4)
        assert c.omx_result_notes(res, sentinel, -5) == need
        assert bytes(sentinel) == b"Z" * (need + 4)

        # Exact fit copies UTF-8 + NUL and leaves trailing sentinel untouched
        got = c.omx_result_notes(res, sentinel, need)
        assert got == need
        assert sentinel[need - 1] == b"\x00"
        assert bytes(sentinel[need:]) == b"ZZZZ"
        notes = bytes(sentinel[: need - 1]).decode("utf-8")
        assert "device:" in notes
    finally:
        c.omx_result_free(res)


def test_no_python_in_the_library(lib):
    deps = subprocess.run(["ldd", str(lib)], capture_output=True, text=True).stdout
    assert "python" not in deps.lower(), deps
    syms = subprocess.run(["nm", "-D", str(lib)], capture_output=True, text=True).stdout
    assert not re.search(r"\bPy[A-Z_]\w*", syms), "the library refers to the Python C API"
    assert "not found" not in deps, deps


@pytest.fixture(scope="module")
def c_test(lib, tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    out = tmp_path_factory.mktemp("capi") / "test_robot_capi"
    r = subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", str(ROOT / "tests/c/test_robot_capi.c"),
                        "-I", str(ROOT / "include"), "-L", str(lib.parent), "-lomxcore_robot",
                        f"-Wl,-rpath,{lib.parent}", "-lpthread", "-lm", "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def test_c_program_exercises_every_function(c_test, tmp_path):
    mp4 = libero_mp4()
    so = so100_root()
    r = subprocess.run([str(c_test), str(mp4) if mp4 else "-", str(tmp_path), str(so) if so else "-"], capture_output=True, text=True,
                       timeout=600)
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.strip().splitlines()[-1].startswith("PASS")
    # the header: "Nothing is printed". The program calls every error path (bad sizes, a 1M-frame request past the
    # device's memory, a directory, truncated files), so anything the library or MAX wrote to stderr shows here
    assert r.stderr == "", r.stderr[-3000:]
    if mp4 is not None and "nvdec 1" in r.stdout:
        assert "device frames equal the host frames" in r.stdout and "truncated to" in r.stdout
    if so is not None:
        assert "ok dataset: SQL per task" in r.stdout and "ok dataset: paths out of the folder" in r.stdout
        assert "ok dataset: files linked outside the folder" in r.stdout


def test_header_compiles_as_cpp(lib, tmp_path):
    cxx = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    src = tmp_path / "t.cpp"
    src.write_text('#include "omxcore_robot.h"\nint main() { omx_vec *h = nullptr; return omx_vec_create(4, &h) == OMX_OK '
                   '&& omx_vec_dim(h) == 4 ? (omx_vec_free(h), 0) : 1; }\n')
    out = tmp_path / "t"
    r = subprocess.run([cxx, "-std=c++17", "-Wall", "-Werror", str(src), "-I", str(ROOT / "include"), "-L", str(lib.parent),
                        "-lomxcore_robot", f"-Wl,-rpath,{lib.parent}", "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert subprocess.run([str(out)]).returncode == 0


# ---- the ctypes layer on small exact data --------------------------------------------------------------------------

def brute(v, groups, q, k, unit, keep=None, exclude=()):
    s_rows = v.astype(np.float64) @ q.astype(np.float64)
    ex = set(exclude)
    if unit == 0:
        ok = [r for r in range(len(v)) if (keep is None or keep[r]) and groups[r] not in ex]
        cand = [(r, s_rows[r]) for r in ok]
    elif unit == 1:
        cand = []
        for g in range(groups.max() + 1):
            rows = [r for r in range(len(v)) if groups[r] == g and (keep is None or keep[r])]
            if rows and g not in ex:
                cand.append((g, max(s_rows[r] for r in rows)))
    else:
        cand = []
        for g in range(groups.max() + 1):
            rows = groups == g
            if rows.any() and g not in ex and (keep is None or keep[g]):
                m = v[rows].astype(np.float64).sum(0)
                m = (m / np.linalg.norm(m)).astype(np.float32)
                cand.append((g, float(m.astype(np.float64) @ q)))
    cand.sort(key=lambda x: (-x[1], x[0]))
    return [c[0] for c in cand[:k]], np.array([c[1] for c in cand[:k]])


@pytest.mark.parametrize("gpu", [False, True])
def test_ctypes_index_equals_brute_force(lib, gpu):
    from omxcore.robot import _lib as native
    if gpu and not native.gpu_available():
        pytest.skip("no GPU")
    rng = np.random.default_rng(7)
    n, dim = 500, 16
    v = rng.integers(-4, 5, (n, dim)).astype(np.float32)
    groups = rng.integers(0, 40, n)
    with native.VectorIndex(dim) as idx:
        idx.add_rows(v[:200], groups[:200])
        idx.add_rows(v[200:], groups[200:])
        idx.build(gpu=gpu)
        assert (len(idx), idx.groups, idx.on_gpu) == (n, groups.max() + 1, gpu)
        keep_rows = rng.random(n) < 0.6
        keep_groups = rng.random(groups.max() + 1) < 0.6
        for t in range(4):
            q = rng.integers(-3, 4, dim).astype(np.float32)
            for unit, keep in ((0, None), (0, keep_rows), (1, None), (1, keep_rows), (2, None), (2, keep_groups)):
                for k in (1, 9, 64):
                    ids, sc = idx.search(q, k, unit=unit, keep=keep, exclude=[3, 4], device="gpu" if gpu else "cpu")
                    wid, ws = brute(v, groups, q, k, unit, keep, (3, 4))
                    assert np.allclose(sc, ws, atol=1e-5 if unit == 2 else 0), (unit, k)
                    if unit != 2:
                        assert list(ids) == wid, (unit, k)
        gv = idx.group_vector([1, 2])
        assert abs(np.linalg.norm(gv) - 1) < 1e-6
        with pytest.raises(ValueError, match="k is 1 .. 512"):
            idx.search(q, 0)
        with pytest.raises(ValueError, match="the query has 15 values, the index 16"):
            idx.search(q[:15], 5)


def test_ctypes_embedder_metadata_and_errors(lib, tmp_path):
    from omxcore.robot import _lib as native

    class Unit:
        model_id, dim, normalized = "example/unit@2", 3, True

    idx = native.VectorIndex.for_embedder(Unit)
    assert (idx.model_id, idx.dim, idx.normalized) == ("example/unit@2", 3, True)
    idx.add_rows(np.array([[1, 0, 0], [0, 0.6, 0.8]], np.float32), [0, 0])
    with pytest.raises(ValueError, match="normalised"):
        idx.add_rows(np.array([[1, 1, 0]], np.float32), [1])
    assert len(idx) == 2
    with pytest.raises(FileNotFoundError, match="cannot be opened"):
        native.Video(tmp_path / "missing.mp4")
    with pytest.raises(FileNotFoundError, match="not a regular file"):
        native.Video(tmp_path)                                         # a directory is OMX_E_IO, not a format error
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"\0\0\0\x08free" + b"x" * 50)
    if native.nvdec_available():
        with pytest.raises(native.EngineError, match="OMX_E_FORMAT"):
            native.Video(bad)


def test_the_worked_c_example_in_the_docs_runs(lib, tmp_path):
    """docs/c-api.md's C example compiles against the header and runs (a missing video is a clean message)."""
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    doc = (ROOT / "docs" / "c-api.md").read_text()
    code = re.findall(r"```c\n(.*?)```", doc, flags=re.S)
    assert len(code) == 1
    src = tmp_path / "example.c"
    src.write_text(code[0])
    exe = tmp_path / "example"
    r = subprocess.run([cc, "-std=c11", "-Wall", "-Werror", str(src), "-I", str(ROOT / "include"), "-L", str(lib.parent),
                        "-lomxcore_robot", f"-Wl,-rpath,{lib.parent}", "-o", str(exe)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([str(exe)], capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = r.stdout.strip().splitlines()
    assert lines[0].startswith("episode 9 ") and [ln.split()[1] for ln in lines] == ["9", "5", "8"], r.stdout
    assert "cannot be opened" in r.stderr


def test_ctypes_keep_is_a_bool_mask_and_bitmap_is_explicit(lib):
    """A 0 / 1 uint8 mask and a packed bitmap look alike: only bool masks are packed, packed bytes go in bitmap=."""
    from omxcore.robot import _lib as native
    v = np.eye(8, dtype=np.float32)
    with native.VectorIndex(8) as idx:
        idx.add_rows(v)
        idx.build(gpu=False)
        q = np.arange(8, dtype=np.float32)                             # row r scores r
        mask = np.zeros(8, bool)
        mask[[1, 2]] = True
        ids, _ = idx.search(q, 8, keep=mask, device="cpu")
        assert list(ids) == [2, 1]
        ids, _ = idx.search(q, 8, bitmap=native.bitmap(mask), device="cpu")
        assert list(ids) == [2, 1]
        ids, _ = idx.search(q, 8, keep=[False, True, True, False, False, False, False, False], device="cpu")
        assert list(ids) == [2, 1]                                     # a list of bools is a bool mask
        with pytest.raises(TypeError, match="boolean mask"):
            idx.search(q, 8, keep=mask.astype(np.uint8), device="cpu")  # the ambiguous case
        with pytest.raises(TypeError, match="boolean mask"):
            idx.search(q, 8, keep=[0, 1, 1, 0, 0, 0, 0, 0], device="cpu")
        with pytest.raises(TypeError, match="packed uint8"):
            idx.search(q, 8, bitmap=mask, device="cpu")
        with pytest.raises(ValueError, match="not both"):
            idx.search(q, 8, keep=mask, bitmap=native.bitmap(mask), device="cpu")


def test_ctypes_closed_objects_say_so(lib, tmp_path):
    from omxcore.robot import _lib as native
    idx = native.VectorIndex(4, model_id="example/m@1", normalized=False)
    idx.close()
    assert idx.closed
    for get in (lambda: idx.model_id, lambda: idx.dim, lambda: idx.groups, lambda: idx.normalized,
                lambda: idx.on_gpu, lambda: len(idx), lambda: idx.build(), lambda: idx.add_rows(np.ones((1, 4))),
                lambda: idx.search(np.ones(4), 1), lambda: idx.set_embedder("m", 4, False)):
        with pytest.raises(native.ClosedError, match="this VectorIndex is closed"):
            get()
    idx.close()                                                        # twice is fine


def test_ctypes_embedder_only_on_an_empty_index(lib):
    from omxcore.robot import _lib as native
    with native.VectorIndex(2) as idx:
        idx.add_rows(np.array([[3, 4]], np.float32))                   # length 5: never checked as unit length
        with pytest.raises(native.EngineError, match="OMX_E_STATE: .*already holds 1 rows"):
            idx.set_embedder("example/unit@1", 2, True)
        assert (idx.model_id, idx.normalized) == ("", False)


def test_c_getters_on_null_follow_one_rule(lib):
    """Counts give OMX_E_HANDLE, flags 0 (false in C), pointers NULL; each sets the last error."""
    from omxcore.robot import _lib as native
    L = native.lib()
    assert L.omx_vec_on_gpu(None) == 0 and b"omx_vec_on_gpu: NULL handle" in L.omx_last_error()
    assert L.omx_vec_normalized(None) == 0 and b"omx_vec_normalized: NULL handle" in L.omx_last_error()
    assert L.omx_vec_model_id(None) is None and b"omx_vec_model_id: NULL handle" in L.omx_last_error()
    assert L.omx_vec_dim(None) == -2 and L.omx_vec_rows(None) == -2 and L.omx_vec_groups(None) == -2
    assert L.omx_video_duration(None) == -1.0


def test_ctypes_keep_length_must_match_the_unit(lib):
    """Re-review D: a mask one short packs into the same bytes and would drop the last id silently; refuse it."""
    from omxcore.robot import _lib as native
    v = np.eye(9, dtype=np.float32)
    with native.VectorIndex(9) as idx:
        idx.add_rows(v, [0, 0, 1, 1, 2, 2, 3, 3, 3])
        idx.build(gpu=False)
        q = np.arange(9, dtype=np.float32)                             # row r scores r
        ok_rows, ok_groups = np.ones(9, bool), np.ones(4, bool)
        assert list(idx.search(q, 9, keep=ok_rows, device="cpu")[0]) == list(range(8, -1, -1))
        for unit, good, ids in (("rows", ok_rows, 9), ("group_max", ok_rows, 9), ("group_mean", ok_groups, 4)):
            idx.search(q, 4, unit=unit, keep=good, device="cpu")
            idx.search(q, 4, unit=unit, bitmap=native.bitmap(good), device="cpu")
            for bad in (good[:-1], np.ones(ids + 1, bool)):
                with pytest.raises(ValueError, match=f"keep= has {bad.size} entries, {ids} wanted"):
                    idx.search(q, 4, unit=unit, keep=bad, device="cpu")
            with pytest.raises(ValueError, match="bitmap= has 3 bytes"):
                idx.search(q, 4, unit=unit, bitmap=np.zeros(3, np.uint8), device="cpu")
        # 8 rows: a 7-entry mask packs into the same single byte as the 8-entry one
        with native.VectorIndex(8) as idx8:
            idx8.add_rows(np.eye(8, dtype=np.float32))
            idx8.build(gpu=False)
            with pytest.raises(ValueError, match="keep= has 7 entries, 8 wanted"):
                idx8.search(np.arange(8, dtype=np.float32), 8, keep=np.ones(7, bool), device="cpu")


def _stated(src, dst, w, h):
    """A copy of the MP4 whose sample description (stsd's av01 entry) states w x h; the pictures keep their size."""
    b = bytearray(src.read_bytes())
    i = b.find(b"stsd")
    j = b.find(b"av01", i)
    assert i >= 0 and j > i
    b[j + 28:j + 30] = w.to_bytes(2, "big")
    b[j + 30:j + 32] = h.to_bytes(2, "big")
    dst.write_bytes(bytes(b))
    return dst


@pytest.mark.parametrize("stated", [64, 512])
def test_ctypes_frames_of_a_file_stating_another_size(lib, tmp_path, stated):
    """Re-review A / B: the host call is refused once (OMX_E_ARG, "picture size changed"), Video.frames re-reads the
    size and returns the real 256x256 frames; the device call retries by itself. Nothing printed (C test)."""
    from omxcore.robot import _lib as native
    mp4 = libero_mp4()
    if mp4 is None:
        pytest.skip("no LeRobot LIBERO file in the Hugging Face cache")
    if not native.nvdec_available():
        pytest.skip("no NVDEC")
    with native.Video(mp4) as v:
        ref = v.frames([0.0, 1.0])
    assert ref.shape == (2, 3, 256, 256)
    path = _stated(mp4, tmp_path / f"stated-{stated}.mp4", stated, stated)
    with native.Video(path) as v:
        assert (v.width, v.height) == (stated, stated)
        got = v.frames([0.0, 1.0])
        assert got.shape == ref.shape and np.array_equal(got, ref)
        assert (v.width, v.height) == (256, 256)
    with native.Video(path) as v:
        out = np.empty((2, 3, stated, stated), np.uint8)
        t = np.array([0.0, 1.0])
        L = native.lib()
        assert L.omx_video_frames(v._live(), t.ctypes.data, 2, out.ctypes.data, out.size) == -1
        assert b"picture size changed: re-read width/height and retry" in L.omx_last_error()
    with native.Video(path) as v, v.frames_device([0.0, 1.0]) as dev:
        assert dev.shape == (2, 3, 256, 256) and np.array_equal(dev.numpy(), ref)
