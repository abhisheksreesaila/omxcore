"""F-230: the robot C interface (include/omxcore_robot.h, build/libomxcore_robot.so) the way a third party uses it.

- the header and the library agree: every declared function is exported, nothing else named omx_ is;
- no Python in the library (an embedder links it from C, C++, Rust ...);
- tests/c/test_robot_capi.c, compiled with the system C compiler against the header, runs every function and its error
  paths (bad k, wrong dimension, missing file, truncated MP4 ...) and must print PASS;
- the ctypes layer (omxcore.robot.native) equals a NumPy brute force on small exact data.
The comparisons with the torch reference and PyAV on real data are in tests/test_robot_native_capi.py (robotics env).
"""
import re
import shutil
import subprocess

import numpy as np
import pytest

from capi_common import HEADER, ROOT, build_lib, libero_mp4


@pytest.fixture(scope="module")
def lib():
    return build_lib()


def declared():
    text = re.sub(r"/\*.*?\*/", "", HEADER.read_text(), flags=re.S)
    return sorted(set(re.findall(r"\b(omx_\w+)\s*\(", text)))


def exported(lib):
    out = subprocess.run(["nm", "-D", "--defined-only", str(lib)], capture_output=True, text=True, check=True).stdout
    return sorted(ln.split()[-1] for ln in out.splitlines() if ln.split()[-1].startswith("omx_") and " T " in ln)


def test_header_and_library_agree(lib):
    names = declared()
    assert len(names) == 30, names
    assert exported(lib) == names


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
    r = subprocess.run([str(c_test), str(mp4) if mp4 else "-", str(tmp_path)], capture_output=True, text=True, timeout=600)
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.strip().splitlines()[-1].startswith("PASS")
    # the header: "Nothing is printed". The program calls every error path (bad sizes, a 1M-frame request past the
    # device's memory, a directory, truncated files), so anything the library or MAX wrote to stderr shows here
    assert r.stderr == "", r.stderr[-3000:]
    if mp4 is not None and "nvdec 1" in r.stdout:
        assert "device frames equal the host frames" in r.stdout and "truncated to" in r.stdout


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
    from omxcore.robot import native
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
    from omxcore.robot import native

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
    from omxcore.robot import native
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
    from omxcore.robot import native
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
    from omxcore.robot import native
    with native.VectorIndex(2) as idx:
        idx.add_rows(np.array([[3, 4]], np.float32))                   # length 5: never checked as unit length
        with pytest.raises(native.EngineError, match="OMX_E_STATE: .*already holds 1 rows"):
            idx.set_embedder("example/unit@1", 2, True)
        assert (idx.model_id, idx.normalized) == ("", False)


def test_c_getters_on_null_follow_one_rule(lib):
    """Counts give OMX_E_HANDLE, flags 0 (false in C), pointers NULL; each sets the last error."""
    from omxcore.robot import native
    L = native.lib()
    assert L.omx_vec_on_gpu(None) == 0 and b"omx_vec_on_gpu: NULL handle" in L.omx_last_error()
    assert L.omx_vec_normalized(None) == 0 and b"omx_vec_normalized: NULL handle" in L.omx_last_error()
    assert L.omx_vec_model_id(None) is None and b"omx_vec_model_id: NULL handle" in L.omx_last_error()
    assert L.omx_vec_dim(None) == -2 and L.omx_vec_rows(None) == -2 and L.omx_vec_groups(None) == -2
    assert L.omx_video_duration(None) == -1.0
