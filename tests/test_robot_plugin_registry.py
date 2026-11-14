"""F-238: the plugin registry (include/omxcore_robot.h "plugins", mojo/omxcore/robot/plugins.mojo, robot/plugins.py).

- the descriptor layout: C's offsetof, the ctypes mirror and the engine's offsets agree;
- a test plugin library built here from C (tests/c/plugin_fixture.c: one plugin of each kind, plus one variant per refusal)
  driven by tests/c/test_robot_plugins.c: found by OMXCORE_PLUGIN_PATH (from four threads at once), loaded by path, every
  refusal (a missing file, a file that is no library, no omx_plugin_entry, another plugin ABI, a size smaller than the header,
  a NULL function, a header-only library entry, a bad name, no descriptor for this ABI, a duplicate, a call back into the
  registry while loading), the facts as JSON, and each kind's table called from C;
- Python: robot.plugins.list() / get(kind, name) over the native registry, the fixture's tables called from Python, a Python
  embedder adapted into the registry and called from C, entry points found through real installed metadata (a dist-info
  folder on sys.path: `omxcore.plugins` factories, a native library path, the old `omxcore.embedders` group with its
  DeprecationWarning, a broken entry point listed as refused), the contract's refusals;
- the old path: load_embedder("embeddinggemma") works and warns; embeddinggemma declares both groups;
- docs/c-api.md's minimal C plugin compiles, loads and embeds.
Every Python check that needs a fresh registry runs in its own interpreter (the registry is one a process).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import numpy as np
import pytest

from capi_common import ROOT, build_lib

VARIANTS = {"fixture": [], "abi2": ["-DFIXTURE_ABI=2"], "small": ["-DFIXTURE_SMALL"], "noentry": ["-DFIXTURE_NO_ENTRY"],
            "nullfn": ["-DFIXTURE_NULL_FN"], "headeronly": ["-DFIXTURE_HEADER_ONLY"], "badname": ["-DFIXTURE_BAD_NAME"],
            "none": ["-DFIXTURE_NONE"], "reenter": ["-DFIXTURE_REENTER"], "dup": []}


def _cc():
    cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
    if cc is None:
        pytest.skip("no system C compiler")
    return cc


@pytest.fixture(scope="module")
def lib():
    return build_lib()


@pytest.fixture(scope="module")
def fixtures(lib, tmp_path_factory):
    """Every variant of the test plugin library in one folder, plus a file that is no library; `path/` holds the default alone."""
    cc, d = _cc(), tmp_path_factory.mktemp("plugins")
    for name, flags in VARIANTS.items():
        r = subprocess.run([cc, "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", "-Wno-unused-variable", "-Wno-unused-function",
                            "-fPIC", "-shared", *flags, "-I", str(ROOT / "include"), str(ROOT / "tests/c/plugin_fixture.c"),
                            "-o", str(d / f"lib{name}.so"), "-lm"], capture_output=True, text=True)
        assert r.returncode == 0, name + ": " + r.stderr
    (d / "libgarbage.so").write_text("not a shared library\n")
    (d / "path").mkdir()
    shutil.copy(d / "libfixture.so", d / "path" / "libfixture.so")
    return d


@pytest.fixture(scope="module")
def c_prog(lib, tmp_path_factory):
    out = tmp_path_factory.mktemp("cplug") / "test_robot_plugins"
    r = subprocess.run([_cc(), "-std=c11", "-O1", "-Wall", "-Wextra", "-Werror", str(ROOT / "tests/c/test_robot_plugins.c"),
                        "-I", str(ROOT / "include"), "-L", str(lib.parent), "-lomxcore_robot", f"-Wl,-rpath,{lib.parent}",
                        "-lpthread", "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    return out


def _env(**kw):
    e = {k: v for k, v in os.environ.items() if k != "OMXCORE_PLUGIN_PATH"}
    e.update(kw)
    return e


def _shim_path() -> str:
    import omxcore
    return str(Path(omxcore.__file__).parent.parent)


def _py(code: str, env=None, args=(), timeout=300):
    e = _env(**(env or {}))
    e["PYTHONPATH"] = os.pathsep.join([_shim_path()] + ([env["PYTHONPATH"]] if env and "PYTHONPATH" in env else []))
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code), *map(str, args)], cwd=ROOT, env=e, capture_output=True,
                          text=True, timeout=timeout)


def _last_json(r):
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---- the layout ---------------------------------------------------------------------------------------------------------

def test_descriptor_layout_agrees_in_c_ctypes_and_the_engine(c_prog):
    lay = json.loads(subprocess.run([str(c_prog), "layout"], capture_output=True, text=True, check=True).stdout)
    from omxcore.robot import plugins as P
    mirror = {"omx_plugin": P.PluginHeader, "omx_embedder": P.EmbedderTable, "omx_reader": P.ReaderTable,
              "omx_decoder": P.DecoderTable, "omx_frames_view": P.FramesView, "omx_picture": P.Picture}
    for key, off in lay.items():
        struct, f = key.split(".")
        if struct == "sizeof":
            import ctypes
            assert ctypes.sizeof(mirror[f]) == off, key
        else:
            assert getattr(mirror[struct], f).offset == off, key
    # the offsets the engine reads (robot/plugins.mojo's constants)
    src = (ROOT / "mojo/omxcore/robot/plugins.mojo").read_text()
    const = {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime (\w+) = (\d+)\b", src, flags=re.M)}
    assert const["HEADER_SIZE"] == lay["sizeof.omx_plugin"] and const["EMBEDDER_SIZE"] == lay["sizeof.omx_embedder"]
    assert const["READER_SIZE"] == lay["sizeof.omx_reader"] and const["DECODER_SIZE"] == lay["sizeof.omx_decoder"]
    assert (const["_OFF_ABI"], const["_OFF_KIND"], const["_OFF_NAME"], const["_OFF_VERSION"], const["_OFF_CAPS"], const["_OFF_SELF"],
            const["_OFF_LAST_ERROR"]) == tuple(lay[f"omx_plugin.{f}"] for f in ("abi", "kind", "name", "version", "caps", "self",
                                                                                 "last_error"))
    assert (const["_OFF_MODEL_ID"], const["_OFF_EMBED_FRAMES"], const["_OFF_EMBED_TEXT"]) == (
        lay["omx_embedder.info"], lay["omx_embedder.embed_frames"], lay["omx_embedder.embed_text"])
    for kind, fields in (("reader", ("probe", "open", "info", "table", "decode", "frame_size", "close")),
                         ("decoder", ("codecs", "open", "send", "receive", "flush", "close"))):
        for f in fields:
            o = lay[f"omx_{kind}.{f}"]
            if (kind, f) == ("decoder", "codecs"):
                continue
            assert re.search(rf'_need\(addr, {o}, "{f}"', src), (kind, f, o)     # the engine checks the slot at C's offset
    assert "_word(addr + 56), MAX_CODECS" in src and lay["omx_decoder.codecs"] == 56


# ---- C alone --------------------------------------------------------------------------------------------------------------

def test_c_finds_plugins_on_the_path_from_four_threads(c_prog, fixtures):
    r = subprocess.run([str(c_prog), "path", str(fixtures / "path")], capture_output=True, text=True, timeout=120,
                       env=_env(OMXCORE_PLUGIN_PATH=f"/nonexistent/f238:{fixtures / 'path'}"))
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert r.stdout.strip().splitlines()[-1].startswith("PASS") and r.stderr == ""
    assert "ok found by OMXCORE_PLUGIN_PATH" in r.stdout and "ok tables: decoder" in r.stdout


def test_c_loads_refuses_and_calls_every_table(c_prog, fixtures):
    r = subprocess.run([str(c_prog), "load", str(fixtures)], capture_output=True, text=True, timeout=120, env=_env())
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    out = r.stdout
    assert out.strip().splitlines()[-1].startswith("PASS") and r.stderr == ""     # nothing printed by the library
    assert len(re.findall(r"^ok refused ", out, flags=re.M)) == 10
    for part in ("ok tables: embedder", "ok tables: reader", "ok tables: decoder", "ok a call back into the registry",
                 "ok in-process registration", "ok registry json", "ok built in"):
        assert part in out, part


def test_the_path_is_scanned_in_order_and_the_first_name_wins(fixtures):
    """Precedence: the folders are OMXCORE_PLUGIN_PATH's (in order), then the library's omxcore/plugins, then the checkout's;
    the first plugin of a name wins and the later one is listed as refused."""
    r = _py("""
        import json, sys
        from omxcore.robot import plugins
        print(json.dumps({"path": plugins.search_path(), "plugins": [(p.kind, p.name, p.source, p.path) for p in plugins.list()],
                          "refused": [(r.path, r.reason) for r in plugins.refused()]}))
        """, env={"OMXCORE_PLUGIN_PATH": f"{fixtures / 'path'}:{fixtures}"})
    got = _last_json(r)
    lib_dir = str(build_lib().parent.resolve())
    assert got["path"][:3] == [str(fixtures / "path"), str(fixtures), lib_dir + "/omxcore/plugins"]
    fx = [p for p in got["plugins"] if p[1] == "fixture_embedder"]
    assert fx == [["embedder", "fixture_embedder", "library", str((fixtures / "path" / "libfixture.so").resolve())]]
    reasons = {Path(p).name: why for p, why in got["refused"] if p}
    assert "is a duplicate" in reasons["libfixture.so"] and "is a duplicate" in reasons["libdup.so"]   # the second folder's copies
    assert "plugin ABI 2" in reasons["libabi2.so"] and "could not be loaded" in reasons["libgarbage.so"]
    # ctypes loads the engine RTLD_LOCAL, so here the re-entering fixture cannot even reach the registry (it names itself
    # reentry_not_refused); the refusal of a call back is the C test's (test_c_loads_refuses_and_calls_every_table)
    assert ("embedder", "reentry_not_refused", "library") in [tuple(p[:3]) for p in got["plugins"]]


# ---- Python over the native registry ----------------------------------------------------------------------------------

def test_python_lists_and_calls_native_plugins(fixtures):
    r = _py("""
        import ctypes as C, json, sys
        import numpy as np, pyarrow as pa
        import omxcore.robot as robot
        P = robot.plugins
        infos = {(p.kind, p.name): p for p in P.list()}
        lr, nv, fe = infos[("reader", "lerobot")], infos[("decoder", "nvdec")], infos[("embedder", "fixture_embedder")]
        e = P.get("embedder", "fixture_embedder")
        frames = np.arange(2 * 3 * 4 * 5, dtype=np.uint8).reshape(2, 3, 4, 5)
        rows = e.embed_frames(frames)
        m = frames.reshape(2, 3, -1).astype(np.float64).mean(2)
        want = np.c_[m[:, 0] + 1, m[:, 1], m[:, 2], np.ones(2)]
        want = (want / np.linalg.norm(want, axis=1, keepdims=True)).astype(np.float32)
        txt = e.embed_text(["pick", "open the drawer"])
        try:
            e.embed_frames(np.zeros((1, 4, 2, 2), np.uint8))
            err = None
        except robot.ArgError as x:
            err = str(x)
        rd = P.get("reader", "fixture_reader")
        src = C.c_void_p()
        t = rd.table
        assert t.probe(t.base.self, b"/x.fixture") == 90
        assert t.open(t.base.self, b"/x.fixture", None, C.byref(src)) == 0
        info = C.c_char_p()
        assert t.info(t.base.self, src, C.byref(info)) == 0
        info = json.loads(info.value)                              # owned by the source: read before close
        st = (C.c_byte * 40)()
        assert t.table(t.base.self, src, b"episodes", C.addressof(st)) == 0
        episodes = pa.RecordBatchReader._import_from_c(C.addressof(st)).read_all()
        t.close(t.base.self, src)
        dec = P.get("decoder", "fixture_decoder").table
        ses = C.c_void_p()
        assert dec.open(dec.base.self, b"av01", None, 0, 2, 2, -1, C.byref(ses)) == 0
        pkt = (C.c_uint8 * 1)(201)
        assert dec.send(dec.base.self, ses, C.addressof(pkt), 1, 42, 1) == 0
        pic = P.Picture()
        assert dec.receive(dec.base.self, ses, C.byref(pic)) == 0
        y = C.string_at(pic.plane[0], 4)
        dec.close(dec.base.self, ses)
        print(json.dumps({"lr": [lr.source, lr.table, sorted(lr.caps)], "nv": [nv.source, sorted(nv.caps)],
                          "fe": [fe.source, fe.version, fe.abi, sorted(fe.caps), fe.facts, fe.table],
                          "native": type(e).__name__, "facts": [e.model_id, e.dim, e.normalized],
                          "rows": float(np.abs(rows - want).max()), "txt": txt.tolist(), "err": err,
                          "info": info, "episodes": episodes.column("episode_index").to_pylist(),
                          "pic": [pic.width, pic.height, pic.pts, list(y)],
                          "decoders": [p.name for p in P.list("decoder")][:1]}))
        """, env={"OMXCORE_PLUGIN_PATH": str(fixtures / "path")})
    got = _last_json(r)
    assert got["lr"] == ["builtin", False, ["thread_safe", "video_refs"]] and got["nv"] == ["builtin", ["device_output"]]
    assert got["fe"] == ["library", "1.2.3", 1, ["host_input", "text", "thread_safe"],
                         {"model_id": "example/fixture-mean@1", "dim": 4, "normalized": True}, True]
    assert got["native"] == "NativePlugin" and got["facts"] == ["example/fixture-mean@1", 4, True]
    assert got["rows"] < 1e-6                                       # the C table's rows, called from Python
    assert got["txt"][0][0] == pytest.approx(4 / np.sqrt(17)) and got["txt"][1][0] == pytest.approx(15 / np.sqrt(226))
    assert got["err"] is not None and "3 channels" in got["err"] and "fixture_embedder" in got["err"]
    assert got["info"]["source_format"] == "fixture" and got["episodes"] == [0, 1]
    assert got["pic"] == [2, 2, 42, [201] * 4] and got["decoders"] == ["nvdec"]


def test_a_python_embedder_is_called_from_c(fixtures):
    """robot.plugins.register adapts a Python object into the engine's registry: C code (the fixture's
    fixture_call_embedder) finds it by name and calls its table; a Python exception comes back as a status and message."""
    r = _py("""
        import ctypes as C, json, sys
        import numpy as np
        import omxcore.robot as robot
        from omxcore.robot import _lib

        class Toy:
            kind, name, version, abi, caps = "embedder", "toy_py", "0.3", 1, {"text", "host_input"}
            model_id, dim, normalized = "example/toy@1", 3, True
            calls = 0
            def embed_frames(self, frames):
                Toy.calls += 1
                if frames.shape[0] == 3:
                    raise ValueError("three frames are too many for a toy")
                v = frames.reshape(len(frames), 3, -1).mean(2).astype(np.float32) + 1
                return v / np.linalg.norm(v, axis=1, keepdims=True)
            def embed_text(self, texts):
                v = np.array([[len(t), 1, 0] for t in texts], np.float32)
                return v / np.linalg.norm(v, axis=1, keepdims=True)

        toy = robot.plugins.register(Toy())
        assert robot.plugins.get("embedder", "toy_py") is toy
        fx = C.CDLL(sys.argv[1])
        find = C.cast(_lib.lib().omx_plugin_find, C.c_void_p)
        fx.fixture_call_embedder.restype = C.c_int32
        fx.fixture_call_embedder.argtypes = [C.c_void_p, C.c_char_p, C.c_void_p, C.c_int64, C.c_int64, C.c_int64, C.c_char_p,
                                             C.c_void_p, C.c_void_p, C.POINTER(C.c_int64)]
        fx.fixture_plugin_error.restype = C.c_char_p
        fx.fixture_plugin_error.argtypes = [C.c_void_p, C.c_int32, C.c_char_p]
        frames = np.random.default_rng(1).integers(0, 255, (2, 3, 4, 4), dtype=np.uint8)
        out, txt, dim = np.zeros((2, 3), np.float32), np.zeros(3, np.float32), C.c_int64()
        st = fx.fixture_call_embedder(find, b"toy_py", frames.ctypes.data, 2, 4, 4, b"open the drawer", out.ctypes.data,
                                      txt.ctypes.data, C.byref(dim))
        bad = np.zeros((3, 3, 2, 2), np.uint8)
        st_bad = fx.fixture_call_embedder(find, b"toy_py", bad.ctypes.data, 3, 2, 2, None, np.zeros((3, 3), np.float32).ctypes.data,
                                          None, C.byref(dim))
        msg = fx.fixture_plugin_error(find, 1, b"toy_py").decode()
        info = [p for p in robot.plugins.list("embedder") if p.name == "toy_py"][0]
        print(json.dumps({"st": st, "dim": dim.value, "rows": float(np.abs(out - toy.embed_frames(frames)).max()),
                          "txt": txt.tolist(), "bad": st_bad, "msg": msg, "calls": Toy.calls,
                          "info": [info.source, info.version, sorted(info.caps), info.facts, info.table]}))
        """, args=[fixtures / "libfixture.so"])
    got = _last_json(r)
    assert got["st"] == 0 and got["dim"] == 3 and got["rows"] == 0.0
    assert got["txt"] == pytest.approx([15 / np.sqrt(226), 1 / np.sqrt(226), 0.0])
    assert got["bad"] == -1 and got["msg"] == "ValueError: three frames are too many for a toy"   # ValueError -> OMX_E_ARG
    assert got["calls"] == 3                                           # two through C, one here
    assert got["info"] == ["python", "0.3", ["host_input", "text"], {"model_id": "example/toy@1", "dim": 3, "normalized": True},
                           True]


def _dist(site: Path, lib: Path):
    """An installed distribution (real metadata importlib.metadata reads) whose entry points are F-238's kinds."""
    (site / "fakeplug").mkdir()
    (site / "fakeplug" / "__init__.py").write_text(textwrap.dedent(f"""
        import numpy as np
        LIB = {str(lib)!r}                    # a string entry point: a native library's path

        class Emb:
            kind, name, version, abi, caps = "embedder", "fake_embedder", "9.9", 1, {{"host_input"}}
            model_id, normalized = "example/fake@9", True
            def __init__(self, dim=2):
                self.dim = dim
            def embed_frames(self, frames):
                return np.full((len(frames), self.dim), 1 / np.sqrt(self.dim), np.float32)
            def embed_text(self, texts):
                raise NotImplementedError("frames only")

        class Rd:
            kind, name, version, abi, caps = "reader", "fake_reader", "0.1", 1, {{"own_frames"}}
            def probe(self, path):
                return 0
            def open(self, path, **options):
                raise NotImplementedError

        class Old:                            # an F-230 embedder: no kind, name, version, caps
            model_id, dim, normalized = "example/old@1", 2, False
            def embed_frames(self, frames):
                return np.zeros((len(frames), 2), np.float32)
            def embed_text(self, texts):
                return np.zeros((len(texts), 2), np.float32)

        def make(**kw):
            return Emb(**kw)

        def make_reader(**kw):
            return Rd()

        def old(**kw):
            return Old()

        def broken(**kw):
            raise RuntimeError("this plugin cannot start")
        """))
    info = site / "fakeplug-0.1.dist-info"
    info.mkdir()
    (info / "METADATA").write_text("Metadata-Version: 2.1\nName: fakeplug\nVersion: 0.1\n")
    (info / "entry_points.txt").write_text(textwrap.dedent("""
        [omxcore.plugins]
        fake_embedder = fakeplug:make
        fake_reader = fakeplug:make_reader
        fake_native = fakeplug:LIB
        fake_broken = fakeplug:broken

        [omxcore.embedders]
        old_style = fakeplug:old
        fake_embedder = fakeplug:old
        """))
    (info / "RECORD").write_text("")


def test_entry_points_from_installed_metadata(fixtures, tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    _dist(site, fixtures / "libfixture.so")
    r = _py("""
        import json, warnings
        import numpy as np
        import omxcore.robot as robot
        from omxcore.robot import _lib, errors
        P = robot.plugins
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            e = P.get("embedder", "fake_embedder")                  # omxcore.plugins wins over the old group's same name
            e3 = P.get("embedder", "fake_embedder", dim=3)          # options: a new instance; the registry keeps the first
            old = P.get("embedder", "old_style")                    # the old group: still an embedder, with a warning
            listed = P.list()
            refused = P.refused()
        dep = [str(x.message) for x in w if issubclass(x.category, DeprecationWarning)]
        c_find = _lib.lib().omx_plugin_find
        native_seen = {n: bool(c_find(k, n.encode())) for k, n in ((1, "fake_embedder"), (1, "old_style"), (2, "fake_reader"),
                                                                     (1, "fixture_embedder"), (3, "fixture_decoder"))}
        try:
            P.get("embedder", "fake_reader")
            wrong_kind = None
        except errors.PluginError as x:
            wrong_kind = [type(x).__name__, str(x)]
        print(json.dumps({"e": [e.dim, e.version, e3.dim, e3 is e, P.get("embedder", "fake_embedder") is e],
                          "old": [old.model_id, type(old).__name__], "dep": dep,
                          "listed": {f"{p.kind}/{p.name}": [p.source, p.table, sorted(p.caps)] for p in listed},
                          "refused": [[r.name, r.reason] for r in refused if r.name], "native": native_seen,
                          "wrong_kind": wrong_kind}))
        """, env={"PYTHONPATH": str(site)})
    got = _last_json(r)
    assert got["e"] == [2, "9.9", 3, False, True]
    assert got["old"] == ["example/old@1", "Old"]
    assert any("`omxcore.embedders` entry point group is read for one release" in m and "old_style" in m for m in got["dep"])
    L = got["listed"]
    assert L["embedder/fake_embedder"] == ["python", True, ["host_input"]]
    assert L["reader/fake_reader"] == ["python", False, ["own_frames"]]          # header-only until F-241's reader adapter
    assert L["embedder/old_style"] == ["python", True, ["device_input", "host_input", "text"]]
    assert L["embedder/fixture_embedder"][0] == "library" and L["decoder/fixture_decoder"][0] == "library"   # fake_native
    assert all(got["native"].values()), got["native"]                            # C sees the Python plugins too
    assert any(n == "fake_broken" and "this plugin cannot start" in why for n, why in got["refused"]), got["refused"]
    assert got["wrong_kind"][0] == "PluginContractError" and "is a reader, not a embedder" in got["wrong_kind"][1]


def test_python_contract_refusals(lib):
    r = _py("""
        import json
        import omxcore.robot as robot
        from omxcore.robot import errors
        P = robot.plugins
        out = {}
        class E:
            kind, name, version, abi, caps = "embedder", "ok_name", "1", 1, set()
            model_id, dim, normalized = "m", 2, False
            def embed_frames(self, f): ...
            def embed_text(self, t): ...
        def attempt(label, obj, **kw):
            try:
                P.register(obj, **kw)
                out[label] = "registered"
            except errors.PluginError as e:
                out[label] = [type(e).__name__, e.code, str(e.message)]
        bad = E(); bad.name = "Bad-Name"; attempt("name", bad)
        bad = E(); bad.caps = {"telepathy"}; attempt("caps", bad)
        bad = E(); bad.abi = 2; attempt("abi", bad)
        bad = E(); bad.dim = 0; attempt("dim", bad)
        bad = E(); bad.kind = "sampler"; attempt("kind", bad)
        class R:
            kind, name, version, abi, caps = "reader", "lerobot", "1", 1, set()
            def probe(self, p): return 0
            def open(self, p): ...
        attempt("duplicate", R())
        good = E(); attempt("good", good); attempt("again", good)
        try:
            P.get("decoder", "no_such_decoder")
        except errors.PluginNotFoundError as e:
            out["missing"] = [isinstance(e, ModuleNotFoundError), e.code, e.message]
        try:
            P.get("sampler", "x")
        except errors.PluginContractError as e:
            out["badkind"] = str(e.message)
        print(json.dumps(out))
        """)
    got = _last_json(r)
    assert got["name"][0] == "PluginContractError" and "name must be 1 .. 64 characters" in got["name"][2]
    assert "unknown capability 'telepathy'" in got["caps"][2] and "plugin ABI 2" in got["abi"][2]
    assert "dim must be an int 1 .. 65536" in got["dim"][2] and "kind must be one of" in got["kind"][2]
    assert got["duplicate"][:2] == ["PluginError", "OMX_E_PLUGIN"] and "is a duplicate" in got["duplicate"][2]
    assert "the engine (built in)" in got["duplicate"][2]                              # refused by the engine's registry
    assert got["good"] == "registered" and got["again"] == "registered"               # the same object again: a no-op
    assert got["missing"][:2] == [True, "OMX_E_PLUGIN"] and "no decoder plugin `no_such_decoder`" in got["missing"][2]
    assert "kind must be one of" in got["badkind"]


# ---- the old path, and the docs ----------------------------------------------------------------------------------------

def test_load_embedder_still_works_with_a_deprecation_warning():
    import omxcore.robot as robot
    from omxcore.robot import plugins
    with pytest.warns(DeprecationWarning, match=r'robot.plugins.get\("embedder", name\)'):
        e = plugins.load_embedder("embeddinggemma")
    assert (e.model_id, e.dim, e.normalized, e.kind, e.name) == ("google/embeddinggemma-2", 768, True, "embedder", "embeddinggemma")
    assert e._model is None                                       # still lazy: discovery loads no model
    with pytest.warns(DeprecationWarning):
        assert robot.load_embedder("embeddinggemma").model_id == "google/embeddinggemma-2"
    assert plugins.get("embedder", "embeddinggemma").model_id == "google/embeddinggemma-2"
    with pytest.warns(DeprecationWarning), pytest.raises(ModuleNotFoundError, match="omxcore.embedders"):
        plugins.load_embedder("no_such_model_f238")


def test_embeddinggemma_declares_both_groups():
    try:
        import tomllib
    except ModuleNotFoundError:
        pytest.skip("Python < 3.11")
    eps = tomllib.loads((ROOT / "plugins/embeddinggemma/pyproject.toml").read_text())["project"]["entry-points"]
    assert eps["omxcore.plugins"] == {"embeddinggemma": "omx_embeddinggemma:plugin"}
    assert eps["omxcore.embedders"] == {"embeddinggemma": "omx_embeddinggemma:plugin"}     # omxcore before F-238 reads only this


def test_the_facade_exposes_the_registry():
    import omxcore.robot as robot
    assert "plugins" in robot.__all__ and callable(robot.plugins.list) and callable(robot.plugins.get)
    assert callable(robot.plugins.register) and callable(robot.plugins.load_library)


def test_the_minimal_c_plugin_in_the_docs_builds_and_loads(lib, tmp_path):
    doc = (ROOT / "docs" / "c-api.md").read_text()
    code = re.findall(r"```c plugin\n(.*?)```", doc, flags=re.S)
    assert len(code) == 1
    (tmp_path / "meanrgb.c").write_text(code[0])
    (tmp_path / "plugins").mkdir()
    r = subprocess.run([_cc(), "-std=c11", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC", "-I", str(ROOT / "include"),
                        str(tmp_path / "meanrgb.c"), "-o", str(tmp_path / "plugins" / "libmeanrgb.so"), "-lm"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    got = _last_json(_py("""
        import json
        import numpy as np
        import omxcore.robot as robot
        m = robot.plugins.get("embedder", "meanrgb")
        f = np.zeros((1, 3, 2, 2), np.uint8); f[0, 0] = 255
        print(json.dumps([m.info.source, m.model_id, m.dim, m.embed_frames(f).astype(float).round(4).tolist()]))
        """, env={"OMXCORE_PLUGIN_PATH": str(tmp_path / "plugins")}))
    assert got == ["library", "example/meanrgb@1", 4, [[0.7071, 0.0, 0.0, 0.7071]]]
