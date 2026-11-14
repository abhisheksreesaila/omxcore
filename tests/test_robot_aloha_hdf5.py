"""F-241: plugins/aloha_hdf5, the example reader plugin (Python over h5py), on ALOHA-format files made here.

No ALOHA dataset is in the Hugging Face cache (checked: no *.hdf5 there), so `make_aloha` writes the ACT layout with h5py: one
episode_<N>.hdf5 an episode, /observations/qpos, /observations/qvel, /action (T, 14), /observations/images/<camera> uint8
(T, H, W, 3), the root attributes sim and compress (JPEG bytes a frame, zero-padded, as ACT's compressed episodes).

- robot.open(folder) probes it (reader "aloha_hdf5"), by name too; the tables meet the contract (episodes / frames / tasks,
  state = qpos as float32 vectors), SQL runs over them;
- decode equals the arrays in the files (nearest frame, clamped), host and device, through the C frames calls; compressed
  episodes decode as OpenCV decodes ACT's JPEG bytes (Pillow, the fallback, within JPEG decoders' rounding);
- search over the embedded dataset: vectors from a stub (each frame's mean colour, NumPy: the meancolor-free path) into a
  MomentIndex, searched by example and by vector, and as SQL table `moments`;
- export refuses it (UnsupportedError: no video to keep); probe claims only HDF5 episode folders; options (fps, task) apply.
Robotics env only (h5py): `pixi run -e robotics bash scripts/run_tests.sh tests/test_robot_aloha_hdf5.py`.
"""
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

h5py = pytest.importorskip("h5py", reason="robotics env (pixi add --feature robotics h5py)")

from capi_common import ROOT, build_lib, so100_root

CAMS = ("angle", "top")
H, W = 48, 64


def make_aloha(folder: Path, lengths=(20, 25), compress=False, sim=True, seed=0):
    """An ALOHA / ACT folder: returns {(episode, camera): uint8 (T, H, W, 3) as a decoder gives it back}, {episode: qpos}."""
    import cv2
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    frames, qpos = {}, {}
    for e, T in enumerate(lengths):
        with h5py.File(folder / f"episode_{e}.hdf5", "w") as f:
            f.attrs["sim"] = sim
            f.attrs["compress"] = compress
            q = rng.normal(size=(T, 14))
            f["observations/qpos"] = q
            f["observations/qvel"] = rng.normal(size=(T, 14))
            f["action"] = rng.normal(size=(T, 14))
            qpos[e] = q
            for cam in CAMS:
                # smooth images (a gradient plus the frame number) so JPEG keeps them recognisable
                yy, xx = np.mgrid[0:H, 0:W]
                a = np.stack([xx + t * 3 + e * 70 + (0 if cam == "top" else 40) for t in range(T)])     # 0 .. 245
                img = np.stack([a, np.broadcast_to(yy * 2 + 30, a.shape), 255 - a], axis=-1).astype(np.uint8)
                if compress:
                    enc = [cv2.imencode(".jpg", im, [int(cv2.IMWRITE_JPEG_QUALITY), 90])[1] for im in img]
                    L = max(len(x) for x in enc)
                    pad = np.zeros((T, L), np.uint8)
                    for t, x in enumerate(enc):
                        pad[t, :len(x)] = x.reshape(-1)
                    f[f"observations/images/{cam}"] = pad
                    frames[(e, cam)] = np.stack([cv2.imdecode(x, cv2.IMREAD_COLOR) for x in enc])
                else:
                    f[f"observations/images/{cam}"] = img
                    frames[(e, cam)] = img
    return frames, qpos


@pytest.fixture(scope="module")
def robot():
    build_lib()
    import omxcore.robot as r
    return r


@pytest.fixture(scope="module")
def aloha(tmp_path_factory):
    d = tmp_path_factory.mktemp("aloha") / "sim_insertion_scripted"
    frames, qpos = make_aloha(d)
    return d, frames, qpos


def test_open_by_probe_and_by_name(robot, aloha):
    d, _, _ = aloha
    ds = robot.open(str(d))
    assert ds.reader == "aloha_hdf5" and ds.fps == 50.0 and ds.robot == "aloha_sim" and ds.cameras == list(CAMS)
    assert ds.info["source_format"] == "aloha-hdf5" and ds.info["sim"] is True and ds.info["compress"] is False
    ds.close()
    ds = robot.open(str(d), reader="aloha_hdf5")
    assert ds.reader == "aloha_hdf5"
    d2 = ds.describe()
    assert d2["episodes"] == 2 and d2["frames"] == 45 and d2["tasks"] == {"sim_insertion_scripted": 2} and d2["reader"] == "aloha_hdf5"


def test_tables_and_sql(robot, aloha):
    d, _, qpos = aloha
    ds = robot.open(str(d))
    ep = ds.episodes
    assert ep.column("episode_index").to_pylist() == [0, 1] and ep.column("length").to_pylist() == [20, 25]
    assert ep.column("seconds").to_pylist() == [0.4, 0.5]
    fr = ds.frames
    assert {"episode_index", "frame_index", "timestamp", "index", "task_index", "observation.state", "observation.velocity",
            "action"} <= set(fr.column_names)
    state = np.asarray(fr.column("observation.state").to_pylist(), np.float32)
    assert np.array_equal(state, np.concatenate([qpos[0], qpos[1]]).astype(np.float32))
    got = ds.sql("SELECT episode_index, count(*) AS n, max(timestamp) AS t FROM frames GROUP BY episode_index ORDER BY episode_index")
    assert got.column("n").to_pylist() == [20, 25] and np.allclose(got.column("t").to_pylist(), [19 / 50, 24 / 50])
    q = qpos[1][7].astype(np.float32)
    top = ds.sql('SELECT "index", episode_index, frame_index FROM frames ORDER BY dot("observation.state", ?) DESC LIMIT 1', q)
    assert top.column("episode_index").to_pylist() == [1]
    joined = ds.sql("SELECT e.task, count(*) AS n FROM frames f JOIN episodes e ON f.episode_index = e.episode_index GROUP BY e.task")
    assert joined.column("n").to_pylist() == [45]


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_decode_equals_the_arrays_in_the_files(robot, aloha, device):
    from omxcore.robot import _lib
    if device == "cuda" and not _lib.gpu_available():
        pytest.skip("no GPU")
    d, frames, _ = aloha
    ds = robot.open(str(d))
    times = [0.0, 0.1, 0.33, 0.48, 7.0, -1.0]           # frame 0, 5, 16 (nearest), 24, clamped to the last, clamped to 0
    for cam in CAMS:
        px = ds.decode(1, times, camera=cam, device=device).numpy()
        want = frames[(1, cam)][[0, 5, 16, 24, 24, 0]].transpose(0, 3, 1, 2)
        assert px.shape == (6, 3, H, W) and np.array_equal(px, want), cam
    mixed = ds.decode([0, 1, 0], [0.02, 0.0, 0.5], camera="top", device=device).numpy()
    assert np.array_equal(mixed, np.stack([frames[(0, "top")][1], frames[(1, "top")][0], frames[(0, "top")][19]]).transpose(0, 3, 1, 2))
    assert ds.native.frame_size("angle", 0) == (H, W)


def test_compressed_episodes(robot, tmp_path, monkeypatch):
    d = tmp_path / "compressed_one"
    frames, _ = make_aloha(d, lengths=(6, 7), compress=True, sim=False)
    ds = robot.open(str(d))
    assert ds.reader == "aloha_hdf5" and ds.info["compress"] is True and ds.robot == "aloha"
    px = ds.decode(1, [0.0, 0.06], camera="top", device="cpu").numpy()
    assert np.array_equal(px, frames[(1, "top")][[0, 3]].transpose(0, 3, 1, 2))
    # Pillow, when OpenCV is missing: the same channel order (JPEG decoders may round differently by a step or two)
    sys.path.insert(0, str(ROOT / "plugins" / "aloha_hdf5"))
    import omx_aloha_hdf5 as aloha_mod
    with h5py.File(d / "episode_1.hdf5") as f:
        raw = f["observations/images/top"][3]
    monkeypatch.setitem(sys.modules, "cv2", None)
    pil = aloha_mod._jpeg(raw).astype(int)
    assert pil.shape == (H, W, 3) and np.abs(pil - frames[(1, "top")][3].astype(int)).max() <= 3


def test_search_over_an_embedded_aloha_dataset(robot, aloha):
    """The meancolor-free path: a stub embedder (NumPy mean colour of each decoded frame) makes the vectors."""
    d, frames, _ = aloha
    ds = robot.open(str(d))
    eps, ts = [], []
    for e, T in ((0, 20), (1, 25)):
        for k in range(0, T, 5):
            eps.append(e)
            ts.append(k / 50)
    px = ds.decode(eps, ts, camera="top", device="cpu").numpy().astype(np.float64)
    vec = px.mean(axis=(2, 3)) - 127.5                     # (n, 3): the mean colour, centred
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    vec = vec.astype(np.float32)
    idx = robot.MomentIndex(dim=3)
    idx.add(ds, eps, ts, vec)
    assert len(idx) == len(eps)
    hits = idx.search(vector=vec[-1], k=1, unit="moment", device="cpu")
    assert hits.column("episode").to_pylist() == [1] and abs(hits.column("t").to_pylist()[0] - ts[-1]) < 1e-9
    ds.use_index(idx)
    like = ds.search(like=0, k=1)
    assert like.column("episode").to_pylist() == [1]
    m = ds.sql("SELECT episode, max(dot(vector, ?)) AS s FROM moments GROUP BY episode ORDER BY s DESC LIMIT 1", vec[0])
    assert m.column("episode").to_pylist() == [0]


def test_export_is_refused(robot, aloha, tmp_path):
    d, _, _ = aloha
    ds = robot.open(str(d))
    with pytest.raises(robot.UnsupportedError, match="no video to keep"):
        ds.export(tmp_path / "out", episodes=[0])
    with pytest.raises(robot.UnsupportedError):
        ds.export(tmp_path / "out2", ranges=[(0, 0.0, 0.1)])


def test_probe_options_and_bad_files(robot, tmp_path):
    sys.path.insert(0, str(ROOT / "plugins" / "aloha_hdf5"))
    import omx_aloha_hdf5 as aloha_mod
    r = aloha_mod.plugin(fps=25, task="insert the peg")
    fake = tmp_path / "fake"
    fake.mkdir()
    (fake / "episode_0.hdf5").write_text("not hdf5")
    assert r.probe(str(fake)) == 0 and r.probe(str(tmp_path / "missing")) == 0
    if so100_root() is not None:
        assert r.probe(str(so100_root())) == 0
    good = tmp_path / "good"
    make_aloha(good, lengths=(3,))
    assert r.probe(str(good)) == 90
    src = r.open(str(good), {"robot": "my_aloha"})
    assert src.info()["fps"] == 25.0 and src.info()["robot"] == "my_aloha"
    assert src.table("tasks").column("task").to_pylist() == ["insert the peg"]
    assert src.table("frames").column("timestamp").to_pylist() == [0.0, 0.04, 0.08]
    src.close()
    with h5py.File(good / "episode_1.hdf5", "w") as f:       # an episode with another camera set
        f["observations/qpos"] = np.zeros((2, 14))
        f["action"] = np.zeros((2, 14))
        f["observations/images/other"] = np.zeros((2, H, W, 3), np.uint8)
    with pytest.raises(ValueError, match="other cameras"):
        robot.open(str(good), reader="aloha_hdf5")


# ---- F-241b: malformed files are FormatErrors naming the file; a refused folder leaves no file open -------------------
# (F-241c: /action a group, observations/images a dataset, a scalar qpos came back as PluginError, not FormatError)

def _second_episode(folder: Path, kind: str):
    """A good episode_0 and a malformed episode_1 of `kind`."""
    make_aloha(folder, lengths=(4,))
    p = folder / "episode_1.hdf5"
    if kind == "junk":
        p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 64)             # HDF5's signature, then nothing
        return
    with h5py.File(p, "w") as f:
        T = 4
        if kind == "images_dataset":
            f["observations/images"] = np.zeros(3)                     # F-241c: a dataset where the camera group belongs
        else:
            f["observations/images/angle"] = np.zeros((T, H, W, 3), np.uint8)
            f["observations/images/top"] = np.zeros((T, H, W, 3), np.uint8)
        f["observations/qvel"] = np.zeros((T, 14))
        if kind == "action_group":
            f.create_group("action")                                   # F-241c: a group where /action (T, d) belongs
        elif kind != "no_action":
            f["action"] = np.zeros((T, 14))
        if kind == "scalar_qpos":
            f["observations/qpos"] = np.float32(3)                     # F-241c: a scalar signal
        elif kind == "short_qpos":
            f["observations/qpos"] = np.zeros((T - 1, 14))
        elif kind == "square_qpos":
            f["observations/qpos"] = np.zeros((T, 7, 7))               # 49 a frame next to episode_0's 14
        elif kind == "narrow_qpos":
            f["observations/qpos"] = np.zeros((T, 7))
        else:
            f["observations/qpos"] = np.zeros((T, 14))


@pytest.mark.parametrize("kind, word", [("no_action", "episode_1.hdf5: no /action"), ("short_qpos", "episode_1.hdf5: observations/qpos has 3 rows"),
                                        ("junk", "episode_1.hdf5: not an HDF5 file"),
                                        ("square_qpos", r"episode_1.hdf5: observations/qpos is \(T, 7, 7\) a frame, episode_0.hdf5's is \(T, 14\)"),
                                        ("narrow_qpos", r"episode_1.hdf5: observations/qpos is \(T, 7\) a frame"),
                                        ("action_group", "episode_1.hdf5: /action is a group, not a dataset"),
                                        ("images_dataset", "episode_1.hdf5: /observations/images is a dataset, not a group of cameras"),
                                        ("scalar_qpos", "episode_1.hdf5: /observations/qpos is a scalar, not a dataset")])
def test_a_malformed_episode_file_is_a_format_error_naming_it(robot, tmp_path, kind, word):
    d = tmp_path / f"bad_{kind}"
    _second_episode(d, kind)
    with pytest.raises(robot.FormatError, match=word) as ei:
        robot.open(str(d), reader="aloha_hdf5")
    assert ei.value.status == -6                                       # not ARG / FAILED: the file's fault


def test_a_refused_folder_closes_its_files(tmp_path):
    sys.path.insert(0, str(ROOT / "plugins" / "aloha_hdf5"))
    import omx_aloha_hdf5 as aloha_mod
    from omxcore.robot.errors import FormatError
    d = tmp_path / "bad_close"
    _second_episode(d, "short_qpos")
    opened = []
    real = h5py.File

    def spy(*a, **k):
        f = real(*a, **k)
        opened.append(f)
        return f
    r = aloha_mod.plugin()
    import unittest.mock as mock
    with mock.patch.object(h5py, "File", spy):
        with pytest.raises(FormatError):
            r.open(str(d), None)
    assert len(opened) == 2 and not any(bool(f.id.valid) for f in opened)      # both files closed
