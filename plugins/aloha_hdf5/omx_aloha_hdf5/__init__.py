"""ALOHA / ACT HDF5 episodes as an omxcore dataset reader (F-241, docs/design/robot-api.md 4.5).

The layout (ACT's record_sim_episodes / record_episodes): a folder of `episode_<N>.hdf5`, one an episode, each holding
`/observations/qpos` (T, d), `/observations/qvel`, optionally `/observations/effort` and `/base_action`, `/action` (T, d), and
`/observations/images/<camera>` uint8 (T, H, W, 3); with the root attribute `compress` set the images are JPEG bytes a frame,
zero-padded to one width (T, L), decoded here (OpenCV when it is installed, else Pillow, channels as OpenCV gives them back).
The root attribute `sim` says a simulated robot.

    import omxcore.robot as robot
    ds = robot.open("data/sim_insertion_scripted")              # probed: a folder of episode_*.hdf5 files
    ds = robot.open("data/sim_insertion_scripted", reader="aloha_hdf5")
    ds.sql('SELECT episode_index, count(*) FROM frames GROUP BY 1')
    px = ds.decode(0, [0.0, 0.5], camera="top")                 # this reader decodes its own frames (caps own_frames)

Tables: episodes (episode_index, length, task, file), frames (episode_index, frame_index, timestamp = frame / fps, index,
task_index, then observation.state = qpos, observation.velocity = qvel, observation.effort, action, base_action as float32
vectors when the files hold them), tasks (task_index 0, the task). Options (`robot.plugins.get("reader", "aloha_hdf5", fps=...)`
or the open's options JSON): `fps` (default 50, ALOHA's), `task` (default: the folder's name), `robot` (default "aloha", or
"aloha_sim" for sim files). A time decodes the frame nearest to it, clamped into the episode (the engine passes the caller's
times as given). A malformed episode file (not HDF5, no /action, a signal of other rows or another shape a frame than the first
file's) is a FormatError naming the file, a bad option an ArgError; a refused folder leaves no file open.
"""
from __future__ import annotations

import io
import re
from pathlib import Path

import numpy as np

NAME = "aloha_hdf5"
VERSION = "0.1.0"
FPS = 50.0
_EPISODE = re.compile(r"episode_(\d+)\.hdf5\Z")
_MAGIC = b"\x89HDF\r\n\x1a\n"
SIGNALS = (("observations/qpos", "observation.state"), ("observations/qvel", "observation.velocity"),
           ("observations/effort", "observation.effort"), ("action", "action"), ("base_action", "base_action"))
OPEN_FILES = 8                                  # h5py files kept open at once by a source


def _errors():
    """omxcore's error classes (the engine keeps an OmxError's code: FormatError for a bad file, ArgError for a bad option; any
    other exception from a reader is OMX_E_PLUGIN). Imported late: the package is imported to probe, before any folder opens."""
    from omxcore.robot import errors
    return errors


def episode_files(folder: Path) -> list:
    """(episode number, path) of every episode_<N>.hdf5 in `folder`, by number."""
    out = []
    for p in folder.iterdir():
        m = _EPISODE.match(p.name)
        if m and p.is_file():
            out.append((int(m.group(1)), p))
    return sorted(out)


def _jpeg(buf: np.ndarray) -> np.ndarray:
    """One frame's JPEG bytes (trailing zero padding allowed) as uint8 (H, W, 3), in the order ACT's cv2.imencode saved them."""
    data = np.ascontiguousarray(buf, dtype=np.uint8)
    try:
        import cv2
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("a compressed frame is not a JPEG image")
        return img
    except ImportError:
        from PIL import Image
        img = np.asarray(Image.open(io.BytesIO(data.tobytes())).convert("RGB"))
        return np.ascontiguousarray(img[..., ::-1])      # cv2 read the bytes as BGR: the same channel order back


class AlohaSource:
    """One opened folder: the tables (made once) and the frames, read from the files on demand."""

    def __init__(self, root: Path, fps: float, task: str | None, robot: str | None):
        import h5py
        E = _errors()
        self._h5py = h5py
        self.root, self.fps = root, float(fps)
        if not self.fps > 0:
            raise E.ArgError(f"fps must be above 0, not {fps!r}")
        self.files = episode_files(root)
        if not self.files:
            raise E.FileError(f"{root} holds no episode_<N>.hdf5 files")
        self._open: dict = {}
        self.lengths, self.cameras, self.signals, self.shapes = {}, None, None, {}
        try:
            self._scan(E)
        except BaseException:
            self.close()                                # a refused folder leaves no file open
            raise
        self.task = task or root.name
        self.robot = robot or ("aloha_sim" if self.sim else "aloha")
        self._tables = None

    def _scan(self, E):
        """Every episode file read for its length, signals and cameras (FormatError naming the file on anything malformed)."""
        sim = compress = False
        for e, path in self.files:
            try:
                f = self._file(e)
            except OSError as x:
                raise E.FormatError(f"{path.name}: not an HDF5 file h5py can open ({x})") from x
            try:
                if "action" not in f:
                    raise E.FormatError(f"{path.name}: no /action dataset (an ALOHA episode holds /action (T, d))")
                H = self._h5py
                if not isinstance(f["action"], H.Dataset):
                    raise E.FormatError(f"{path.name}: /action is a group, not a dataset (T, d)")
                if len(f["action"].shape) < 1:
                    raise E.FormatError(f"{path.name}: /action is a scalar, not (T, d)")
                T = int(f["action"].shape[0])
                for k, _ in SIGNALS:                    # F-241c: a group or a scalar where a signal (T, ...) belongs
                    if k in f and (not isinstance(f[k], H.Dataset) or len(f[k].shape) < 1):
                        raise E.FormatError(f"{path.name}: /{k} is " + ("a group" if not isinstance(f[k], H.Dataset) else "a scalar") +
                                            ", not a dataset (T, ...)")
                if "observations/images" in f:
                    if not isinstance(f["observations/images"], H.Group):
                        raise E.FormatError(f"{path.name}: /observations/images is a dataset, not a group of cameras")
                    for c in f["observations/images"].keys():
                        im = f["observations/images/" + c]
                        if not isinstance(im, H.Dataset) or len(im.shape) < 1:
                            raise E.FormatError(f"{path.name}: camera {c} is " + ("a group" if not isinstance(im, H.Dataset) else "a scalar") +
                                                ", not a dataset of frames (T, ...)")
                # the whole shape a signal has after its rows (and its width): (7, 7) and (14,) are not one signal
                sig = [(k, n, int(np.prod(f[k].shape[1:])), tuple(int(x) for x in f[k].shape[1:])) for k, n in SIGNALS if k in f]
                cams = sorted(f["observations/images"].keys()) if "observations/images" in f else []
                for k, n, d, _ in sig:
                    if f[k].shape[0] != T:
                        raise E.FormatError(f"{path.name}: {k} has {f[k].shape[0]} rows, action has {T}")
                for c in cams:
                    if f["observations/images/" + c].shape[0] != T:
                        raise E.FormatError(f"{path.name}: camera {c} has {f['observations/images/' + c].shape[0]} frames, action {T}")
            except (KeyError, TypeError, ValueError, OSError, AttributeError, IndexError) as x:   # F-241c: any other surprise names the file too
                if isinstance(x, E.OmxError):
                    raise
                raise E.FormatError(f"{path.name}: {type(x).__name__}: {x}") from x
            if self.cameras is None:
                self.cameras, self.signals = cams, sig
            elif cams != self.cameras or [s[:2] for s in sig] != [s[:2] for s in self.signals]:
                raise E.FormatError(f"{path.name} holds other cameras or signals than {self.files[0][1].name}")
            else:
                for (k, n, d, shape), (_, _, d0, shape0) in zip(sig, self.signals):
                    if shape != shape0:
                        raise E.FormatError(f"{path.name}: {k} is (T, {', '.join(map(str, shape))}) a frame, "
                                            f"{self.files[0][1].name}'s is (T, {', '.join(map(str, shape0))}): one shape a signal")
            self.lengths[e] = T
            sim = sim or bool(f.attrs.get("sim", False))
            compress = compress or bool(f.attrs.get("compress", False))
        self.sim, self.compress = sim, compress

    def _file(self, e: int):
        f = self._open.get(e)
        if f is None:
            if len(self._open) >= OPEN_FILES:
                old = next(iter(self._open))
                self._open.pop(old).close()
            path = dict(self.files)[e]
            f = self._open[e] = self._h5py.File(path, "r")
        return f

    def info(self) -> dict:
        return {"repo": self.root.name, "fps": self.fps, "robot": self.robot, "cameras": list(self.cameras), "license": None,
                "source_format": "aloha-hdf5", "sim": self.sim, "compress": self.compress, "episodes": len(self.files)}

    def _make_tables(self):
        import pyarrow as pa
        eps, frames = [], {"episode_index": [], "frame_index": [], "timestamp": [], "index": [], "task_index": []}
        vectors = {n: [] for _, n, _, _ in self.signals}
        at = 0
        for e, path in self.files:
            T = self.lengths[e]
            eps.append((e, T, path.name))
            frames["episode_index"].append(np.full(T, e, np.int64))
            frames["frame_index"].append(np.arange(T, dtype=np.int64))
            frames["timestamp"].append(np.arange(T, dtype=np.float64) / self.fps)
            frames["index"].append(np.arange(at, at + T, dtype=np.int64))
            frames["task_index"].append(np.zeros(T, np.int64))
            f = self._file(e)
            for k, n, d, _ in self.signals:
                vectors[n].append(np.asarray(f[k][()], np.float32).reshape(T, d))
            at += T
        cols = {k: pa.array(np.concatenate(v)) for k, v in frames.items()}
        for k, n, d, _ in self.signals:
            flat = np.concatenate(vectors[n]).reshape(-1)
            cols[n] = pa.FixedSizeListArray.from_arrays(pa.array(flat, pa.float32()), d)
        episodes = pa.table({"episode_index": pa.array([x[0] for x in eps], pa.int64()),
                             "length": pa.array([x[1] for x in eps], pa.int64()),
                             "task": pa.array([self.task] * len(eps), pa.string()),
                             "file": pa.array([x[2] for x in eps], pa.string())})
        tasks = pa.table({"task_index": pa.array([0], pa.int64()), "task": pa.array([self.task], pa.string())})
        self._tables = {"episodes": episodes, "frames": pa.table(cols), "tasks": tasks}

    def table(self, name: str):
        if self._tables is None:
            self._make_tables()
        if name not in self._tables:
            raise ValueError(f"no table {name!r} (episodes, frames, tasks)")
        return self._tables[name]

    def _images(self, camera: str, e: int):
        if camera not in self.cameras:
            raise ValueError(f"no camera {camera!r} (cameras: {', '.join(self.cameras)})")
        if e not in self.lengths:
            raise ValueError(f"no episode {e}")
        return self._file(e)["observations/images/" + camera]

    def _frame(self, ds, i: int) -> np.ndarray:
        img = np.asarray(ds[i]) if not self.compress else _jpeg(ds[i])
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError(f"a frame of {ds.name} is {img.dtype} {img.shape}, not uint8 (H, W, 3)")
        return img

    def frame_size(self, camera: str, episode: int):
        key = (camera, int(episode))
        if key not in self.shapes:
            ds = self._images(camera, int(episode))
            self.shapes[key] = tuple(ds.shape[1:3]) if not self.compress else self._frame(ds, 0).shape[:2]
        return self.shapes[key]

    def decode(self, camera: str, episodes, times) -> np.ndarray:
        n = len(times)
        h, w = self.frame_size(camera, int(episodes[0])) if n else (0, 0)
        out = np.empty((n, 3, h, w), np.uint8)
        for i, (e, t) in enumerate(zip(episodes, times)):
            e = int(e)
            ds = self._images(camera, e)
            k = int(min(max(round(float(t) * self.fps), 0), self.lengths[e] - 1))
            img = self._frame(ds, k)
            if img.shape[:2] != (h, w):
                raise ValueError(f"episode {e} of {camera} is {img.shape[1]}x{img.shape[0]}, not {w}x{h}: one call, one size")
            out[i] = img.transpose(2, 0, 1)
        return out

    def close(self):
        for f in self._open.values():
            f.close()
        self._open.clear()


class AlohaReader:
    """The reader plugin (kind "reader", caps own_frames): probe a folder, open it as an AlohaSource."""
    kind = "reader"
    name = NAME
    version = VERSION
    abi = 1
    caps = {"own_frames"}

    def __init__(self, fps: float = FPS, task: str | None = None, robot: str | None = None):
        self.fps, self.task, self.robot = float(fps), task, robot

    def probe(self, path: str) -> int:
        """90 for a folder whose first episode_<N>.hdf5 starts with HDF5's signature, else 0 (names and 8 bytes read)."""
        p = Path(path)
        if not p.is_dir():
            return 0
        try:
            files = episode_files(p)
            if not files:
                return 0
            with open(files[0][1], "rb") as fh:
                return 90 if fh.read(8) == _MAGIC else 0
        except OSError:
            return 0

    def open(self, path: str, options: dict | None = None) -> AlohaSource:
        o = dict(options or {})
        return AlohaSource(Path(path), float(o.get("fps", self.fps)), o.get("task", self.task), o.get("robot", self.robot))


def plugin(**options) -> AlohaReader:
    """The `omxcore.plugins` entry point's factory (cheap: h5py is imported when a folder is opened)."""
    return AlohaReader(**options)
