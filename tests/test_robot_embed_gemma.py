"""F-239: EmbeddingGemma (plugins/embeddinggemma, a Python plugin) through the engine's embed pipeline equals its old Python path.

The old path is F-230's `omx_embeddinggemma.embedding.embed` (removed by F-239), written out here as the oracle: per episode the
reference's sample times, the frames, the plugin's resize, and `gemma.embed_images` over the batch. The engine's pipeline
(`ds.embed("embeddinggemma")`) samples, decodes and batches itself and hands the plugin device frames (it declares
`device_input`); the plugin's `embed_frames` now resizes. With the same frames in (the engine's NVDEC frames given to the old
algorithm) the moments tables are equal and the vectors equal within float32 rounding (measured: bit for bit). With the old path's
own torchcodec frames the moments table is equal too, and the vectors agree (cosine > 0.999) wherever the two decoders give the
same frame; on SO-100 episodes 1-3 torchcodec returns a neighbouring frame at every sample time (mean |diff| 2.5-5 / 255: F-227's
timestamp-boundary difference between the decoders, docs/lessons.md), so those rows are reported, not compared. Robotics env (the model, torch), the GPU, a small subset of
SO-100 pick-place (6 episodes at 0.5 fps) so it stays a few seconds after the model loads.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch", reason="robotics env (torch, sentence-transformers)")
pytest.importorskip("sentence_transformers", reason="robotics env")

from capi_common import build_lib, so100_root

SO100 = "lerobot/svla_so100_pickplace"
EPISODES = [0, 1, 2, 3, 4, 5]
FPS = 0.5


@pytest.fixture(scope="module")
def gemma():
    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    if so100_root() is None:
        pytest.skip(f"{SO100} is not in the Hugging Face cache")
    build_lib()
    import omxcore.robot as robot
    from omxcore.robot import _lib
    if not _lib.nvdec_available():
        pytest.skip("needs NVDEC")
    plugin = robot.plugins.get("embedder", "embeddinggemma")
    _ = plugin.model                                                   # load once for the module
    return robot, plugin


def _old_path(robot, plugin, decode):
    """F-230's embed(), with `decode(episode, times)` giving the frames (uint8 (n, 3, H, W) on the GPU)."""
    from omx_embeddinggemma import gemma
    from omxcore.robot._ref.decode import sample_times
    ds = robot.open(SO100)
    cols = {k: [] for k in ("dataset", "robot", "episode", "t", "task", "seconds")}
    buf, vecs = [], []
    for e in EPISODES:
        r = ds.episode(e)
        ts = sample_times(r["seconds"], FPS)
        buf.append(gemma.resize(decode(ds, e, ts)))
        for k, v in (("dataset", SO100), ("robot", ds.robot), ("episode", e), ("task", r["task"]), ("seconds", r["seconds"])):
            cols[k] += [v] * len(ts)
        cols["t"] += ts
    vecs = gemma.embed_images(plugin.model, torch.cat(buf))
    return cols, vecs


def _table(idx):
    t = idx.table
    cols = {c: t[c].to_pylist() for c in ("dataset", "robot", "episode", "t", "task", "seconds")}
    v = np.asarray(t["vector"].combine_chunks().values, np.float32).reshape(len(t), -1)
    return cols, v


def test_embeddinggemma_through_the_engine_equals_its_old_path(gemma):
    robot, plugin = gemma
    ds = robot.open(SO100)
    idx = ds.embed(plugin, episodes=EPISODES, fps=FPS)
    st = idx.stats[SO100]
    assert st["on_device"] is True                                    # device frames: the plugin declares device_input
    assert idx.embedder == {"model_id": "google/embeddinggemma-2", "dim": 768, "normalized": True, "plugin": "embeddinggemma",
                            "plugin_version": plugin.version}
    cols, v = _table(idx)
    same_cols, same = _old_path(robot, plugin, lambda d, e, ts: d.decode(e, ts, device="cuda").torch())
    assert cols == same_cols
    assert np.abs(v - same).max() <= 1e-6, np.abs(v - same).max()     # same frames in: float32 rounding
    from omxcore.robot._ref.dataset import open_lerobot
    from omxcore.robot._ref.decode import frames as ref_frames
    ref = open_lerobot(SO100)
    mad = []

    def torchcodec(d, e, ts):
        x = ref_frames(ref, e, ts)
        mad.extend((x.float() - d.decode(e, ts, device="cuda").torch().float()).abs().mean(dim=(1, 2, 3)).cpu().tolist())
        return x

    ref_cols, old = _old_path(robot, plugin, torchcodec)
    assert ref_cols == cols
    cos = np.sum(v * old, axis=1)
    same_frame = np.asarray(mad) < 0.5
    print(f"engine pipeline vs the old path: same frames max |dv| {np.abs(v - same).max():.2e}; torchcodec frames: "
          f"{same_frame.sum()} of {len(cos)} rows the same frame, min cos {cos[same_frame].min():.6f} there, {cos.min():.4f} overall; "
          f"{st['frames']} frames, decode {st['decode_s']} s, embed {st['embed_s']} s")
    assert same_frame.sum() >= len(cos) // 3 and cos[same_frame].min() > 0.999, cos[same_frame].min()


def test_embed_dataset_keeps_its_f230_shape(gemma):
    """`plugin.embed_dataset(ds, episodes, fps)` (F-230's entry) runs the engine's pipeline and returns (moments table, stats)."""
    robot, plugin = gemma
    from omxcore.robot._ref.dataset import open_lerobot
    t, stats = plugin.embed_dataset(open_lerobot(SO100), EPISODES[:2], fps=FPS, log=None)
    assert t.column_names == ["dataset", "robot", "episode", "t", "task", "seconds", "vector"]
    assert set(t["dataset"].to_pylist()) == {SO100} and set(stats) == {"frames", "decode_s", "embed_s", "wall_s"}
    assert stats["frames"] == len(t) > 0
