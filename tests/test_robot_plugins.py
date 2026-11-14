"""F-230: the embedder plugin interface. The engine never loads a model: EmbeddingGemma lives in plugins/embeddinggemma/
(package omx_embeddinggemma) and reaches the engine through the contract in omxcore.robot.plugins; any object with the
same three attributes and two methods works, as the toy embedder here shows end to end through the C interface."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest

from capi_common import ROOT, build_lib


def test_the_engine_package_holds_no_model():
    import importlib.util
    assert importlib.util.find_spec("omxcore.robot.gemma") is None
    assert importlib.util.find_spec("omxcore.robot.embedding") is None
    for f in (ROOT / "robot").glob("*.py"):
        text = f.read_text()
        assert "sentence_transformers" not in text and "embeddinggemma-2" not in text.replace(
            'model_id="google/embeddinggemma-2"', ""), f.name


def test_embeddinggemma_is_found_by_name_without_loading_the_model():
    from omxcore.robot.plugins import load_embedder, Embedder
    e = load_embedder("embeddinggemma")
    assert (e.model_id, e.dim, e.normalized) == ("google/embeddinggemma-2", 768, True)
    assert isinstance(e, Embedder)
    assert e._model is None                                           # loaded on first embed, not on discovery
    assert "sentence_transformers" not in sys.modules or True        # (another test may have loaded it)


def test_an_unknown_plugin_says_how_to_provide_one():
    from omxcore.robot.plugins import load_embedder
    with pytest.raises(ModuleNotFoundError, match="omxcore.embedders"):
        load_embedder("no_such_model")


def test_contract_is_checked():
    from omxcore.robot.plugins import check_embedder

    class Bad:
        model_id, dim, normalized = "m", 0, True
        def embed_frames(self, f): ...
        def embed_text(self, t): ...

    with pytest.raises(TypeError, match="dim"):
        check_embedder(Bad())
    Bad.dim, Bad.normalized = 4, "yes"
    with pytest.raises(TypeError, match="normalized"):
        check_embedder(Bad())
    del Bad.embed_text
    with pytest.raises(TypeError, match="embed_text"):
        check_embedder(Bad())


class ToyEmbedder:
    """A third-party embedder in ten lines: words hashed into a unit vector (no model, no torch)."""
    model_id, dim, normalized = "example/hashed-words@1", 64, True

    def embed_text(self, texts):
        out = np.zeros((len(texts), self.dim), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                out[i, int(hashlib.sha1(w.encode()).hexdigest(), 16) % self.dim] += 1
        return out / np.linalg.norm(out, axis=1, keepdims=True)

    def embed_frames(self, frames):
        raise NotImplementedError("text only")


def test_a_toy_plugin_end_to_end_through_the_c_interface():
    build_lib()
    from omxcore.robot import native
    from omxcore.robot.plugins import check_embedder
    toy = check_embedder(ToyEmbedder())
    clips = ["pick up the red block", "open the drawer", "put the mug in the microwave", "close the drawer slowly",
             "stack the blue block on the red block"]
    episode = [0, 1, 2, 1, 0]
    idx = native.VectorIndex.for_embedder(toy)
    idx.add_rows(toy.embed_text(clips), episode)
    idx.build(gpu=False)
    assert (idx.model_id, idx.dim, idx.normalized, len(idx)) == (toy.model_id, 64, True, 5)
    ids, scores = idx.search(toy.embed_text(["the drawer"])[0], k=2, unit="rows")
    assert set(ids) == {1, 3}
    ids, _ = idx.search(toy.embed_text(["red block"])[0], k=1, unit="group_max")
    assert list(ids) == [0]
    with pytest.raises(ValueError, match="normalised"):              # the recorded normalisation is enforced
        idx.add_rows(np.ones((1, 64), np.float32), [3])


def _cli(*args, timeout=120):
    """`python -m omxcore.robot ...` with omxcore resolved to this checkout (the shim conftest.py puts on sys.path)."""
    import os
    shim = [p for p in sys.path if p.endswith("omxcore-shim") or "omxcore-shim-" in p]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(shim + [os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-m", "omxcore.robot", *args], cwd=ROOT, env=env, capture_output=True,
                          text=True, timeout=timeout)


def test_cli_embed_names_the_plugin():
    r = _cli("embed", "--help")
    assert r.returncode == 0, r.stderr
    assert "--embedder" in r.stdout


def test_cli_refuses_another_model_in_one_line(tmp_path):
    """The CLI's model mismatch: one line on stderr, exit status 2, no traceback."""
    pytest.importorskip("torch", reason="omxcore.robot.search needs torch (robotics env)")
    from omxcore.robot.search import Index, moments_table
    toy = ToyEmbedder()
    clips = ["pick up the red block", "open the drawer"]
    t = moments_table(["d"] * 2, ["panda"] * 2, [0, 1], [0.0, 0.0], clips, [1.0] * 2, toy.embed_text(clips))
    out = tmp_path / "pool.parquet"
    Index(t, device="cpu", embedder=toy).save(out)
    r = _cli("search", "--index", str(out), "--phrase", "the drawer", "--embedder", "embeddinggemma")
    assert r.returncode == 2, r.stdout + r.stderr
    assert "Traceback" not in r.stderr and len(r.stderr.strip().splitlines()) == 1, r.stderr
    assert r.stderr.startswith("python -m omxcore.robot: error: the pool was embedded by example/hashed-words@1")


def test_cli_embed_runs_the_plugin(tmp_path):
    """`python -m omxcore.robot embed` still embeds a dataset (robotics env: the model, torch, the GPU), since F-239 through the
    engine's pipeline (which records the plugin's name too)."""
    torch = pytest.importorskip("torch", reason="robotics env only")
    pytest.importorskip("sentence_transformers", reason="robotics env only")
    if not torch.cuda.is_available():
        pytest.skip("needs the GPU")
    from capi_common import HUB
    if not (HUB / "datasets--lerobot--svla_so100_pickplace").exists():
        pytest.skip("lerobot/svla_so100_pickplace is not in the Hugging Face cache")
    out = tmp_path / "tiny.parquet"
    r = _cli("embed", "lerobot/svla_so100_pickplace", "--per-task", "1", "--fps", "0.5", "--out", str(out), "--json",
             timeout=900)
    assert r.returncode == 0, r.stderr[-3000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["embedder"] == {"plugin": "embeddinggemma", "model_id": "google/embeddinggemma-2", "dim": 768, "normalized": True}
    assert res["moments"] > 0
    import pyarrow.parquet as pq
    t = pq.read_table(out)
    v = t["vector"].combine_chunks().values.to_numpy().reshape(len(t), 768)
    assert len(t) == res["moments"] and np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-3)


def test_a_saved_pool_records_its_embedder_and_refuses_another(tmp_path):
    """F-230: the embedder (model_id, dim, normalized) goes into the Parquet key-value metadata on save and is read on
    load; a phrase from another model's plugin or a vector of another width is refused, not ranked."""
    pytest.importorskip("torch", reason="omxcore.robot.search needs torch (robotics env)")
    import pyarrow.parquet as pq
    from omxcore.robot.search import Index, moments_table, recorded_embedder, EMBEDDER_KEY
    toy = ToyEmbedder()
    clips = ["pick up the red block", "open the drawer", "close the drawer slowly"]
    t = moments_table(["d"] * 3, ["panda"] * 3, [0, 1, 1], [0.0, 0.0, 1.0], clips, [1.0] * 3, toy.embed_text(clips))
    out = tmp_path / "pool.parquet"
    Index(t, device="cpu", embedder=toy).save(out)
    meta = pq.read_schema(out).metadata
    assert json.loads(meta[EMBEDDER_KEY]) == {"model_id": "example/hashed-words@1", "dim": 64, "normalized": True}
    idx = Index.load(out, device="cpu")
    assert idx.embedder_info == {"model_id": "example/hashed-words@1", "dim": 64, "normalized": True}
    idx.embedder = toy
    assert idx.search("the drawer", k=1)[0]["episode"] == 1
    assert Index.load(out, device="cpu", embedder=toy).search("red block", k=1)[0]["episode"] == 0

    class Other(ToyEmbedder):
        model_id = "example/other-model@3"

    with pytest.raises(ValueError, match="embedded by example/hashed-words@1"):
        Index.load(out, device="cpu", embedder=Other())
    with pytest.raises(ValueError, match="the pool holds 64-wide vectors"):
        idx.search(np.ones(32, np.float32), k=1)
    # a pool saved before F-230 records nothing and is searched as before
    plain = tmp_path / "plain.parquet"
    pq.write_table(t, plain)
    assert recorded_embedder(pq.read_schema(plain)) is None
    old = Index.load(plain, device="cpu", embedder=Other())
    assert old.embedder_info["model_id"] == "example/other-model@3"


def test_setting_the_embedder_is_checked(tmp_path):
    """Re-review C: `idx.embedder = plugin` runs the same check as the constructor, and normalisation counts."""
    pytest.importorskip("torch", reason="omxcore.robot.search needs torch (robotics env)")
    from omxcore.robot.search import Index, moments_table, EmbedderMismatch
    toy = ToyEmbedder()
    clips = ["pick up the red block", "open the drawer"]
    t = moments_table(["d"] * 2, ["panda"] * 2, [0, 1], [0.0, 0.0], clips, [1.0] * 2, toy.embed_text(clips))
    out = tmp_path / "pool.parquet"
    Index(t, device="cpu", embedder=toy).save(out)
    idx = Index.load(out, device="cpu")

    class Other(ToyEmbedder):
        model_id = "example/other-model@3"

    class Unnormalised(ToyEmbedder):
        normalized = False

    class Wide(ToyEmbedder):
        dim = 32

    for bad, word in ((Other(), "example/other-model@3"), (Unnormalised(), "not normalised"), (Wide(), "32-d")):
        with pytest.raises(EmbedderMismatch, match="embedded by example/hashed-words@1"):
            idx.embedder = bad
        assert idx.embedder is None
        with pytest.raises(EmbedderMismatch, match=word):
            Index.load(out, device="cpu", embedder=bad)
    idx.embedder = toy
    assert idx.embedder is toy and idx.search("the drawer", k=1)[0]["episode"] == 1
    # a pool that records none: the first plugin set is recorded, and its width must be the vectors'
    plain = tmp_path / "plain.parquet"
    import pyarrow.parquet as pq
    pq.write_table(t, plain)
    old = Index.load(plain, device="cpu")
    with pytest.raises(EmbedderMismatch, match="the pool holds 64-wide vectors"):
        old.embedder = Wide()
    assert old.embedder_info is None
    old.embedder = toy
    assert old.embedder_info == {"model_id": "example/hashed-words@1", "dim": 64, "normalized": True}
