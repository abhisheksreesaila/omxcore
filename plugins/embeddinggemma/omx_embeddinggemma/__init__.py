"""omx_embeddinggemma: an example embedder plugin for omxcore (F-230; docs/c-api.md, "Embedder plugins").

The engine never loads a model (ADR 0001). This package owns one, Google's EmbeddingGemma 2, and hands the engine
float32 rows; the engine records the plugin's metadata with them:

    model_id    "google/embeddinggemma-2"
    dim         768
    normalized  True    (every vector has unit length: the engine's dot product is the cosine)

The contract is three attributes and two methods (`omxcore.robot.plugins.Embedder`):
    embed_frames(frames) -> float32 (n, dim)    frames: uint8 (n, 3, H, W), a torch CUDA tensor or anything
                                                 with __cuda_array_interface__ / a NumPy array
    embed_text(texts)    -> float32 (n, dim)
`embed_frames` takes the frames at the size the engine decodes them and resizes them on the GPU itself (longest side 256,
the model's 70-token budget): the preprocessing is the plugin's, the pipeline the engine's (F-239: `ds.embed("embeddinggemma")`
samples, decodes, batches and calls this table, device frames in). `embed_dataset(ds, episodes, fps)` -> (moments table,
stats) is kept for callers of F-230 and runs that same engine pipeline.

Install beside omxcore (`pip install plugins/embeddinggemma`) and the engine finds it through the `omxcore.plugins`
entry point (`omxcore.robot.plugins.get("embedder", "embeddinggemma")`; the older `omxcore.embedders` group is declared too,
for omxcore before F-238); in a source checkout `omxcore.robot.plugins` finds it in plugins/ without installing.
"""
from __future__ import annotations

import numpy as np

MODEL_ID = "google/embeddinggemma-2"
DIM = 768


class EmbeddingGemma:
    kind = "embedder"                       # the plugin registry's facts (F-238, omxcore.robot.plugins)
    name = "embeddinggemma"
    version = "0.1.0"
    abi = 1
    caps = frozenset({"text", "device_input", "host_input"})
    model_id = MODEL_ID
    dim = DIM
    normalized = True

    def __init__(self, tokens: int = 70, device: str = "cuda", model=None):
        self.tokens, self.device, self._model = tokens, device, model

    @property
    def model(self):
        """The sentence-transformers model, loaded on first use (so describing the plugin stays light)."""
        if self._model is None:
            from . import gemma
            self._model = gemma.load(tokens=self.tokens, device=self.device)
        return self._model

    def embed_frames(self, frames) -> np.ndarray:
        """uint8 (n, 3, H, W) frames (a torch tensor, anything with __cuda_array_interface__, or a NumPy array), resized to a
        longest side of 256 on the GPU, embedded: float32 (n, 768), unit length."""
        import torch
        from . import gemma
        x = frames if isinstance(frames, torch.Tensor) else torch.as_tensor(frames, device=self.device)
        x = gemma.resize(x.to(self.device))
        return np.ascontiguousarray(gemma.embed_images(self.model, x), dtype=np.float32)

    def embed_text(self, texts) -> np.ndarray:
        from . import gemma
        return np.ascontiguousarray(gemma.embed_text(self.model, list(texts)), dtype=np.float32)

    def embed_dataset(self, ds, episodes=None, fps: float = 1.0, camera=None, log=print):
        """F-230's entry, kept: the engine's embed pipeline (`ds.embed(self, ...)`) over a `robot.open` Dataset (a reference
        dataset is opened natively from its folder). Returns (the moments table, stats) as before."""
        import pyarrow as pa
        import omxcore.robot as robot
        native = ds if isinstance(ds, robot.Dataset) else robot.open(ds.root)
        name = getattr(ds, "repo", None) or native.repo
        idx = native.embed(self, fps=fps, camera=camera, episodes=episodes, dataset=name)
        t = idx.table
        cols = {c: (t[c].cast(pa.string()) if pa.types.is_dictionary(t[c].type) else t[c]) for c in t.column_names}
        st = idx.stats[name]
        if log:
            log(f"  {name}: {st['frames']} moments of {st['episodes']} episodes in {st['wall_s']} s")
        return pa.table(cols), {k: st[k] for k in ("frames", "decode_s", "embed_s", "wall_s")}


def plugin(**kwargs) -> EmbeddingGemma:
    """The entry point omxcore calls (`omxcore.plugins` = `omx_embeddinggemma:plugin`; also `omxcore.embedders`)."""
    return EmbeddingGemma(**kwargs)
