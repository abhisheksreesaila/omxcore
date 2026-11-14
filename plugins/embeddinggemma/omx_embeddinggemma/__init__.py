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
plus, for this plugin, `embed_dataset(ds, episodes, fps)` -> (moments table, stats): the robot pipeline (frames decoded
by the engine, resized, embedded) that `python -m omxcore.robot embed` runs.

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
        import torch
        from . import gemma
        x = frames if isinstance(frames, torch.Tensor) else torch.as_tensor(frames, device=self.device)
        return np.ascontiguousarray(gemma.embed_images(self.model, x.to(self.device)), dtype=np.float32)

    def embed_text(self, texts) -> np.ndarray:
        from . import gemma
        return np.ascontiguousarray(gemma.embed_text(self.model, list(texts)), dtype=np.float32)

    def embed_dataset(self, ds, episodes=None, fps: float = 1.0, camera=None, log=print):
        from .embedding import embed
        return embed(ds, episodes, fps=fps, camera=camera, model=self.model, log=log)


def plugin(**kwargs) -> EmbeddingGemma:
    """The entry point omxcore calls (`omxcore.plugins` = `omx_embeddinggemma:plugin`; also `omxcore.embedders`)."""
    return EmbeddingGemma(**kwargs)
