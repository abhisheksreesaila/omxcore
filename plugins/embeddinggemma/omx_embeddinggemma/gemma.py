"""EmbeddingGemma 2 over frames that are already on the GPU (robotics goal, M0 attempt 2; an example plugin since F-230).

sentence-transformers runs the model's image processor on the CPU: at 256-pixel frames that is 2.1 s per 64 frames, while
the processor's own torchvision path on the GPU takes 0.036 s. Every frame of a batch has the same size, so the text around
each image (the chat template's tokens) is the same: it is built once from the library's own preprocess and repeated.
`check()` compares the vectors with `model.encode` on the same frames.
"""
import numpy as np
import torch
from PIL import Image
from sentence_transformers import SentenceTransformer

MODEL = "google/embeddinggemma-2"


def load(tokens=70, device="cuda"):
    m = SentenceTransformer(MODEL, device=device, model_kwargs={"torch_dtype": torch.bfloat16},
                            config_kwargs={"audio_config": None})
    p = m[0].processor
    p.image_processor.max_soft_tokens = tokens
    p.video_processor.max_soft_tokens = tokens
    return m


def _template(m, h, w, video_frames=0):
    """The library's own features for one dummy input of this shape: everything but the pixels."""
    if video_frames:
        f = m.preprocess([{"video": np.zeros((video_frames, h, w, 3), np.uint8)}])
    else:
        f = m.preprocess([Image.fromarray(np.zeros((h, w, 3), np.uint8))])
    return f


@torch.no_grad()
def embed_images(m, frames, batch=64):
    """frames: uint8 tensor (N, 3, H, W) on the GPU, one size. Returns float32 (N, 768) L2-normalised, on the CPU."""
    n, _, h, w = frames.shape
    t = _template(m, h, w)
    ip = m[0].processor.image_processor
    out = []
    for i in range(0, n, batch):
        x = list(frames[i:i + batch])
        pv = ip(x, device=frames.device)
        k = len(x)
        feats = {"input_ids": t["input_ids"].to(frames.device).repeat(k, 1),
                 "attention_mask": t["attention_mask"].to(frames.device).repeat(k, 1),
                 "pixel_values": pv["pixel_values"], "image_position_ids": pv["image_position_ids"],
                 "num_images_per_sample": torch.ones(k, dtype=t["num_images_per_sample"].dtype, device=frames.device)}
        e = m(feats)["sentence_embedding"].float()
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out).numpy()


def embed_text(m, phrases):
    return m.encode(phrases, prompt_name="SearchQuery", normalize_embeddings=True)


def check(m, frames):
    """Max |cos - 1| between this path and model.encode on the same frames."""
    ours = embed_images(m, frames)
    ref = m.encode([Image.fromarray(f.permute(1, 2, 0).cpu().numpy()) for f in frames], normalize_embeddings=True)
    return float(np.max(np.abs(np.sum(ours * ref, axis=1) - 1)))
