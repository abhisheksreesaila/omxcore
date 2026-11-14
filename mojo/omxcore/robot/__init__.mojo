"""omxcore.robot: robot data in the engine (docs/design/robot-api.md 3.1, F-233).

    dataset.mojo          Dataset (tables, cameras, video refs, decoders, budget; reader-agnostic): frames, frames_at
    readers/lerobot.mojo  the built-in LeRobot v3 reader: open_lerobot fills a Dataset (LeRobotDataset: its old name)
    video/mp4.mojo        the MP4 container: Mp4Video, open_mp4_video
    video/nvdec.mojo      NVIDIA's hardware decoder (NVDEC): VideoDecoder, nvdec_available
    video/convert.mojo    NV12 -> planar RGB on the GPU (nv12_to_rgb_kernel)
    video/decode.mojo     the decode verb: decode_frames
    export.mojo           the LeRobot v3 writer: export, export_moments, ExportResult (F-229)
    index.mojo            the moments index: MomentIndex (open, add, save, search), EmbedderInfo, SearchQuery (F-237)
    embed.mojo            the embed pipeline: embed, embed_into, EmbedOptions, EmbedStats, sample_times (F-239)
    json.mojo             private: the small JSON reader (parse_json, JsonDoc)
    trust.mojo            private: which files a dataset may open (FileTrust, F-227 S1)
    errors.mojo           the error model (F-234)

Dependencies point down docs/design/robot-api.md's diagram (scripts/check_robot_layers.py). The names below are the robot
public surface; `from omxcore import ...` re-exports them for one release.
"""
from .video.mp4 import Mp4Video, open_mp4_video
from .video.nvdec import VideoDecoder, nvdec_available
from .video.decode import decode_frames
from .json import parse_json, JsonDoc
from .dataset import Dataset, frames, frames_at
from .readers.lerobot import LeRobotDataset, open_lerobot
from .export import export, export_moments, ExportResult
from .index import MomentIndex, EmbedderInfo, SearchQuery, parse_embedder
from .embed import embed, embed_into, EmbedOptions, EmbedStats, sample_times
