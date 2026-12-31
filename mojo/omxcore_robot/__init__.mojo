"""omxcore_robot: robot data on the omxcore engine, a package on top of it (docs/design/robot-api.md 3.1, F-233, F-311).

    dataset.mojo          Dataset (tables, cameras, video refs, decoders, budget; reader-agnostic): frames, frames_at
    readers/lerobot.mojo  the built-in LeRobot v3 reader: open_lerobot fills a Dataset (LeRobotDataset: its old name)
    readers/reader.mojo   the reader plugin contract: a plugin's tables (Arrow C streams) into a Dataset (F-241); readers/
                          open_dataset(path, reader) picks the reader ("auto": the one that claims the path)
    export.mojo           the LeRobot v3 writer: export, export_moments, ExportResult (F-229)
    index.mojo            the moments index: MomentIndex (open, add, save, search), EmbedderInfo, SearchQuery (F-237)
    embed.mojo            the embed pipeline: embed, embed_into, EmbedOptions, EmbedStats, sample_times (F-239)
    errors.mojo           the error model (F-234), re-exported from the core's errors.mojo

In the core since F-309, as any field may need them: video/ (MP4, NVDEC, decoder plugins, colour), plugins.mojo (the registry),
json.mojo and trust.mojo (which files a dataset may open).

Only the core's public names are used, and imports point down (scripts/check_robot_layers.py). The names below are the robot public
surface. For one release the bundle build/omxcore.mojoc offers them as `omxcore.robot` (scripts/build_mojo_pkg.sh).
"""
from omxcore.video.mp4 import Mp4Video, open_mp4_video
from omxcore.video.nvdec import VideoDecoder, nvdec_available
from omxcore.video.decode import decode_frames
from omxcore.video.decoder import FrameDecoder, choose_decoder, engine_context, on_gpu, memory_budget, CPU_DECODER_HINT
from omxcore.json import parse_json, JsonDoc
from .dataset import Dataset, frames, frames_at, windows
from omxcore.asof import asof_windows, asof_join, AsofSpec, ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST
from .readers.lerobot import LeRobotDataset, open_lerobot
from .readers import open_dataset, read_mcap_topic, register_readers
from .export import export, export_moments, ExportResult
from .index import MomentIndex, EmbedderInfo, SearchQuery, parse_embedder
from .embed import embed, embed_into, EmbedOptions, EmbedStats, sample_times
from .loader import (Loader, LoaderOptions, LoaderBatch, BatchTensor, LOADER_DTYPE_F32, LOADER_DTYPE_BF16,
                     LOADER_DTYPE_I64, LOADER_DTYPE_F64, LOADER_DTYPE_BOOL)
