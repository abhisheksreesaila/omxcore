"""omxcore.robot: robot data in the engine (docs/design/robot-api.md 3.1, F-233).

    dataset.mojo          Dataset (tables, cameras, video refs, decoders, budget; reader-agnostic): frames, frames_at
    readers/lerobot.mojo  the built-in LeRobot v3 reader: open_lerobot fills a Dataset (LeRobotDataset: its old name)
    readers/reader.mojo   the reader plugin contract: a plugin's tables (Arrow C streams) into a Dataset (F-241); readers/
                          open_dataset(path, reader) picks the reader ("auto": the one that claims the path)
    video/mp4.mojo        the MP4 container: Mp4Video, open_mp4_video
    video/nvdec.mojo      NVIDIA's hardware decoder (NVDEC): VideoDecoder, nvdec_available
    video/decoder.mojo    the one decode path over any decoder (NVDEC or a decoder plugin): FrameDecoder, choose_decoder (F-240)
    video/plan.mojo       the decode plan every decoder runs (wanted frames, keyframe seeks)
    video/colour.mojo     the colour (matrix, range) a stream states: AV1 (av1.mojo), H.264 and HEVC (h26x.mojo), over bits.mojo
    video/convert.mojo    YUV 4:2:0 -> planar RGB on the GPU and the CPU (one formula)
    video/decode.mojo     the decode verb: decode_frames
    export.mojo           the LeRobot v3 writer: export, export_moments, ExportResult (F-229)
    index.mojo            the moments index: MomentIndex (open, add, save, search), EmbedderInfo, SearchQuery (F-237)
    embed.mojo            the embed pipeline: embed, embed_into, EmbedOptions, EmbedStats, sample_times (F-239)
    json.mojo             private: the small JSON reader (parse_json, JsonDoc)
    trust.mojo            private: which files a dataset may open (FileTrust, F-227 S1)
    errors.mojo           the error model (F-234), re-exported from the core's errors.mojo

Dependencies point down docs/design/robot-api.md's diagram (scripts/check_robot_layers.py). The names below are the robot
public surface; `from omxcore import ...` re-exports them for one release.
"""
from .video.mp4 import Mp4Video, open_mp4_video
from .video.nvdec import VideoDecoder, nvdec_available
from .video.decode import decode_frames
from .video.decoder import FrameDecoder, choose_decoder, engine_context, on_gpu, memory_budget, CPU_DECODER_HINT
from .json import parse_json, JsonDoc
from .dataset import Dataset, frames, frames_at, windows
from ..asof import asof_windows, asof_join, AsofSpec, ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST
from .readers.lerobot import LeRobotDataset, open_lerobot
from .readers import open_dataset, read_mcap_topic
from .export import export, export_moments, ExportResult
from .index import MomentIndex, EmbedderInfo, SearchQuery, parse_embedder
from .embed import embed, embed_into, EmbedOptions, EmbedStats, sample_times
from .loader import (Loader, LoaderOptions, LoaderBatch, BatchTensor, LOADER_DTYPE_F32, LOADER_DTYPE_BF16,
                     LOADER_DTYPE_I64, LOADER_DTYPE_F64, LOADER_DTYPE_BOOL)
