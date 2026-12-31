"""F-251: Zero-copy GPU / CPU streaming training `DataLoader` (`omx_loader`, `ds.loader`).

Streams shuffled or sequential policy training batches directly from a `Dataset`:
  1. Filters anchor frames by optional episode allowlist and SQL `where` predicate (`where_mask` or `IN (SELECT ...)` over
     `episodes` / `tasks` / `moments`).
  2. Permutes anchor frames deterministically per `(seed, epoch)` via SplitMix64 Fisher-Yates (zero host table copies).
  3. Expands per-camera, `state`, and `action` `delta_timestamps` horizons (`ASOF_NEAREST` / `ASOF_BACKWARD` / `ASOF_FORWARD`,
     optional `tolerance_sec`) with LeRobot episode-boundary clamping and `pad_mask` / `<key>_is_pad`.
  4. Deduplicates repeated `(episode, frame)` steps within each batch, decodes unique frames per MP4 file in monotonic GOP
     runs through the loader's own isolated `FrameDecoder` LRU pool, and runs fused `crop + align_corners=False bilinear resize +
     normalize (uint8 -> float32/bfloat16 CHW)` (`convert.mojo`) on GPU or CPU.
  5. Prefetches up to `prefetch` batches ahead on a dedicated background `pthread` (`start_pool()` + isolated `DeviceContext`
     and `FrameDecoder` cache: zero shared mutable state with `Dataset`), bounded up front by `gpu_budget` (`OMX_E_BUDGET`).
"""
from omxcore.addr import ptr_at
from std.collections import Dict
from std.ffi import c_int, external_call
from std.math import ceildiv
from std.memory import ArcPointer, Pointer
from std.memory.alloc import unsafe_alloc
from max.gpu.host import DeviceContext, DeviceBuffer
from omxcore.table import Table, SharedTable, INT, FLOAT, F32_COLUMN, VECTOR, TIMESTAMP
from omxcore.bind import Catalog
from omxcore.sql import SqlQuery, parse_query, query_files, SET_NONE, EXPLAIN_NONE, lower_ascii
from omxcore.sqlquery import sql
from omxcore.vecsql import where_mask
from omxcore.job import SERIAL, THREADS
from omxcore.gpu_turn import gpu_turn
from omxcore.fan import start_thread
from omxcore.threads import start_pool, join_thread
from omxcore.gpu import gpu_available, human_bytes
from omxcore.gpu_age import old_gpu_note
from omxcore.asof import ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST
from .dataset import Dataset, MAX_DECODERS, OwnSource, own_frames_from_source
from .index import DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU
from omxcore.trust import FileTrust, reword, close_quietly
from omxcore.video.nvdec import nvdec_available
from omxcore.video.decoder import FrameDecoder, OpenDecoders, DecoderSource, frames_side_by_side, splits_a_file, decoder_bytes, PART_ROWS, LOADER_PART_ROWS, cpu_context, engine_context, host_context, on_gpu, memory_budget, check_decoder_name
from omxcore.video.convert import (DTYPE_F32, DTYPE_BF16, pack_f32_pair, rgb_transform_kernel, rgb_transform_cpu, GPU_BLOCK)
from omxcore.errors import fail, budget_fail, code_of, OMX_E_ARG, OMX_E_FORMAT, OMX_E_NO_GPU, OMX_E_BUDGET

comptime LOADER_DTYPE_F32 = 0
comptime LOADER_DTYPE_BF16 = 1
comptime LOADER_DTYPE_I64 = 2
comptime LOADER_DTYPE_F64 = 3
comptime LOADER_DTYPE_BOOL = 4

comptime DEFAULT_LOADER_BATCH = 32
comptime MAX_LOADER_BATCH = 65536
comptime DEFAULT_LOADER_PREFETCH = 2
comptime MAX_LOADER_PREFETCH = 16
comptime MAX_LOADER_DELTAS = 4096
comptime MAX_LOADER_SIDE = 16384

comptime _DecP = Pointer[FrameDecoder, MutAnyOrigin]
comptime _BatchP = Pointer[LoaderBatch, MutAnyOrigin]
comptime _U8P = Pointer[UInt8, MutAnyOrigin]
comptime _I64P = Pointer[Int64, MutAnyOrigin]
comptime _F64P = Pointer[Float64, MutAnyOrigin]
comptime _F32P = Pointer[Float32, MutAnyOrigin]


struct LoaderOptions(Copyable, Movable):
    var batch_size: Int
    var has_cameras: Bool
    var cameras: List[String]
    var cam_deltas: List[List[Float64]]
    var has_state: Bool
    var state_col: String
    var state_deltas: List[Float64]
    var has_action: Bool
    var action_col: String
    var action_deltas: List[Float64]
    var has_crop: Bool
    var crop_y: Int
    var crop_x: Int
    var crop_h: Int
    var crop_w: Int
    var resize_h: Int
    var resize_w: Int
    var dtype: Int
    var mean0: Float32
    var mean1: Float32
    var mean2: Float32
    var std0: Float32
    var std1: Float32
    var std2: Float32
    var has_episodes: Bool
    var episodes: List[Int]
    var where_sql: String
    var shuffle: Bool
    var seed: UInt64
    var drop_last: Bool
    var prefetch: Int              # 0: synchronous (no worker thread), 1..16: background ring slots (default 2)
    var device: Int                # DEVICE_AUTO (-1), DEVICE_CPU (0), DEVICE_GPU (1)
    var budget: Int                # -1: memory_budget(ctx)
    var has_tol: Bool
    var tol_s: Float64
    var direction: Int             # ASOF_NEAREST (default), ASOF_BACKWARD, ASOF_FORWARD
    var decoder: String            # "": dataset's decoder

    def __init__(out self):
        self.batch_size = DEFAULT_LOADER_BATCH
        self.has_cameras = False
        self.cameras = List[String]()
        self.cam_deltas = List[List[Float64]]()
        self.has_state = True
        self.state_col = String()
        self.state_deltas = List[Float64]()
        self.has_action = True
        self.action_col = String()
        self.action_deltas = List[Float64]()
        self.has_crop = False
        self.crop_y = 0
        self.crop_x = 0
        self.crop_h = 0
        self.crop_w = 0
        self.resize_h = 0
        self.resize_w = 0
        self.dtype = LOADER_DTYPE_F32
        self.mean0 = 0.0
        self.mean1 = 0.0
        self.mean2 = 0.0
        self.std0 = 1.0
        self.std1 = 1.0
        self.std2 = 1.0
        self.has_episodes = False
        self.episodes = List[Int]()
        self.where_sql = String()
        self.shuffle = False
        self.seed = 0
        self.drop_last = False
        self.prefetch = DEFAULT_LOADER_PREFETCH
        self.device = DEVICE_AUTO
        self.budget = -1
        self.has_tol = False
        self.tol_s = 0.0
        self.direction = ASOF_NEAREST
        self.decoder = String()


struct BatchTensor(Movable):
    """One named contiguous tensor inside a `LoaderBatch`, backed by a `DeviceBuffer[DType.uint8]` on GPU or host CPU."""
    var name: String
    var buf: DeviceBuffer[DType.uint8]
    var dtype: Int                 # LOADER_DTYPE_*
    var byte_len: Int
    var shape: List[Int]

    def __init__(out self, name: String, var buf: DeviceBuffer[DType.uint8], dtype: Int, byte_len: Int, var shape: List[Int]):
        self.name = name
        self.buf = buf^
        self.dtype = dtype
        self.byte_len = byte_len
        self.shape = shape^

    def ptr(self) -> Int:
        return Int(self.buf.unsafe_ptr())


struct LoaderBatch(Movable):
    """One materialized batch of `batch_size` anchors across all requested cameras, state/action horizons, pad masks, and metadata."""
    var batch_size: Int
    var gpu: Bool
    var device_id: Int
    var tensors: List[BatchTensor]

    def __init__(out self, batch_size: Int, gpu: Bool, device_id: Int = 0):
        self.batch_size = batch_size
        self.gpu = gpu
        self.device_id = device_id
        self.tensors = List[BatchTensor]()

    def find(self, name: String) -> Int:
        for i in range(len(self.tensors)):
            if self.tensors[i].name == name:
                return i
        return -1

    def index_of(self, name: String) -> Int:
        return self.find(name)


# ---- isolated decoder pool (owned by worker or sync loader; zero shared mutable state with Dataset) -------------------

struct _DecoderPool(DecoderSource, Movable):
    var repo: String
    var trust: FileTrust
    var cameras: List[String]
    var cam_h: List[Int]
    var cam_w: List[Int]
    var ep_index: Dict[Int, Int]
    var vfile: List[List[String]]
    var vfrom: List[List[Float64]]
    var vto: List[List[Float64]]
    var vto_err: List[String]
    var max_decoders: Int
    var share: Int               # of those, how many one camera's files may have at work at once
    var part_rows: Int           # the fewest rows of a batch worth a decoder of their own (LOADER_PART_ROWS)
    var decoder: String
    var _open: OpenDecoders
    var _spare: Int              # bytes for decoders in the memory of the loader's own device (`share_out`),
    var _gpu: Int                # and in the GPU's, for a CPU loader that opened a file with NVDEC; -1: it has not
    var _call: Int               # the frames of one call, in bytes: NVDEC puts them in the GPU's memory
    var _pixels: Int
    var _cams: Int

    def __init__(out self, ds: Dataset, decoder_choice: String):
        self.repo = ds.repo
        self.trust = ds.trust.copy()
        self.cameras = ds.cameras.copy()
        self.cam_h = ds.cam_h.copy()
        self.cam_w = ds.cam_w.copy()
        self.ep_index = ds._ep_index.copy()
        self.vfile = ds._vfile.copy()
        self.vfrom = ds._vfrom.copy()
        self.vto = ds._vto.copy()
        self.vto_err = ds._vto_err.copy()
        self.max_decoders = ds.max_decoders if ds.max_decoders > 0 else MAX_DECODERS
        self.share = self.max_decoders
        self.part_rows = PART_ROWS
        self.decoder = decoder_choice if decoder_choice.byte_length() > 0 else ds.decoder
        self._open = OpenDecoders(self.max_decoders)
        self._spare = Int.MAX
        self._gpu = -1
        self._call = 0
        self._pixels = 1
        self._cams = 1

    def share_out(mut self, cameras: Int, batches: Int, spare: Int, frame_pixels: Int, call_bytes: Int):
        """Before the first batch: the decoders fit the `spare` bytes of the budget (one a camera is always kept), and each camera gets an
        equal part of them, so that two cameras do not take each other's at every batch. A batch is split only when others follow."""
        self._cams = max(cameras, 1)
        self._spare = max(spare, 0)
        self._pixels = frame_pixels
        self._call = call_bytes
        self._fit()
        self.part_rows = LOADER_PART_ROWS if batches > 1 else PART_ROWS

    def _fit(mut self):
        var room = self._spare if self._gpu < 0 else min(self._spare, max(self._gpu - self._call, 0))
        self._open.limit = max(min(self.max_decoders, room // decoder_bytes(self._pixels)), min(self._cams, self.max_decoders))
        self.share = max(self._open.limit // self._cams, 1)

    def camera_index(self, camera: String) raises -> Int:
        for i in range(len(self.cameras)):
            if self.cameras[i] == camera:
                return i
        var known = String()
        for i in range(len(self.cameras)):
            known += (", " if i > 0 else "") + self.cameras[i]
        raise fail(OMX_E_ARG, "dataset `" + self.repo + "` has no camera `" + camera + "` (it has: " +
                   (known if len(self.cameras) > 0 else "none") + ")")

    def episode_row(self, episode: Int) raises -> Int:
        var r = self.ep_index.get(episode, -1)
        if r < 0:
            raise fail(OMX_E_ARG, "dataset `" + self.repo + "`: no episode " + String(episode))
        return r

    def video_file(self, k: Int, episode: Int) raises -> String:
        var r = self.episode_row(episode)
        var path = self.vfile[k][r]
        if path.byte_length() == 0:
            raise fail(OMX_E_FORMAT, "dataset `" + self.repo + "`: episode " + String(episode) +
                       " names no video file for `" + self.cameras[k] + "`")
        return path

    def time_in_file(self, k: Int, episode: Int, t: Float64) raises -> Float64:
        if t != t:
            raise fail(OMX_E_ARG, "loader: a frame timestamp is NaN")
        var r = self.episode_row(episode)
        if self.vto_err[k].byte_length() > 0:
            raise fail(OMX_E_FORMAT, self.vto_err[k])
        var s0 = self.vfrom[k][r]
        var s1 = self.vto[k][r]
        var room = max(s1 - s0 - 1e-3, 0.0)
        return s0 + min(max(t, 0.0), room)

    def files_of(self, k: Int, episodes: List[Int]) raises -> Tuple[List[String], List[Int]]:
        var files = List[String]()
        var which = List[Int](capacity=len(episodes))
        var seen = Dict[String, Int]()
        for i in range(len(episodes)):
            var path = self.video_file(k, episodes[i])
            var idx = seen.get(path, -1)
            if idx < 0:
                idx = len(files)
                seen[path] = idx
                files.append(path)
            which.append(idx)
        return (files^, which^)

    def open_decoder(mut self, path: String, ctx: DeviceContext[], part: Int = 0) raises -> _DecP:
        var kept = self._open.find(path, part)
        if kept:
            return kept.value()
        self.trust.check(path)
        var f = self.trust.open(path)
        var rp = self.trust.read_path(f, path)
        try:
            var dec = self._new_decoder(rp, ctx)
            if self._gpu < 0 and dec.is_nvdec() and not on_gpu(ctx):      # asked only now: a CPU loader that never gets here leaves the GPU alone
                self._gpu = memory_budget(dec.ctx)
                self._fit()
            close_quietly(f^)
            return self._open.keep(path, dec^, part)
        except e:
            close_quietly(f^)
            raise reword(e, rp, path)

    def nvdec_engines(mut self, d: FrameDecoder) -> Int:
        return self._open.engines(d)

    def decoders_at_once(self, engines: Int) -> Int:
        return self.share

    def size_error(self, path: String, camera: String, have_w: Int, have_h: Int, w: Int, h: Int) -> Error:
        return fail(OMX_E_FORMAT, "loader: `" + path + "` holds " + String(have_w) + "x" + String(have_h) + " pictures, expected " +
                    String(w) + "x" + String(h) + " for `" + camera + "`")

    def _new_decoder(self, rp: String, ctx: DeviceContext[]) raises -> FrameDecoder:
        try:
            return FrameDecoder(rp, ctx, self.decoder)
        except e:
            if not on_gpu(ctx) and code_of(e) == OMX_E_NO_GPU and nvdec_available():
                var gctx = engine_context()
                if on_gpu(gctx):
                    return FrameDecoder(rp, gctx, self.decoder)
            raise e^


# ---- RNG, horizon search, and batch assembly --------------------------------------------------------------------------

@always_inline
def _splitmix64(mut state: UInt64) -> UInt64:
    state += UInt64(0x9E3779B97F4A7C15)
    var z = state
    z = (z ^ (z >> 30)) * UInt64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> 27)) * UInt64(0x94D049BB133111EB)
    return z ^ (z >> 31)


@always_inline
def _rand_below(mut state: UInt64, bound: UInt64) -> UInt64:
    """Unbiased integer in `[0, bound)` from SplitMix64."""
    var thresh = (UInt64(0) - bound) % bound
    while True:
        var r = _splitmix64(state)
        if r >= thresh:
            return r % bound


def _build_perm(anchors: List[Int32], shuffle: Bool, seed: UInt64, epoch: Int) -> List[Int32]:
    var out = anchors.copy()
    if not shuffle or len(out) <= 1:
        return out^
    var ep_u = Int64(epoch).cast[DType.uint64]()
    var mix = seed ^ (ep_u * UInt64(0xD1B54A32D192ED03))
    _ = _splitmix64(mix)
    var n = len(out)
    for i in range(n - 1, 0, -1):
        var j = Int(_rand_below(mix, UInt64(i + 1)))
        var tmp = out[i]
        out[i] = out[j]
        out[j] = tmp
    return out^


@always_inline
def _finite64(x: Float64) -> Bool:
    return x == x and x - x == 0.0


@always_inline
def _finite32(x: Float32) -> Bool:
    return x == x and x - x == 0.0


def _deltas_equal(a: List[Float64], b: List[Float64]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):
        if a[i] != b[i]:
            return False
    return True


def _bsearch_f64(vals: List[Float64], lo: Int, hi: Int, q: Float64, direction: Int) -> Int:
    """Finds the matching index in sorted `vals[lo .. hi)` (`hi > lo`) for clamped query `q`."""
    if direction == ASOF_BACKWARD:
        # last idx with vals[idx] <= q
        var l = lo
        var r = hi
        while l < r:
            var m = l + (r - l) // 2
            if vals[m] <= q:
                l = m + 1
            else:
                r = m
        return max(l - 1, lo)
    if direction == ASOF_FORWARD:
        # first idx with vals[idx] >= q
        var l = lo
        var r = hi
        while l < r:
            var m = l + (r - l) // 2
            if vals[m] < q:
                l = m + 1
            else:
                r = m
        return min(l, hi - 1)
    # ASOF_NEAREST (ties go to earlier index, matching asof.mojo / LeRobot)
    var l = lo
    var r = hi
    while l < r:
        var m = l + (r - l) // 2
        if vals[m] < q:
            l = m + 1
        else:
            r = m
    if l <= lo:
        return lo
    if l >= hi:
        return hi - 1
    var d_prev = q - vals[l - 1]
    var d_curr = vals[l] - q
    return l - 1 if d_prev <= d_curr else l


def _bsearch_i64(vals: List[Int64], lo: Int, hi: Int, q: Int64, direction: Int) -> Int:
    if direction == ASOF_BACKWARD:
        var l = lo
        var r = hi
        while l < r:
            var m = l + (r - l) // 2
            if vals[m] <= q:
                l = m + 1
            else:
                r = m
        return max(l - 1, lo)
    if direction == ASOF_FORWARD:
        var l = lo
        var r = hi
        while l < r:
            var m = l + (r - l) // 2
            if vals[m] < q:
                l = m + 1
            else:
                r = m
        return min(l, hi - 1)
    var l = lo
    var r = hi
    while l < r:
        var m = l + (r - l) // 2
        if vals[m] < q:
            l = m + 1
        else:
            r = m
    if l <= lo:
        return lo
    if l >= hi:
        return hi - 1
    var d_prev = q.cast[DType.uint64]() - vals[l - 1].cast[DType.uint64]()
    var d_curr = vals[l].cast[DType.uint64]() - q.cast[DType.uint64]()
    return l - 1 if d_prev <= d_curr else l


struct _LoaderPlan(Movable):
    """Immutable dataset index + validated configuration shared with `_ProduceEngine`."""
    var frames: SharedTable
    var c_ep: Int
    var c_fi: Int
    var c_state: Int
    var d_state: Int
    var c_action: Int
    var d_action: Int
    var is_ts_ns: Bool
    var is_f32_ts: Bool
    var row_rel_ts: List[Float64]      # per row of `frames`: relative seconds from its episode's start (for video decode & metadata)
    var row_abs_f64: List[Float64]     # per row of `frames`: FLOAT timestamp when not is_ts_ns
    var row_abs_i64: List[Int64]       # per row of `frames`: TIMESTAMP[ns] when is_ts_ns
    var row_fi: List[Int64]            # per row of `frames`: frame_index (from column or 0..ep_len-1)
    var ep_map: Dict[Int, Int]         # episode_index -> segment 0 .. P - 1
    var seg_offs: List[Int]            # P + 1 offsets
    var seg_rows: List[Int32]          # sorted row indices into `frames`
    var seg_ts_f64: List[Float64]      # sorted timestamps (FLOAT)
    var seg_ts_i64: List[Int64]        # sorted timestamps (TIMESTAMP[ns])
    var anchors: List[Int32]           # filtered anchor row indices in dataset order
    var cameras: List[String]
    var cam_indices: List[Int]         # camera index in Dataset.cameras
    var cam_src_h: List[Int]
    var cam_src_w: List[Int]
    var cam_crop_y: List[Int]
    var cam_crop_x: List[Int]
    var cam_crop_h: List[Int]
    var cam_crop_w: List[Int]
    var cam_out_h: List[Int]
    var cam_out_w: List[Int]
    var cam_deltas: List[List[Float64]]
    var state_deltas: List[Float64]
    var action_deltas: List[Float64]
    var batch_size: Int
    var drop_last: Bool
    var shuffle: Bool
    var seed: UInt64
    var dtype: Int
    var m0: Float32
    var m1: Float32
    var m2: Float32
    var s0: Float32
    var s1: Float32
    var s2: Float32
    var direction: Int
    var has_tol: Bool
    var tol_s: Float64
    var tol_ns: Int64
    var ws_budget: Int
    var distinct_horizons: Bool
    var has_own: Bool
    var own_src: ArcPointer[OwnSource]

    def __init__(out self):
        self.frames = Table.empty().share()
        self.c_ep = -1
        self.c_fi = -1
        self.c_state = -1
        self.d_state = 0
        self.c_action = -1
        self.d_action = 0
        self.is_ts_ns = False
        self.is_f32_ts = False
        self.row_rel_ts = List[Float64]()
        self.row_abs_f64 = List[Float64]()
        self.row_abs_i64 = List[Int64]()
        self.row_fi = List[Int64]()
        self.ep_map = Dict[Int, Int]()
        self.seg_offs = List[Int]()
        self.seg_rows = List[Int32]()
        self.seg_ts_f64 = List[Float64]()
        self.seg_ts_i64 = List[Int64]()
        self.anchors = List[Int32]()
        self.cameras = List[String]()
        self.cam_indices = List[Int]()
        self.cam_src_h = List[Int]()
        self.cam_src_w = List[Int]()
        self.cam_crop_y = List[Int]()
        self.cam_crop_x = List[Int]()
        self.cam_crop_h = List[Int]()
        self.cam_crop_w = List[Int]()
        self.cam_out_h = List[Int]()
        self.cam_out_w = List[Int]()
        self.cam_deltas = List[List[Float64]]()
        self.state_deltas = List[Float64]()
        self.action_deltas = List[Float64]()
        self.batch_size = DEFAULT_LOADER_BATCH
        self.drop_last = False
        self.shuffle = False
        self.seed = 0
        self.dtype = LOADER_DTYPE_F32
        self.m0 = 0.0
        self.m1 = 0.0
        self.m2 = 0.0
        self.s0 = 1.0
        self.s1 = 1.0
        self.s2 = 1.0
        self.direction = ASOF_NEAREST
        self.has_tol = False
        self.tol_s = 0.0
        self.tol_ns = 0
        self.ws_budget = 0
        self.distinct_horizons = False
        self.has_own = False
        self.own_src = ArcPointer(OwnSource())

    def batch_count(self) -> Int:
        var n = len(self.anchors)
        if n == 0:
            return 0
        if self.drop_last:
            return n // self.batch_size
        return ceildiv(n, self.batch_size)

    def expand_horizon(self, batch_rows: List[Int32], deltas: List[Float64]) -> Tuple[List[Int32], List[UInt8]]:
        var b = len(batch_rows)
        var t_len = len(deltas)
        var total = b * t_len
        var matched = List[Int32](length=total, fill=0)
        var pads = List[UInt8](length=total, fill=0)
        var deltas_ns = List[Int64](capacity=t_len if self.is_ts_ns else 0)
        comptime _MAX_DELTA_NS = Int64.MAX // 2
        comptime _MAX_DELTA_NS_F = Float64(_MAX_DELTA_NS)
        if self.is_ts_ns:
            for k in range(t_len):
                var ns_f = deltas[k] * 1e9
                if ns_f >= _MAX_DELTA_NS_F:
                    deltas_ns.append(_MAX_DELTA_NS)
                elif ns_f <= -_MAX_DELTA_NS_F:
                    deltas_ns.append(-_MAX_DELTA_NS)
                else:
                    deltas_ns.append(Int64(ns_f + 0.5) if ns_f >= 0.0 else Int64(ns_f - 0.5))
        var tol_u64 = self.tol_ns.cast[DType.uint64]()

        for a in range(b):
            var r = Int(batch_rows[a])
            var ep = Int(self.frames.get(self.c_ep, r))
            var seg = self.ep_map.get(ep, -1)
            var seg_lo = self.seg_offs[seg]
            var seg_hi = self.seg_offs[seg + 1]
            for k in range(t_len):
                var idx = a * t_len + k
                if not self.is_ts_ns:
                    var ep_min = self.seg_ts_f64[seg_lo]
                    var ep_max = self.seg_ts_f64[seg_hi - 1]
                    var a_f = self.row_abs_f64[r]
                    var d_f = deltas[k]
                    var raw_q = a_f + d_f
                    var f32_eps = 0.0
                    if self.is_f32_ts:
                        var min_abs = ep_min if ep_min >= 0.0 else -ep_min
                        var max_abs = ep_max if ep_max >= 0.0 else -ep_max
                        var mag = max_abs if max_abs >= min_abs else min_abs
                        if mag < 1.0:
                            mag = 1.0
                        f32_eps = 4e-7 * mag
                    var cl = raw_q
                    var pad = False
                    if cl < ep_min:
                        cl = ep_min
                        if raw_q < ep_min - f32_eps:
                            pad = True
                    elif cl > ep_max:
                        cl = ep_max
                        if raw_q > ep_max + f32_eps:
                            pad = True
                    var pos = _bsearch_f64(self.seg_ts_f64, seg_lo, seg_hi, cl, self.direction)
                    var mr = self.seg_rows[pos]
                    matched[idx] = mr
                    if not pad and self.has_tol:
                        var diff = self.seg_ts_f64[pos] - raw_q
                        if diff < 0.0:
                            diff = -diff
                        if diff > self.tol_s:
                            pad = True
                    pads[idx] = UInt8(1 if pad else 0)
                else:
                    var ep_min = self.seg_ts_i64[seg_lo]
                    var ep_max = self.seg_ts_i64[seg_hi - 1]
                    var a_t = self.row_abs_i64[r]
                    var d_t = deltas_ns[k]
                    var raw_q: Int64
                    if d_t > 0 and a_t > Int64.MAX - d_t:
                        raw_q = Int64.MAX
                    elif d_t < 0 and a_t < Int64.MIN - d_t:
                        raw_q = Int64.MIN
                    else:
                        raw_q = a_t + d_t
                    var cl = raw_q
                    var pad = False
                    if cl < ep_min:
                        cl = ep_min
                        pad = True
                    elif cl > ep_max:
                        cl = ep_max
                        pad = True
                    var pos = _bsearch_i64(self.seg_ts_i64, seg_lo, seg_hi, cl, self.direction)
                    var mr = self.seg_rows[pos]
                    matched[idx] = mr
                    if not pad and self.has_tol:
                        var mv = self.seg_ts_i64[pos]
                        var dist = (mv.cast[DType.uint64]() - raw_q.cast[DType.uint64]()) if mv >= raw_q else (raw_q.cast[DType.uint64]() - mv.cast[DType.uint64]())
                        if dist > tol_u64:
                            pad = True
                    pads[idx] = UInt8(1 if pad else 0)
        return (matched^, pads^)


def _copy_bytes_to_ctx(ctx: DeviceContext[], gpu: Bool, src_addr: Int, byte_len: Int) raises -> DeviceBuffer[DType.uint8]:
    var alloc_len = max(byte_len, 1)
    var buf = ctx.enqueue_create_buffer[DType.uint8](alloc_len)
    if byte_len > 0:
        if gpu:
            ctx.enqueue_copy(dst_buf=buf.create_sub_buffer[DType.uint8](0, byte_len),
                             src_ptr=ptr_at[_U8P](src_addr))
            ctx.synchronize()
        else:
            _ = external_call["memcpy", Int](Int(buf.unsafe_ptr()), src_addr, byte_len)
    return buf^


def _decode_unique_camera(mut dec: _DecoderPool, cam_slot: Int, cam_name: String, u_eps: List[Int], u_rel_ts: List[Float64],
                          src_h: Int, src_w: Int, ctx: DeviceContext[], ws_budget: Int) raises -> DeviceBuffer[DType.uint8]:
    var n = len(u_rel_ts)
    if n == 0:
        return ctx.enqueue_create_buffer[DType.uint8](1)
    var k = dec.camera_index(cam_name)
    var files = dec.files_of(k, u_eps)
    var at = List[Float64](capacity=n)
    for i in range(n):
        at.append(dec.time_in_file(k, u_eps[i], u_rel_ts[i]))
    var frame = 3 * src_h * src_w
    var gpu = on_gpu(ctx)
    if len(files[0]) == 1:
        var d = dec.open_decoder(files[0][0], ctx)
        var d_gpu = on_gpu(d[].ctx)
        if (gpu or not d_gpu) and n * frame <= ws_budget and splits_a_file(d[], n, dec.part_rows):
            var whole = ctx.enqueue_create_buffer[DType.uint8](n * frame)
            _ = frames_side_by_side(dec, files, at, cam_name, src_h, src_w, whole, ctx, part_rows=dec.part_rows, spare=ws_budget - n * frame)
            return whole^
        var room = min(ws_budget, memory_budget(d[].ctx)) if (d_gpu and not gpu) else ws_budget
        var buf = d[].frames_within(at, room)
        if d[].height() != src_h or d[].width() != src_w:
            raise dec.size_error(files[0][0], cam_name, d[].width(), d[].height(), src_w, src_h)
        if d_gpu and not gpu:
            var host_out = ctx.enqueue_create_buffer[DType.uint8](n * frame)
            d[].ctx.enqueue_copy(dst_ptr=ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(host_out.unsafe_ptr())),
                                 src_buf=buf.create_sub_buffer[DType.uint8](0, n * frame))
            d[].ctx.synchronize()
            _ = buf^
            return host_out^
        return buf^

    var out = ctx.enqueue_create_buffer[DType.uint8](n * frame)
    var done = frames_side_by_side(dec, files, at, cam_name, src_h, src_w, out, ctx, part_rows=dec.part_rows, spare=ws_budget - n * frame)
    for j in range(done, len(files[0])):                 # a loader on the CPU: from the first file NVDEC decodes on, one at a time
        var ts = List[Float64]()
        var slots = List[Int]()
        for i in range(n):
            if files[1][i] == j:
                ts.append(at[i])
                slots.append(i)
        var d = dec.open_decoder(files[0][j], ctx)
        var buf = d[].frames_within(ts, min(max(ws_budget - n * frame, len(ts) * frame), memory_budget(d[].ctx)))
        if d[].height() != src_h or d[].width() != src_w:
            raise dec.size_error(files[0][j], cam_name, d[].width(), d[].height(), src_w, src_h)
        var stage = List[UInt8](length=len(slots) * frame, fill=0)
        d[].ctx.enqueue_copy(dst_ptr=ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(stage.unsafe_ptr())),
                             src_buf=buf.create_sub_buffer[DType.uint8](0, len(slots) * frame))
        d[].ctx.synchronize()
        var out_base = Int(out.unsafe_ptr())
        var stage_base = Int(stage.unsafe_ptr())
        for q in range(len(slots)):
            _ = external_call["memcpy", Int](out_base + slots[q] * frame, stage_base + q * frame, frame)
        _ = stage^
        _ = buf^
    return out^


def _get_or_expand_horizon(
    plan: _LoaderPlan,
    batch_rows: List[Int32],
    deltas: List[Float64],
    mut cached_deltas: List[List[Float64]],
    mut cached_matched: List[List[Int32]],
    mut cached_pads: List[List[UInt8]],
) -> Int:
    for c in range(len(cached_deltas)):
        if _deltas_equal(cached_deltas[c], deltas):
            return c
    var res = plan.expand_horizon(batch_rows, deltas)
    var idx = len(cached_deltas)
    cached_deltas.append(deltas.copy())
    cached_matched.append(res[0].copy())
    cached_pads.append(res[1].copy())
    return idx


def _produce_batch(plan: _LoaderPlan, mut dec: _DecoderPool, ctx: DeviceContext[],
                   batch_anchors: List[Int32]) raises -> LoaderBatch:
    var b = len(batch_anchors)
    var gpu = on_gpu(ctx)
    var batch = LoaderBatch(b, gpu, Int(ctx.id()) if gpu else -1)

    var batch_rows = List[Int32](capacity=b)
    var ep_host = List[Int64](capacity=b)
    var fi_host = List[Int64](capacity=b)
    var ts_host = List[Float64](capacity=b)
    for i in range(b):
        var r = Int(batch_anchors[i])
        batch_rows.append(Int32(r))
        ep_host.append(plan.frames.get(plan.c_ep, r))
        fi_host.append(plan.row_fi[r])
        ts_host.append(plan.row_rel_ts[r])

    # Cache horizon expansions across modalities that share identical `deltas`
    var cached_deltas = List[List[Float64]]()
    var cached_matched = List[List[Int32]]()
    var cached_pads = List[List[UInt8]]()

    var primary_pad_h = -1
    var elem_bytes = 2 if plan.dtype == LOADER_DTYPE_BF16 else 4

    # 1. Cameras: deduplicate -> GOP decode -> fused crop + bilinear resize + normalize
    for c in range(len(plan.cameras)):
        var cam_name = plan.cameras[c]
        var h_idx = _get_or_expand_horizon(plan, batch_rows, plan.cam_deltas[c], cached_deltas, cached_matched, cached_pads)
        if primary_pad_h < 0:
            primary_pad_h = h_idx
        ref matched = cached_matched[h_idx]
        var t_cam = len(plan.cam_deltas[c])
        var n_out = b * t_cam

        var seen_mr = Dict[Int, Int]()
        var u_eps = List[Int]()
        var u_ts = List[Float64]()
        var idx_map = List[Int32](capacity=n_out)
        for s in range(n_out):
            var mr = Int(matched[s])
            var u = seen_mr.get(mr, -1)
            if u < 0:
                u = len(u_eps)
                seen_mr[mr] = u
                u_eps.append(Int(plan.frames.get(plan.c_ep, mr)))
                u_ts.append(plan.row_rel_ts[mr])
            idx_map.append(Int32(u))

        var src_h = plan.cam_src_h[c]
        var src_w = plan.cam_src_w[c]
        var raw_rgb: DeviceBuffer[DType.uint8]
        if plan.has_own:
            raw_rgb = own_frames_from_source(plan.own_src, u_eps, u_ts, cam_name, ctx, plan.ws_budget)
        else:
            raw_rgb = _decode_unique_camera(dec, c, cam_name, u_eps, u_ts, src_h, src_w, ctx, plan.ws_budget)

        var out_h = plan.cam_out_h[c]
        var out_w = plan.cam_out_w[c]
        var out_bytes = n_out * 3 * out_h * out_w * elem_bytes
        var cam_buf = ctx.enqueue_create_buffer[DType.uint8](max(out_bytes, 1))

        if gpu:
            var map_buf = ctx.enqueue_create_buffer[DType.int32](max(n_out, 1))
            ctx.enqueue_copy(dst_buf=map_buf, src_ptr=idx_map.unsafe_ptr())
            ctx.enqueue_function[rgb_transform_kernel](
                Int64(Int(raw_rgb.unsafe_ptr())),
                Int64(Int(map_buf.unsafe_ptr())),
                Int64(Int(cam_buf.unsafe_ptr())),
                Int64(n_out), Int64(src_h), Int64(src_w),
                Int64(plan.cam_crop_y[c]), Int64(plan.cam_crop_x[c]),
                Int64(plan.cam_crop_h[c]), Int64(plan.cam_crop_w[c]),
                Int64(out_h), Int64(out_w), Int64(plan.dtype),
                pack_f32_pair(plan.m0, plan.m1),
                pack_f32_pair(plan.m2, plan.s0),
                pack_f32_pair(plan.s1, plan.s2),
                grid_dim=ceildiv(n_out * out_h * out_w, GPU_BLOCK),
                block_dim=GPU_BLOCK,
            )
            ctx.synchronize()
            _ = idx_map^
            _ = map_buf^
            _ = raw_rgb^
        else:
            var map_addr = Int(idx_map.unsafe_ptr())
            rgb_transform_cpu(
                Int(raw_rgb.unsafe_ptr()), map_addr, Int(cam_buf.unsafe_ptr()), n_out,
                src_h, src_w, plan.cam_crop_y[c], plan.cam_crop_x[c], plan.cam_crop_h[c], plan.cam_crop_w[c],
                out_h, out_w, plan.dtype,
                plan.m0, plan.m1, plan.m2, plan.s0, plan.s1, plan.s2,
            )
            _ = idx_map^
            _ = raw_rgb^

        var shape = List[Int](capacity=5)
        shape.append(b)
        shape.append(t_cam)
        shape.append(3)
        shape.append(out_h)
        shape.append(out_w)
        batch.tensors.append(BatchTensor(cam_name, cam_buf^, plan.dtype, out_bytes, shape^))
        if plan.distinct_horizons:
            ref c_pad = cached_pads[h_idx]
            var pad_addr = Int(c_pad.unsafe_ptr())
            var pad_buf = _copy_bytes_to_ctx(ctx, gpu, pad_addr, len(c_pad))
            var pshape = List[Int](capacity=2)
            pshape.append(b)
            pshape.append(t_cam)
            batch.tensors.append(BatchTensor(cam_name + "_is_pad", pad_buf^, LOADER_DTYPE_BOOL, len(c_pad), pshape^))

    # 2. State vector horizon: [B, T_state, D_state] float32
    if plan.c_state >= 0:
        var h_idx = _get_or_expand_horizon(plan, batch_rows, plan.state_deltas, cached_deltas, cached_matched, cached_pads)
        if primary_pad_h < 0:
            primary_pad_h = h_idx
        ref matched = cached_matched[h_idx]
        var t_s = len(plan.state_deltas)
        var dim = plan.d_state
        var n_floats = b * t_s * dim
        var host_f = List[Float32](length=max(n_floats, 1), fill=0.0)
        ref src_vecs = plan.frames._table[].cols[plan.c_state].vecs
        for s in range(b * t_s):
            var mr = Int(matched[s])
            if not plan.frames.is_null(plan.c_state, mr):
                var base_s = mr * dim
                var base_d = s * dim
                for d in range(dim):
                    host_f[base_d + d] = src_vecs[base_s + d]
        var st_bytes = n_floats * 4
        var st_addr = Int(host_f.unsafe_ptr())
        var st_buf = _copy_bytes_to_ctx(ctx, gpu, st_addr, st_bytes)
        _ = host_f^
        var shape = List[Int](capacity=3)
        shape.append(b)
        shape.append(t_s)
        shape.append(dim)
        batch.tensors.append(BatchTensor("state", st_buf^, LOADER_DTYPE_F32, st_bytes, shape^))
        if plan.distinct_horizons:
            ref s_pad = cached_pads[h_idx]
            var pad_addr = Int(s_pad.unsafe_ptr())
            var pad_buf = _copy_bytes_to_ctx(ctx, gpu, pad_addr, len(s_pad))
            var pshape = List[Int](capacity=2)
            pshape.append(b)
            pshape.append(t_s)
            batch.tensors.append(BatchTensor("state_is_pad", pad_buf^, LOADER_DTYPE_BOOL, len(s_pad), pshape^))

    # 3. Action vector horizon: [B, T_act, D_act] float32
    if plan.c_action >= 0:
        var h_idx = _get_or_expand_horizon(plan, batch_rows, plan.action_deltas, cached_deltas, cached_matched, cached_pads)
        if primary_pad_h < 0:
            primary_pad_h = h_idx
        ref matched = cached_matched[h_idx]
        var t_a = len(plan.action_deltas)
        var dim = plan.d_action
        var n_floats = b * t_a * dim
        var host_f = List[Float32](length=max(n_floats, 1), fill=0.0)
        ref src_vecs = plan.frames._table[].cols[plan.c_action].vecs
        for s in range(b * t_a):
            var mr = Int(matched[s])
            if not plan.frames.is_null(plan.c_action, mr):
                var base_s = mr * dim
                var base_d = s * dim
                for d in range(dim):
                    host_f[base_d + d] = src_vecs[base_s + d]
        var ac_bytes = n_floats * 4
        var ac_addr = Int(host_f.unsafe_ptr())
        var ac_buf = _copy_bytes_to_ctx(ctx, gpu, ac_addr, ac_bytes)
        _ = host_f^
        var shape = List[Int](capacity=3)
        shape.append(b)
        shape.append(t_a)
        shape.append(dim)
        batch.tensors.append(BatchTensor("action", ac_buf^, LOADER_DTYPE_F32, ac_bytes, shape^))
        if plan.distinct_horizons:
            ref a_pad = cached_pads[h_idx]
            var pad_addr = Int(a_pad.unsafe_ptr())
            var pad_buf = _copy_bytes_to_ctx(ctx, gpu, pad_addr, len(a_pad))
            var pshape = List[Int](capacity=2)
            pshape.append(b)
            pshape.append(t_a)
            batch.tensors.append(BatchTensor("action_is_pad", pad_buf^, LOADER_DTYPE_BOOL, len(a_pad), pshape^))

    # 4. Primary pad_mask: [B, T_primary] uint8 (0 / 1)
    ref prim_pads = cached_pads[primary_pad_h]
    var t_prim = len(cached_deltas[primary_pad_h])
    var pm_addr = Int(prim_pads.unsafe_ptr())
    var pm_buf = _copy_bytes_to_ctx(ctx, gpu, pm_addr, len(prim_pads))
    var pm_shape = List[Int](capacity=2)
    pm_shape.append(b)
    pm_shape.append(t_prim)
    batch.tensors.append(BatchTensor("pad_mask", pm_buf^, LOADER_DTYPE_BOOL, len(prim_pads), pm_shape^))

    # 5. Anchor metadata: episode_index [B], frame_index [B], timestamp [B]
    var ep_addr = Int(ep_host.unsafe_ptr())
    var ep_buf = _copy_bytes_to_ctx(ctx, gpu, ep_addr, b * 8)
    var fi_addr = Int(fi_host.unsafe_ptr())
    var fi_buf = _copy_bytes_to_ctx(ctx, gpu, fi_addr, b * 8)
    var ts_addr = Int(ts_host.unsafe_ptr())
    var ts_buf = _copy_bytes_to_ctx(ctx, gpu, ts_addr, b * 8)
    if gpu:
        ctx.synchronize()
    _ = ep_host^
    _ = fi_host^
    _ = ts_host^
    _ = cached_pads^
    _ = cached_matched^
    _ = cached_deltas^

    var s1 = List[Int](capacity=1)
    s1.append(b)
    var s2 = List[Int](capacity=1)
    s2.append(b)
    var s3 = List[Int](capacity=1)
    s3.append(b)
    batch.tensors.append(BatchTensor("episode_index", ep_buf^, LOADER_DTYPE_I64, b * 8, s1^))
    batch.tensors.append(BatchTensor("frame_index", fi_buf^, LOADER_DTYPE_I64, b * 8, s2^))
    batch.tensors.append(BatchTensor("timestamp", ts_buf^, LOADER_DTYPE_F64, b * 8, s3^))
    return batch^


# ---- background pthread ring prefetcher -------------------------------------------------------------------------------

def _new_sync_obj() -> Int:
    """128 zeroed bytes: holds `pthread_mutex_t` or `pthread_cond_t` on both Linux x86_64/aarch64 and macOS arm64."""
    return external_call["calloc", Int](1, 128)


def _free_batch_ptr(addr: Int):
    if addr == 0:
        return
    var p = ptr_at[_BatchP](addr)
    with gpu_turn():
        _ = p.unsafe_take_pointee()
    p.unsafe_free()


struct _PrefetchRing(Movable):
    var mutex: Int
    var cv_prod: Int
    var cv_cons: Int
    var cap: Int
    var ring_batch: List[Int]
    var ring_err: List[String]
    var sticky_err: String
    var head: Int
    var count: Int
    var gen: Int
    var epoch: Int
    var prod_cursor: Int
    var batch_count: Int
    var stop: Bool
    var perm: List[Int32]
    # Exclusively touched by worker thread while running:
    var plan: _LoaderPlan
    var dec: _DecoderPool
    var ctx: DeviceContext[]

    def __init__(out self, cap: Int, var plan: _LoaderPlan, var dec: _DecoderPool, ctx: DeviceContext[], epoch: Int):
        self.mutex = _new_sync_obj()
        self.cv_prod = _new_sync_obj()
        self.cv_cons = _new_sync_obj()
        comptime if THREADS:
            _ = external_call["pthread_mutex_init", c_int](self.mutex, 0)
            _ = external_call["pthread_cond_init", c_int](self.cv_prod, 0)
            _ = external_call["pthread_cond_init", c_int](self.cv_cons, 0)
        self.cap = cap
        self.ring_batch = List[Int](length=cap, fill=0)
        self.ring_err = List[String]()
        for _ in range(cap):
            self.ring_err.append(String())
        self.sticky_err = String()
        self.head = 0
        self.count = 0
        self.gen = 1
        self.epoch = epoch
        self.prod_cursor = 0
        self.batch_count = plan.batch_count()
        self.stop = False
        self.perm = _build_perm(plan.anchors, plan.shuffle, plan.seed, epoch)
        self.plan = plan^
        self.dec = dec^
        self.ctx = ctx

    def drain_locked(mut self):
        for i in range(self.count):
            var slot = (self.head + i) % self.cap
            _free_batch_ptr(self.ring_batch[slot])
            self.ring_batch[slot] = 0
            self.ring_err[slot] = String()
        self.sticky_err = String()
        self.head = 0
        self.count = 0

    def __del__(deinit self):
        for i in range(len(self.ring_batch)):
            _free_batch_ptr(self.ring_batch[i])
        comptime if THREADS:
            if self.cv_cons != 0:
                _ = external_call["pthread_cond_destroy", c_int](self.cv_cons)
            if self.cv_prod != 0:
                _ = external_call["pthread_cond_destroy", c_int](self.cv_prod)
            if self.mutex != 0:
                _ = external_call["pthread_mutex_destroy", c_int](self.mutex)
        if self.cv_cons != 0:
            external_call["free", NoneType](self.cv_cons)
        if self.cv_prod != 0:
            external_call["free", NoneType](self.cv_prod)
        if self.mutex != 0:
            external_call["free", NoneType](self.mutex)


comptime _RingP = Pointer[_PrefetchRing, MutAnyOrigin]


def _loader_worker_entry(arg: Int) abi("C") -> Int:
    comptime if not SERIAL:
        start_pool()
    comptime if THREADS:
        var st = ptr_at[_RingP](arg)
        _ = external_call["pthread_mutex_lock", c_int](st[].mutex)
        while True:
            while not st[].stop and (st[].prod_cursor >= st[].batch_count or st[].count >= st[].cap):
                _ = external_call["pthread_cond_wait", c_int](st[].cv_prod, st[].mutex)
            if st[].stop:
                _ = external_call["pthread_mutex_unlock", c_int](st[].mutex)
                return 0
            var my_gen = st[].gen
            var b_idx = st[].prod_cursor
            var bs = st[].plan.batch_size
            var start = b_idx * bs
            var end = min(start + bs, len(st[].perm))
            var batch_anchors = List[Int32](capacity=max(end - start, 0))
            for k in range(start, end):
                batch_anchors.append(st[].perm[k])
            st[].prod_cursor += 1
            _ = external_call["pthread_mutex_unlock", c_int](st[].mutex)

            var b_ptr = 0
            var err_msg = String()
            try:
                with gpu_turn(on_gpu(st[].ctx)):
                    var batch = _produce_batch(st[].plan, st[].dec, st[].ctx, batch_anchors)
                    var mem = unsafe_alloc[LoaderBatch](1)
                    mem.unsafe_write(batch^)
                    b_ptr = Int(mem)
            except e:
                err_msg = String(e)
            _ = batch_anchors^

            _ = external_call["pthread_mutex_lock", c_int](st[].mutex)
            if st[].stop or st[].gen != my_gen:
                _free_batch_ptr(b_ptr)
                continue
            var slot = (st[].head + st[].count) % st[].cap
            st[].ring_batch[slot] = b_ptr
            st[].ring_err[slot] = err_msg
            st[].count += 1
            if err_msg.byte_length() > 0:
                if st[].sticky_err.byte_length() == 0:
                    st[].sticky_err = err_msg
                st[].prod_cursor = st[].batch_count
                _ = external_call["pthread_cond_broadcast", c_int](st[].cv_cons)
            else:
                _ = external_call["pthread_cond_signal", c_int](st[].cv_cons)
    return 0


# ---- validation & Loader ----------------------------------------------------------------------------------------------

def _sort_seg_f64(mut rows: List[Int32], mut ts: List[Float64], lo: Int, hi: Int):
    var n = hi - lo
    if n <= 1:
        return
    var tr = List[Int32](length=n, fill=0)
    var tt = List[Float64](length=n, fill=0.0)
    for i in range(n):
        tr[i] = rows[lo + i]
        tt[i] = ts[lo + i]
    var r2 = List[Int32](length=n, fill=0)
    var t2 = List[Float64](length=n, fill=0.0)
    var w = 1
    while w < n:
        var p = 0
        while p < n:
            var mid = min(p + w, n)
            var end = min(p + 2 * w, n)
            var i = p
            var j = mid
            var k = p
            while i < mid and j < end:
                if tt[j] < tt[i]:
                    r2[k] = tr[j]
                    t2[k] = tt[j]
                    j += 1
                else:
                    r2[k] = tr[i]
                    t2[k] = tt[i]
                    i += 1
                k += 1
            while i < mid:
                r2[k] = tr[i]
                t2[k] = tt[i]
                i += 1
                k += 1
            while j < end:
                r2[k] = tr[j]
                t2[k] = tt[j]
                j += 1
                k += 1
            p += 2 * w
        swap(tr, r2)
        swap(tt, t2)
        w *= 2
    for i in range(n):
        rows[lo + i] = tr[i]
        ts[lo + i] = tt[i]


def _sort_seg_i64(mut rows: List[Int32], mut ts: List[Int64], lo: Int, hi: Int):
    var n = hi - lo
    if n <= 1:
        return
    var tr = List[Int32](length=n, fill=0)
    var tt = List[Int64](length=n, fill=0)
    for i in range(n):
        tr[i] = rows[lo + i]
        tt[i] = ts[lo + i]
    var r2 = List[Int32](length=n, fill=0)
    var t2 = List[Int64](length=n, fill=0)
    var w = 1
    while w < n:
        var p = 0
        while p < n:
            var mid = min(p + w, n)
            var end = min(p + 2 * w, n)
            var i = p
            var j = mid
            var k = p
            while i < mid and j < end:
                if tt[j] < tt[i]:
                    r2[k] = tr[j]
                    t2[k] = tt[j]
                    j += 1
                else:
                    r2[k] = tr[i]
                    t2[k] = tt[i]
                    i += 1
                k += 1
            while i < mid:
                r2[k] = tr[i]
                t2[k] = tt[i]
                i += 1
                k += 1
            while j < end:
                r2[k] = tr[j]
                t2[k] = tt[j]
                j += 1
                k += 1
            p += 2 * w
        swap(tr, r2)
        swap(tt, t2)
        w *= 2
    for i in range(n):
        rows[lo + i] = tr[i]
        ts[lo + i] = tt[i]


def _eval_where_keep(ds: Dataset, frames: SharedTable, where_sql: String,
                     moments: Optional[SharedTable] = None) raises -> List[UInt8]:
    """Evaluates `where_sql` over `frames` (`episodes`, `tasks`, and optional `moments` in catalog for `IN (SELECT ...)`)."""
    var text = "SELECT 1 AS __k FROM frames WHERE " + where_sql
    var q: SqlQuery
    try:
        q = parse_query(text)
    except e:
        raise fail(OMX_E_ARG, "loader: invalid `where` SQL: " + String(e))
    if len(query_files(q)) > 0:
        raise fail(OMX_E_ARG, "loader: `where` may only query dataset tables (`frames`, `episodes`, `tasks`, `moments`), not external files")
    ref root = q.stmts[len(q.stmts) - 1]
    if (root.where < 0 or len(root.group_by) > 0 or root.having >= 0 or len(root.order_by) > 0 or root.limit >= 0
            or root.offset > 0 or root.has_right or len(root.extra) > 0 or len(root.ctes) > 0 or root.set_op != SET_NONE
            or root.qualify >= 0 or root.distinct or root.explain != EXPLAIN_NONE or lower_ascii(root.table) != "frames"
            or root.table_kid >= 0 or len(root.wins) > 0 or len(root.items) != 1):
        raise fail(OMX_E_ARG, "loader: `where` must be a single boolean expression over `frames` (no GROUP BY, ORDER BY, LIMIT, UNION, or JOIN)")

    var n = frames.rows()
    if n == 0:
        return List[UInt8]()
    var cat = Catalog()
    cat.add_table("episodes", ds.episodes_table())
    cat.add_table("frames", frames)
    cat.add_table("tasks", ds.tasks)
    if moments:
        cat.add_table("moments", moments.value())

    if len(q.stmts) == 1:
        try:
            return where_mask(cat, "frames", where_sql)
        except e:
            raise fail(OMX_E_ARG, "loader: `where` failed: " + String(e))

    # Subquery predicate (`episode_index IN (SELECT ... FROM episodes ...)`): skip copying unreferenced VECTOR columns
    var where_low = lower_ascii(where_sql)
    var tagged = Table()
    for ci in range(frames.columns()):
        ref sc = frames._table[].cols[ci]
        if sc.kind == VECTOR and lower_ascii(sc.name) not in where_low:
            continue
        var dc_idx = tagged.add_vector_column(sc.name, sc.dim, scale=sc.scale) if sc.kind == VECTOR else tagged.add_column(sc.name, sc.kind, scale=sc.scale)
        ref dc = tagged.cols[dc_idx]
        dc.copy_values_from(sc)
        dc.high = sc.high.copy()
        dc.validity = sc.validity.copy()
        dc.nulls = sc.nulls
        dc.dict = sc.dict
        dc.vecs = sc.vecs.copy()
        dc.vecs64 = sc.vecs64.copy()
        dc.ordered_rows = sc.ordered_rows
    var rid_name = String("__omx_loader_row__")
    while tagged.index(rid_name) >= 0:
        rid_name += "_"
    var c_rid = tagged.add_column(rid_name, INT)
    tagged.cols[c_rid].values = List[Int64](length=n, fill=0)
    for i in range(n):
        tagged.cols[c_rid].values[i] = Int64(i)
    tagged.cols[c_rid].ordered_rows = n

    var cat2 = Catalog()
    cat2.add_table("episodes", ds.episodes_table())
    cat2.add_table("frames", tagged^.share())
    cat2.add_table("tasks", ds.tasks)
    if moments:
        cat2.add_table("moments", moments.value())
    var res: Table
    try:
        var sr = sql(cat2, "SELECT \"" + rid_name + "\" FROM frames WHERE " + where_sql)
        res = sr.take_table()
    except e:
        raise fail(OMX_E_ARG, "loader: `where` failed: " + String(e))
    var nb = ceildiv(n, 8)
    var bits = List[UInt8](length=max(nb, 1), fill=0)
    for r in range(res.rows()):
        var idx = Int(res.get(0, r))
        if idx >= 0 and idx < n:
            bits[idx >> 3] |= UInt8(1) << UInt8(idx & 7)
    return bits^


def _check_deltas(deltas: List[Float64], label: String) raises -> List[Float64]:
    if len(deltas) == 0:
        var d = List[Float64](capacity=1)
        d.append(0.0)
        return d^
    if len(deltas) > MAX_LOADER_DELTAS:
        raise fail(OMX_E_ARG, "loader: `" + label + "` has " + String(len(deltas)) + " steps (max " + String(MAX_LOADER_DELTAS) + ")")
    for i in range(len(deltas)):
        if not _finite64(deltas[i]):
            raise fail(OMX_E_ARG, "loader: `" + label + "` delta " + String(i) + " is not finite")
    return deltas.copy()


def _make_loader_context(device: Int) raises -> DeviceContext[]:
    if device == DEVICE_GPU:
        if not gpu_available():
            raise fail(OMX_E_NO_GPU, "loader: device GPU requested, and this process has no usable GPU" + old_gpu_note(),
                       hint="pass device CPU or AUTO")
        return DeviceContext()
    if device == DEVICE_CPU:
        return cpu_context()
    if device == DEVICE_AUTO:                          # a Mac decodes into host memory, and its CPU makes the batch faster than two copies to
        return host_context()                           # and from Metal take (M4: 2 to 4 times, F-282)
    raise fail(OMX_E_ARG, "loader: device must be AUTO (-1), CPU (0), or GPU (1), not " + String(device))


struct Loader(Movable):
    """Zero-copy GPU / CPU streaming training batch loader over a `Dataset`."""
    var _sync_mode: Bool
    var _gpu: Bool
    var _anchor_count: Int
    var _batch_count: Int
    var _epoch: Int
    var _cons_cursor: Int
    var _sticky_err: String
    # Thread-prefetch state (`_sync_mode == False`):
    var _ring: Int
    var _tid: Int
    var _joined: Bool
    # Synchronous state (`_sync_mode == True`):
    var _plan: _LoaderPlan
    var _dec: _DecoderPool
    var _ctx: DeviceContext[]
    var _perm: List[Int32]

    def __init__(out self, mut ds: Dataset, opts: LoaderOptions,
                 moments: Optional[SharedTable] = None) raises:
        if opts.batch_size < 1 or opts.batch_size > MAX_LOADER_BATCH:
            raise fail(OMX_E_ARG, "loader: batch_size must be 1 .. " + String(MAX_LOADER_BATCH) + ", not " + String(opts.batch_size))
        if opts.dtype != LOADER_DTYPE_F32 and opts.dtype != LOADER_DTYPE_BF16:
            raise fail(OMX_E_ARG, "loader: dtype must be F32 (0) or BF16 (1), not " + String(opts.dtype))
        if opts.direction != ASOF_BACKWARD and opts.direction != ASOF_FORWARD and opts.direction != ASOF_NEAREST:
            raise fail(OMX_E_ARG, "loader: direction must be BACKWARD (0), FORWARD (1), or NEAREST (2), not " + String(opts.direction))
        if opts.has_tol and (not _finite64(opts.tol_s) or opts.tol_s < 0.0):
            raise fail(OMX_E_ARG, "loader: tolerance_sec must be finite and >= 0, not " + String(opts.tol_s))
        if not (_finite32(opts.mean0) and _finite32(opts.mean1) and _finite32(opts.mean2)):
            raise fail(OMX_E_ARG, "loader: normalization `mean` values must be finite")
        if not (_finite32(opts.std0) and _finite32(opts.std1) and _finite32(opts.std2)
                and opts.std0 > 0.0 and opts.std1 > 0.0 and opts.std2 > 0.0):
            raise fail(OMX_E_ARG, "loader: normalization `std` values must be finite and > 0")
        if opts.prefetch < 0 or opts.prefetch > MAX_LOADER_PREFETCH:
            raise fail(OMX_E_ARG, "loader: prefetch must be 0 .. " + String(MAX_LOADER_PREFETCH) + ", not " + String(opts.prefetch))
        if (opts.resize_h == 0) != (opts.resize_w == 0):
            raise fail(OMX_E_ARG, "loader: resize height and width must both be 0 (keep cropped size) or both >= 1")
        if opts.resize_h < 0 or opts.resize_w < 0 or opts.resize_h > MAX_LOADER_SIDE or opts.resize_w > MAX_LOADER_SIDE:
            raise fail(OMX_E_ARG, "loader: resize must be 1 .. " + String(MAX_LOADER_SIDE) + " per side")
        if opts.has_crop and (opts.crop_y < 0 or opts.crop_x < 0 or opts.crop_h < 1 or opts.crop_w < 1):
            raise fail(OMX_E_ARG, "loader: crop (top, left, height, width) requires top >= 0, left >= 0, height >= 1, width >= 1")

        var want_dec = opts.decoder if opts.decoder.byte_length() > 0 else ds.decoder
        check_decoder_name(want_dec)
        var ctx = _make_loader_context(opts.device)
        var gpu = on_gpu(ctx)

        var frames = ds.frames_table()
        var c_ep = frames.index("episode_index")
        if c_ep < 0 or frames.kind(c_ep) != INT:
            raise fail(OMX_E_FORMAT, "loader: dataset `" + ds.repo + "` frames table has no INT `episode_index` column")
        var c_ts = frames.index("timestamp")
        if c_ts < 0 or (frames.kind(c_ts) != FLOAT and frames.kind(c_ts) != TIMESTAMP):
            raise fail(OMX_E_FORMAT, "loader: dataset `" + ds.repo + "` frames table has no FLOAT or TIMESTAMP `timestamp` column")
        var c_fi = frames.index("frame_index")
        if c_fi >= 0 and frames.kind(c_fi) != INT:
            c_fi = -1

        var plan = _LoaderPlan()
        plan.frames = frames
        plan.c_ep = c_ep
        plan.c_fi = c_fi
        plan.is_ts_ns = frames.kind(c_ts) == TIMESTAMP
        plan.is_f32_ts = frames.kind(c_ts) == FLOAT and frames.scale(c_ts) == F32_COLUMN
        plan.batch_size = opts.batch_size
        plan.drop_last = opts.drop_last
        plan.shuffle = opts.shuffle
        plan.seed = opts.seed
        plan.dtype = opts.dtype
        plan.m0 = opts.mean0
        plan.m1 = opts.mean1
        plan.m2 = opts.mean2
        plan.s0 = opts.std0
        plan.s1 = opts.std1
        plan.s2 = opts.std2
        plan.direction = opts.direction
        plan.has_tol = opts.has_tol
        plan.tol_s = opts.tol_s
        if opts.has_tol and plan.is_ts_ns:
            var tns = opts.tol_s * 1e9
            plan.tol_ns = Int64.MAX if tns >= Float64(Int64.MAX) else Int64(tns + 0.5)
        plan.has_own = ds.own_frames()
        if plan.has_own:
            plan.own_src = ds._own

        # Resolve cameras & per-camera deltas
        var cams = List[String]()
        if opts.has_cameras:
            cams = opts.cameras.copy()
        elif len(ds.cameras) > 0:
            cams.append(ds.cameras[0])
        if len(opts.cam_deltas) > 1 and len(opts.cam_deltas) != len(cams):
            raise fail(OMX_E_ARG, "loader: cam_deltas has " + String(len(opts.cam_deltas)) + " entries for " +
                       String(len(cams)) + " cameras (pass 0, 1, or one per camera)")
        var seen_cam = Dict[String, Int]()
        for i in range(len(cams)):
            var c_idx = ds.camera_index(cams[i])
            if cams[i] in seen_cam:
                raise fail(OMX_E_ARG, "loader: camera `" + cams[i] + "` is listed twice")
            seen_cam[cams[i]] = 1
            plan.cameras.append(cams[i])
            plan.cam_indices.append(c_idx)
            if i < len(opts.cam_deltas):
                plan.cam_deltas.append(_check_deltas(opts.cam_deltas[i], cams[i]))
            elif len(opts.cam_deltas) == 1:
                plan.cam_deltas.append(_check_deltas(opts.cam_deltas[0], cams[i]))
            else:
                plan.cam_deltas.append(_check_deltas(List[Float64](), cams[i]))

        # Resolve state & action VECTOR columns
        if opts.has_state:
            var sc_name = opts.state_col if opts.state_col.byte_length() > 0 else String("observation.state")
            var sc = frames.index(sc_name)
            if sc < 0:
                if opts.state_col.byte_length() > 0:
                    raise fail(OMX_E_ARG, "loader: dataset `" + ds.repo + "` has no state column `" + sc_name + "`")
            else:
                if frames.kind(sc) != VECTOR:
                    if opts.state_col.byte_length() > 0:
                        raise fail(OMX_E_ARG, "loader: state column `" + sc_name + "` must be VECTOR")
                else:
                    plan.c_state = sc
                    plan.d_state = frames.dim(sc)
                    plan.state_deltas = _check_deltas(opts.state_deltas, sc_name)

        if opts.has_action:
            var ac_name = opts.action_col if opts.action_col.byte_length() > 0 else String("action")
            var ac = frames.index(ac_name)
            if ac < 0:
                if opts.action_col.byte_length() > 0:
                    raise fail(OMX_E_ARG, "loader: dataset `" + ds.repo + "` has no action column `" + ac_name + "`")
            else:
                if frames.kind(ac) != VECTOR:
                    if opts.action_col.byte_length() > 0:
                        raise fail(OMX_E_ARG, "loader: action column `" + ac_name + "` must be VECTOR")
                else:
                    plan.c_action = ac
                    plan.d_action = frames.dim(ac)
                    plan.action_deltas = _check_deltas(opts.action_deltas, ac_name)

        if len(plan.cameras) == 0 and plan.c_state < 0 and plan.c_action < 0:
            raise fail(OMX_E_ARG, "loader: dataset `" + ds.repo + "` has no requested cameras, state, or action columns to load")

        # Check whether modalities have distinct delta horizons
        var ref_deltas = List[Float64]()
        var have_ref = False
        for i in range(len(plan.cam_deltas)):
            if not have_ref:
                ref_deltas = plan.cam_deltas[i].copy()
                have_ref = True
            elif not _deltas_equal(ref_deltas, plan.cam_deltas[i]):
                plan.distinct_horizons = True
        if plan.c_state >= 0:
            if not have_ref:
                ref_deltas = plan.state_deltas.copy()
                have_ref = True
            elif not _deltas_equal(ref_deltas, plan.state_deltas):
                plan.distinct_horizons = True
        if plan.c_action >= 0:
            if not have_ref:
                ref_deltas = plan.action_deltas.copy()
                have_ref = True
            elif not _deltas_equal(ref_deltas, plan.action_deltas):
                plan.distinct_horizons = True

        # Validate episode allowlist
        var ep_allow = Dict[Int, Int]()
        if opts.has_episodes:
            for e in opts.episodes:
                _ = ds.episode_row(e)
                if e in ep_allow:
                    raise fail(OMX_E_ARG, "loader: episode " + String(e) + " is listed twice")
                ep_allow[e] = 1

        # Index `frames` rows by `episode_index` and sort per-episode timestamps
        var n_rows = frames.rows()
        plan.row_rel_ts = List[Float64](length=n_rows, fill=0.0)
        if plan.is_ts_ns:
            plan.row_abs_i64 = List[Int64](length=n_rows, fill=0)
        else:
            plan.row_abs_f64 = List[Float64](length=n_rows, fill=0.0)
        plan.row_fi = List[Int64](length=n_rows, fill=0)

        var ep_lists = List[List[Int32]]()
        var ep_order = List[Int]()
        for r in range(n_rows):
            if frames.is_null(c_ep, r) or frames.is_null(c_ts, r):
                raise fail(OMX_E_FORMAT, "loader: frames row " + String(r) + " has NULL episode_index or timestamp")
            var ep = Int(frames.get(c_ep, r))
            _ = ds.episode_row(ep)
            var seg = plan.ep_map.get(ep, -1)
            if seg < 0:
                seg = len(ep_lists)
                plan.ep_map[ep] = seg
                ep_lists.append(List[Int32]())
                ep_order.append(ep)
            var pos_in_ep = len(ep_lists[seg])
            ep_lists[seg].append(Int32(r))
            plan.row_fi[r] = frames.get(c_fi, r) if (c_fi >= 0 and not frames.is_null(c_fi, r)) else Int64(pos_in_ep)
            if plan.is_ts_ns:
                plan.row_abs_i64[r] = frames.get(c_ts, r)
            else:
                var tf = frames.get_float(c_ts, r)
                if not _finite64(tf):
                    raise fail(OMX_E_FORMAT, "loader: frames row " + String(r) + " has non-finite timestamp")
                plan.row_abs_f64[r] = tf
                plan.row_rel_ts[r] = tf

        var n_segs = len(ep_lists)
        plan.seg_offs = List[Int](capacity=n_segs + 1)
        plan.seg_offs.append(0)
        plan.seg_rows = List[Int32](capacity=n_rows)
        if plan.is_ts_ns:
            plan.seg_ts_i64 = List[Int64](capacity=n_rows)
        else:
            plan.seg_ts_f64 = List[Float64](capacity=n_rows)

        for s in range(n_segs):
            var lo = len(plan.seg_rows)
            var sorted_ok = True
            for i in range(len(ep_lists[s])):
                var r = Int(ep_lists[s][i])
                plan.seg_rows.append(Int32(r))
                if plan.is_ts_ns:
                    var ti = plan.row_abs_i64[r]
                    if i > 0 and ti < plan.seg_ts_i64[lo + i - 1]:
                        sorted_ok = False
                    plan.seg_ts_i64.append(ti)
                else:
                    var tf = plan.row_abs_f64[r]
                    if i > 0 and tf < plan.seg_ts_f64[lo + i - 1]:
                        sorted_ok = False
                    plan.seg_ts_f64.append(tf)
            var hi = len(plan.seg_rows)
            if not sorted_ok:
                if plan.is_ts_ns:
                    _sort_seg_i64(plan.seg_rows, plan.seg_ts_i64, lo, hi)
                else:
                    _sort_seg_f64(plan.seg_rows, plan.seg_ts_f64, lo, hi)
            if plan.is_ts_ns and hi > lo:
                var t0 = plan.seg_ts_i64[lo]
                for idx in range(lo, hi):
                    var r = Int(plan.seg_rows[idx])
                    plan.row_rel_ts[r] = Float64(plan.seg_ts_i64[idx] - t0) * 1e-9
            plan.seg_offs.append(hi)

        # Evaluate SQL `where` filter and build ordered `anchors`
        var has_where = opts.where_sql.byte_length() > 0
        var keep_bits = _eval_where_keep(ds, frames, opts.where_sql, moments) if has_where else List[UInt8]()
        for r in range(n_rows):
            if opts.has_episodes:
                var ep = Int(frames.get(c_ep, r))
                if ep not in ep_allow:
                    continue
            if has_where:
                if len(keep_bits) == 0 or ((keep_bits[r >> 3] >> UInt8(r & 7)) & UInt8(1)) == 0:
                    continue
            plan.anchors.append(Int32(r))

        # Build isolated `_DecoderPool` and check camera sizes, crop/resize geometry, and memory budget
        var dec = _DecoderPool(ds, want_dec)
        var own = plan.has_own

        # Determine active episodes for sizing / multi-file workspace estimate
        var active_eps = List[Int]()
        var seen_ae = Dict[Int, Int]()
        for i in range(len(plan.anchors)):
            var ep = Int(frames.get(c_ep, Int(plan.anchors[i])))
            if ep not in seen_ae:
                seen_ae[ep] = 1
                active_eps.append(ep)
        if len(active_eps) == 0 and len(ep_order) > 0:
            active_eps.append(ep_order[0])

        var max_ws_bytes = 0
        var call_bytes = 0
        var elem_bytes = 2 if plan.dtype == LOADER_DTYPE_BF16 else 4
        var cam_out_bytes_per_anchor = 0

        for c in range(len(plan.cameras)):
            var cam_name = plan.cameras[c]
            var k = plan.cam_indices[c]
            var sh = 0
            var sw = 0
            var n_distinct_files = 1
            if own:
                if len(active_eps) > 0:
                    var hw = plan.own_src[].size_of(active_eps, cam_name)
                    sh = hw[0]
                    sw = hw[1]
            else:
                if len(active_eps) > 0:
                    var files = dec.files_of(k, active_eps)
                    n_distinct_files = len(files[0])
                    for fp in files[0]:
                        dec.trust.check(fp)
                    if dec.cam_h[k] > 0 and dec.cam_w[k] > 0:
                        sh = dec.cam_h[k]
                        sw = dec.cam_w[k]
                        # Verify a decoder can run on `ctx` even when info.json gave dimensions
                        if len(files[0]) > 0:
                            _ = dec.open_decoder(files[0][0], ctx)
                    elif len(files[0]) > 0:
                        var d0 = dec.open_decoder(files[0][0], ctx)
                        sh = d0[].height()
                        sw = d0[].width()
                elif dec.cam_h[k] > 0 and dec.cam_w[k] > 0:
                    sh = dec.cam_h[k]
                    sw = dec.cam_w[k]
            if sh <= 0 or sw <= 0:
                sh = 1
                sw = 1
            var cy = opts.crop_y if opts.has_crop else 0
            var cx = opts.crop_x if opts.has_crop else 0
            var ch = opts.crop_h if opts.has_crop else sh
            var cw = opts.crop_w if opts.has_crop else sw
            if cy + ch > sh or cx + cw > sw:
                raise fail(OMX_E_ARG, "loader: crop (" + String(cy) + ", " + String(cx) + ", " + String(ch) + ", " +
                           String(cw) + ") exceeds `" + cam_name + "` frame size " + String(sh) + " x " + String(sw))
            var oh = opts.resize_h if opts.resize_h > 0 else ch
            var ow = opts.resize_w if opts.resize_w > 0 else cw

            plan.cam_src_h.append(sh)
            plan.cam_src_w.append(sw)
            plan.cam_crop_y.append(cy)
            plan.cam_crop_x.append(cx)
            plan.cam_crop_h.append(ch)
            plan.cam_crop_w.append(cw)
            plan.cam_out_h.append(oh)
            plan.cam_out_w.append(ow)

            var t_cam = len(plan.cam_deltas[c])
            cam_out_bytes_per_anchor += t_cam * 3 * oh * ow * elem_bytes
            var u_max = plan.batch_size * t_cam
            var mult = 2 if (not own and n_distinct_files > 1) else 1
            var ws = mult * u_max * 3 * sh * sw + u_max * 4
            if ws > max_ws_bytes:
                max_ws_bytes = ws
            call_bytes = max(call_bytes, u_max * 3 * sh * sw)

        # Enforce GPU / host memory budget before allocating ring buffers or spawning worker thread
        var eff_prefetch = opts.prefetch
        if SERIAL or plan.batch_count() == 0:
            eff_prefetch = 0
        var per_anchor_out = cam_out_bytes_per_anchor
        if plan.c_state >= 0:
            per_anchor_out += len(plan.state_deltas) * plan.d_state * 4
        if plan.c_action >= 0:
            per_anchor_out += len(plan.action_deltas) * plan.d_action * 4
        var t_prim = len(ref_deltas) if len(ref_deltas) > 0 else 1
        per_anchor_out += t_prim + 24
        if plan.distinct_horizons:
            for c in range(len(plan.cam_deltas)):
                per_anchor_out += len(plan.cam_deltas[c])
            if plan.c_state >= 0:
                per_anchor_out += len(plan.state_deltas)
            if plan.c_action >= 0:
                per_anchor_out += len(plan.action_deltas)

        var batch_out_bytes = plan.batch_size * per_anchor_out
        var live_batches = eff_prefetch + 1
        var peak_need = live_batches * batch_out_bytes + max_ws_bytes
        var room = opts.budget if opts.budget >= 0 else memory_budget(ctx)
        if peak_need > room:
            var per_item_total = live_batches * per_anchor_out + ceildiv(max_ws_bytes, plan.batch_size)
            var max_b = room // per_item_total if per_item_total > 0 else 0
            var b_hint = ("set batch_size <= " + String(max_b) + ", lower prefetch, or raise gpu_budget"
                          if max_b > 0 else "not even batch_size=1 fits: lower prefetch, shrink resize, or raise gpu_budget")
            raise budget_fail("loader: batch_size " + String(plan.batch_size) + " (prefetch " + String(eff_prefetch) +
                              ") needs " + human_bytes(peak_need) + " of " + ("device" if gpu else "host") +
                              " memory, " + human_bytes(room) + " can be used; lower batch_size or prefetch",
                              peak_need, room, max_b, b_hint)
        plan.ws_budget = max(max_ws_bytes, 1)
        if not own:
            var pixels = 1
            for c in range(len(plan.cameras)):
                pixels = max(pixels, plan.cam_src_h[c] * plan.cam_src_w[c])
            dec.share_out(len(plan.cameras), plan.batch_count(), room - peak_need, pixels, call_bytes)

        self._gpu = gpu
        self._anchor_count = len(plan.anchors)
        self._batch_count = plan.batch_count()
        self._epoch = 0
        self._cons_cursor = 0
        self._sticky_err = String()
        self._ring = 0
        self._tid = 0
        self._joined = True

        comptime if THREADS:
            if eff_prefetch > 0:
                dec._open.clear()
                self._sync_mode = False
                self._plan = _LoaderPlan()
                self._dec = _DecoderPool(ds, want_dec)
                self._ctx = ctx
                self._perm = List[Int32]()
                var cap = min(eff_prefetch, max(self._batch_count, 1))
                var rmem = unsafe_alloc[_PrefetchRing](1)
                rmem.unsafe_write(_PrefetchRing(cap, plan^, dec^, ctx, 0))
                self._ring = Int(rmem)
                var spawned_tid = 0
                var rc = start_thread(_loader_worker_entry, self._ring, spawned_tid)
                if rc != 0:
                    _ = rmem.unsafe_take_pointee()
                    rmem.unsafe_free()
                    self._ring = 0
                    raise Error("loader: pthread_create failed with status " + String(rc))
                self._tid = spawned_tid
                self._joined = False
                return

        self._sync_mode = True
        self._perm = _build_perm(plan.anchors, plan.shuffle, plan.seed, 0)
        self._plan = plan^
        self._dec = dec^
        self._ctx = ctx

    def stop(mut self):
        """Ends the loader's thread, when there is one, and waits for it: not to be called while holding a `gpu_turn`."""
        comptime if THREADS:
            if not self._sync_mode and self._ring != 0 and not self._joined:
                var st = ptr_at[_RingP](self._ring)
                _ = external_call["pthread_mutex_lock", c_int](st[].mutex)
                st[].stop = True
                _ = external_call["pthread_cond_signal", c_int](st[].cv_prod)
                _ = external_call["pthread_mutex_unlock", c_int](st[].mutex)
                _ = join_thread(self._tid)
                self._joined = True

    def __del__(deinit self):
        self.stop()
        if not self._sync_mode and self._ring != 0:
            var st = ptr_at[_RingP](self._ring)
            with gpu_turn():
                _ = st.unsafe_take_pointee()
            st.unsafe_free()
            self._ring = 0

    def anchor_count(self) -> Int:
        return self._anchor_count

    def batch_count(self) -> Int:
        return self._batch_count

    def on_gpu(self) -> Bool:
        return self._gpu

    def epoch(self) -> Int:
        return self._epoch

    def set_epoch(mut self, epoch: Int):
        """Resets iteration to batch 0 for `epoch` (re-permuting deterministically when `shuffle=True`)."""
        self._epoch = epoch
        self._cons_cursor = 0
        self._sticky_err = String()
        comptime if THREADS:
            if not self._sync_mode and self._ring != 0:
                var st = ptr_at[_RingP](self._ring)
                var new_perm = _build_perm(st[].plan.anchors, st[].plan.shuffle, st[].plan.seed, epoch)
                _ = external_call["pthread_mutex_lock", c_int](st[].mutex)
                st[].drain_locked()
                st[].gen += 1
                st[].epoch = epoch
                st[].prod_cursor = 0
                st[].perm = new_perm^
                _ = external_call["pthread_cond_signal", c_int](st[].cv_prod)
                _ = external_call["pthread_mutex_unlock", c_int](st[].mutex)
                return
        self._perm = _build_perm(self._plan.anchors, self._plan.shuffle, self._plan.seed, epoch)

    def reset(mut self):
        """Rewinds iteration to batch 0 of the current epoch."""
        self.set_epoch(self._epoch)

    def next_ptr(mut self) raises -> Int:
        """Returns heap `Pointer[LoaderBatch, MutAnyOrigin]` address for the next batch, or `0` at end of epoch."""
        if self._sticky_err.byte_length() > 0:
            raise Error(self._sticky_err)
        if self._cons_cursor >= self._batch_count:
            return 0
        comptime if THREADS:
            if not self._sync_mode and self._ring != 0:
                var st = ptr_at[_RingP](self._ring)
                _ = external_call["pthread_mutex_lock", c_int](st[].mutex)
                while st[].count == 0 and st[].sticky_err.byte_length() == 0:
                    _ = external_call["pthread_cond_wait", c_int](st[].cv_cons, st[].mutex)
                if st[].count == 0:
                    var serr = st[].sticky_err
                    _ = external_call["pthread_mutex_unlock", c_int](st[].mutex)
                    self._sticky_err = serr
                    raise Error(serr)
                var slot = st[].head
                var b_ptr = st[].ring_batch[slot]
                var err_msg = st[].ring_err[slot]
                st[].ring_batch[slot] = 0
                st[].ring_err[slot] = String()
                st[].head = (slot + 1) % st[].cap
                st[].count -= 1
                self._cons_cursor += 1
                _ = external_call["pthread_cond_signal", c_int](st[].cv_prod)
                _ = external_call["pthread_mutex_unlock", c_int](st[].mutex)
                if err_msg.byte_length() > 0:
                    self._sticky_err = err_msg
                    raise Error(err_msg)
                return b_ptr

        var b_idx = self._cons_cursor
        var start = b_idx * self._plan.batch_size
        var end = min(start + self._plan.batch_size, len(self._perm))
        var batch_anchors = List[Int32](capacity=max(end - start, 0))
        for k in range(start, end):
            batch_anchors.append(self._perm[k])
        self._cons_cursor += 1
        try:
            var at = 0
            with gpu_turn(on_gpu(self._ctx)):
                var batch = _produce_batch(self._plan, self._dec, self._ctx, batch_anchors)
                var mem = unsafe_alloc[LoaderBatch](1)
                mem.unsafe_write(batch^)
                at = Int(mem)
            _ = batch_anchors^
            return at
        except e:
            _ = batch_anchors^
            self._sticky_err = String(e)
            raise e^

    def next(mut self) raises -> Optional[LoaderBatch]:
        var ptr = self.next_ptr()
        if ptr == 0:
            return None
        var p = ptr_at[_BatchP](ptr)
        var out = p.unsafe_take_pointee()
        p.unsafe_free()
        return Optional[LoaderBatch](out^)
