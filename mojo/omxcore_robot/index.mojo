"""F-237: the moments index, native (docs/design/robot-api.md 1.2 `Index`, 2.1 `omx_index_*`).

An index is one moments table plus what ranks it:

    dataset TEXT, robot TEXT, episode INT, t FLOAT (seconds from the episode's start), task TEXT, seconds FLOAT (the episode's
    length), vector VECTOR(dim)

the reference's format (robot/_ref/search.py `moments_table`), so a pool saved by either side loads in the other. Moments are grouped
by episode, a group a (dataset, episode) in the order the moments first name it (the reference's episode rows), and ranked by the
engine's VectorIndex (vector.mojo: CPU SIMD or the GPU kernels), built on the first search and rebuilt only after rows are added
(or when a GPU search finds it on the CPU).

    var idx = MomentIndex.open("build/robotics/index.parquet")          # or MomentIndex(EmbedderInfo(...)) + add(ds, name, ...)
    var q = SearchQuery(); q.kind = QUERY_LIKE; q.like_datasets = ["lerobot/svla_so100_pickplace"]; q.like_episodes = [3]
    q.where = "seconds > 10"; q.has_where = True
    var hits = idx.search(q)          # dataset, episode, task, robot, score, row (+ t for moments), best first

The rules, each the reference's (the oracle tests compare every unit, CPU and GPU):
- by vector: unit episode is each episode's best moment (VEC_GROUP_MAX), unit moment every moment (VEC_ROWS).
- by example (one or several (dataset, episode)): the mean of their episodes' normalised mean vectors, normalised (`group_vector`);
  unit episode ranks the episodes' own mean vectors (VEC_GROUP_MEAN), unit moment every moment. The examples' episodes are left out
  of the answer unless `exclude_examples` is off.
- `where`: one SQL boolean over the moments table's columns, run by the engine's filter (vecsql.mojo `where_mask`), so `t` works
  too. It always selects moments: unit moment keeps those moments, unit episode by vector ranks each episode by its best kept moment,
  unit episode by example keeps an episode with at least one kept moment. For the episode-level columns (dataset, robot, episode,
  task, seconds: one value an episode) that is the reference's filter over its episodes table exactly. A `keep` bitmap over the
  moments (the caller's own filter) is ANDed with it.
- ties go to the lower row (episode); fewer than k come back when fewer pass. `row` is the moment's row, or the episode's group number
  (the reference's `row` for each unit).
The embedder: the file's key-value metadata `omxcore.embedder` (JSON: model_id, dim, normalized, and since F-237 plugin and
plugin_version) is read on open and written on save, byte for byte as read (a pool saved before F-230 records none, and is searched
as before). A query vector of another width, or a check against another model (`check_embedder`), is OMX_E_MISMATCH.
Errors carry their code (errors.mojo `fail`): arguments OMX_E_ARG, a missing file OMX_E_IO, a malformed one OMX_E_FORMAT.
"""
from omxcore.addr import ptr_at
from std.collections import Dict
from std.math import ceildiv, sqrt
from std.os.path import isfile, isdir, dirname
from std.bit import pop_count
from omxcore.table import Table, SharedTable, INT, TEXT, FLOAT, VECTOR, F32_COLUMN
from omxcore.parquet import read_parquet, write_parquet, parquet_columns, ParquetResult
from omxcore.vector import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, check_query, check_device_vectors
from omxcore.vecsql import where_mask
from omxcore.sql import lower_ascii
from omxcore.bind import Catalog
from omxcore.gpu import gpu_available
from omxcore.gpu_age import old_gpu_note
from omxcore.json import parse_json, json_string, J_OBJ, J_STR, J_NUM, J_BOOL
from .dataset import Dataset
from omxcore.errors import fail, within, code_of, OMX_OK, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_MISMATCH, OMX_E_NO_GPU

comptime EMBEDDER_KEY = "omxcore.embedder"
comptime MOMENTS_TABLE = "moments"
comptime UNIT_EPISODE = 0
comptime UNIT_MOMENT = 1
comptime QUERY_VECTOR = 0
comptime QUERY_LIKE = 1
comptime DEVICE_AUTO = -1
comptime DEVICE_CPU = 0
comptime DEVICE_GPU = 1
comptime _EP_LIMIT = 1 << 40         # an episode number fits below this (the group key is dataset code * 2^40 + episode)
comptime NORM_TOLERANCE = 2e-3       # a normalised embedder's rows: |length^2 - 1| at most this (omx_vec_add_rows' rule)


def moment_columns() -> List[String]:
    return ["dataset", "robot", "episode", "t", "task", "seconds", "vector"]


struct EmbedderInfo(Copyable, Movable):
    """What made an index's vectors. `recorded` False: the index records none (a pool saved before F-230), and only its width is
    known. `raw` is the JSON as a file held it (written back unchanged, so a load and a save keep the bytes); "" for one made here."""
    var model_id: String
    var dim: Int
    var normalized: Bool
    var plugin: String
    var plugin_version: String
    var recorded: Bool
    var raw: String

    def __init__(out self, dim: Int):
        self.model_id = String()
        self.dim = dim
        self.normalized = False
        self.plugin = String()
        self.plugin_version = String()
        self.recorded = False
        self.raw = String()

    def __init__(out self, model_id: String, dim: Int, normalized: Bool, plugin: String = "", plugin_version: String = ""):
        self.model_id = model_id
        self.dim = dim
        self.normalized = normalized
        self.plugin = plugin
        self.plugin_version = plugin_version
        self.recorded = True
        self.raw = String()

    def json(self) -> String:
        """The `omxcore.embedder` value: the text read, else the reference's shape (json.dumps of model_id, dim, normalized), plus
        plugin and plugin_version when known."""
        if self.raw.byte_length() > 0:
            return self.raw
        var s = String('{"model_id": ') + json_string(self.model_id) + ', "dim": ' + String(self.dim) + ', "normalized": ' + \
                ("true" if self.normalized else "false")
        if self.plugin.byte_length() > 0:
            s += ', "plugin": ' + json_string(self.plugin)
        if self.plugin_version.byte_length() > 0:
            s += ', "plugin_version": ' + json_string(self.plugin_version)
        return s + "}"

    def describe(self) -> String:
        return self.model_id + " (" + String(self.dim) + "-d, " + ("normalised" if self.normalized else "not normalised") + ")"

    def same_model(self, other: EmbedderInfo) -> Bool:
        return self.model_id == other.model_id and self.dim == other.dim and self.normalized == other.normalized


def parse_embedder(text: String, where: String) raises -> EmbedderInfo:
    """The `omxcore.embedder` JSON (model_id, dim, normalized required; plugin, plugin_version optional). OMX_E_FORMAT when malformed."""
    try:
        var doc = parse_json(text)
        var r = doc.root()
        if doc.kind(r) != J_OBJ:
            raise Error("not a JSON object")
        var m = doc.get(r, "model_id")
        var d = doc.get(r, "dim")
        var nz = doc.get(r, "normalized")
        if m < 0 or doc.kind(m) != J_STR or d < 0 or doc.kind(d) != J_NUM or nz < 0 or doc.kind(nz) != J_BOOL:
            raise Error("needs model_id (a string), dim (a number) and normalized (true / false)")
        var dim_f = doc.number(d)
        if not (dim_f >= 1 and dim_f <= 65536 and Float64(Int(dim_f)) == dim_f):
            raise Error("dim " + String(dim_f) + " is not a width 1 .. 65536")
        var info = EmbedderInfo(doc.string(m), Int(dim_f), doc.boolean(nz))
        var p = doc.get(r, "plugin")
        if p >= 0 and doc.kind(p) == J_STR:
            info.plugin = doc.string(p)
        var pv = doc.get(r, "plugin_version")
        if pv >= 0 and doc.kind(pv) == J_STR:
            info.plugin_version = doc.string(pv)
        info.raw = text
        return info^
    except e:
        if code_of(e) != OMX_OK:
            raise within(e, where + ": the " + EMBEDDER_KEY + " metadata: ")
        raise fail(OMX_E_FORMAT, where + ": the " + EMBEDDER_KEY + " metadata: " + String(e))


struct SearchQuery(Copyable, Movable):
    """One search (the C `omx_search_query`): exactly one of a vector (QUERY_VECTOR) or examples (QUERY_LIKE: (dataset, episode)
    pairs); `where` (has_where) SQL over the moments; `keep` a bitmap over the moments (empty: all); k 1 .. VEC_MAX_K; unit
    UNIT_EPISODE / UNIT_MOMENT; device DEVICE_AUTO (the GPU when there is one) / _CPU / _GPU."""
    var kind: Int
    var vector: List[Float32]
    var like_datasets: List[String]
    var like_episodes: List[Int]
    var where: String
    var has_where: Bool
    var keep: List[UInt8]
    var k: Int
    var unit: Int
    var exclude_examples: Bool
    var device: Int

    def __init__(out self):
        self.kind = QUERY_VECTOR
        self.vector = List[Float32]()
        self.like_datasets = List[String]()
        self.like_episodes = List[Int]()
        self.where = String()
        self.has_where = False
        self.keep = List[UInt8]()
        self.k = 10
        self.unit = UNIT_EPISODE
        self.exclude_examples = True
        self.device = DEVICE_AUTO


def _bit(bits: List[UInt8], i: Int) -> Bool:
    return (bits[i >> 3] >> UInt8(i & 7)) & 1 == 1


def _any_bit(bits: List[UInt8], n: Int) -> Bool:
    for b in range(n >> 3):
        if bits[b] != 0:
            return True
    if n & 7 != 0 and (bits[n >> 3] & ((UInt8(1) << UInt8(n & 7)) - 1)) != 0:
        return True
    return False


struct MomentIndex(Movable):
    var table: SharedTable
    var info: EmbedderInfo
    var dim: Int
    var c_dataset: Int                # the moments table's columns (a loaded file keeps its own order)
    var c_robot: Int
    var c_episode: Int
    var c_t: Int
    var c_task: Int
    var c_seconds: Int
    var c_vector: Int
    var group: List[Int]              # each moment's episode group (first-seen order of (dataset, episode))
    var first: List[Int]              # each group's first moment
    var gkey: Dict[Int, Int]          # dataset code * 2^40 + episode -> group
    var _vi: VectorIndex
    var _vi_ok: Bool                  # _vi holds the current rows (built)
    var _gpu: Int                     # -1 not asked yet, 0 / 1: gpu_available()
    var _vecs_on_host: Bool           # False while device-added vectors live only on the GPU in _vi

    def __init__(out self, info: EmbedderInfo) raises:
        """An empty index for vectors of info.dim (info.recorded False: no embedder recorded)."""
        if info.dim < 1 or info.dim > 65536:
            raise fail(OMX_E_ARG, "an index's width is 1 .. 65536, not " + String(info.dim))
        var t = Table()
        _ = t.add_column("dataset", TEXT)
        _ = t.add_column("robot", TEXT)
        _ = t.add_column("episode", INT)
        _ = t.add_column("t", FLOAT)
        _ = t.add_column("task", TEXT)
        _ = t.add_column("seconds", FLOAT)
        _ = t.add_vector_column("vector", info.dim)
        self.table = t^.share()
        self.info = info.copy()
        self.dim = info.dim
        self.c_dataset = 0
        self.c_robot = 1
        self.c_episode = 2
        self.c_t = 3
        self.c_task = 4
        self.c_seconds = 5
        self.c_vector = 6
        self.group = List[Int]()
        self.first = List[Int]()
        self.gkey = Dict[Int, Int]()
        self._vi = VectorIndex(info.dim)
        self._vi_ok = False
        self._gpu = -1
        self._vecs_on_host = True

    def __init__(out self, var table: SharedTable, info: EmbedderInfo, where: String) raises:
        """An index over a moments table (checked: the seven columns and their kinds, no NULL dataset / episode / vector)."""
        var cs = List[Int]()
        var names = moment_columns()
        for n in names:
            var c = table.index(n)
            if c < 0:
                raise fail(OMX_E_FORMAT, where + ": a moments index needs the columns dataset, robot, episode, t, task, seconds, "
                           "vector; `" + n + "` is missing")
            cs.append(c)
        var want = [TEXT, TEXT, INT, FLOAT, TEXT, FLOAT, VECTOR]
        var said = ["TEXT", "TEXT", "INT", "FLOAT", "TEXT", "FLOAT", "VECTOR (a fixed-size list of float32)"]
        for i in range(7):
            if table.kind(cs[i]) != want[i]:
                raise fail(OMX_E_FORMAT, where + ": column `" + names[i] + "` is " + String(table.kind(cs[i])) + ", not " + said[i])
        for i in [0, 2, 6]:
            if table.null_count(cs[i]) > 0:
                raise fail(OMX_E_FORMAT, where + ": column `" + names[i] + "` holds " + String(table.null_count(cs[i])) + " NULLs")
        var dim = table.dim(cs[6])
        if info.recorded and info.dim != dim:
            raise fail(OMX_E_FORMAT, where + ": the index records " + info.describe() + " but holds " + String(dim) + "-wide vectors")
        self.table = table^
        self.info = info.copy()
        self.info.dim = dim
        self.dim = dim
        self.c_dataset = cs[0]
        self.c_robot = cs[1]
        self.c_episode = cs[2]
        self.c_t = cs[3]
        self.c_task = cs[4]
        self.c_seconds = cs[5]
        self.c_vector = cs[6]
        self.group = List[Int]()
        self.first = List[Int]()
        self.gkey = Dict[Int, Int]()
        self._vi = VectorIndex(dim)
        self._vi_ok = False
        self._gpu = -1
        self._vecs_on_host = True
        self._regroup(where)

    @staticmethod
    def open(path: String) raises -> MomentIndex:
        """A saved pool (the reference's Parquet, or one `save` wrote), read by the engine's Parquet reader."""
        if isdir(path) or not isfile(path):
            raise fail(OMX_E_IO, "`" + path + "` is not a file this process can read")
        var res: ParquetResult
        try:
            var have = parquet_columns(String(path))
            for n in moment_columns():
                if n not in have:
                    raise fail(OMX_E_FORMAT, "`" + path + "`: a moments index needs the columns dataset, robot, episode, t, task, "
                               "seconds, vector; `" + n + "` is missing")
            res = read_parquet(String(path), moment_columns(), compact=False)
        except e:
            if code_of(e) != OMX_OK:
                raise e^
            var why = String(e)                          # (F-231c: the reader's message names the file already: not twice)
            raise fail(OMX_E_FORMAT, why if ("`" + path + "`") in why else "`" + path + "`: " + why)
        var info = EmbedderInfo(1)
        var raw = res.value(EMBEDDER_KEY)
        if raw:
            info = parse_embedder(raw.value(), "`" + path + "`")
        return MomentIndex(res.take_table().share(), info, "`" + path + "`")

    def _regroup(mut self, where: String) raises:
        var n = self.table.rows()
        self.group = List[Int](length=n, fill=0)
        self.first = List[Int]()
        self.gkey = Dict[Int, Int]()
        for r in range(n):
            var e = Int(self.table.get(self.c_episode, r))
            if e < 0 or e >= _EP_LIMIT:
                raise fail(OMX_E_FORMAT, where + ": moment " + String(r) + " names episode " + String(e) + " (0 .. 2^40 - 1)")
            var key = Int(self.table.get(self.c_dataset, r)) * _EP_LIMIT + e
            var g = self.gkey.get(key, -1)
            if g < 0:
                g = len(self.first)
                self.gkey[key] = g
                self.first.append(r)
            self.group[r] = g
        self._vi_ok = False

    def rows(self) -> Int:
        return self.table.rows()

    def episodes(self) -> Int:
        return len(self.first)

    def materialize_table(mut self) raises -> SharedTable:
        """Ensures `self.table`'s `vector` column holds all rows on the host (downloading GPU-staged vectors once when needed)."""
        if not self._vecs_on_host:
            self._vi.ensure_host_data()
            self.table._table[].cols[self.c_vector].vecs = self._vi.data.copy()
            self.table._table[].check()
            self._vecs_on_host = True
        return self.table

    # ---- adding moments (vectors made outside: the plain "vectors in" path) ----------------------------------------------
    def add(mut self, ds: Dataset, name: String, episodes: List[Int], ts: List[Float64], vectors: Pointer[Float32, ImmutAnyOrigin]) raises:
        """Appends len(episodes) moments of dataset `ds` under the name `name` (the `dataset` column; the reference uses the repo id):
        episode e at time ts[i] (seconds from its start) with vector i (dim float32, row-major, copied). robot, task and seconds come
        from the dataset's episodes table. Every row is checked first (nothing is added on a refusal)."""
        var n = len(episodes)
        if len(ts) != n:
            raise fail(OMX_E_ARG, "add: " + String(n) + " episodes but " + String(len(ts)) + " times")
        if name.byte_length() == 0:
            raise fail(OMX_E_ARG, "add: the dataset's name is empty")
        var et = ds.episodes_table()
        var c_task = et.index("task")
        var c_sec = et.index("seconds")
        if c_task < 0 or et.kind(c_task) != TEXT or c_sec < 0 or et.kind(c_sec) != FLOAT:
            raise fail(OMX_E_FORMAT, "add: the dataset's episodes table has no TEXT task and FLOAT seconds columns")
        var rows = List[Int](capacity=n)
        for i in range(n):
            var e = episodes[i]
            var r = ds._ep_index.get(e, -1)
            if r < 0:
                raise fail(OMX_E_ARG, "add: moment " + String(i) + ": the dataset has no episode " + String(e))
            var x = ts[i]
            if x != x or x - x != x - x:
                raise fail(OMX_E_ARG, "add: moment " + String(i) + ": time " + String(x) + " is not finite")
            rows.append(r)
        var dim = self.dim
        for i in range(n):
            var s = Float64(0)
            for d in range(dim):
                var x = Float64(vectors[i * dim + d])
                s += x * x
            if s != s or s - s != s - s:
                raise fail(OMX_E_ARG, "add: vector " + String(i) + " holds a NaN or an infinity")
            if self.info.recorded and self.info.normalized and not (abs(s - 1.0) <= NORM_TOLERANCE):
                raise fail(OMX_E_ARG, "add: vector " + String(i) + " has length^2 " + String(s) + "; the embedder `" +
                           self.info.model_id + "` was recorded as normalised")
        _ = self.materialize_table()
        # a new table: the old rows (their buffers copied once), then the new ones
        var old = self.table
        var t = Table()
        var names = moment_columns()
        var src_cols = [self.c_dataset, self.c_robot, self.c_episode, self.c_t, self.c_task, self.c_seconds, self.c_vector]
        for i in range(7):
            ref sc = old._table[].cols[src_cols[i]]
            var oc = t.add_vector_column(names[i], dim) if i == 6 else t.add_column(names[i], sc.kind, scale=sc.scale)
            ref dc = t.cols[oc]
            dc.copy_values_from(sc)
            dc.validity = sc.validity.copy()
            dc.nulls = sc.nulls
            if sc.kind == TEXT:
                dc.dict = sc.dict
            if i == 6:
                dc.vecs = sc.vecs.copy()
        var robot = ds.robot
        for i in range(n):
            t.append_text(0, name)
            t.append_text(1, robot)
            t.append(2, Int64(episodes[i]))
            t.append_float(3, ts[i])
            var r = rows[i]
            if et.is_null(c_task, r):
                t.append_null(4)
            else:
                t.append_text(4, et.text_of(c_task, Int(et.get(c_task, r))))
            if et.is_null(c_sec, r):
                t.append_null(5)
            else:
                t.append_float(5, et.get_float(c_sec, r))
        t.append_vectors(6, vectors, n)
        t.check()
        self.table = t^.share()
        self.c_dataset = 0
        self.c_robot = 1
        self.c_episode = 2
        self.c_t = 3
        self.c_task = 4
        self.c_seconds = 5
        self.c_vector = 6
        self._vi = VectorIndex(dim)
        self._regroup("add")

    def add_device(mut self, ds: Dataset, name: String, episodes: List[Int], ts: List[Float64],
                   device_ptr: Int, device_id: Int) raises:
        """F-245: appends `len(episodes)` moments whose `n * dim` float32 vectors already sit on the GPU (`device_ptr` on
        `device_id` 0, the engine's context), keeping them on the GPU with no host round trip. Every row is checked on the GPU
        first (nothing is added on a refusal)."""
        var n = len(episodes)
        if len(ts) != n:
            raise fail(OMX_E_ARG, "add_device: " + String(n) + " episodes but " + String(len(ts)) + " times")
        if name.byte_length() == 0:
            raise fail(OMX_E_ARG, "add_device: the dataset's name is empty")
        if not gpu_available():
            raise fail(OMX_E_NO_GPU, "add_device: no GPU on this machine or build" + old_gpu_note(),
                       "pass host vectors to omx_index_add instead")
        if device_id != 0:
            raise fail(OMX_E_ARG, "add_device: device_id must be 0 (the engine's GPU context), not " + String(device_id))
        if n > 0 and device_ptr == 0:
            raise fail(OMX_E_ARG, "add_device: vectors_device is NULL")
        var et = ds.episodes_table()
        var c_task = et.index("task")
        var c_sec = et.index("seconds")
        if c_task < 0 or et.kind(c_task) != TEXT or c_sec < 0 or et.kind(c_sec) != FLOAT:
            raise fail(OMX_E_FORMAT, "add_device: the dataset's episodes table has no TEXT task and FLOAT seconds columns")
        var rows = List[Int](capacity=n)
        for i in range(n):
            var e = episodes[i]
            if e < 0 or e >= _EP_LIMIT:
                raise fail(OMX_E_ARG, "add_device: moment " + String(i) + ": episode " + String(e) + " is not 0 .. 2^40 - 1")
            var r = ds._ep_index.get(e, -1)
            if r < 0:
                raise fail(OMX_E_ARG, "add_device: moment " + String(i) + ": the dataset has no episode " + String(e))
            var x = ts[i]
            if x != x or x - x != x - x:
                raise fail(OMX_E_ARG, "add_device: moment " + String(i) + ": time " + String(x) + " is not finite")
            rows.append(r)
        if n == 0:
            return
        try:
            check_device_vectors(device_ptr, device_id, n, self.dim, self.info.recorded and self.info.normalized,
                                 NORM_TOLERANCE, self.info.model_id, "add_device")
        except e:
            if code_of(e) != OMX_OK:
                raise e^
            raise fail(OMX_E_ARG, String(e))
        var old_n = self.table.rows()
        if self._vi.rows() != old_n:
            var vi = VectorIndex(self.dim)
            var vp = self.table._table[].cols[self.c_vector].vecs.unsafe_ptr()
            vi.add_rows_from(ptr_at[Pointer[Float32, ImmutAnyOrigin]](Int(vp)), old_n, self.group)
            self._vi = vi^
        var old = self.table
        var t = Table()
        var names = moment_columns()
        var src_cols = [self.c_dataset, self.c_robot, self.c_episode, self.c_t, self.c_task, self.c_seconds, self.c_vector]
        for i in range(7):
            ref sc = old._table[].cols[src_cols[i]]
            var oc = t.add_vector_column(names[i], self.dim) if i == 6 else t.add_column(names[i], sc.kind, scale=sc.scale)
            ref dc = t.cols[oc]
            dc.copy_values_from(sc)
            dc.validity = sc.validity.copy()
            dc.nulls = sc.nulls
            if sc.kind == TEXT:
                dc.dict = sc.dict
        var robot = ds.robot
        for i in range(n):
            t.append_text(0, name)
            t.append_text(1, robot)
            t.append(2, Int64(episodes[i]))
            t.append_float(3, ts[i])
            var r = rows[i]
            if et.is_null(c_task, r):
                t.append_null(4)
            else:
                t.append_text(4, et.text_of(c_task, Int(et.get(c_task, r))))
            if et.is_null(c_sec, r):
                t.append_null(5)
            else:
                t.append_float(5, et.get_float(c_sec, r))
            t.cols[6].push(0, True)
        var new_ts = t^.share()
        var total = old_n + n
        var all_group = List[Int](length=total, fill=0)
        var all_first = List[Int]()
        var all_gkey = Dict[Int, Int]()
        for r in range(total):
            var e = Int(new_ts.get(2, r))
            var key = Int(new_ts.get(0, r)) * _EP_LIMIT + e
            var g = all_gkey.get(key, -1)
            if g < 0:
                g = len(all_first)
                all_gkey[key] = g
                all_first.append(r)
            all_group[r] = g
        var new_groups = List[Int](capacity=n)
        for i in range(n):
            new_groups.append(all_group[old_n + i])
        self._vi.add_rows_device(device_ptr, device_id, n, new_groups, check_finite=False, check_unit=False, caller="add_device")
        self.table = new_ts^
        self.c_dataset = 0
        self.c_robot = 1
        self.c_episode = 2
        self.c_t = 3
        self.c_task = 4
        self.c_seconds = 5
        self.c_vector = 6
        self.group = all_group^
        self.first = all_first^
        self.gkey = all_gkey^
        self._vecs_on_host = False
        self._vi_ok = False

    # ---- the embedder ------------------------------------------------------------------------------------------------
    def check_embedder(self, e: EmbedderInfo) raises:
        """Refuses (OMX_E_MISMATCH) another model than the index records, or one whose vectors are not as wide as the index's."""
        if self.info.recorded and not self.info.same_model(e):
            raise fail(OMX_E_MISMATCH, "the index was embedded by " + self.info.describe() + "; the embedder " + e.describe() +
                       " makes vectors it cannot be searched with",
                       "use the plugin of " + self.info.model_id + " (--embedder), or embed the datasets again with this one")
        if e.dim != self.dim:
            raise fail(OMX_E_MISMATCH, "the embedder " + e.describe() + " makes vectors the index cannot be searched with: the index "
                       "holds " + String(self.dim) + "-wide vectors")

    # ---- save --------------------------------------------------------------------------------------------------------
    def save(mut self, path: String) raises:
        """Parquet (written to a temporary name and renamed into place), the embedder under `omxcore.embedder` when recorded."""
        var parent = dirname(path)
        if parent.byte_length() > 0 and not isdir(parent):
            raise fail(OMX_E_IO, "save: the folder of `" + path + "` does not exist")
        if isdir(path):
            raise fail(OMX_E_IO, "save: `" + path + "` is a folder")
        var tbl = self.materialize_table()
        var extra = List[String]()
        if self.info.recorded:
            extra.append(EMBEDDER_KEY)
            extra.append(self.info.json())
        try:
            write_parquet(path, tbl, extra=extra)
        except e:
            if code_of(e) != OMX_OK:
                raise e^
            raise fail(OMX_E_IO, "save `" + path + "`: " + String(e))

    # ---- the moments of one dataset (SQL table `moments` once attached) ------------------------------------------------
    def rows_of(mut self, name: String) raises -> SharedTable:
        """The moments whose `dataset` is `name`, as their own table (columns in the index's order)."""
        var code = self.table.code_of(self.c_dataset, name)
        var keep = List[Int]()
        if code >= 0:
            for r in range(self.table.rows()):
                if Int(self.table.get(self.c_dataset, r)) == code:
                    keep.append(r)
        if len(keep) == 0:
            var held = String()
            var d = self.table.dictionary(self.c_dataset)
            for i in range(len(d)):
                held += (", " if i > 0 else "") + d[i]
            raise fail(OMX_E_ARG, "the index holds no moments of `" + name + "` (it holds " + held + ")",
                       "attach it under the name the index uses")
        var src = self.materialize_table()
        var t = Table()
        for c in range(src.columns()):
            ref sc = src._table[].cols[c]
            var oc = t.add_vector_column(sc.name, sc.dim) if sc.kind == VECTOR else t.add_column(sc.name, sc.kind, scale=sc.scale)
            ref dc = t.cols[oc]
            if sc.kind == TEXT:
                dc.dict = sc.dict
            dc.values = List[Int64](capacity=len(keep))
            for r in keep:
                dc.push(sc.get(r), not sc.is_null(r))
            if sc.kind == VECTOR:
                dc.vecs = List[Float32](capacity=len(keep) * sc.dim)
                var p = sc.vecs.unsafe_ptr()
                for r in keep:
                    for d in range(sc.dim):
                        dc.vecs.append(p[r * sc.dim + d])
        t.check()
        return t^.share()

    # ---- search ------------------------------------------------------------------------------------------------------
    def _ensure(mut self, device: Int) raises -> Int:
        """The VectorIndex for the current rows, on the GPU when the search will run there; the device to search on (0 / 1)."""
        if device < DEVICE_AUTO or device > DEVICE_GPU:
            raise fail(OMX_E_ARG, "device is -1 (auto), 0 (CPU) or 1 (GPU), not " + String(device))
        if self._gpu < 0:
            self._gpu = 1 if gpu_available() else 0
        if device == DEVICE_GPU and self._gpu == 0:
            raise fail(OMX_E_NO_GPU, "a GPU search was asked for and this machine (or build) has none" + old_gpu_note(),
                       "search on the CPU: OMX_DEVICE_CPU or OMX_DEVICE_AUTO")
        var want_gpu = device == DEVICE_GPU or (device == DEVICE_AUTO and self._gpu == 1)
        if not self._vi_ok or (want_gpu and not self._vi.on_gpu()):
            if self._vi.rows() == self.table.rows():
                self._vi.build(want_gpu)
            else:
                var vi = VectorIndex(self.dim)
                var vp = self.table._table[].cols[self.c_vector].vecs.unsafe_ptr()
                vi.add_rows_from(ptr_at[Pointer[Float32, ImmutAnyOrigin]](Int(vp)), self.table.rows(), self.group)
                vi.build(want_gpu)
                self._vi = vi^
            self._vi_ok = True
        return 1 if want_gpu else 0

    def search(mut self, q: SearchQuery) raises -> SharedTable:
        if q.k < 1 or q.k > VEC_MAX_K:
            raise fail(OMX_E_ARG, "k is 1 .. " + String(VEC_MAX_K) + ", not " + String(q.k))
        if q.unit != UNIT_EPISODE and q.unit != UNIT_MOMENT:
            raise fail(OMX_E_ARG, "unit is 0 (episode) or 1 (moment), not " + String(q.unit))
        if q.kind != QUERY_VECTOR and q.kind != QUERY_LIKE:
            raise fail(OMX_E_ARG, "the query kind is 0 (a vector) or 1 (examples), not " + String(q.kind))
        var n = self.table.rows()
        if len(q.keep) > 0 and len(q.keep) < ceildiv(n, 8):
            raise fail(OMX_E_ARG, "the keep bitmap has " + String(len(q.keep)) + " bytes, " + String(ceildiv(n, 8)) + " needed for " +
                       String(n) + " moments")
        var groups = List[Int]()
        if q.kind == QUERY_LIKE:
            if len(q.like_datasets) != len(q.like_episodes) or len(q.like_episodes) == 0:
                raise fail(OMX_E_ARG, "a search by example names at least one (dataset, episode)")
            for i in range(len(q.like_episodes)):
                var code = self.table.code_of(self.c_dataset, q.like_datasets[i])
                var e = q.like_episodes[i]
                var g = -1
                if code >= 0 and e >= 0 and e < _EP_LIMIT:
                    g = self.gkey.get(code * _EP_LIMIT + e, -1)
                if g < 0:
                    raise fail(OMX_E_ARG, "example (" + q.like_datasets[i] + ", " + String(e) + "): the index holds no moments of it")
                groups.append(g)
        else:
            if len(q.vector) != self.dim:
                raise fail(OMX_E_MISMATCH, "a query vector of " + String(len(q.vector)) + " values; the index holds " + String(self.dim) +
                           "-wide vectors" + ((" (" + self.info.model_id + ")") if self.info.recorded else ""))
            try:
                check_query(q.vector)
            except e:
                raise fail(OMX_E_ARG, String(e))
        # the moments a search may answer: where (the engine's filter) AND keep
        var rows_keep = List[UInt8]()
        if len(q.keep) > 0:
            rows_keep = List[UInt8](length=ceildiv(n, 8), fill=0)
            for i in range(len(rows_keep)):
                rows_keep[i] = q.keep[i]
        if q.has_where and n > 0:
            if not self._vecs_on_host and "vector" in lower_ascii(q.where):
                _ = self.materialize_table()
            var cat = Catalog()
            cat.add_table(MOMENTS_TABLE, self.table)
            var m: List[UInt8]
            try:
                m = where_mask(cat, MOMENTS_TABLE, q.where)
            except e:
                if code_of(e) != OMX_OK:
                    raise e^
                raise fail(OMX_E_ARG, "where: " + String(e))
            if len(rows_keep) == 0:
                rows_keep = m^
            else:
                for i in range(len(rows_keep)):
                    rows_keep[i] &= m[i]
        var out = self._result_shape(q.unit)
        if n == 0 or (len(rows_keep) > 0 and not _any_bit(rows_keep, n)):
            return out^.share()
        var dev = self._ensure(q.device)
        var qv: List[Float32]
        var how: Int
        if q.kind == QUERY_LIKE:
            qv = self._vi.group_vector(groups)
            how = VEC_GROUP_MEAN if q.unit == UNIT_EPISODE else VEC_ROWS
        else:
            qv = q.vector.copy()
            how = VEC_GROUP_MAX if q.unit == UNIT_EPISODE else VEC_ROWS
        var keep = rows_keep^
        if how == VEC_GROUP_MEAN and len(keep) > 0:      # an episode with a kept moment
            var G = len(self.first)
            var gk = List[UInt8](length=ceildiv(G, 8), fill=0)
            for r in range(n):
                if _bit(keep, r):
                    var g = self.group[r]
                    gk[g >> 3] |= UInt8(1) << UInt8(g & 7)
            keep = gk^
        var exclude = groups.copy() if (q.kind == QUERY_LIKE and q.exclude_examples) else List[Int]()
        var hits = self._vi.search(qv, q.k, how, keep, exclude, dev)
        self._fill(out, hits, q.unit)
        return out^.share()

    def _result_shape(self, unit: Int) raises -> Table:
        var t = Table()
        _ = t.add_column("dataset", TEXT)
        _ = t.add_column("episode", INT)
        _ = t.add_column("task", TEXT)
        _ = t.add_column("robot", TEXT)
        _ = t.add_column("score", FLOAT)
        _ = t.add_column("row", INT)
        if unit == UNIT_MOMENT:
            _ = t.add_column("t", FLOAT)
        t.share_dictionary(0, self.table, self.c_dataset)
        t.share_dictionary(2, self.table, self.c_task)
        t.share_dictionary(3, self.table, self.c_robot)
        return t^

    def _fill(self, mut out: Table, hits: List[Hit], unit: Int) raises:
        ref src = self.table
        for h in hits:
            var r = h.id if unit == UNIT_MOMENT else self.first[h.id]
            out.cols[0].push(src.get(self.c_dataset, r), True)
            out.cols[1].push(src.get(self.c_episode, r), True)
            out.cols[2].push(src.get(self.c_task, r), not src.is_null(self.c_task, r))
            out.cols[3].push(src.get(self.c_robot, r), not src.is_null(self.c_robot, r))
            out.append_float(4, Float64(h.score))
            out.append(5, Int64(h.id))
            if unit == UNIT_MOMENT:
                out.cols[6].push(src.get(self.c_t, r), not src.is_null(self.c_t, r))
