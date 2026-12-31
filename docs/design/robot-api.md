# omxcore robot data: the public interface, module layout and plugin model (W6-W8)

Status: design, 2026-11-14 (autopilot; owner asleep). Goal: docs/goals/engine-world-class/GOAL.md W6 (easy to use), W7 (modular
code), W8 (plugin model). Forks taken here are D-W03..D-W14 in docs/goals/engine-world-class/decisions.md. Tickets: F-233..F-243
in docs/plan.md (robotics section), with F-229 and F-231 fitted in. The next agents implement this directly; where this doc and
the code disagree after a ticket lands, the ticket updates this doc.

Ground rules this design keeps (ADR 0001 and its amendment):
- **The engine stands alone.** Every verb is Mojo in the engine, reachable from Mojo, C (`libomxcore_robot.so`), Python
  (`omxcore.robot`) and `mx robot`. omxplorer is one consumer, third parties are others; they all use the same surface.
- **Models stay outside.** The engine takes vectors in. It may *call* an embedder through a function table (D-W10), but it never
  loads, downloads or links a model.
- **Speed is good enough when close to the best** (D-W02): no ticket here is a speed ticket; each must not regress the F-232 numbers.

---

## 0. The 10-line quick start (the W6 acceptance test, `examples/robot/quickstart.py`)

```python
import omxcore.robot as robot

ds = robot.open("lerobot/svla_so100_pickplace")          # a folder, or a Hugging Face repo id (fetched once into the HF cache)
print(ds)                                                # <Dataset svla_so100_pickplace: robot, fps, episodes, frames, cameras>
ds.sql("SELECT task, count(*) AS n FROM episodes GROUP BY task")         # a pyarrow Table
px = ds.decode(3, [0.0, 0.5, 1.0])                       # Frames (3, 3, H, W) uint8: on the GPU when there is one, else the CPU
index = ds.embed("embeddinggemma", fps=1)                # the model is a plugin; the engine keeps the vectors
hits = ds.search(like=3, where="seconds > 10", k=5)      # episodes like episode 3 (by example), best first
ds.export("out/picked", episodes=hits)                   # a LeRobot v3 dataset `lerobot` trains on
```

Same flow in C (`examples/robot/quickstart.c`) and on the command line:

```sh
mx robot describe lerobot/svla_so100_pickplace
mx robot sql lerobot/svla_so100_pickplace "SELECT task, count(*) AS n FROM episodes GROUP BY task"
mx robot embed lerobot/svla_so100_pickplace --embedder meancolor --out idx.parquet      # mx runs native embedders only (section 4.3)
mx robot search --index idx.parquet --like svla_so100_pickplace:3 --where "seconds > 10" -k 5 > hits.json
mx robot export lerobot/svla_so100_pickplace --from-search hits.json --out out/picked
```

---

## 1. The Python entry point

### 1.1 Which layer is public (D-W03)

Today there are two overlapping layers:

| | reference (torch / pyarrow / torchcodec / DuckDB) | native (ctypes over `libomxcore_robot.so`) |
| --- | --- | --- |
| open | `dataset.py` `open_lerobot`, `Dataset` (pyarrow tables) | `native.Dataset` (handle; `sql`, `table`, `frames_at`) |
| frames | `decode.py` `frames`, `frames_at` (torchcodec, NVDEC or CPU, any codec) | `native.Dataset.frames*`, `native.Video` (NVDEC, AV1) |
| search | `search.py` `Index` (torch matmul, DuckDB for `where`, Parquet save with `omxcore.embedder`) | `native.VectorIndex` (primitive only: no moments table, no persistence, no `where`) |
| export | `exporter.py` (pyarrow) | none (F-229) |
| embed | in the plugin (`omx_embeddinggemma.embedding`, imports `robot.decode` and `robot.search`) | none |
| CLI | `python -m omxcore.robot` | none (F-231) |

**Decision.** The native layer becomes the public API. `omxcore.robot` is a thin Python facade over the C ABI: every verb is one
or a few C calls; Python adds only types (pyarrow, NumPy, DLPack), defaults, docstrings and plugin adapters. A rule for reviewers:
**a Python function may compute only from native outputs** (e.g. `ds.episode(e)` as a dict from the native episodes table); it may
not read a dataset file, run a model, sort, filter or rank on its own. The reference becomes the **oracle**: it moves to
`robot/_ref/` (private, F-236), then to `tests/reference/robot_ref/` (F-243), and every native verb has an "equals the oracle"
test (most exist: `tests/test_robot_dataset_native.py`, `test_robot_search_native.py`, `test_robot_frames_native.py`).

**Migration with no behaviour regressions** (F-236 .. F-243; as built in F-236: `open_lerobot` returns the *reference* Dataset, its old type, and every alias runs the reference on a reference dataset and the native verb on a `robot.open` one, D-W236-2; the C functions F-236 lists in 2.1 are gaps worked around in Python, docs/plan.md F-236):
1. The facade lands with new names (section 1.2). Old names stay as deprecated aliases for one release, with the *old* behaviour
   and return types: `open_lerobot` (returns the facade `Dataset`, whose `.episodes` / `.frames` / `.info` / `.cameras` / `.fps` /
   `.robot` / `.episode()` / `.episode_frames()` / `.video_path()` keep their meaning), `frames(ds, e, times, camera, device)` and
   `frames_at(ds, rows, ...)` (return a torch tensor as before, through `Frames.torch()`), `Index` (`Index.load`, `.search(query,
   k, where, unit)` returning the list of dicts as before), `embed`, `export(ds, episodes, out)`, `describe(ds)`. Each alias warns
   `DeprecationWarning` naming the new verb.
2. A verb's alias switches from the reference to native only in the ticket whose oracle test proves them equal on the four cached
   datasets (SO-100 pickplace / sorting / stacking, LIBERO). Until then the alias keeps calling `_ref`.
3. Behaviour that only the reference has today (any codec on the CPU, `where` as a pyarrow Expression, multi-dataset indexes,
   repo ids) gets its native twin in the listed ticket (section 3.4) before the alias switches. Nothing is dropped.
4. The demo (`scripts/robotics/demo_server.py`) and the embeddinggemma plugin move to the new names (F-239, F-243).

**As built in F-243 (D-W243-1..8):** the reference is `tests/reference/robot_ref/` (not packaged); every deprecated name runs the native
verb through robot/_compat.py (`open_lerobot` is `robot.open`; `Index` keeps `load` / `search(query, k, where, unit)` -> list of dicts
over `MomentIndex`); the CLI and the demo use the facade only; tests/test_robot_no_torch.py proves no torch / torchcodec / DuckDB import.
F-243b: the facade Dataset has `episode_frames(e)` and `video_path(e, camera=None)` (an episode's video file, as the engine resolved it);
`open_lerobot` returns a facade Dataset that also keeps the reference's `tasks` dict, `task_of(e)`, `data_files()` and the old
`video_path(camera, chunk, file)` form (D-W243b-2, -3).

### 1.2 The verbs

```python
robot.open(source, *, reader="auto", revision=None, download=True, device="auto", gpu_budget=None) -> Dataset
```
- `source`: a folder, or a Hugging Face repo id. A repo id already in the HF cache is resolved natively (the cache layout,
  `datasets--org--name/snapshots/<rev>`); one that is not is downloaded by Python (`huggingface_hub.snapshot_download`, meta + data
  + videos) when `download=True` (D-W11). C and `mx` resolve cached ids and otherwise fail with a hint (`FileError`: "not in the
  Hugging Face cache: `python -c 'import omxcore.robot as r; r.open(\"lerobot/x\")'` or `huggingface-cli download --repo-type
  dataset lerobot/x`").
- `reader`: `"auto"` asks each registered reader's `probe(path)` and picks the highest score (LeRobot is built in); or a name.
- `device`: the dataset's default for every verb below (`"auto"`, `"cpu"`, `"cuda"` / `"cuda:N"`). `"auto"` = the GPU when one is
  usable (`omx_gpu_available`), else the CPU; decode follows the decoder that runs (section 4.4).
- `gpu_budget`: bytes or `"4G"`; default 90% of the GPU's free memory (the engine's existing rule). Also `OMXCORE_GPU_BUDGET`
  (documented; `MXFRAME_GPU_MEM_BUDGET` stays the test override).

`Dataset` (a context manager; `close()` frees the handle and its decoders; methods of a closed one raise `ClosedError`):

| member | returns | notes |
| --- | --- | --- |
| `root`, `repo`, `robot`, `fps`, `cameras`, `reader`, `info` (dict) | plain values | `info` is the reader's info JSON (LeRobot: `meta/info.json`) |
| `episodes`, `frames`, `tasks` | `pyarrow.Table` | cached; zero copy where section 1.3 says; the SQL tables of the same names |
| `table(name)` | `pyarrow.Table` | any registered table, incl. `moments` once an index is attached |
| `sql(query, *vectors, device=None, dictionary=False)` | `pyarrow.Table` | `?`s bound in order, each a float32 array-like (`dot(v, ?)`, section 8d); TEXT as plain strings (prints as text), `dictionary=True` the zero-copy dictionary columns (F-236c) |
| `describe()` | `dict` | the native describe (repo, robot, fps, episodes, frames, hours, cameras, tasks: counts, license); `repr(ds)` is its one-line form |
| `episode(e)` | `dict` | one row of `episodes` (sugar over the native table) |
| `decode(episodes, times=None, *, fps=None, camera=None, device=None, decoder="auto")` | `Frames` | `decode(3)` (every frame of episode 3; `fps=5`: every 0.2 s; F-236c), `decode(3, [0.0, 0.5])`, `decode([3, 3, 7], [0.0, 0.5, 2.0])`, or `decode(rows)` with a pyarrow Table / RecordBatch holding `episode_index` and `timestamp` (seconds from the episode's start, LeRobot's own column), so `ds.decode(ds.sql("SELECT episode_index, timestamp FROM frames WHERE ..."))` composes. Times clamp into the episode (the reference's rule). `camera` defaults to `cameras[0]` |
| `embed(embedder, *, fps=1.0, camera=None, episodes=None, batch=256)` | `Index` | `embedder`: a plugin name or an object meeting the contract; `episodes`: a list or a pyarrow table with `episode_index` (e.g. an SQL result). Also attaches the index: `ds.index` |
| `index`, `use_index(path_or_index)` | `Index` or `None` | attaching registers the index's rows of this dataset as SQL table `moments` |
| `search(*, like=None, phrase=None, vector=None, where=None, k=10, unit="episode", embedder=None)` | `pyarrow.Table` | `ds.index.search(...)` limited to this dataset; `NoIndexError` when none is attached |
| `export(out, *, episodes=None, ranges=None, repo_id=None)` | `pathlib.Path` | F-229. `episodes`: a list, or a table with `episode_index` (a search result's rows of this dataset); `ranges`: `[(episode, t0, t1), ...]` (the "moments" form); exactly one of the two |
| `loader(*, batch_size=32, cameras=None, delta_timestamps=None, state=True, action=True, crop=None, resize=None, dtype="float32", mean=None, std=None, episodes=None, where=None, shuffle=False, seed=0, drop_last=False, prefetch=2, tolerance=None, direction="nearest", decoder=None, device=None, gpu_budget=None, output="auto")` | `Loader` | F-251. Zero-copy GPU / CPU policy training batch streamer yielding `Batch` (`BatchTensor` / `torch.Tensor` via DLPack) |

```python
robot.embed(datasets, embedder, *, fps=1.0, camera=None, episodes=None) -> Index     # one index over several datasets
robot.load_index(path) -> Index                                                       # = Index.open(path)
```

`Index` (native `omx_index`): `len(index)`, `index.embedder` (`{"plugin", "model_id", "dim", "normalized"}`), `index.table`
(the moments table: dataset, robot, episode, t, task, seconds, vector), `index.save(path)` (Parquet; the embedder recorded under the
key `omxcore.embedder`, the reference's format, so pools saved before keep loading), and

```python
index.search(*, like=None, phrase=None, vector=None, where=None, k=10, unit="episode", embedder=None, exclude_examples=True) -> pyarrow.Table
```
- exactly one of `like` / `phrase` / `vector` (`ArgError` otherwise).
- `like`: an episode (`3`, within a dataset's search) or `("svla_so100_pickplace", 3)`, or a list of either: the mean of their
  episodes' mean vectors, normalised; the examples are left out of the answer (`exclude_examples=False` keeps them).
- `phrase`: text embedded by `embedder` (default: the plugin the index records, loaded by name; a different model is
  `EmbedderMismatch`). `vector`: a float32 array of the index's dim.
- `where`: an SQL boolean over the moments table's columns (`"task LIKE '%cube%' AND seconds > 10"`), run by the engine's own
  filter (no DuckDB); or, Python only, a pyarrow `Expression` or a boolean NumPy mask, which Python turns into the keep bitmap the
  C call takes (allowed by the rule above: it is a filter of the caller's, not a verb).
- `unit`: `"episode"` (phrase / vector: each episode's best moment; like: each episode's mean vector, as the reference) or `"moment"`.
- returns columns `dataset, episode, task, robot, score, row` (+ `t` for moments), best first, ties to the lower row. The deprecated
  `Index.search(query, ...)` returns `table.to_pylist()` rounded as before.

`Frames` (the one pixel type, D-W05): `shape` `(n, 3, H, W)`, `dtype` uint8, `device` (`"cpu"` or `"cuda:N"`), `numpy()`,
`torch()` (imports torch lazily), `__array__`, `__dlpack__` / `__dlpack_device__` (`torch.from_dlpack(f)`, CuPy, JAX: zero copy),
`__cuda_array_interface__`, `to("cpu" | "cuda")`, `close()` and the context manager (leaving it waits for consumers as
`native.DeviceFrames.release` does today). Host frames own a NumPy array; device frames own an `omx_frames` handle.

Plugins (section 4): `robot.plugins.list(kind=None)`, `robot.plugins.get(kind, name, **options)`, `robot.plugins.register(obj)`,
the Protocols `Embedder`, `Reader`, `Decoder`, and `load_embedder(name)` (kept).

Primitives stay public for power users: `robot.VectorIndex`, `robot.Video` (today's `native` classes).

Every public function and class has type hints, a docstring with one example, and the package ships `py.typed` (F-242).

### 1.3 Return types and the zero-copy rules (D-W05)

- **Tables are pyarrow.** Results cross the C ABI through the Arrow C Data Interface (`omx_result_arrow_stream`, F-235): INT and
  FLOAT columns, VECTOR (`fixed_size_list<float32, d>`) and the codes of TEXT (a dictionary array: int64 indices over the engine's
  dictionary, the dictionary strings copied once) are **zero copy**; the Arrow array's release callback holds a reference to the
  engine's `SharedTable`, so the memory lives as long as Python holds the array. BOOL (bytes in the engine, bits in Arrow), DATE
  (int64 days vs `date32`) and DECIMAL (int64 scaled vs `decimal128`) are converted, once. Until F-235 lands, the column-by-column
  copy of `native.Result.column` stays. Polars / DuckDB read the tables zero copy from pyarrow; the facade does not wrap them.
- **Pixels are `Frames`.** Device frames are never copied to hand them on (DLPack / CUDA array interface); host frames are decoded
  into a NumPy array Python allocates (one copy from the decoder, which is the decode itself).
- **Vectors in are borrowed for the call and copied once** into the engine (`omx_vec_add_rows`' rule).
- **Search results** are small and copied.
- `omxcore.robot` never imports torch, torchcodec or DuckDB (a test imports the package with those modules blocked, F-236).

### 1.4 Errors: one hierarchy mirroring the C status codes (D-W06)

| C status | Python exception | also a | raised for |
| --- | --- | --- | --- |
| (base) | `OmxError` (`.status`, `.code` e.g. `"OMX_E_ARG"`, `.message`, `.hint`) | `omxcore.OmxError` (and each class below also its namesake in `omxcore`) | every engine failure |
| `OMX_E_ARG` -1 | `ArgError` | `ValueError` | bad ranges, sizes, SQL the engine refuses, times past the end |
| `OMX_E_HANDLE` -2 | `ClosedError` | `ValueError` | a closed object (Python never passes NULL otherwise) |
| `OMX_E_STATE` -3 | `StateError`; `NoIndexError(StateError)` | `RuntimeError` | not built, no index attached |
| `OMX_E_NO_GPU` -4 | `NoGPUError` | `RuntimeError` | a GPU / NVDEC asked for and absent (hint: the CPU decoder plugin) |
| `OMX_E_IO` -5 | `FileError` | `FileNotFoundError` (an `OSError`) | missing, unreadable, not in the HF cache |
| `OMX_E_FORMAT` -6 | `FormatError` | `ValueError` | malformed MP4, JSON, Parquet, a reader table missing a column |
| `OMX_E_UNSUPPORTED` -7 | `UnsupportedError`; `VersionError(UnsupportedError, ValueError)` | `NotImplementedError` | a codec no decoder handles, LeRobot v2 (`VersionError` from the Python reader, also the `ValueError` it was) |
| `OMX_E_FAILED` -8 | `InternalError` | `RuntimeError` | the engine raised past the checks |
| `OMX_E_BUDGET` -9 (new) | `BudgetError` (`.needed`, `.available`, `.max_frames`) | `MemoryError`, `ValueError` | a call that would not fit the GPU budget (`OMX_E_ARG`, a `ValueError`, in ABI 1) |
| `OMX_E_MISMATCH` -10 (new) | `EmbedderMismatch` | `ValueError` | another model than the index records, another width |
| `OMX_E_PLUGIN` -11 (new) | `PluginError` | `LookupError` | a plugin not found, of another ABI, or breaking its contract |

`EngineError` and `native.NoGPUError` stay as aliases of `OmxError` / `NoGPUError` for one release. As built (F-234): the
plugin errors are `PluginNotFoundError(PluginError, ModuleNotFoundError)` and `PluginContractError(PluginError, TypeError)`
(the builtins `load_embedder` raised before); `BudgetError`'s numbers come from `omx_last_error_budget` (a third C
function beside `omx_last_error_hint`, D-W234-2); `python -m omxcore.robot` exits 2 for an `OMX_E_MISMATCH` (the
`--embedder` flag names another model, so the command line is what to fix) and 1 for every other error. The Mojo side raises through one
helper, `errors.mojo` (in the core since F-264, re-exported by `robot/errors.mojo`) `fail(code, message, hint="")`, which prefixes the message with the code name (`"OMX_E_FORMAT: ..."`), so
the C boundary maps by prefix instead of guessing, and Mojo callers can match the code too. The markers after the message
("\nhint: ", "\nbudget: ") come only from that coded form: a newline in a message, hint or added context is written as the
two characters `\n`, so a camera key, a path or a quoted SQL name cannot fake a hint or budget numbers (F-234 review). A
missing file is `OMX_E_IO` in every front end (a folder without `meta/info.json` too). `mx robot` prints `{"error": {"code",
"message", "hint"}}` (section 2.3). The three new codes and the renamed decode symbols bump `OMX_ROBOT_ABI_VERSION` to 2 (F-234);
the old `omx_dataset_frames*` symbols remain as aliases in ABI 2.

---

## 2. The same verbs in C and `mx robot`

### 2.1 Naming and handles (C)

Prefix `omx_`, then the handle's noun, then the verb: `omx_<noun>_<verb>`. Handles are opaque and owned by the caller until their
`omx_<noun>_free` (the header's existing ownership, thread and error rules hold unchanged). Nouns: `omx_vec`, `omx_video`,
`omx_frames`, `omx_dataset`, `omx_result`, and new: `omx_index` (moments + a vector index + the embedder), `omx_plugin` (a
registry entry, never freed by the caller). Options that would make a long argument list are a small struct with a `size` field
first (`omx_search_query`, `omx_export_options`), so fields can be added without an ABI bump.

**What is missing from include/omxcore_robot.h today** (added by the ticket named):
- F-234 (done): `OMX_E_BUDGET`, `OMX_E_MISMATCH`, `OMX_E_PLUGIN`; `omx_status_name(status)`; `omx_last_error_hint()`;
  `omx_last_error_budget(int64_t out3[3])`.
- F-235: `omx_result_arrow_stream(r, struct ArrowArrayStream *out)`, `omx_result_arrow(r, struct ArrowSchema *, struct ArrowArray *)`
  (the Arrow C Data Interface structs, declared under the standard `ARROW_C_DATA_INTERFACE` guard), and the import twin
  `omx_result_from_arrow_stream(struct ArrowArrayStream *in, omx_result **out)` used by reader plugins.
- F-236: `omx_dataset_open_with(path, reader, omx_dataset **out)` (`reader` NULL = auto), `omx_dataset_root`, `omx_dataset_repo`,
  `omx_dataset_reader`, `omx_dataset_info_json`, `omx_dataset_describe(d, const char **json)` (owned by the handle),
  `omx_dataset_set_budget(d, bytes)`, `omx_dataset_set_device(d, OMX_DEVICE_*)`, `omx_dataset_decode` / `omx_dataset_decode_device`
  (today's `omx_dataset_frames*`, renamed; aliases kept), `omx_resolve_hf(repo_id, revision, char *dst, int64_t dst_bytes)`.
- F-237: `omx_index_create(const omx_embedder_info *, omx_index **)`, `omx_index_open(path, omx_index **)`, `omx_index_save`,
  `omx_index_add(idx, omx_dataset *d, const int64_t *episodes, const double *t, int64_t n, const float *vectors)` (vectors made
  outside: the plain "vectors in" path), `omx_index_rows`, `omx_index_embedder(idx, omx_embedder_info *out)`, `omx_index_table(idx,
  omx_result **)`, `omx_index_search(idx, const omx_search_query *, omx_result **)`, `omx_dataset_attach_index(d, idx)` (SQL table
  `moments`), `omx_index_free`. `omx_search_query` = { size, kind (`OMX_QUERY_LIKE` / `OMX_QUERY_VECTOR`), vector + dim, like:
  n examples of (dataset name, episode), where (SQL text or NULL), keep bitmap (or NULL), k, unit (`OMX_UNIT_EPISODE` /
  `OMX_UNIT_MOMENT`), exclude_examples }. A phrase in C is a vector: the caller embeds the text (`omx_embedder.embed_text`).
  As built (F-237, D-W237-3..5): `omx_index_add` also takes the dataset's name (NULL: its folder name); `omx_search_query` ends with
  `device`; also `omx_index_episodes`, `_dim`, `_embedder_json`, `_check_embedder`; `omx_embedder_info` gains `plugin`, `plugin_version`.
  Python: `robot.MomentIndex` (the native class) until F-243 frees the name `robot.Index` (D-W237-1).
- F-229: `omx_dataset_export(d, const char *out, const omx_export_options *)` with episodes, or ranges (episode, t0, t1), and repo_id.
- F-238 (done): the plugin registry (section 4.2): `OMX_PLUGIN_ABI_VERSION`, `omx_plugin` header struct, `omx_plugin_register`,
  `omx_plugin_load(path)`, `omx_plugin_count(kind)`, `omx_plugin_at(kind, i)`, `omx_plugin_find(kind, name)`, `omx_plugin_info_json(p)`,
  and `omx_plugin_registry_json()` (every entry plus every refusal with its reason: what `mx robot plugins` prints, D-W238-2);
  the three kinds' structs `omx_embedder`, `omx_reader`, `omx_decoder` (with `omx_frames_view`, `omx_picture`) are declared there
  too, so F-239..F-241 only implement them.
- F-239: `omx_embedder` (the function table, section 4.3), `omx_dataset_embed(d, const omx_embedder *, const omx_embed_options *,
  omx_index *into)`.
- F-240: `omx_decoder` (section 4.4), `omx_dataset_set_decoder(d, name)`, `omx_video_open_with(path, decoder, omx_video **)`.
- F-241: `omx_reader` (section 4.5).

### 2.2 `mx robot` (F-231)

One native subcommand of `mx` (mojo/cli/mx.mojo), same JSON conventions as `mx sql` (section 8 of docs/omxcore-mojo-api.md: one JSON
object on stdout, exit 0 / 1 query error / 2 usage error). `<dataset>` is a folder or a cached HF repo id everywhere.

```
mx robot describe <dataset>                                               -> the describe object
mx robot sql <dataset> "<SQL>" [--vector q.f32 | --param v1,v2,...]... [--index idx.parquet] [--format json|jsonl|csv|parquet] [--out f [--force]] [--max-rows N] [--device ...]
mx robot decode <dataset> (--episode E --times t1,t2,... | --rows e:t,e:t,...) [--camera C] [--out frames.npy [--force]] [--decoder auto|nvdec|dav1d]
mx robot embed <dataset>... --embedder NAME --out idx.parquet [--fps 1] [--camera C] [--episodes 1,2 | --per-task N]
mx robot search --index idx.parquet (--like ds:ep [--like ...] | --vector v.npy | --phrase "..." ) [--embedder NAME] [--where SQL] [-k 10] [--unit episode|moment]
mx robot export <dataset> (--episodes 1,2 | --from-search hits.json | --ranges 3:1.5:4.0,...) --out DIR [--repo-id ID]
mx robot plugins [--kind embedder|reader|decoder]
```
Common flags: `--device auto|cpu|gpu`, `--gpu-budget 4G`, `--reader NAME`, `--reader-options JSON`, `--plugin-path DIR` (absolute; searched before
`OMXCORE_PLUGIN_PATH`), `--help` (the verb's options and an example). `sql --index` adds table `moments` (the index's rows of this dataset, as
`omx_dataset_attach_index`); `decode --rows` takes (episode, seconds) pairs (F-231b: pairs on the line rather than a rows.parquet).

JSON shapes (the Python facade's `describe()` dict and the `python -m omxcore.robot` output are the same objects, one test asserts it):
- describe: `{"repo","root","reader","robot","fps","episodes","frames","hours","cameras":[...],"tasks":{"text":count},"license"}`
- sql: `mx sql`'s object (`columns`, `rows`, `row_count`, `truncated`, `ms`, `device`, `notes`).
- decode: `{"shape":[n,3,h,w],"out":"frames.npy","decoder":"nvdec","device":"gpu","ms"}` (`.npy` is written natively; no image encoder in the engine;
  the full key list of every verb is tests/fixtures/robot_json_keys.json).
- embed: `{"index","moments","per_dataset":{repo:{frames,decode_s,embed_s,wall_s}},"embedder":{"plugin","model_id","dim","normalized"},"ms"}`
- search: `{"hits":[{"dataset","episode","task","robot","score","row"[, "t"]}],"index":{...embedder},"unit","k","ms","notes"}` (D-W13:
  an object, not the bare list `python -m omxcore.robot search --json` prints today; `--from-search` reads both).
- export: `{"out","episodes","frames","videos_linked","ms"}`
- plugins: `{"plugins":[{"kind","name","version","abi","caps":[...],"source":"builtin|library|registered","path",...}],"refused":[...],"search_path":[...]}`
  (F-231b: `omx_plugin_registry_json` as the engine writes it; Python plugins are listed by the Python side, not by mx)
- error: `{"error":{"code":"OMX_E_FORMAT","message":"...","hint":"..."}}`, exit 1 (2 for usage).

`--phrase` needs an embedder with `embed_text`: native embedders only in `mx` (it links no Python, section 4.3). With an index made by
a Python plugin, `mx robot search --phrase` fails `OMX_E_PLUGIN` with the hint "run `python -m omxcore.robot search --phrase ...`
(the index's embedder `embeddinggemma` is a Python plugin) or pass `--vector`". `python -m omxcore.robot` keeps every verb above with
the same flags and JSON, implemented over the facade, so a Python plugin works there.

### 2.3 The line-up: verb x Python x C x CLI x SQL

| verb | Python (`omxcore.robot`) | C (`omxcore_robot.h`) | `mx robot` | SQL |
| --- | --- | --- | --- | --- |
| open | `robot.open(src, reader=, options=, device=, gpu_budget=)`, `robot.read_mcap(path, topic, start_ns=, end_ns=)` | `omx_dataset_open` / `_open_with` / `_open_options`, `omx_mcap_topic_table`, `omx_dataset_reader`, `omx_gpu_available`; planned: `omx_dataset_set_budget`, `_set_device`, `omx_resolve_hf` | `<dataset>` argument, `--reader`, `--reader-options`, `--gpu-budget` | tables `episodes`, `frames`, `tasks` registered |
| describe | `ds.describe()`, `repr(ds)` | `omx_dataset_info_json`, `omx_dataset_robot`, `_fps`, `_episodes`, `_frame_count`, `_camera`; planned: `omx_dataset_describe` | `describe` | `SELECT task, count(*) FROM episodes GROUP BY task` |
| tables | `ds.episodes`, `ds.frames`, `ds.tasks`, `ds.table(n)` | `omx_dataset_table` + `omx_result_arrow_stream`, `omx_dataset_table_arrow_stream` | `sql <ds> "SELECT * FROM episodes" --format parquet --out f` | `FROM episodes` |
| sql | `ds.sql(q, *vectors, device=)`, `robot.sql(q, *vectors, tables=, device=)` | `omx_dataset_sql`, `omx_dataset_sql_device`, `omx_sql`, `omx_sql_device` | `sql <ds> "<SQL>" --param ...` | itself; `ASOF JOIN ... BY ... TOLERANCE ...`, `dot(v, ?)` nearest-k, `v[i]`, `avg(v)` |
| windows | `ds.windows(deltas, columns=, anchors=, by=, time=, tolerance=, direction=, device=)`, `robot.windows(src, deltas, by=, time=, columns=, tolerance=, direction=, device=)` | `omx_dataset_windows`, `omx_asof_windows` | `sql <ds> "<SQL>"` | `FROM anchors a ASOF JOIN frames f ON a.t >= f.timestamp BY episode_index` |
| decode | `ds.decode(e, times)` / `ds.decode(rows)` -> `Frames` | `omx_dataset_frames`, `_frames_device`, `_frame_size`, `_set_decoder`, `omx_frames_*`; planned: `omx_dataset_decode`, `_decode_device` (D-W04's names) | `decode` | none (pixels never enter SQL) |
| embed | `ds.embed(emb)`, `robot.embed([ds...], emb)` | `omx_dataset_embed` (+ `omx_index_add`, `omx_index_add_device` for outside vectors) | `embed` | none |
| index | `robot.load_index`, `index.save`, `ds.use_index` | `omx_index_open` / `_save` / `_table`, `omx_dataset_attach_index` | `--index` | table `moments` once attached |
| search | `ds.search(...)`, `index.search(...)` | `omx_index_search` | `search` | phrase / vector: `SELECT episode, max(dot(vector, ?)) AS s FROM moments WHERE ... GROUP BY episode ORDER BY s DESC LIMIT k`; like (group means): `SELECT episode, dot(mean_by(vector, episode), (SELECT group_vector(vector, episode) FROM moments WHERE episode IN (...))) AS s FROM moments WHERE episode NOT IN (...) GROUP BY episode ORDER BY s DESC LIMIT k` |
| export | `ds.export(out, episodes= / ranges=)` | `omx_dataset_export`, `_export_moments` (ranges) | `export` | none (a later `COPY ... TO ... (FORMAT lerobot)` is out of scope) |
| loader | `ds.loader(batch_size=, cameras=, delta_timestamps=, state=, action=, crop=, resize=, dtype=, mean=, std=, episodes=, where=, shuffle=, seed=, drop_last=, prefetch=, tolerance=, direction=, decoder=, device=, gpu_budget=, output=)`, `Loader`, `Batch`, `BatchTensor` | `omx_loader_*`, `omx_batch_*` | none (Python and C training loops) | `WHERE ...` over `frames`, `episodes`, `tasks`, `moments` |
| plugins | `robot.plugins.list / get / register` | `omx_plugin_*` | `plugins` | none |
| errors | `OmxError` subclasses | `omx_status`, `omx_status_name`, `omx_last_error`, `omx_last_error_hint`, `omx_last_error_budget` | `{"error":{code,message,hint}}` | the engine's error (`code` in `mx`) |
| primitives | `robot.VectorIndex`, `robot.Video` | `omx_vec_*`, `omx_video_*` | none (power users: Python and C) | none |
| Mojo | `from omxcore.robot import open_dataset, read_mcap_topic, frames_at, embed, MomentIndex, export, windows, Loader` (section 3.1) | | | `sql(ds.catalog(), ...)` |

The table is checked against the code by scripts/check_robot_surface.py (tests/test_robot_surface.py, F-242): every name on every side exists (Python `__all__` and members, the header, `mx robot --help`, the Mojo package), every `mx robot` verb and public Python name is some row's, every header function is in docs/c-api.md. Names after `planned:` are designed and not built (the C half F-236 left out, D-W236-1; the facade works around each in Python): the check fails once one lands in the header, so the table moves it then. As built, Mojo opens with `open_dataset(path, reader)` (readers/, F-241), not `open` (D-W242-3).

---

## 3. Module layout

### 3.1 Mojo (D-W14)

> Since F-309 (2026-12-30) `video/`, `plugins.mojo`, `json.mojo` and `trust.mojo` sit in the core, `mojo/omxcore/`, not in `robot/`:
> any field may need them. Since F-311 the robot code is its own package on top, `mojo/omxcore_robot/` (`from omxcore_robot import ...`), and the
> core builds without it; for one release a bundle still offers it as `omxcore.robot`. `scripts/check_robot_layers.py` holds the current layers. The
> text and diagram below are the older layout.

The robot code becomes a Mojo subpackage `mojo/omxcore/robot/` with small public surfaces; the core (tables, Parquet, SQL, vectors)
stays where it is. `omxcore/__init__.mojo` keeps re-exporting today's names (`open_lerobot`, `frames`, `frames_at`, `LeRobotDataset`,
`VideoDecoder`, `Mp4Video`, `decode_frames`, `nvdec_available`, `parse_json`) for one release.

```
                        mojo/capi/omxcore_robot.mojo  (every @export; thin: boxes handles, maps errors)
                        mojo/capi/_handles.mojo (thread-local error, C strings, handle boxes)    mojo/cli/mx.mojo (mx robot)
                                   |                                                                |
                                   v                                                                v
   omxcore.robot (subpackage) -------------------------------------------------------------------------------------
     __init__.mojo   open, Dataset, decode, Index, embed, export, describe, registry  (the Mojo public surface)
     errors.mojo     fail(code, msg, hint), code names                                  <- everything below raises through it
     readers/
       reader.mojo   Reader contract, native plugin adapter (Arrow stream -> SharedTable), probe / pick      -> plugins.mojo, arrowc
       lerobot.mojo  built-in LeRobot v3 reader: fills a Dataset (F-233b)                                    -> dataset, parquet, json
     dataset.mojo    Dataset: tables + cameras + fps + robot + video refs + catalog + decoder cache + budget   (reader-agnostic) -> video/nvdec
     video/
       mp4.mojo      container: Mp4Video, sample table, codec config                     (today's mp4.mojo)
       decoder.mojo  Decoder contract (packets in, YUV out), pick by codec / device, plugin adapter          -> plugins.mojo
       nvdec.mojo    built-in NVDEC decoder (today's VideoDecoder's NVDEC half)                              -> gpu
       convert.mojo  YUV 4:2:0 -> planar RGB, one integer formula on CPU and GPU (today's nv12_to_rgb_kernel)
       decode.mojo   the decode verb: rows -> files, GOP-aware batches, clamp, budget, order, host/device out -> mp4, decoder, convert
     index.mojo      Index: moments table + VectorIndex + embedder info; save / load (Parquet kv); search      -> vector, vecsql (where mask), parquet
     embed.mojo      the embed pipeline: sample times, decode, batch, call the embedder table, add rows       -> decode, index
     export.mojo     LeRobot v3 writer (F-229)                                                                -> parquet, json, dataset
     plugins.mojo    the native registry: register, dlopen + omx_plugin_entry, OMXCORE_PLUGIN_PATH scan
     json.mojo       private: the small JSON reader (+ a writer for describe / info)   (today's json.mojo)
     trust.mojo      private: which files a dataset may open (inside its folder or its HF repo's blobs; F-227 S1)
   -------------------------------------------------------------------------------------------------------------------
   core: table.mojo (VECTOR) | parquet.mojo (+ arbitrary key-value metadata) | arrowc.mojo (new: Arrow C Data Interface in and out)
         sqlquery / bind / vecsql (+ where_mask) / vgroups (private) | vector.mojo (VectorIndex, kernels) | gpu.mojo (budget)
```

Public vs private: each module's public names are the ones `robot/__init__.mojo` re-exports; everything else is `_`-prefixed or
documented "internal" (vgroups, the kernels in vector.mojo, `_DecState`, json.mojo). Dependencies only point down the diagram;
`dataset.mojo` never imports a reader, a reader never imports `video/` (readers hand back reference columns; decode resolves them); a
reader fills a `Dataset`, so dataset.mojo sits below readers/ (D-W20).
What moves (F-233 did the file moves; the Dataset / reader split and the capi helper split are F-233b in docs/plan.md): `lerobot.mojo` -> `robot/readers/lerobot.mojo` (its dataset struct splits into `Dataset` + the reader that fills it),
`video.mojo` -> `robot/video/{nvdec,convert,decode}.mojo`, `mp4.mojo` -> `robot/video/mp4.mojo`, `json.mojo` -> `robot/json.mojo`
(the core may import it from there; nothing in the core does today). The capi's 1,300 lines split (F-233b did the helpers): helpers to `mojo/capi/_handles.mojo`
and the per-noun glue into the robot modules, but **every `@export` stays defined in `omxcore_robot.mojo`** (a library that only
re-imports `@export` functions exports nothing, docs/lessons.md), each a few lines.

### 3.2 Python

```
robot/                         (installed as omxcore.robot)
  __init__.py     open, Dataset, Frames, Index, embed, load_index, plugins, errors, VectorIndex, Video; deprecated aliases (lazy)
  _lib.py         the ctypes library: finding it, every signature, status -> exception, the handle base   (from native.py)
  errors.py       the hierarchy of section 1.4
  dataset.py      Dataset (native handle): tables, sql, describe, decode, embed, search, export
  pixels.py       Frames (host / device, DLPack, CUDA array interface)   (F-236: not frames.py, the deprecated `robot.frames` verb, docs/lessons.md)
  moments.py      F-236's search bridge (native VectorIndex ranking, engine `where`) until index.py (F-237) replaces it
  index.py        Index
  hub.py          repo id -> folder (cached natively; download through huggingface_hub, imported only then)
  plugins.py      the Protocols, entry points (`omxcore.plugins`, `omxcore.embedders` kept), adapters into the native registry
  cli.py          python -m omxcore.robot: the verbs and JSON of `mx robot`
  __main__.py     calls cli.main
  native.py       deprecated shim: the same module object as _lib (one release; PendingDeprecationWarning, D-W236-3)
  decode.py, search.py, exporter.py   the same module objects as _ref/'s (one release: the embeddinggemma plugin and tests import them)
  py.typed
  _ref/           the reference (dataset, decode, search, exporter), private, the oracle until F-243 moves it to tests/reference/robot_ref/
examples/robot/   quickstart.py, quickstart.c, quickstart.sh (mx robot), search_by_example.py, custom_reader.py: each run by tests/test_robot_examples.py
plugins/<name>/   embeddinggemma (Python, exists), meancolor (C embedder), dav1d (C decoder), aloha_hdf5 (Python reader); kind from metadata, not the folder (D-W12)
```

### 3.3 What is not robot-specific

Arrow C Data Interface (arrowc.mojo), Parquet key-value metadata, the WHERE mask (`vecsql.where_mask`) and the plugin registry are
engine features; they sit in the core (or in `plugins.mojo` with a neutral name) so `mx sql` and the Mojo API gain them too.

### 3.4 Python-only features the native API lacks today (each closed by the ticket named)

1. **Hugging Face repo ids** (`open_lerobot("lerobot/x")`): native resolves cached ids (F-236); downloading stays Python by design (D-W11).
2. **describe** (task counts, hours, license): F-236 (`omx_dataset_describe`).
3. **Any codec, and decoding without a GPU** (torchcodec decodes H.264 / HEVC / AV1 on CPU or GPU): native is NVDEC + AV1 only. F-240
   adds the decoder contract and dav1d (CPU AV1); H.264 / HEVC on NVDEC is a follow-up ticket recorded in F-240 (LeRobot v3 encodes
   AV1 by default; community datasets with H.264 exist).
4. **The moments index**: the table (dataset, robot, episode, t, task, seconds, vector), save / load with `omxcore.embedder`, the
   embedder check (`EmbedderMismatch`), multi-dataset pools: F-237 (needs Parquet key-value metadata: the writer stores only `omx`).
5. **search by example / phrase with `where` and units**: the reference ranks in torch and filters with DuckDB; native has the
   primitives (`omx_vec_*` group means, exclude, bitmaps) but no composite and no SQL `where`: F-237.
6. **The embed pipeline** (sample times, decode, batch, moments table) lives in the embeddinggemma plugin over the reference: F-239.
7. **export**: F-229.
8. **The CLI**: `python -m omxcore.robot` only: F-231.
9. **Plugin discovery**: Python entry points only; C has only `omx_embedder_info`: F-238.
10. **`--per-task` episode sampling** (Python CLI `embed`): F-239 (`omx_embed_options.per_task`) and F-231.
11. **Zero-copy tables**: native results are copied column by column into Python: F-235.
12. By design, not gaps: `where` as a pyarrow Expression or a NumPy mask (Python turns it into the C keep bitmap); `Frames.torch()`.

---

## 4. The plugin model (D-W07)

### 4.1 One registry, three kinds

There is **one registry, in the engine** (`plugins.mojo`), keyed by (kind, name). Kinds: `embedder` (exists), `reader`,
`decoder`. Every front end sees the same registry: Mojo and C directly, `mx` directly, Python through `omx_plugin_*`. Entries come
from three sources, in this order of precedence (a later source with the same (kind, name) is refused with `OMX_E_PLUGIN`, listed by
`mx robot plugins` with the reason):
1. **built in**: readers `lerobot` and `mcap` (declared by `robot/readers/` through `plugin_builtin`, F-310), decoder `nvdec` (the core's).
2. **native shared libraries**: `omx_plugin_load(path)`, or found lazily (on the first `find` / `count`) as `*.so` / `*.dylib` in the
   directories of `OMXCORE_PLUGIN_PATH` (colon-separated), then `<library dir>/omxcore/plugins/`, then, in a checkout,
   `plugins/*/build/`. A library exports one symbol, `const omx_plugin *const *omx_plugin_entry(int32_t host_abi, int64_t *count)`,
   returning its entries (one library may hold several, e.g. a reader and its decoder).
3. **in-process registration**: `omx_plugin_register(const omx_plugin *)`, used by C programs that link a plugin statically and by
   Python, which adapts Python plugins into native entries with ctypes callbacks (below).

Python discovery: one entry point group, **`omxcore.plugins`**; each entry point loads to a factory `plugin(**options)` returning an
object with `kind` (`"embedder"` / `"reader"` / `"decoder"`), `name`, `abi`, `version`, `caps` plus the kind's methods; or to a
string path of a native library, which Python passes to `omx_plugin_load`. The group `omxcore.embedders` stays readable as embedders
for one release (embeddinggemma's `pyproject.toml` moves to `omxcore.plugins` in F-238). The checkout fallback (`plugins/<name>/`,
package `omx_<name>`) stays. Python plugins are registered into the native registry when first got (`robot.plugins.get`) or when
`robot.open` / `embed` / `decode` names them, so the engine's pipelines (decode batching, embed) call them through the same tables
as native ones. `mx` never sees Python plugins (no Python linked); `mx robot plugins` says so in a note.

### 4.2 The common header, versioning and capability flags

```c
#define OMX_PLUGIN_ABI_VERSION 1
#define OMX_PLUGIN_EMBEDDER 1
#define OMX_PLUGIN_READER   2
#define OMX_PLUGIN_DECODER  3

typedef struct omx_plugin {
    int64_t     size;          /* sizeof the kind's struct as the plugin was built: the host reads only fields inside it */
    int32_t     abi;           /* OMX_PLUGIN_ABI_VERSION the plugin was built against; another major is refused (OMX_E_PLUGIN) */
    int32_t     kind;          /* OMX_PLUGIN_* */
    const char *name;          /* registry name: [a-z0-9_]{1,64}, e.g. "dav1d" */
    const char *version;       /* the plugin's own version, free text, recorded (e.g. in an index's embedder info) */
    uint64_t    caps;          /* the kind's OMX_CAP_* flags */
    void       *self;          /* passed back to every function */
    const char *(*last_error)(void *self);   /* the plugin's message after a failing call (copied by the host) */
} omx_plugin;
```
Each kind's struct starts with an `omx_plugin` (C "inheritance"), then its function pointers. Rules: functions return `omx_status`;
a plugin never aborts and never prints; buffers are owned as the header's rules say; the host calls one plugin session from one thread
at a time unless the plugin sets `OMX_CAP_THREAD_SAFE`. Growth: a new optional function is appended and gated by `size` (and a cap
flag); only a change to an existing field bumps `OMX_PLUGIN_ABI_VERSION`. `omx_plugin_entry` receives the host's ABI, so a plugin may
serve several.

Capability flags (uint64, `OMX_CAP_*`): common `THREAD_SAFE`; embedder `TEXT` (has `embed_text`), `DEVICE_INPUT` (reads frames in
GPU memory), `HOST_INPUT`; reader `VIDEO_REFS` (frames reference video files the decoders read), `OWN_FRAMES` (the reader decodes
its own pixels: images stored in arrays), `VECTORS` (tables carry precomputed embeddings, with their embedder info); decoder
`HOST_OUTPUT`, `DEVICE_OUTPUT` (CUDA device pictures), plus a codecs string (`"av01"`, `"avc1,hvc1"`). Python plugins declare the same
as `caps = {"text", "device_input"}`.

**As built (F-238).** The registry is `mojo/omxcore/plugins.mojo` (layer 1 of 3.1's diagram), its C calls a marked block
of the capi and the header's "plugins" section; docs/c-api.md, "Plugins", has the descriptor layout (byte offsets, checked with
`offsetof` by `tests/c/test_robot_plugins.c`) and a minimal C plugin the docs test builds and loads. Decisions where the text
above left room (D-W238-1..7, decisions.md):
- the bits: `THREAD_SAFE` bit 0; embedder `TEXT`, `DEVICE_INPUT`, `HOST_INPUT` bits 8-10; reader `VIDEO_REFS`, `OWN_FRAMES`,
  `VECTORS` 16-18; decoder `HOST_OUTPUT`, `DEVICE_OUTPUT` 24-25; `receive` returns `OMX_DECODER_AGAIN` (1) for "send more";
  `omx_picture.layout` `OMX_YUV_I420` 0 / `OMX_YUV_NV12` 1;
- what is checked at registration, each a refusal naming the plugin, library and rule: `size` >= the header, and for a library
  the kind's whole ABI 1 struct (an in-process registration may be header-only, `size` 56: the built-ins, and Python readers /
  decoders until their adapters); `abi` 1; kind; name `[a-z0-9_]{1,64}`; version 1 .. 256 bytes of text; the kind's
  functions not NULL (with the cap that needs `embed_text` / `decode` / `frame_size`); an embedder's `info`; a decoder's
  `codecs` and an output cap; no duplicate; `last_error` may be NULL. Unknown cap bits are kept, not refused (a newer plugin's
  optional flags);
- a library is all or nothing (one bad descriptor refuses it whole), read once by real path, never unloaded; the scan runs on
  the registry's first use (any `omx_plugin_*` call), sorted by file name in each folder; scan refusals are listed, not
  returned; `omx_plugin_load` returns them (`OMX_E_IO` for a missing file);
- one recursive lock; a library that calls the registry while it is being loaded (constructor, `omx_plugin_entry`) gets
  `OMX_E_PLUGIN` instead of a deadlock;
- Python (`robot/plugins.py`): `list(kind=None)`, `get(kind, name, **options)`, `register(obj)`, `load_library(path)`,
  `refused()`, `search_path()`; a native plugin comes back as `NativePlugin` (facts, its ctypes table, and for embedders the
  Embedder contract over the table); a Python embedder is adapted with a full `omx_embedder` table of ctypes callbacks (a
  Python exception becomes a status and `last_error`: `ValueError` -> `OMX_E_ARG`, `NotImplementedError` -> `OMX_E_UNSUPPORTED`,
  an `OmxError` its own); `list()` makes and registers every Python plugin once (factories must be cheap), and a broken entry
  point is a refusal, not an error; `load_embedder` and the `omxcore.embedders` group warn `DeprecationWarning`;
  embeddinggemma declares both groups and the registry facts.

### 4.3 Embedders (exists; gains a function table in F-239)

The contract is today's (`model_id`, `dim`, `normalized`, `embed_frames(frames) -> float32 (n, dim)`, `embed_text(texts)`), plus
`kind = "embedder"`, `name`, `version`, `caps`. Preprocessing (resize, normalise pixels) is the plugin's: the engine hands over the
decoded frames at full size (today the resize lives in the plugin's pipeline; it moves into its `embed_frames`).

```c
typedef struct omx_frames_view { int64_t n, channels, height, width; int32_t on_device; int64_t device_id; const uint8_t *data; } omx_frames_view;
typedef struct omx_embedder {
    omx_plugin  base;                 /* kind OMX_PLUGIN_EMBEDDER */
    omx_embedder_info info;           /* model_id, dim, normalized (the struct that exists) */
    omx_status (*embed_frames)(void *self, const omx_frames_view *frames, float *out /* n * dim */);
    omx_status (*embed_text)(void *self, const char *const *texts, int64_t n, float *out);   /* NULL without OMX_CAP_TEXT */
} omx_embedder;
```
The engine calls the table; it never loads a model (ADR 0001 holds: the model and its runtime are the plugin's). The embed pipeline
(`robot/embed.mojo`, `omx_dataset_embed`) does what `omx_embeddinggemma.embedding.embed` does today: sample times at `fps` per episode,
decode in batches within the budget, call `embed_frames` (device frames when the plugin has `DEVICE_INPUT` and the decoder made them),
check normalisation, add rows to the index. The embedder recorded in an index gains `plugin` and `plugin_version` beside
`model_id` / `dim` / `normalized`; a mismatch is judged on `model_id` and `dim` only.

**Example (to build, F-239): `plugins/meancolor/`**, a native C embedder of ~80 lines: each frame's mean R, G, B over a 4x4 grid
(48 values), normalised; `embed_text` not offered. It needs no model and no GPU, so CI, the C tests and `mx robot embed` exercise the
whole pipeline. embeddinggemma stays the real Python embedder.

**As built (F-239).** `omx_dataset_embed(d, const omx_embedder *, const omx_embed_options *, omx_index **into, omx_embed_stats *)`:
`*into` NULL makes a new index recording the embedder, else the moments go into that index (same model, else `OMX_E_MISMATCH`;
an empty one recording none takes the plugin's), and a fifth argument returns the stats `mx` / Python print (D-W239-1). Options:
`fps`, `camera`, `episodes`, `per_task`, `batch` (256), `device` (AUTO: device frames to a `DEVICE_INPUT` plugin, else host) and
`dataset` (the index's name for the moments). The engine checks the plugin's rows before keeping any (D-W239-2): its status with
its `last_error`, writes past `n * dim` (a guard region after the output), NaN / infinity (the output starts as NaN, so unwritten
rows show), unit length when normalised; each `OMX_E_PLUGIN` naming the plugin and the row, nothing added. Only registered
descriptors are called. Non-thread-safe plugins are called under their own call guard (the registry's per-plugin mutex, F-239b: omx_plugin_call_begin, which Python's NativePlugin.lock() takes too). Python: `ds.embed(name | object, *, fps,
camera, episodes, per_task, batch, device, into, dataset)` (also attaches the index) and `robot.embed(datasets, embedder, ...)`
(one index; `index.stats[repo]`); `python -m omxcore.robot embed` and `mx robot embed ... --embedder NAME` run it (mx: native
plugins only). embeddinggemma's resize moved into its `embed_frames`; its `embed_dataset` runs the engine pipeline; with the same
frames in its vectors equal the old path's bit for bit (tests/test_robot_embed_gemma.py). meancolor: 4 x 4 grid, `mean / 255`,
L2-normalised, the definition above (D-W239-3); R-precision by example 0.47 over the three SO-100 sets (chance 0.33).

### 4.4 Video decoders (D-W08)

A decoder plugin is **codec-level: packets in, 8-bit YUV 4:2:0 pictures out**. The engine keeps the container (mp4.mojo), the seek
plan (keyframes, GOP-aware batches), the batching per file, order, clamping, budgets and the YUV -> RGB conversion (one integer formula,
`video/convert.mojo`, the same on the CPU and GPU). So every decoder's frames are **bit-equal** for the same stream (AV1 decoding
is bit-exact by the spec), and a plugin is small (dav1d's and VideoToolbox's APIs are exactly this shape).

```c
typedef struct omx_picture { int64_t width, height; int32_t on_device; int64_t device_id;
                             const uint8_t *plane[3]; int64_t pitch[3]; int32_t layout; /* OMX_YUV_I420 | OMX_YUV_NV12 */ int64_t pts; } omx_picture;
typedef struct omx_decoder {
    omx_plugin  base;                 /* kind OMX_PLUGIN_DECODER; codecs in `codecs` */
    const char *codecs;               /* e.g. "av01" */
    omx_status (*open)(void *self, const char *codec, const uint8_t *config, int64_t config_len,   /* av1C / avcC box payload */
                       int64_t width, int64_t height, int64_t device_id, void **session);
    omx_status (*send)(void *self, void *session, const uint8_t *packet, int64_t len, int64_t pts, int32_t keyframe);
    omx_status (*receive)(void *self, void *session, omx_picture *out);   /* OMX_OK with a picture, 1 when it needs more input */
    omx_status (*flush)(void *self, void *session);                       /* end of stream, or before the engine seeks */
    void       (*close)(void *self, void *session);
} omx_decoder;
```
A picture is valid until the next `receive` or `flush` on that session; the engine converts it at once. Choice (`decoder="auto"`):
`nvdec` when NVDEC works and supports the codec, else the registered decoder with the codec (`HOST_OUTPUT` decoders' frames are
converted on the CPU and returned on the host, or uploaded when `device="cuda"` was asked), else `UnsupportedError` /
`NoGPUError` with the hint "install a CPU decoder plugin (`plugins/dav1d`)". NVDEC is refactored behind the same table internally
(`video/nvdec.mojo`), so the engine has one decode path.

**Example (to build, F-240): `plugins/dav1d/`**, a native C decoder of ~200 lines over libdav1d (conda-forge `dav1d`, added to the
robotics env): codec `av01`, `HOST_OUTPUT | THREAD_SAFE` (one dav1d context a session). Acceptance: its frames equal NVDEC's bit for bit
on the SO-100 files, and `ds.decode` works with `CUDA_VISIBLE_DEVICES=""`. VideoToolbox (the M4) is the next decoder plugin, same
table, not in this set.

### 4.5 Dataset readers (D-W09)

A reader turns a source into the engine's three tables plus an info object; everything else (SQL, decode, embed, search, export
to LeRobot) then works unchanged.

```c
typedef struct omx_reader {
    omx_plugin  base;                 /* kind OMX_PLUGIN_READER */
    int32_t    (*probe)(void *self, const char *path);                    /* 0 .. 100: how sure it can open path (cheap: names, magic bytes) */
    omx_status (*open)(void *self, const char *path, const char *options_json, void **source);
    omx_status (*info)(void *self, void *source, const char **json);      /* owned by the source until close */
    omx_status (*table)(void *self, void *source, const char *name, struct ArrowArrayStream *out);   /* "episodes", "frames", "tasks" */
    omx_status (*decode)(void *self, void *source, const char *camera, const int64_t *episodes, const double *times, int64_t n,
                         uint8_t *dst, int64_t dst_bytes);               /* OMX_CAP_OWN_FRAMES only: planar RGB (n, 3, H, W) */
    omx_status (*frame_size)(void *self, void *source, const char *camera, int64_t episode, int64_t out2[2]);   /* OWN_FRAMES only */
    void       (*close)(void *self, void *source);
} omx_reader;
```
What a reader must produce (the engine checks it at open and names the reader, table and column on any miss: `FormatError`):
- **info** JSON: `repo`, `fps`, `robot` (or `"unknown"`), `cameras` (names, in order), `license` (or null), `source_format`
  (e.g. `"aloha-hdf5"`), anything else kept verbatim in `ds.info`.
- **episodes**: `episode_index` INT (unique), `length` INT; optional `task` TEXT (else from `tasks` via the frames' lowest
  `task_index`, the LeRobot rule). The engine adds `seconds` and `robot` as it does for LeRobot.
- **frames**: `episode_index` INT, `frame_index` INT, `timestamp` FLOAT (seconds from the episode's start), `index` INT (global row),
  `task_index` INT; signals as INT / FLOAT / VECTOR (`observation.state`, `action`, any name). With `VIDEO_REFS`, per camera
  `<camera>.file` TEXT (a path the decoders open; MP4 today) and `<camera>.ts` FLOAT (seconds in that file); with `OWN_FRAMES` the
  reader's `decode` serves the camera and no reference columns are needed. With `VECTORS`, a VECTOR column plus its embedder info in
  `info.embedders` (so an index can be built without running a model: `omx_index_add`).
- **tasks**: `task_index` INT, `task` TEXT.
Tables cross as Arrow C streams (`arrowc.mojo` imports them into `SharedTable`s, zero copy where the kinds allow, as in section 1.3),
so a Python reader returns pyarrow tables (`table.__arrow_c_stream__()`), a C++ reader uses nanoarrow or Arrow C++, and the built-in
LeRobot reader fills the same `Dataset` directly. Export reads only the `Dataset`, so any reader's data exports to LeRobot v3 (video
re-encoding of `OWN_FRAMES` sources is out of scope: export refuses them with `UnsupportedError` until a writer ticket).

**Example (to build, F-241): `plugins/aloha_hdf5/`**, a Python reader of ~150 lines over h5py for the ALOHA / ACT layout (one
`episode_*.hdf5` per episode: `/observations/qpos`, `/observations/qvel`, `/action`, `/observations/images/<camera>` uint8 (T, H, W, 3)),
caps `OWN_FRAMES`; fps from an option (default 50, ALOHA's). Tests build a two-episode file with h5py (`pixi add -e robotics h5py`),
so no download.

**As built (F-241, D-W241-1..9).** `robot/readers/reader.mojo` runs a reader plugin's table (every call, the stream's
callbacks included, under its call lock) and `readers/__init__.mojo` `open_dataset(path, reader)` chooses: "auto" scores the
built-in lerobot 100 for a folder with meta/info.json, else asks each plugin's probe (an answer outside 0 .. 100 skips it),
the highest wins, ties to the earlier registered, and nothing above 0 falls back to the LeRobot reader so its errors are
unchanged. The import (`arrowc.import_stream`, also public as `omx_result_from_arrow_stream`) copies the values into the
engine's columns (they are its own Lists: zero copy goes the other way only) and checks every length, offset, count and
UTF-8 byte first. Export refuses any reader but lerobot (`UnsupportedError`) until a writer lays out another reader's files.
C: `omx_dataset_open_with(path, reader, out)` (no options argument yet), `omx_dataset_reader`, `omx_dataset_info_json`;
`mx robot ... --reader`. ROS 2 bag / MCAP come next as native readers: omxplorer's Mojo MCAP reader is the starting point (ADR 0001's "merged
once the engine's version is proven"); HDF5 robomimic and RLDS (TFRecord) follow the same contract.

---

## 5. Implementation order (tickets in docs/plan.md, after F-232)

Shared files most tickets touch: `include/omxcore_robot.h`, `mojo/capi/omxcore_robot.mojo`, `robot/_lib.py`, `robot/__init__.py`,
`docs/c-api.md`. **Rule for parallel agents:** each ticket adds its declarations in its own `/* ---- <noun> (F-xxx) ---- */` section of
the header and the capi file, its ctypes signatures in its own block of `_lib.py`, and its names in `__init__.py`'s `__all__` in one
line; with that rule tickets marked "parallel-safe" merge mechanically. Tickets marked "alone" rewrite shared structure and run with no
other robot ticket in flight.

| wave | ticket | needs | parallel |
| --- | --- | --- | --- |
| 1 | F-233 Mojo `omxcore.robot` subpackage and capi helpers (moves only) | none | alone (moves every robot Mojo file) |
| 1 | F-234 one error model (codes, `errors.mojo`, `robot/errors.py`, ABI 2) | F-233 | alone (touches every capi function's error path) |
| 2 | F-235 Arrow C Data Interface in and out; zero-copy tables | F-234 | parallel-safe with F-236 (F-236 uses `Result.to_arrow()` only) |
| 2 | F-236 the Python entry point `robot.open` over native; reference to `robot/_ref/` | F-234 | parallel-safe with F-235 |
| 3 | F-237 native Index and search | F-236 | parallel-safe with F-229, F-238 (shares `parquet.mojo` with F-229: key-value metadata is F-237's; F-229 waits for it or uses `omx` only) |
| 3 | F-229 native export (existing ticket, design fitted) | F-236 | parallel-safe with F-237, F-238 |
| 3 | F-238 the plugin registry (native + Python, versioning, caps) | F-234 | parallel-safe with F-237, F-229 |
| 4 | F-239 the embed pipeline in the engine; meancolor example | F-237, F-238 | parallel-safe with F-240, F-241 |
| 4 | F-240 the decoder contract; NVDEC behind it; dav1d example | F-238 | parallel-safe with F-239, F-241 (owns `video/`) |
| 4 | F-241 the reader contract; aloha_hdf5 example | F-235, F-238 | parallel-safe with F-239, F-240 (owns `robot/readers/`) |
| 5 | F-231 `mx robot` (existing ticket, design fitted) | F-237, F-229, F-239 (decode / plugins verbs: F-240 when merged) | alone in `mojo/cli/mx.mojo` (no other ticket edits it) |
| 6 | F-242 quick start, types, docstrings, the surface check | F-231 | parallel-safe with F-243 |
| 6 | F-243 retire the reference from the package | F-237, F-229, F-239 | parallel-safe with F-242 |

Every ticket: `pixi run pytest` and `pixi run mojo-test` pass, the C tests (`tests/c/test_robot_capi.c`) pass, the oracle tests stay
green, docs/c-api.md and this doc updated for what it changed, and the independent reviewer passes it (GOAL's milestone rule).
