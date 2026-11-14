"""The embedded pool and search on the GPU (robotics goal M3, hero changed by D-R08 to search by example).

An `Index` is one Arrow table of moments (dataset, robot, episode, t, task, seconds, vector: fixed_size_list<float32, 768>)
saved as Parquet. Search is a matrix multiply and a stable sort on the GPU, after an ordinary filter (`where`):
- `query` a phrase: needs the model; each episode scores its best moment (or each moment, unit="moment").
- `query` an example (dataset, episode) or a list of them: their moments' mean vector, normalised; episodes score their
  own mean vector (M0: R-precision 0.75 against 0.36 for phrases). The examples themselves are left out of the answer.
- `query` a vector.
Ties go to the lower row id (the stable sort), which the NumPy reference in tests/test_robot_search.py repeats.

The embedder that made the vectors (F-230: `model_id`, `dim`, `normalized`, the plugin contract) is saved in the
Parquet file's key-value metadata under `omxcore.embedder` (JSON) and read back on load, so a phrase embedded by
another model, or a vector of another width, is refused instead of ranked. A pool saved before F-230 records none
and is searched as before. (The native reader, F-227, reads the same key when it lands.)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from omxcore.robot.errors import EmbedderMismatch, FormatError   # EmbedderMismatch lives in errors (F-234); importable from here too

DIM = 768
EMBEDDER_KEY = b"omxcore.embedder"


def embedder_info(e) -> dict:
    """The three facts of an embedder plugin (or of a dict of them) as a plain dict."""
    if isinstance(e, dict):
        return {"model_id": str(e["model_id"]), "dim": int(e["dim"]), "normalized": bool(e["normalized"])}
    return {"model_id": str(e.model_id), "dim": int(e.dim), "normalized": bool(e.normalized)}


def recorded_embedder(table_or_schema) -> dict | None:
    """The embedder a saved pool records (its Parquet key-value metadata), or None for a pool that records none."""
    schema = getattr(table_or_schema, "schema", table_or_schema)
    raw = (schema.metadata or {}).get(EMBEDDER_KEY)
    return None if raw is None else embedder_info(json.loads(raw))


def moments_table(dataset, robot, episodes, ts, tasks, seconds, vectors) -> pa.Table:
    v = np.ascontiguousarray(vectors, dtype=np.float32)
    flat = pa.array(v.reshape(-1))
    return pa.table({"dataset": pa.array(dataset, pa.string()), "robot": pa.array(robot, pa.string()),
                     "episode": pa.array(episodes, pa.int64()), "t": pa.array(ts, pa.float64()),
                     "task": pa.array(tasks, pa.string()), "seconds": pa.array(seconds, pa.float64()),
                     "vector": pa.FixedSizeListArray.from_arrays(flat, v.shape[1])})


class Index:
    def __init__(self, table: pa.Table, device: str = "cuda", embedder=None):
        self.table = table
        self._embedder = None
        self.embedder_info = recorded_embedder(table)       # what made the vectors, from the file (or the plugin)
        if embedder is not None and self.embedder_info is not None:
            self._check_embedder(embedder)                  # refuse another model before any work (the file says what made it)
        self.device = device if (device != "cuda" or torch.cuda.is_available()) else "cpu"
        v = table["vector"].combine_chunks()
        self.np = v.values.to_numpy(zero_copy_only=False).reshape(len(table), v.type.list_size)
        self.v = torch.from_numpy(self.np).to(self.device)
        # episodes: one row each, in first-seen order; `ep_of[i]` is moment i's episode row
        keys = list(zip(table["dataset"].to_pylist(), table["episode"].to_pylist()))
        self.ep_keys, first, self.ep_of = [], {}, np.empty(len(keys), np.int64)
        for i, k in enumerate(keys):
            if k not in first:
                first[k] = len(self.ep_keys)
                self.ep_keys.append(k)
            self.ep_of[i] = first[k]
        self.ep_pos = first
        ep_of = torch.from_numpy(self.ep_of).to(self.device)
        s = torch.zeros(len(self.ep_keys), self.v.shape[1], device=self.device).index_add_(0, ep_of, self.v)
        self.ep_v = torch.nn.functional.normalize(s, dim=-1)
        self.ep_of_t = ep_of
        _, idx = np.unique(self.ep_of, return_index=True)   # each episode's first moment
        self.episodes = table.drop_columns(["vector", "t"]).take(pa.array(idx))
        if self.embedder_info is not None and self.embedder_info["dim"] != self.np.shape[1]:
            raise FormatError(f"the pool records {self.embedder_info['model_id']} ({self.embedder_info['dim']}-d) but "
                             f"holds {self.np.shape[1]}-wide vectors")
        # the plugin last: its check compares it with the vectors, which exist only now (re-review nit)
        self.embedder = embedder        # a plugin (omxcore.robot.plugins) for phrase queries; loaded on first phrase

    @property
    def embedder(self):
        """The plugin that embeds phrases. Setting it checks it against the pool (`_check_embedder`), and on a pool
        that records no embedder, records this one's facts."""
        return self._embedder

    @embedder.setter
    def embedder(self, e):
        if e is not None:
            self._check_embedder(e)
            if self.embedder_info is None:
                self.embedder_info = embedder_info(e)
        self._embedder = e

    def _check_embedder(self, e):
        """Refuse an embedder other than the one the pool records (another model's vectors rank as noise, and a
        normalised query against unnormalised rows, or the reverse, ranks by length), or one whose vectors are not
        as wide as the pool's."""
        want, got = self.embedder_info, embedder_info(e)
        fmt = lambda x: f"{x['model_id']} ({x['dim']}-d, {'normalised' if x['normalized'] else 'not normalised'})"
        if want is not None and want != got:
            raise EmbedderMismatch(f"the pool was embedded by {fmt(want)}; the embedder {fmt(got)} makes vectors it cannot "
                                   "be searched with", hint=f"use the plugin of {want['model_id']} (--embedder), or embed "
                                   "the datasets again with this one")
        held = getattr(self, "np", None)
        if held is not None and got["dim"] != held.shape[1]:
            raise EmbedderMismatch(f"the embedder {fmt(got)} makes vectors the pool cannot be searched with: the pool holds "
                             f"{held.shape[1]}-wide vectors")

    @classmethod
    def load(cls, path, device="cuda", embedder=None) -> "Index":
        """A saved pool; `embedder` (for phrase queries) must be the one the file records, if it records one."""
        return cls(pq.read_table(path, memory_map=True), device, embedder=embedder)

    def save(self, path):
        """Parquet, with the embedder (when known) in the key-value metadata."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        t = self.table
        if self.embedder_info is not None:
            meta = dict(t.schema.metadata or {})
            meta[EMBEDDER_KEY] = json.dumps(self.embedder_info).encode()
            t = t.replace_schema_metadata(meta)
        pq.write_table(t, path)

    def __len__(self):
        return len(self.table)

    # --- queries -------------------------------------------------------------------------------------------------
    def phrase_vector(self, phrase: str) -> np.ndarray:
        if self.embedder is None:
            from omxcore.robot.plugins import _embedder as load_embedder   # F-238: no deprecation warning inside the package
            e = load_embedder()
            self._check_embedder(e)
            self.embedder = e
        return self.embedder.embed_text([phrase])[0]

    def example_vector(self, examples) -> np.ndarray:
        rows = [self.ep_pos[(d, int(e))] for d, e in examples]
        v = self.ep_v[rows].mean(0)
        return torch.nn.functional.normalize(v, dim=0).cpu().numpy()

    def _mask(self, where, unit):
        """Boolean mask over moments (unit="moment") or episodes, from a pyarrow Expression or a SQL WHERE string."""
        t = self.table.drop_columns(["vector"]) if unit == "moment" else self.episodes
        if where is None:
            return None
        if isinstance(where, str):
            import duckdb
            con = duckdb.connect()
            con.register("m", t.append_column("_row", pa.array(np.arange(len(t)))))
            keep = con.execute(f"SELECT _row FROM m WHERE {where}").fetchnumpy()["_row"]
            m = np.zeros(len(t), bool)
            m[keep] = True
        else:
            m = _expr_mask(t, where)
        return torch.from_numpy(np.asarray(m, bool)).to(self.device)

    def search(self, query, k: int = 10, where=None, unit: str = "episode"):
        """Top k as a list of dicts (dataset, episode, task, score[, t]), best first."""
        exclude = []
        if isinstance(query, str):
            q, how = self.phrase_vector(query), "max"
        elif isinstance(query, tuple) and len(query) == 2 and isinstance(query[0], str):
            q, how, exclude = self.example_vector([query]), "mean", [query]
        elif isinstance(query, list):
            q, how, exclude = self.example_vector(query), "mean", list(query)
        else:
            q, how = np.asarray(query, np.float32), "max"
            if q.ndim != 1 or q.shape[0] != self.np.shape[1]:
                raise EmbedderMismatch(f"a query vector of shape {q.shape}; the pool holds {self.np.shape[1]}-wide vectors"
                                 + (f" ({self.embedder_info['model_id']})" if self.embedder_info else ""))
        qt = torch.from_numpy(np.asarray(q, np.float32)).to(self.device)
        if unit == "moment":
            s = self.v @ qt
        elif how == "mean":
            s = self.ep_v @ qt
        else:
            s = torch.full((len(self.ep_keys),), -torch.inf, device=self.device)
            s = s.scatter_reduce(0, self.ep_of_t, self.v @ qt, reduce="amax")
        mask = self._mask(where, unit)
        if mask is not None:
            s = torch.where(mask, s, torch.tensor(-torch.inf, device=self.device))
        for d, e in exclude:
            j = self.ep_pos[(d, int(e))]
            if unit == "moment":
                s = torch.where(self.ep_of_t == j, torch.tensor(-torch.inf, device=self.device), s)
            else:
                s[j] = -torch.inf
        order = torch.sort(s, descending=True, stable=True)
        n = int(torch.isfinite(s).sum())
        top, sc = order.indices[:min(k, n)].cpu().numpy(), order.values[:min(k, n)].cpu().numpy()
        t = self.table if unit == "moment" else self.episodes
        out = []
        for i, v in zip(top, sc):
            r = {"dataset": t["dataset"][int(i)].as_py(), "episode": t["episode"][int(i)].as_py(),
                 "task": t["task"][int(i)].as_py(), "robot": t["robot"][int(i)].as_py(),
                 "score": round(float(v), 4), "row": int(i)}
            if unit == "moment":
                r["t"] = t["t"][int(i)].as_py()
            out.append(r)
        return out


def _expr_mask(t: pa.Table, expr) -> np.ndarray:
    """Rows of `t` where a pyarrow Expression holds (nulls count as false)."""
    import pyarrow.dataset as pads
    rows = pads.dataset(t.append_column("_row", pa.array(np.arange(len(t))))).to_table(filter=expr)["_row"].to_numpy()
    m = np.zeros(len(t), bool)
    m[rows] = True
    return m
