"""Search over a saved moments index for one dataset: the bridge `Dataset.use_index` / `Dataset.search` stand on until the
native Index (F-237, `omx_index_*`) replaces it.

What is native here: the ranking (`VectorIndex`: group means, best moment per episode, exclusion, the keep bitmap; CPU or GPU)
and the SQL `where` (run by the engine over the dataset's episodes table). What Python does, until F-237: reads the index
Parquet (the reference's format: dataset, robot, episode, t, task, seconds, vector; the embedder under `omxcore.embedder`),
picks this dataset's rows of it, and turns a pyarrow Expression or a boolean mask (the caller's filter) into the keep bitmap.
Answers equal the reference `Index.search` limited to the dataset (tests/test_robot_facade.py).
"""
from __future__ import annotations

import json

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from . import _lib
from .errors import ArgError, EmbedderMismatch, FormatError

EMBEDDER_KEY = b"omxcore.embedder"
UNITS = ("episode", "moment")


def _sql_text(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


class Moments:
    """One dataset's rows of a moments index, ranked by a native `VectorIndex` (group = episode, in first-seen order)."""

    def __init__(self, table: pa.Table, dataset: str, gpu: bool = True):
        need = {"dataset", "episode", "vector", "task", "robot"}
        if not need <= set(table.column_names):
            raise FormatError(f"a moments index needs columns {sorted(need)}; it has {table.column_names}")
        raw = (table.schema.metadata or {}).get(EMBEDDER_KEY)
        self.embedder_info = None if raw is None else json.loads(raw)
        self.dataset = dataset
        # global positions, as the reference numbers them: moments by row, episodes by first appearance in the pool
        ds_codes = pc.dictionary_encode(table.column("dataset")).combine_chunks()
        key = ds_codes.indices.to_numpy().astype(np.int64) * (1 << 40) + table.column("episode").to_numpy()
        uniq, first, inv = np.unique(key, return_index=True, return_inverse=True)
        rank = np.empty(len(uniq), np.int64)
        rank[np.argsort(first, kind="stable")] = np.arange(len(uniq))
        ep_global = rank[inv]
        sel = np.flatnonzero(np.asarray(pc.equal(table.column("dataset"), dataset).fill_null(False)))
        if sel.size == 0:
            held = sorted(set(table.column("dataset").to_pylist()))
            raise ArgError(f"the index holds no moments of `{dataset}` (it holds {held})",
                           hint="ds.use_index(path, dataset=<the name the index uses>)")
        self.rows = sel                                          # global moment rows of this dataset
        g = ep_global[sel]
        eps_global, local_first, local = np.unique(g, return_index=True, return_inverse=True)
        order = np.argsort(local_first, kind="stable")           # local group ids in first-seen order
        remap = np.empty(len(order), np.int64)
        remap[order] = np.arange(len(order))
        self.group_of_row = remap[local]                         # local group id of each selected moment
        firsts = sel[local_first[order]]                         # each episode's first moment (global row)
        self.ep_row = eps_global[order]                          # the reference's episode row of each group
        self.episode = table.column("episode").take(pa.array(firsts)).to_numpy()
        sub = table.take(pa.array(sel))
        self.moments = sub.drop_columns(["vector"])
        self.episodes = table.drop_columns([c for c in ("vector", "t") if c in table.column_names]).take(pa.array(firsts))
        self.group_of_episode = {int(e): i for i, e in enumerate(self.episode)}
        v = sub.column("vector").combine_chunks()
        dim = v.type.list_size if pa.types.is_fixed_size_list(v.type) else None
        if dim is None:
            raise FormatError(f"the index's `vector` column is {v.type}, not fixed_size_list<float32, d>")
        if self.embedder_info is not None and int(self.embedder_info["dim"]) != dim:
            raise FormatError(f"the index records {self.embedder_info['model_id']} ({self.embedder_info['dim']}-d) but "
                              f"holds {dim}-wide vectors")
        vecs = np.asarray(v.values.to_numpy(zero_copy_only=False), np.float32).reshape(len(sel), dim)
        self.dim = dim
        self.vi = _lib.VectorIndex(dim)
        self.vi.add_rows(vecs, self.group_of_row)
        self.vi.build(gpu=gpu)

    @classmethod
    def load(cls, index, dataset: str, gpu: bool = True) -> "Moments":
        if isinstance(index, pa.Table):
            return cls(index, dataset, gpu)
        import pyarrow.parquet as pq
        return cls(pq.read_table(index, memory_map=True), dataset, gpu)

    # --- the query ---------------------------------------------------------------------------------------------------
    def _groups(self, like) -> list[int]:
        items = like if isinstance(like, list) else [like]
        out = []
        for x in items:
            if isinstance(x, tuple):
                d, e = x
                if d != self.dataset:
                    raise ArgError(f"example {x}: this dataset's search takes episodes of `{self.dataset}`")
                x = e
            if int(x) not in self.group_of_episode:
                raise ArgError(f"episode {x} of `{self.dataset}` has no moments in the index")
            out.append(self.group_of_episode[int(x)])
        if not out:
            raise ArgError("like= names no episode")
        return out

    def _phrase_vector(self, phrase: str, embedder) -> np.ndarray:
        from .plugins import _embedder as load_embedder   # F-238: no deprecation warning inside the package
        if embedder is None:
            name = (self.embedder_info or {}).get("plugin", "embeddinggemma")
            embedder = load_embedder(name)
        elif isinstance(embedder, str):
            embedder = load_embedder(embedder)
        want = self.embedder_info
        if want is not None and (want["model_id"] != embedder.model_id or int(want["dim"]) != int(embedder.dim)):
            raise EmbedderMismatch(f"the index was embedded by {want['model_id']} ({want['dim']}-d); the embedder "
                                   f"{embedder.model_id} ({embedder.dim}-d) makes vectors it cannot be searched with",
                                   hint=f"use the plugin of {want['model_id']}, or embed the dataset again with this one")
        return np.asarray(embedder.embed_text([phrase])[0], np.float32)

    def _keep(self, ds, where, unit: str, how: int):
        """The keep mask over the engine's ids for this unit (rows for ROWS / GROUP_MAX, groups for GROUP_MEAN)."""
        if where is None:
            return None
        if isinstance(where, str):           # the engine's filter, over the episodes (episode-level columns)
            q = (f"SELECT episode FROM (SELECT episode_index AS episode, task, seconds, robot, {_sql_text(self.dataset)} AS "
                 f"dataset FROM episodes) WHERE {where}")
            kept_eps = np.asarray(ds.sql(q).column("episode").to_numpy(zero_copy_only=False), np.int64)
            ep_keep = np.isin(self.episode, kept_eps)
        else:
            t = self.moments if unit == "moment" else self.episodes
            if isinstance(where, pc.Expression):
                import pyarrow.dataset as pads
                rows = pads.dataset(t.append_column("_row", pa.array(np.arange(len(t))))).to_table(filter=where)
                m = np.zeros(len(t), bool)
                m[rows.column("_row").to_numpy()] = True
            else:
                m = np.asarray(where)
                if m.dtype != np.bool_ or m.shape != (len(t),):
                    raise ArgError(f"where= as a mask is {len(t)} booleans (one a {unit} of `{self.dataset}`), got "
                                   f"{m.dtype} {m.shape}")
            if unit == "moment":
                return m if how != _lib.UNIT_GROUP_MEAN else None
            ep_keep = m
        if how == _lib.UNIT_GROUP_MEAN:
            return ep_keep
        return ep_keep[self.group_of_row]

    def search(self, ds, *, like=None, phrase=None, vector=None, where=None, k=10, unit="episode", embedder=None,
               exclude_examples=True) -> pa.Table:
        if sum(x is not None for x in (like, phrase, vector)) != 1:
            raise ArgError("search takes exactly one of like=, phrase= and vector=")
        if unit not in UNITS:
            raise ArgError(f"unit `{unit}`: \"episode\" or \"moment\"")
        if not 1 <= int(k) <= _lib.MAX_K:
            raise ArgError(f"k {k}: 1 .. {_lib.MAX_K}")
        exclude = None
        if like is not None:
            groups = self._groups(like)
            q = self.vi.group_vector(groups)
            how = _lib.UNIT_GROUP_MEAN if unit == "episode" else _lib.UNIT_ROWS
            exclude = groups if exclude_examples else None
        else:
            q = self._phrase_vector(phrase, embedder) if phrase is not None else np.asarray(vector, np.float32)
            if q.ndim != 1 or q.shape[0] != self.dim:
                raise EmbedderMismatch(f"a query vector of shape {q.shape}; the index holds {self.dim}-wide vectors")
            how = _lib.UNIT_GROUP_MAX if unit == "episode" else _lib.UNIT_ROWS
        keep = self._keep(ds, where, unit, how)
        dev = "auto" if self.vi.on_gpu else "cpu"
        if unit == "moment" and exclude is not None:     # moments of the examples are left out, as the reference does
            drop = np.isin(self.group_of_row, exclude)
            keep = ~drop if keep is None else (keep & ~drop)
            exclude = None
        if keep is not None and not keep.any():
            ids, scores = np.empty(0, np.int64), np.empty(0, np.float32)
        else:
            ids, scores = self.vi.search(q, k=int(k), unit=how, keep=keep, exclude=exclude, device=dev)
        if unit == "moment":
            t = self.moments.take(pa.array(ids))
            out = {"dataset": t.column("dataset"), "episode": t.column("episode"), "task": t.column("task"),
                   "robot": t.column("robot"), "score": pa.array(scores.astype(np.float64)),
                   "row": pa.array(self.rows[ids]), "t": t.column("t")}
        else:
            t = self.episodes.take(pa.array(ids))
            out = {"dataset": t.column("dataset"), "episode": t.column("episode"), "task": t.column("task"),
                   "robot": t.column("robot"), "score": pa.array(scores.astype(np.float64)),
                   "row": pa.array(self.ep_row[ids])}
        return pa.table(out)
