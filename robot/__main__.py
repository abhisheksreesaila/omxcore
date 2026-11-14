"""python -m omxcore.robot: describe | embed | search | export (an agent tool: every verb takes --json).

Errors (F-234): with --json, `{"error": {"code": "OMX_E_FORMAT", "message": "...", "hint": "..."}}` on stdout and nothing on
stderr; otherwise one line on stderr, `python -m omxcore.robot: error: <message>` (then ` (hint: ...)`), no traceback.
Exit status: 0 success, 1 an error (EXIT_ERROR), 2 a usage error (EXIT_USAGE: the command line, and an --embedder of
another model than the index records, OMX_E_MISMATCH).
"""
import argparse
import json
import sys

PROG = "python -m omxcore.robot"
EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2
DESCRIBE_KEYS = ("repo", "robot", "fps", "episodes", "frames", "hours", "cameras", "tasks", "license")


def _ex(s):
    d, e = s.rsplit(":", 1)
    return d, int(e)


def _report(err, as_json: bool) -> int:
    """Prints an OmxError the CLI's way and returns the exit status."""
    from .errors import EmbedderMismatch
    if as_json:
        print(json.dumps(err.to_json()))
    else:
        print(f"{PROG}: error: {err.message}" + (f" (hint: {err.hint})" if err.hint else ""), file=sys.stderr)
    return EXIT_USAGE if isinstance(err, EmbedderMismatch) else EXIT_ERROR


class _Parser(argparse.ArgumentParser):
    """argparse, except that a usage error with --json on the line is the JSON error shape (OMX_E_ARG, exit 2)."""
    json_errors = False

    def error(self, message):
        if _Parser.json_errors:
            from .errors import ArgError
            print(json.dumps(ArgError(message, hint=f"`{PROG} --help`").to_json()))
            sys.exit(EXIT_USAGE)
        super().error(message)


def _wants_json(args) -> bool:
    """Whether --json is on the line as the option (before a `--`, not the value of an option that takes one), for an error
    raised before argparse has finished: a dataset path named `--json` (after `--`, or as --out's value) is no option."""
    takes_value = {"--out", "--fps", "--per-task", "--embedder", "--index", "--like", "--phrase", "--where", "-k", "--unit",
                   "--episodes", "--from-search", "--camera"}
    skip = False
    for a in args:
        if skip:
            skip = False
        elif a == "--":
            return False
        elif a == "--json":
            return True
        elif a in takes_value:
            skip = True
    return False


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    _Parser.json_errors = _wants_json(args)
    try:
        _main(args)
    except Exception as e:          # every failure answers with a code; a KeyboardInterrupt still stops the process
        from .errors import as_omx
        sys.exit(_report(as_omx(e), _Parser.json_errors))


def _main(argv=None):
    p = _Parser(prog=PROG)
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("describe", help="what a LeRobot v3 dataset holds")
    d.add_argument("dataset")
    d.add_argument("--json", action="store_true")
    m = sub.add_parser("embed", help="embed datasets' moments into an index (Parquet)")
    m.add_argument("datasets", nargs="+")
    m.add_argument("--out", required=True)
    m.add_argument("--fps", type=float, default=1.0)
    m.add_argument("--per-task", type=int, default=0, help="at most this many episodes per task (0: all)")
    m.add_argument("--embedder", default="embeddinggemma", help="the embedder plugin (omxcore.robot.plugins): a Python or a "
                   "native one, e.g. meancolor")
    m.add_argument("--camera", help="the video feature to embed (default: the dataset's first camera)")
    m.add_argument("--episodes", help="comma-separated episode indexes (default: all)")
    m.add_argument("--force", action="store_true", help="replace an existing --out (F-231c: refused otherwise, as mx does)")
    m.add_argument("--json", action="store_true")
    s = sub.add_parser("search", help="rank episodes (or moments) by example or by phrase")
    s.add_argument("--index", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--like", action="append", type=_ex, help="dataset:episode, repeatable (a few examples)")
    g.add_argument("--phrase")
    s.add_argument("--where", help="SQL over dataset, robot, episode, task, seconds (and t for --unit moment)")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--unit", choices=["episode", "moment"], default="episode")
    s.add_argument("--embedder", help="the plugin that embeds --phrase (default: the default plugin); it must be the "
                   "model the index records")
    s.add_argument("--json", action="store_true")
    x = sub.add_parser("export", help="write episodes as a LeRobot v3 dataset")
    x.add_argument("dataset")
    x.add_argument("--episodes", help="comma-separated episode indexes")
    x.add_argument("--from-search", help="a `search --json` answer ({\"hits\": [...]}, or a bare list of hits); its hits of this "
                   "dataset are exported")
    x.add_argument("--out", required=True)
    x.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    _Parser.json_errors = a.json                         # what argparse read decides from here on

    from . import open as open_dataset                   # F-243: every verb is the engine's (the facade), no reference
    if a.cmd == "describe":
        with open_dataset(a.dataset) as ds:
            d = ds.describe()
        r = {k: d[k] for k in DESCRIBE_KEYS}             # the keys both CLIs print (tests/fixtures/robot_json_keys.json)
    elif a.cmd == "embed":                               # F-239: the engine's pipeline (omx_dataset_embed); the model is the plugin's
        import time
        from . import embed
        t0 = time.perf_counter()
        import os
        from .errors import ArgError
        if os.path.isdir(a.out) and not os.path.islink(a.out):
            raise ArgError(f"--out `{a.out}` is a folder: name a file (in it)")
        if os.path.lexists(a.out) and not a.force:
            raise ArgError(f"--out `{a.out}` already exists", hint="pass --force to replace it")
        eps = [int(e) for e in a.episodes.split(",") if e.strip()] if a.episodes else None
        idx = None
        for name in a.datasets:
            ds = open_dataset(name)
            idx = embed(ds, a.embedder, fps=a.fps, per_task=a.per_task, camera=a.camera, episodes=eps, into=idx)
            st = idx.stats[ds.repo]
            if not a.json:
                print(f"  {ds.repo}: {st['frames']} moments of {st['episodes']} episodes in {st['wall_s']} s", file=sys.stderr)
        idx.save(a.out)
        e = idx.embedder
        r = {"index": a.out, "moments": len(idx),
             "per_dataset": {k: {f: v[f] for f in ("frames", "decode_s", "embed_s", "wall_s")} for k, v in idx.stats.items()},
             "embedder": {"plugin": e.get("plugin"), "model_id": e["model_id"], "dim": e["dim"], "normalized": e["normalized"]},
             "ms": round((time.perf_counter() - t0) * 1000, 1)}
    elif a.cmd == "search":                              # F-237: the native index (omx_index_search)
        import time
        from . import _lib, load_index
        t0 = time.perf_counter()
        plugin = None
        if a.embedder:
            from . import plugins                            # the registry's instance (F-243b: no deprecated name inside)
            plugin = plugins.check_embedder(plugins.get("embedder", a.embedder))
        idx = load_index(a.index)
        if plugin is not None:
            idx.check_embedder(plugin)                   # refuses a plugin of another model than the index records
        if a.phrase:
            q = {"phrase": a.phrase, "embedder": plugin}
        else:
            q = {"like": a.like[0] if len(a.like) == 1 else a.like}
        hits = idx.search(k=a.k, where=a.where, unit=a.unit, **q).to_pylist()
        for h in hits:
            h["score"] = round(float(h["score"]), 4)
        rec = idx.embedder
        # F-231b (D-W13): the object `mx robot search` prints (tests/fixtures/robot_json_keys.json), not a bare list of hits
        r = {"hits": hits,
             "index": {"path": a.index, "moments": len(idx), "episodes": idx.episode_count, "dim": idx.dim,
                       "embedder": None if rec is None else {"model_id": rec["model_id"], "dim": int(rec["dim"]),
                                                             "normalized": bool(rec["normalized"])}},
             "unit": a.unit, "k": a.k, "device": "gpu" if _lib.gpu_available() else "cpu",
             "ms": round((time.perf_counter() - t0) * 1000, 1), "notes": []}
    else:
        ds = open_dataset(a.dataset)
        if a.from_search:
            rows = json.loads(open(a.from_search).read())
            if isinstance(rows, dict):                   # a search answer ({"hits": [...]}, D-W13), or the bare list printed before it
                rows = rows.get("hits", [])
            eps = list(dict.fromkeys(x["episode"] for x in rows if x["dataset"] == ds.repo))
        else:
            eps = [int(e) for e in a.episodes.split(",")]
        r = {"out": str(ds.export(a.out, episodes=eps)), "episodes": len(eps)}
    if a.json or a.cmd == "search" and not sys.stdout.isatty():
        print(json.dumps(r))
    elif a.cmd == "search":
        for i, x in enumerate(r["hits"], 1):
            print(f"{i:>2}. {x['score']:.3f}  {x['dataset']}:{x['episode']}  {x['task']}" + (f"  t={x['t']}" if 't' in x else ""))
    else:
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
