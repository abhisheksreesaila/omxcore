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
                   "--episodes", "--from-search"}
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
    m.add_argument("--embedder", default="embeddinggemma", help="the embedder plugin (omxcore.robot.plugins)")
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
    x.add_argument("--from-search", help="a `search --json` file; its rows of this dataset are exported")
    x.add_argument("--out", required=True)
    x.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    _Parser.json_errors = a.json                         # what argparse read decides from here on

    from ._ref.dataset import open_lerobot, describe      # the CLI keeps the reference until F-231 (no deprecation noise)
    if a.cmd == "describe":
        r = describe(open_lerobot(a.dataset, videos=False))
    elif a.cmd == "embed":
        import pyarrow as pa
        from .plugins import _embedder as load_embedder   # F-238: no deprecation warning inside the package
        from ._ref.search import Index
        plugin, parts, stats = load_embedder(a.embedder), [], {}      # the model lives in the plugin (F-230)
        for name in a.datasets:
            ds = open_lerobot(name)
            eps = None
            if a.per_task:
                seen, eps = {}, []
                for e, t in zip(ds.episodes["episode_index"].to_pylist(), ds.episodes["task"].to_pylist()):
                    if seen.get(t, 0) < a.per_task:
                        seen[t] = seen.get(t, 0) + 1
                        eps.append(e)
            t, st = plugin.embed_dataset(ds, eps, fps=a.fps, log=lambda m: print(m, file=sys.stderr))
            parts.append(t)
            stats[ds.repo] = st
        Index(pa.concat_tables(parts), device="cpu", embedder=plugin).save(a.out)   # records the embedder
        r = {"index": a.out, "moments": sum(len(t) for t in parts), "per_dataset": stats,
             "embedder": {"model_id": plugin.model_id, "dim": plugin.dim, "normalized": plugin.normalized}}
    elif a.cmd == "search":
        from ._ref.search import Index
        plugin = None
        if a.embedder:
            from .plugins import _embedder as load_embedder   # F-238: no deprecation warning inside the package
            plugin = load_embedder(a.embedder)
        idx = Index.load(a.index, embedder=plugin)       # refuses a plugin of another model than the index records
        q = a.phrase if a.phrase else (a.like[0] if len(a.like) == 1 else a.like)
        r = idx.search(q, k=a.k, where=a.where, unit=a.unit)
    else:
        from ._ref.exporter import export
        ds = open_lerobot(a.dataset)
        if a.from_search:
            rows = json.loads(open(a.from_search).read())
            eps = list(dict.fromkeys(x["episode"] for x in rows if x["dataset"] == ds.repo))
        else:
            eps = [int(e) for e in a.episodes.split(",")]
        r = {"out": str(export(ds, eps, a.out)), "episodes": len(eps)}
    if a.json or a.cmd == "search" and not sys.stdout.isatty():
        print(json.dumps(r))
    elif a.cmd == "search":
        for i, x in enumerate(r, 1):
            print(f"{i:>2}. {x['score']:.3f}  {x['dataset']}:{x['episode']}  {x['task']}" + (f"  t={x['t']}" if 't' in x else ""))
    else:
        print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
