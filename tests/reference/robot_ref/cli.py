"""The reference CLI's search (`python -m omxcore.robot search` as it was before F-243, over the torch reference Index): the oracle
tests/test_mx_robot.py compares `mx robot search` with. Prints the same JSON object (D-W13).

    PYTHONPATH=<omxcore shim>:tests/reference python -m robot_ref.cli search --index pool.parquet --like org/a:0 --json
"""
import argparse
import json
import time


def _ex(s):
    d, e = s.rsplit(":", 1)
    return d, int(e)


def main(argv=None):
    p = argparse.ArgumentParser(prog="robot_ref.cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("search")
    s.add_argument("--index", required=True)
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--like", action="append", type=_ex)
    g.add_argument("--phrase")
    s.add_argument("--where")
    s.add_argument("-k", type=int, default=10)
    s.add_argument("--unit", choices=["episode", "moment"], default="episode")
    s.add_argument("--embedder")
    s.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    from .search import Index, recorded_embedder
    t0 = time.perf_counter()
    plugin = None
    if a.embedder:
        from omxcore.robot.plugins import _embedder as load_embedder
        plugin = load_embedder(a.embedder)
    idx = Index.load(a.index, embedder=plugin)
    q = a.phrase if a.phrase else (a.like[0] if len(a.like) == 1 else a.like)
    hits = idx.search(q, k=a.k, where=a.where, unit=a.unit)
    print(json.dumps({"hits": hits,
                      "index": {"path": a.index, "moments": len(idx), "episodes": len(idx.ep_keys), "dim": int(idx.np.shape[1]),
                                "embedder": recorded_embedder(idx.table)},
                      "unit": a.unit, "k": a.k, "device": "gpu" if str(idx.device).startswith("cuda") else "cpu",
                      "ms": round((time.perf_counter() - t0) * 1000, 1), "notes": []}))


if __name__ == "__main__":
    main()
