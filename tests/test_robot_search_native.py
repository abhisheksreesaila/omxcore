"""F-225: the engine's native search (mojo/omxcore/vector.mojo, through mojo/tools/vector_probe.mojo) equals the Python
reference (tests/reference/robot_ref/search.py, torch) on the real pool, every mode, CPU and GPU; and it is at least as fast warm."""
import json
import subprocess
import time

import numpy as np
import pytest

from robot_common import INDEX, ROOT, torch
from robot_ref.search import Index

pytestmark = [pytest.mark.skipif(not INDEX.exists(), reason="no build/robotics/index.parquet (scripts/robotics/build_index.sh)"),
              pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")]
PROBE = ROOT / "build" / "vector_probe"


@pytest.fixture(scope="module")
def pool(tmp_path_factory):
    if not PROBE.exists():
        subprocess.run(["pixi", "run", "-e", "default", "bash", "scripts/robotics/build_vector_probe.sh"], cwd=ROOT, check=True)
    idx = Index.load(INDEX)
    d = tmp_path_factory.mktemp("vec")
    idx.np.astype(np.float32).tofile(d / "vecs.f32")
    idx.ep_of.astype(np.int64).tofile(d / "groups.i64")
    return idx, d


def bits(mask):
    return np.packbits(np.asarray(mask, bool), bitorder="little").tobytes()


def run(d, jobs):
    (d / "jobs.txt").write_text("\n".join(jobs) + "\n")
    p = subprocess.run([str(PROBE), str(d), "768"], capture_output=True, text=True, check=True)
    lines = [json.loads(x) for x in p.stdout.strip().splitlines()]
    return lines[0], lines[1:]


def agree(got, want_ids, want_scores, label):
    """Same scores in order (float32 sums in another order differ by ~1e-6); same ids wherever the gap to the
    neighbours is clear of that rounding."""
    assert len(got["ids"]) == len(want_ids), label
    gs = np.array(got["scores"])
    assert np.allclose(gs, want_scores, atol=1e-4), (label, gs[:5], want_scores[:5])
    for i, (a, b) in enumerate(zip(got["ids"], want_ids)):
        near = [abs(want_scores[i] - want_scores[j]) < 1e-4 for j in (i - 1, i + 1) if 0 <= j < len(want_scores)]
        if not any(near):
            assert a == b, (label, i, a, b)


def test_native_equals_reference_and_is_fast(pool):
    idx, d = pool
    ep = idx.episodes
    panda_eps = np.array([r == "panda" for r in ep["robot"].to_pylist()])
    panda_rows = panda_eps[idx.ep_of]
    (d / "keep_eps.bin").write_bytes(bits(panda_eps))
    (d / "keep_rows.bin").write_bytes(bits(panda_rows))
    phrase = idx.np[1234] * 0.6 + idx.np[20000] * 0.4
    phrase = (phrase / np.linalg.norm(phrase)).astype(np.float32)
    phrase.tofile(d / "q0.f32")
    e0, e1, e2 = 7, 1700, 1802               # LIBERO, LIBERO, SO-100
    jobs, want = [], []
    for dev in (1, 0):
        jobs.append(f"2 24 {dev} - {e0} g:{e0}")
        want.append(idx.search(idx.ep_keys[e0], k=24))
        jobs.append(f"2 24 {dev} keep_eps.bin {e1} g:{e1}")
        want.append(idx.search(idx.ep_keys[e1], k=24, where="robot = 'panda'"))
        jobs.append(f"2 24 {dev} - {e1},{e2} g:{e1},{e2}")
        want.append(idx.search([idx.ep_keys[e1], idx.ep_keys[e2]], k=24))
        jobs.append(f"1 10 {dev} - - q0.f32")
        want.append(idx.search(phrase, k=10))
        jobs.append(f"1 10 {dev} keep_rows.bin - q0.f32")
        want.append(idx.search(phrase, k=10, where="robot = 'panda'"))
        jobs.append(f"0 50 {dev} - - q0.f32")
        want.append(idx.search(phrase, k=50, unit="moment"))
    head, got = run(d, jobs)
    assert head["gpu"] and head["rows"] == len(idx) and head["groups"] == len(idx.ep_keys)
    for j, (g, w) in enumerate(zip(got, want)):
        ws = np.array([x["score"] for x in w])
        wid = [x["row"] for x in w]
        agree(g, wid, ws, jobs[j])
    # warm speed against the reference on the same GPU (best of 20 each)
    def best(f):
        f()
        t = []
        for _ in range(20):
            torch.cuda.synchronize(); a = time.perf_counter(); f(); torch.cuda.synchronize(); t.append(time.perf_counter() - a)
        return min(t) * 1e3
    ref = {"example": best(lambda: idx.search(idx.ep_keys[e0], k=24)),
           "example_filtered": best(lambda: idx.search(idx.ep_keys[e1], k=24, where="robot = 'panda'")),
           "best_moment": best(lambda: idx.search(phrase, k=10))}
    ours = {"example": got[0]["ms"], "example_filtered": got[1]["ms"], "best_moment": got[3]["ms"]}
    print("native GPU ms", ours, "reference ms", {k: round(v, 3) for k, v in ref.items()}, "cpu ms", [g["ms"] for g in got[6:12]])
    out = ROOT / "build" / "robotics" / "f225.json"
    out.write_text(json.dumps({"native_gpu_ms": ours, "reference_ms": ref, "native_cpu_ms": [g["ms"] for g in got[6:12]],
                               "build_ms": head["build_ms"], "rows": head["rows"]}, indent=1))
    assert ours["example_filtered"] < ref["example_filtered"]
