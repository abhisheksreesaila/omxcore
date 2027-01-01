"""F-318: a GROUP BY with more different keys than the GPU's table holds gives up quickly. On a Mac every row left walked 256 slots of a full
table: 4 million keys took 9 s, 16 million held the GPU for minutes."""
import time

import numpy as np
import pyarrow as pa
import pytest

import omxcore


@pytest.mark.skipif(not omxcore.gpu_available(), reason="needs a GPU")
@pytest.mark.parametrize("n, kept", [(1_500_000, True), (8_000_000, False)])   # (a table that grows and is kept; past a Mac's largest table)
def test_more_keys_than_the_gpu_table_holds(n, kept):
    rng = np.random.default_rng(3)
    q = "SELECT v, count(*) AS c FROM {} GROUP BY v HAVING count(*) > 1 ORDER BY v"
    with omxcore.connect() as c:
        c.register("t", pa.table({"v": rng.integers(0, 10**9, n)}), pin=True)
        c.register("small", pa.table({"v": rng.integers(0, 10**9, 300_000)}), pin=True)
        want = c.sql(q.format("t"), device="cpu").fetchall()
        assert len(want) > 10
        c.sql(q.format("small"), device="gpu").fetchall()   # (the same GPU code, built outside the clock)
        t = time.perf_counter()
        r = c.sql(q.format("t"), device="gpu")
        got = r.fetchall()
        took = time.perf_counter() - t
    assert r.device == "gpu" or (not kept and "hash table filled past" in str(r.notes)), f"the GPU's table was not tried: {r.notes}"
    assert got == want
    assert took < 3, f"took {took:.1f} s"
