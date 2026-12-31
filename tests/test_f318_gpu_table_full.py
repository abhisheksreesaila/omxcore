"""F-318: a GROUP BY with more different keys than the GPU's table holds gives up quickly. On a Mac every row left walked 256 slots of a full
table: 4 million keys took 9 s, 16 million held the GPU for minutes."""
import time

import numpy as np
import pyarrow as pa
import pytest

import omxcore


@pytest.mark.skipif(not omxcore.gpu_available(), reason="needs a GPU")
def test_more_keys_than_the_gpu_table_holds():
    n = 8_000_000
    with omxcore.connect() as c:
        c.register("t", pa.table({"v": np.random.default_rng(3).integers(0, 10**9, n)}), pin=True)
        q = "SELECT v, count(*) AS c FROM t GROUP BY v HAVING count(*) > 2 ORDER BY v"
        want = c.sql(q, device="cpu").fetchall()
        assert len(want) > 10
        c.sql("SELECT v, count(*) FROM t WHERE v < 1000 GROUP BY v", device="auto").fetchall()   # (the GPU's code is built)
        t = time.perf_counter()
        got = c.sql(q, device="auto").fetchall()
        took = time.perf_counter() - t
    assert got == want
    assert took < 5, f"took {took:.1f} s"
