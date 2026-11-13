"""F-223: a star whose WHERE mixes the fact table's own filter with conditions over the dimensions' columns filters the fact rows before it probes.

TPC-H Q7 (2026-11-12, M4 at SF10): lineitem's date filter keeps 18M of 60M rows, but its WHERE also compares the two nations' names, which only exist
after the probe, so the whole predicate waited for it: every one of the 60M rows looked its supplier up (and the 8% with a French or German supplier its
order). The lowering now emits such a WHERE in two parts (the fact table's filter, then the rest) and the kernel runs the first on the whole block, probes
the rows that pass and runs the rest on those. A star whose filter reads only the fact table runs all of it first. The second part runs alone only when
it can raise no error (its guard, the first part, is not there on the probe's rows). Answers equal DuckDB; the notes say which path ran.
"""
import pytest

from conftest import oracle_connection
from mx_oracle import check, mx_binary

SPLIT = "probe filter first: the probe table's own filter"
FIRST = "probe filter first: the filter reads only the probe table's columns"


@pytest.fixture(scope="module")
def mx():
    return mx_binary()


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("f223")
    con = oracle_connection()
    con.execute("create table nation as select i as nk, (['FRANCE','GERMANY','PERU','CHINA','KENYA'])[1 + i] as name from range(5) r(i)")
    con.execute("create table supp as select i as sk, (hash(i, 'n') % 5)::bigint as nk, (i % 9)::varchar as code, "
                "case when i % 7 = 0 then null else i % 3 end as grp from range(1000) r(i)")
    con.execute("create table cust as select i as ck, (hash(i, 'c') % 5)::bigint as nk from range(10000) r(i)")
    con.execute("create table ord as select i as ok, (hash(i, 'o') % 10000)::bigint as ck from range(100000) r(i)")
    # the fact table: past the size a filtered table is read unfiltered and filtered in the pipeline (DEFER_MIN_ROWS), dates over 4 years, NULLs
    con.execute("""create table line as select i as lid, (hash(i, 'l') % 100000)::bigint as ok, (hash(i, 's') % 1000)::bigint as sk,
        case when i % 41 = 0 then null else date '1994-01-01' + ((i * 17) % 1460)::int end as ship,
        ((i % 900) * 1.5)::decimal(12,2) as price, ((i % 10) * 0.01)::decimal(4,2) as disc from range(600000) r(i)""")
    files = {}
    for t, rg in (("nation", 10), ("supp", 1000), ("cust", 10000), ("ord", 50000), ("line", 100000)):
        files[t] = d / f"{t}.parquet"
        con.execute(f"copy {t} to '{files[t]}' (format parquet, row_group_size {rg})")
    return files, con


Q7 = """SELECT n1.name AS sn, n2.name AS cn, extract(year FROM ship) AS y, sum(price * (1 - disc)) AS rev, count(*) AS c
FROM supp, line, ord, cust, nation n1, nation n2
WHERE supp.sk = line.sk AND ord.ok = line.ok AND cust.ck = ord.ck AND supp.nk = n1.nk AND cust.nk = n2.nk
  AND ((n1.name = 'FRANCE' AND n2.name = 'GERMANY') OR (n1.name = 'GERMANY' AND n2.name = 'FRANCE'))
  AND ship BETWEEN DATE '1995-01-01' AND DATE '1996-12-31'
GROUP BY sn, cn, y ORDER BY sn, cn, y"""


def notes(res):
    return "\n".join(res["notes"])


@pytest.mark.parametrize("threads", ["1", "4", "16"])
def test_q7_shape_filters_before_the_probe(mx, world, threads):
    files, con = world
    res = check(mx, Q7, con, files=files, ordered=True,
                extra=("--device", "cpu", "--threads", threads))
    assert "a star from line" in notes(res) and SPLIT in notes(res), notes(res)


STAR = """FROM supp, line, ord, cust, nation n1, nation n2
       WHERE supp.sk = line.sk AND ord.ok = line.ok AND cust.ck = ord.ck AND supp.nk = n1.nk AND cust.nk = n2.nk"""


# (sql, the note that says which path ran; None: none is said (a row query's notes do not say it))
CASES = [
    # the derived table of Q7 itself (a row query over the star), aggregated outside
    ("""SELECT sn, cn, y, sum(v) AS rev FROM (SELECT n1.name AS sn, n2.name AS cn, extract(year FROM ship) AS y, price * (1 - disc) AS v
       """ + STAR + """
         AND ((n1.name = 'FRANCE' AND n2.name = 'GERMANY') OR (n1.name = 'GERMANY' AND n2.name = 'FRANCE'))
         AND ship BETWEEN DATE '1995-01-01' AND DATE '1996-12-31') AS t GROUP BY sn, cn, y ORDER BY sn, cn, y""", None),
    # rows listed, several filters of the fact table and two conditions across tables
    ("SELECT lid, n1.name, price " + STAR + """
         AND ship > DATE '1997-06-01' AND price < 300 AND n1.name <> n2.name AND (n1.nk + n2.nk) % 3 = 1 ORDER BY lid LIMIT 50""", None),
    # the condition across tables reads a fact column too
    ("SELECT n2.name, count(*) AS c " + STAR + """
         AND ship IS NOT NULL AND (n1.name = 'PERU' OR price > 1300) GROUP BY n2.name ORDER BY n2.name""", SPLIT),
    # a dimension column with NULLs in the second part (unknown is not true; OR of an unknown and a true is true)
    ("SELECT n1.name, count(*) AS c, sum(price) AS p " + STAR + """
         AND ship < DATE '1996-06-01' AND (supp.grp = 1 OR n2.name = 'PERU') AND NOT (supp.grp = 2) GROUP BY n1.name ORDER BY n1.name""", SPLIT),
    # nothing passes the fact table's filter (the count says so before any join runs: no note)
    ("SELECT count(*), sum(price) " + STAR + " AND ship > DATE '2030-01-01' AND n1.name = n2.name", None),
    # the fact table's filter only: it all runs before the probe
    ("SELECT n1.name, count(*) AS c, sum(price) AS p " + STAR + """
         AND ship < DATE '1995-03-01' AND disc > 0.03 GROUP BY n1.name ORDER BY n1.name""", FIRST),
]


@pytest.mark.parametrize("sql,note", CASES)
@pytest.mark.parametrize("stream", ["never", "always"])
def test_answers(mx, world, sql, note, stream):
    files, con = world
    res = check(mx, sql, con, files=files, ordered=True, extra=("--device", "cpu", "--stream", stream))
    if note:
        assert note in notes(res), notes(res)


def test_a_filter_of_the_fact_table_alone_runs_first(mx, world):
    files, con = world
    res = check(mx, """SELECT n1.name, count(*) AS c, sum(price) AS p FROM supp, line, ord, cust, nation n1, nation n2
       WHERE supp.sk = line.sk AND ord.ok = line.ok AND cust.ck = ord.ck AND supp.nk = n1.nk AND cust.nk = n2.nk
         AND ship < DATE '1995-03-01' AND disc > 0.03 GROUP BY n1.name ORDER BY n1.name""", con, files=files, ordered=True,
                extra=("--device", "cpu", "--stream", "never"))
    assert FIRST in notes(res), notes(res)


def test_a_condition_that_can_fail_keeps_the_whole_filter_after_the_probe(mx, world):
    """A CAST to TINYINT in the condition across tables raises on a value past 127 (a row-level error flag), here only on rows the fact table's
    filter drops: its guard must be there (no split), or the query fails where DuckDB answers. (A CAST of text is answered once per dictionary word,
    not per row: it splits.)"""
    files, con = world
    res = check(mx, """SELECT n1.name, count(*) AS c FROM supp, line, ord, cust, nation n1, nation n2
       WHERE supp.sk = line.sk AND ord.ok = line.ok AND cust.ck = ord.ck AND supp.nk = n1.nk AND cust.nk = n2.nk
         AND ship > DATE '1996-01-01' AND CAST(n2.nk + CASE WHEN ship > DATE '1996-01-01' THEN 0 ELSE 200 END AS TINYINT) > 2 GROUP BY n1.name ORDER BY n1.name""", con, files=files, ordered=True,
                extra=("--device", "cpu", "--stream", "never"))
    assert SPLIT not in notes(res), notes(res)
