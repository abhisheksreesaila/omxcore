"""F-223: a derived table (or a CTE read once) that only filters and projects an inner join of named tables is inlined into the query that reads it.

TPC-H Q7, Q8 and Q9 aggregate over `(SELECT expressions FROM six or eight tables WHERE ...) AS t`. The derived table was evaluated in place: the star ran as
a row query that wrote every selected row (Q7 at SF10 on Linux: 142 ms of kernel), then the aggregate read them. Inlined, the aggregate runs over the star
itself (45 ms). A LEFT / SEMI / ANTI join, a join with USING, a derived table or file among its tables, a CTE or view among them, and `SELECT *` over a join
keep the old path. Answers equal DuckDB; the step notes say which path ran.
"""
import pytest

from mx_oracle import check
from test_f223_split_filter import mx, world      # noqa: F401  (the fixtures: the Q7-shaped world of supp, line, ord, cust, nation)

INLINED = "inlined into the query that reads it"
IN_PLACE = "evaluated in place"

JOIN6 = """FROM supp, line, ord, cust, nation n1, nation n2
       WHERE supp.sk = line.sk AND ord.ok = line.ok AND cust.ck = ord.ck AND supp.nk = n1.nk AND cust.nk = n2.nk"""


def step_notes(res):
    return "\n".join(n for n in res["notes"] if n.startswith("step: "))


CASES = [
    # Q7's shape
    ("q7", """SELECT sn, cn, y, sum(v) AS rev, count(*) AS c FROM (SELECT n1.name AS sn, n2.name AS cn, extract(year FROM ship) AS y, price * (1 - disc) AS v
       """ + JOIN6 + """ AND ((n1.name = 'FRANCE' AND n2.name = 'GERMANY') OR (n1.name = 'GERMANY' AND n2.name = 'FRANCE'))
         AND ship BETWEEN DATE '1995-01-01' AND DATE '1996-12-31') AS shipping GROUP BY sn, cn, y ORDER BY sn, cn, y""", INLINED),
    # Q9's shape: a CASE over the projected columns outside, the outer WHERE on a projected expression, ORDER BY a column DESC
    ("q9", """SELECT nation, o_year, sum(amount) AS s FROM (SELECT n2.name AS nation, extract(year FROM ship) AS o_year, price * (1 - disc) - disc AS amount
       """ + JOIN6 + """) AS profit WHERE amount > 100 GROUP BY nation, o_year ORDER BY nation, o_year DESC""", INLINED),
    # Q8's shape: sum(CASE ...) / sum(...) over the projection
    ("q8", """SELECT o_year, sum(CASE WHEN nation = 'PERU' THEN volume ELSE 0 END) / sum(volume) AS share FROM (SELECT extract(year FROM ship) AS o_year,
       price * (1 - disc) AS volume, n2.name AS nation """ + JOIN6 + """ AND ship IS NOT NULL) AS all_nations GROUP BY o_year ORDER BY o_year""", INLINED),
    # JOIN ... ON written out, a column kept under its own name, the outer select list naming the derived table, a row query outside
    ("join-on", """SELECT t.lid, t.name, t.price FROM (SELECT lid, n1.name, price FROM line JOIN supp ON supp.sk = line.sk JOIN nation n1 ON supp.nk = n1.nk
       WHERE price > 1300) t WHERE t.name <> 'PERU' ORDER BY t.lid LIMIT 40""", INLINED),
    # a CTE read once
    ("cte", """WITH j AS (SELECT n1.name AS sn, price FROM line, supp, nation n1 WHERE supp.sk = line.sk AND supp.nk = n1.nk)
       SELECT sn, count(*) AS c, max(price) AS mp FROM j GROUP BY sn ORDER BY sn""", INLINED),
    # `*` outside over a projection of a join
    ("star-outside", """SELECT * FROM (SELECT lid, n1.name AS sn FROM line, supp, nation n1 WHERE supp.sk = line.sk AND supp.nk = n1.nk AND lid < 30) x
       ORDER BY lid""", INLINED),
    # a derived table inside the derived table (the inner one folds first)
    ("nested", """SELECT sn, count(*) AS c FROM (SELECT sn, lid FROM (SELECT n1.name AS sn, lid, price FROM line, supp, nation n1
       WHERE supp.sk = line.sk AND supp.nk = n1.nk) a WHERE price < 200) b GROUP BY sn ORDER BY sn""", INLINED),
    # kept: a LEFT join, `SELECT *` over a join, a grouped derived table
    ("left", """SELECT sn, count(*) AS c FROM (SELECT n1.name AS sn FROM supp LEFT JOIN nation n1 ON supp.nk = n1.nk AND n1.name = 'PERU') x
       GROUP BY sn ORDER BY sn NULLS FIRST""", IN_PLACE),
    ("star-inside", """SELECT count(*) AS c FROM (SELECT * FROM supp, nation n1 WHERE supp.nk = n1.nk AND n1.name = 'KENYA') x""", IN_PLACE),
    ("grouped", """SELECT max(c) AS m FROM (SELECT n1.name, count(*) AS c FROM supp, nation n1 WHERE supp.nk = n1.nk GROUP BY n1.name) x""", IN_PLACE),
    ("using", """SELECT count(*) AS c FROM (SELECT lid FROM line JOIN supp USING (sk) WHERE price > 1000) x""", IN_PLACE),
    ("derived-inside", """SELECT count(*) AS c FROM (SELECT lid FROM line, (SELECT sk FROM supp WHERE nk = 1) s WHERE s.sk = line.sk) x""", None),
    ("cte-inside", """WITH s AS (SELECT sk FROM supp WHERE nk = 1) SELECT count(*) AS c FROM (SELECT lid FROM line, s WHERE s.sk = line.sk) x""", IN_PLACE),
    # the derived table's alias is also an alias of a table under it
    ("same-alias", """SELECT s.n, count(*) AS c FROM (SELECT s.name AS n FROM supp t, nation s WHERE t.nk = s.nk) s GROUP BY s.n ORDER BY s.n""", INLINED),
    # review: names that would mean something else once inlined keep the old path (and its answers)
    ("duplicate-names", """SELECT name FROM (SELECT n1.name, supp.sk AS name FROM supp, nation n1 WHERE supp.nk = n1.nk AND supp.sk < 3) x ORDER BY 1""", IN_PLACE),
    ("alias-is-a-derived-name", """SELECT -v AS v FROM (SELECT price AS v FROM line, supp WHERE supp.sk = line.sk AND lid < 6) x ORDER BY v""", IN_PLACE),
    ("alias-is-a-table-column", """SELECT lid % 3 AS sk, count(*) AS c FROM (SELECT lid FROM line, supp WHERE supp.sk = line.sk) x GROUP BY sk ORDER BY sk""", IN_PLACE),
    ("alias-is-a-column-single", """SELECT lid % 3 AS sk, count(*) AS c FROM (SELECT lid FROM line WHERE price > 10) x GROUP BY sk ORDER BY sk""", IN_PLACE),
]


@pytest.mark.parametrize("name,sql,path", CASES, ids=[c[0] for c in CASES])
def test_inline(mx, world, name, sql, path):
    files, con = world
    res = check(mx, sql, con, files=files, ordered="ORDER BY" in sql, extra=("--device", "cpu"))
    if path:
        assert path in step_notes(res), step_notes(res)
    if path == IN_PLACE:
        assert INLINED not in step_notes(res), step_notes(res)


def test_q7_aggregates_over_the_star(mx, world):
    """Inlined, Q7 is one aggregate over the star: no row query writes the joined rows first."""
    files, con = world
    res = check(mx, CASES[0][1], con, files=files, ordered=True, extra=("--device", "cpu"))
    text = "\n".join(res["notes"])
    assert "a star from line" in text and "sink: rows" not in text, text
