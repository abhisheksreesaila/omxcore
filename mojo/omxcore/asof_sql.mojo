"""SQL `ASOF JOIN` binder, executor, `EXPLAIN`, and `VECTOR` column pass-through (F-249).

Supported SQL forms:
    SELECT ... FROM l [INNER | LEFT [OUTER]] ASOF [BACKWARD | FORWARD | NEAREST] JOIN r
      [BY ep | BY (ep, cam) | BY l.ep = r.ep]
      ON l.ep = r.ep AND l.ts >= r.ts      -- (`>=`, `>`, `<=`, `<`, or `=`)
      | USING (ep, ts)
      [TOLERANCE INTERVAL '100 milliseconds' | TOLERANCE 0.1]
      [WHERE ...] [GROUP BY ...] [HAVING ...] [ORDER BY ...] [LIMIT ...]
"""
from std.collections import Dict
from std.time import perf_counter_ns
from .table import Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, TIMESTAMP, take_rows
from .sql import (SqlStatement, SqlExpr, SelectItem, OrderItem, WinSpec, sql_error, closest, lower_ascii,
                  X_INT, X_DEC, X_FLT, X_STR, X_COL, X_NEG, X_BIN, X_CALL, X_INTERVAL, X_CAST,
                  X_SUBIN, X_IN_Q, X_EXISTS, X_EXISTS_Q, X_SCALAR_Q,
                  JK_INNER, JK_LEFT, EXPLAIN_NONE, EXPLAIN_PLAN, EXPLAIN_ANALYZE)
from .bind import Catalog, SqlSource, SRC_TABLE, bind_statement, _split_and_expr, _and_chain, _has_aggregate, parse_number
from .csv import parse_float_text, F_OK
from .sqlfn import NS_PER_US, NS_PER_MS, NS_PER_SEC, NS_PER_MIN, NS_PER_HOUR, NS_PER_DAY
from .planner import Planner, PlannerOptions, commas
from .query import CPU, GPU, AUTO
from .joincore import JOIN_BUDGET_BYTES
from .asof import (AsofSpec, AsofMatches, ASOF_BACKWARD, ASOF_FORWARD, ASOF_NEAREST,
                   asof_direction_name, asof_match, gather_asof, _gather_col_indexed)
from .vecsql import calls_dot, run_nearest, calls_vector_agg, run_vector_agg, lower_vector_scalars
from .sqlexec import SqlResult, run_sql, _run_windows


def _run_non_asof[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String,
                              planner: P, options: PlannerOptions) raises -> SqlResult:
    """Dispatches a single-table (non-ASOF) `SqlStatement` without mutually recursing through `run_plain`."""
    if calls_dot(st):
        return run_nearest(catalog, st^, text, planner, options)
    if calls_vector_agg(catalog, st):
        return run_vector_agg(catalog, st^, text, planner, options)
    var work_cat = catalog.copy()
    if lower_vector_scalars(work_cat, st, text):
        if len(st.wins) > 0:
            return _run_windows(work_cat, st^, text, planner, options)
        var qv = bind_statement(work_cat, st^, text)
        return run_sql(work_cat, qv, planner, options)
    if len(st.wins) > 0:
        return _run_windows(catalog, st^, text, planner, options)
    var q = bind_statement(catalog, st^, text)
    return run_sql(catalog, q, planner, options)


def _err(st: SqlStatement, ast: Int, msg: String) -> Error:
    if ast >= 0 and ast < len(st.exprs):
        return sql_error(st.exprs[ast].line, st.exprs[ast].col, msg)
    return sql_error(st.right_line, st.right_col, msg)


def _ms(ms: Float64) -> String:
    var tenths = Int(ms * 10.0 + 0.5)
    return String(tenths // 10) + "." + String(tenths % 10)


def _realize_side_table[P: Planner](mut catalog: Catalog, src_idx: Int, planner: P, opts: PlannerOptions) raises -> SharedTable:
    """Returns a `SharedTable` for source `src_idx` (zero-copy for plain `SRC_TABLE`, realized via single-table SELECT for `Frame` / `ParquetScan`)."""
    if catalog.sources[src_idx].kind == SRC_TABLE and not catalog.sources[src_idx].framed:
        return catalog.sources[src_idx].table
    var s = SqlStatement("")
    s.table = catalog.sources[src_idx].name
    s.items.append(SelectItem(-1, String(), False, 1, 1, True))
    var o2 = opts.copy()
    if o2.device == GPU:
        o2.device = AUTO
    var r = _run_non_asof(catalog, s^, "", planner, o2)
    var tbl = r.take_table()
    if catalog.sources[src_idx].scan and not catalog.sources[src_idx].framed:
        for c in range(tbl.columns()):
            if catalog.sources[src_idx].scan.value().column_ordered(c):
                tbl.mark_ordered(c, True)
    return tbl^.share()


def _filter_side_table[P: Planner](t: SharedTable, tab_name: String, tab_alias: String, st_orig: SqlStatement,
                                   conj: List[Int], planner: P, opts: PlannerOptions) raises -> SharedTable:
    """Applies single-side `ON` / `WHERE` predicates to `t` (preserving `VECTOR` columns via row-id `take_rows`)."""
    if len(conj) == 0 or t.rows() == 0:
        return t
    var refs = List[Int]()
    for e in conj:
        _collect_col_refs(st_orig, e, refs)
    var read = Dict[String, Bool]()
    for e in refs:
        read[lower_ascii(st_orig.exprs[e].text)] = True
    var flat = Table()
    for c in range(t.columns()):
        if t.kind(c) != VECTOR:
            var oc = flat.add_column(t.name(c), t.kind(c), scale=t.scale(c))
            flat.cols[oc].copy_values_from(t._table[].cols[c])
            flat.cols[oc].high = t._table[].cols[c].high.copy()
            flat.cols[oc].validity = t._table[].cols[c].validity.copy()
            flat.cols[oc].nulls = t._table[].cols[c].nulls
            if t.kind(c) == TEXT:
                flat.cols[oc].dict = t._table[].cols[c].dict
        elif lower_ascii(t.name(c)) in read:                    # `v[1] > 0`: only the VECTOR columns the predicates name are copied
            ref sc = t._table[].cols[c]
            var oc = flat.add_vector_column(sc.name, sc.dim, sc.scale)
            flat.cols[oc].copy_values_from(sc)
            flat.cols[oc].validity = sc.validity.copy()
            flat.cols[oc].nulls = sc.nulls
            flat.cols[oc].vecs = sc.vecs.copy()
            flat.cols[oc].vecs64 = sc.vecs64.copy()
    var rid_name = String("__asof_side_rid")
    var rc = flat.add_column(rid_name, INT)
    flat.cols[rc].values = List[Int64](length=t.rows(), fill=0)
    for i in range(t.rows()):
        flat.cols[rc].values[i] = Int64(i)

    var s = SqlStatement(st_orig.text)
    s.exprs = st_orig.exprs.copy()
    s.table = tab_name
    s.table_alias = tab_alias
    s.where = _and_chain(s, conj)
    s.exprs.append(SqlExpr(X_COL, rid_name, String(), -1, -1, -1, List[Int](), False, 1, 1))
    s.items.append(SelectItem(len(s.exprs) - 1, rid_name, True, 1, 1))

    var cat = Catalog()
    cat.add_table(tab_name, flat^.share())
    var o2 = opts.copy()
    if o2.device == GPU:
        o2.device = AUTO
    var r = _run_non_asof(cat, s^, st_orig.text, planner, o2)
    var rids = List[Int](length=r.table.rows(), fill=0)
    for i in range(r.table.rows()):
        rids[i] = Int(r.table.get(0, i))
    if len(rids) == t.rows():
        var all_same = True
        for i in range(len(rids)):
            if rids[i] != i:
                all_same = False
                break
        if all_same:
            return t
    return take_rows(t, rids).share()


def _side_named(q: String, l_name: String, l_alias: String, r_name: String, r_alias: String) -> Int:
    """Which side the lower-case qualifier `q` names (0 left, 1 right, -1 neither). The names in force come first (an alias, or the table's
    name when it has none); an aliased table's own name is still taken when nothing else answers to it."""
    var ln = lower_ascii(l_name)
    var rn = lower_ascii(r_name)
    if q == (lower_ascii(l_alias) if l_alias.byte_length() > 0 else ln):
        return 0
    if q == (lower_ascii(r_alias) if r_alias.byte_length() > 0 else rn):
        return 1
    if ln == rn:
        return -1
    return 0 if q == ln else (1 if q == rn else -1)


def _lookup_two(st: SqlStatement, lt: SharedTable, rt: SharedTable, l_name: String, l_alias: String,
                r_name: String, r_alias: String, using_cols: List[String], ast: Int,
                in_on: Bool = False) raises -> Tuple[Int, Int]:
    """Resolves `st.exprs[ast]` (`X_COL`) to `(side, col_idx)` (`side` in `{0, 1}`)."""
    ref x = st.exprs[ast]
    var key = lower_ascii(x.text)
    if x.text2.byte_length() > 0:
        var q = lower_ascii(x.text2)
        var side = _side_named(q, l_name, l_alias, r_name, r_alias)
        if side < 0:
            raise _err(st, ast, "unknown table or alias `" + x.text2 + "` in `" + x.text2 + "." + x.text + "`")
        ref tbl = lt if side == 0 else rt
        for c in range(tbl.columns()):
            if lower_ascii(tbl.name(c)) == key:
                return (side, c)
        var shown = (l_alias if l_alias.byte_length() > 0 else l_name) if side == 0 else (r_alias if r_alias.byte_length() > 0 else r_name)
        raise _err(st, ast, "column `" + x.text + "` not found in `" + shown + "`")

    var lc = -1
    var rc = -1
    for c in range(lt.columns()):
        if lower_ascii(lt.name(c)) == key:
            lc = c
            break
    for c in range(rt.columns()):
        if lower_ascii(rt.name(c)) == key:
            rc = c
            break
    if lc >= 0 and rc >= 0:
        if not in_on:
            for u in using_cols:
                if lower_ascii(u) == key:
                    return (0, lc)
        raise _err(st, ast, "column `" + x.text + "` is in both tables: qualify it as `" +
                   (l_alias if l_alias.byte_length() > 0 else l_name) + "." + x.text + "` or `" +
                   (r_alias if r_alias.byte_length() > 0 else r_name) + "." + x.text + "`")
    if lc >= 0:
        return (0, lc)
    if rc >= 0:
        return (1, rc)
    raise _err(st, ast, "column `" + x.text + "` not found")


def _expr_sides(st: SqlStatement, lt: SharedTable, rt: SharedTable, l_name: String, l_alias: String,
                r_name: String, r_alias: String, using_cols: List[String], ast: Int) raises -> Int:
    """Bitmask of tables referenced under `ast`: `1` left, `2` right, `3` both, `0` neither."""
    if ast < 0:
        return 0
    ref x = st.exprs[ast]
    if x.kind == X_COL:
        var loc = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, ast, True)
        return 1 << loc[0]
    if x.kind == X_CALL:
        var m = 0
        for it in x.items:
            m |= _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, it)
        return m
    if x.kind == X_CAST or x.kind == X_SUBIN or x.kind == X_IN_Q or x.kind == X_EXISTS or x.kind == X_EXISTS_Q or x.kind == X_SCALAR_Q:
        return _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, x.a)
    var m = 0
    if x.a >= 0:
        m |= _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, x.a)
    if x.b >= 0:
        m |= _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, x.b)
    if x.c >= 0:
        m |= _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, x.c)
    for it in x.items:
        m |= _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, it)
    return m


def _flip_cmp(op: String) -> String:
    if op == ">=":
        return "<="
    if op == ">":
        return "<"
    if op == "<=":
        return ">="
    if op == "<":
        return ">"
    return op


def _parse_tolerance(st: SqlStatement, tol_ast: Int, time_kind: ColumnKind, target_scale: Int) raises -> Tuple[Int64, Float64]:
    """Evaluates `TOLERANCE <expr>` into `(tol_i64, tol_f64)` for `time_kind`."""
    ref tx = st.exprs[tol_ast]
    if tx.kind == X_NEG:
        raise _err(st, tol_ast, "ASOF JOIN TOLERANCE must be non-negative")
    if tx.kind == X_INTERVAL:
        ref ax = st.exprs[tx.a]
        if ax.kind == X_NEG:
            raise _err(st, tol_ast, "ASOF JOIN TOLERANCE must be non-negative")
        var unit = tx.text
        if unit == "MONTH" or unit == "YEAR":
            raise _err(st, tol_ast, "ASOF JOIN TOLERANCE does not take variable-length `" + unit + "` intervals (use fixed units such as MILLISECOND, SECOND, MINUTE, HOUR or DAY)")
        var ns_unit: Int64
        if unit == "NANOSECOND":
            ns_unit = 1
        elif unit == "MICROSECOND":
            ns_unit = NS_PER_US
        elif unit == "MILLISECOND":
            ns_unit = NS_PER_MS
        elif unit == "SECOND":
            ns_unit = NS_PER_SEC
        elif unit == "MINUTE":
            ns_unit = NS_PER_MIN
        elif unit == "HOUR":
            ns_unit = NS_PER_HOUR
        elif unit == "DAY":
            ns_unit = NS_PER_DAY
        elif unit == "WEEK":
            ns_unit = 7 * NS_PER_DAY
        else:
            raise _err(st, tol_ast, "unsupported TOLERANCE interval unit `" + unit + "`")

        var amt_f = Float64(0.0)
        var amt_i = Int64(0)
        var is_int_amt = False
        if ax.kind == X_INT:
            var pn = parse_number(ax.text)
            if not pn.ok or pn.value < 0:
                raise _err(st, tol_ast, "invalid TOLERANCE interval amount `" + ax.text + "`")
            amt_i = pn.value
            amt_f = Float64(pn.value)
            is_int_amt = True
        elif ax.kind == X_DEC or ax.kind == X_FLT or ax.kind == X_STR:
            var pf_rc = parse_float_text(String(ax.text.strip()), amt_f)
            if pf_rc != F_OK or amt_f < 0.0:
                raise _err(st, tol_ast, "invalid TOLERANCE interval amount `" + ax.text + "`")
        else:
            raise _err(st, tol_ast, "ASOF JOIN TOLERANCE expects a constant interval or number")

        if time_kind == FLOAT:
            var sec = (Float64(amt_i) * Float64(ns_unit)) / 1e9 if is_int_amt else (amt_f * Float64(ns_unit)) / 1e9
            return (0, sec)
        if time_kind == TIMESTAMP:
            if is_int_amt:
                if amt_i > 0 and amt_i > Int64.MAX // ns_unit:
                    raise _err(st, tol_ast, "ASOF JOIN TOLERANCE interval overflows int64 nanoseconds")
                return (amt_i * ns_unit, 0.0)
            var ns_f = amt_f * Float64(ns_unit)
            if not (ns_f >= 0.0 and ns_f < 9.223372e18):
                raise _err(st, tol_ast, "ASOF JOIN TOLERANCE interval overflows int64 nanoseconds")
            return (Int64(ns_f + 0.5), 0.0)
        if time_kind == DATE:
            if unit != "DAY" and unit != "WEEK":
                raise _err(st, tol_ast, "ASOF JOIN on a DATE column takes TOLERANCE in DAY or WEEK (found " + unit + ")")
            var day_mul = Int64(7 if unit == "WEEK" else 1)
            if not is_int_amt:
                raise _err(st, tol_ast, "ASOF JOIN on a DATE column takes a whole-number DAY/WEEK tolerance")
            if amt_i > 0 and amt_i > Int64.MAX // day_mul:
                raise _err(st, tol_ast, "ASOF JOIN TOLERANCE interval overflows int64 days")
            return (amt_i * day_mul, 0.0)
        raise _err(st, tol_ast, "INTERVAL tolerance requires a TIMESTAMP, DATE or FLOAT time column")

    if time_kind == FLOAT:
        if tx.kind == X_INT or tx.kind == X_DEC or tx.kind == X_FLT:
            var f_tol = Float64(0.0)
            var pf_rc = parse_float_text(tx.text, f_tol)
            if pf_rc != F_OK or f_tol < 0.0:
                raise _err(st, tol_ast, "invalid TOLERANCE `" + tx.text + "`")
            return (0, f_tol)
        raise _err(st, tol_ast, "ASOF JOIN TOLERANCE on a FLOAT column expects a non-negative number or INTERVAL")

    if time_kind == DECIMAL:
        if tx.kind == X_INT or tx.kind == X_DEC:
            var pn = parse_number(tx.text)
            if not pn.ok or pn.value < 0 or pn.scale > target_scale:
                raise _err(st, tol_ast, "TOLERANCE `" + tx.text + "` has more decimal places than DECIMAL scale " + String(target_scale))
            var m = Int64(1)
            for _ in range(target_scale - pn.scale):
                if pn.value > 0 and pn.value > Int64.MAX // (m * 10):
                    raise _err(st, tol_ast, "TOLERANCE `" + tx.text + "` overflows DECIMAL(18, " + String(target_scale) + ")")
                m *= 10
            return (pn.value * m, 0.0)
        raise _err(st, tol_ast, "ASOF JOIN TOLERANCE on a DECIMAL column expects a non-negative number")

    if tx.kind == X_INT:
        var pn = parse_number(tx.text)
        if not pn.ok or pn.value < 0:
            raise _err(st, tol_ast, "invalid TOLERANCE `" + tx.text + "`")
        return (pn.value, 0.0)
    if time_kind == TIMESTAMP:
        raise _err(st, tol_ast, "ASOF JOIN TOLERANCE on a TIMESTAMP column expects an INTERVAL (e.g. TOLERANCE INTERVAL '100 milliseconds') or integer nanoseconds")
    raise _err(st, tol_ast, "ASOF JOIN TOLERANCE expects a non-negative integer literal")


def _collect_col_refs(st: SqlStatement, ast: Int, mut out: List[Int]):
    if ast < 0:
        return
    ref x = st.exprs[ast]
    if x.kind == X_COL:
        out.append(ast)
        return
    if x.kind == X_CALL:
        for it in x.items:
            _collect_col_refs(st, it, out)
        return
    if x.kind == X_CAST or x.kind == X_SUBIN or x.kind == X_IN_Q or x.kind == X_EXISTS or x.kind == X_EXISTS_Q or x.kind == X_SCALAR_Q:
        if x.a >= 0:
            _collect_col_refs(st, x.a, out)
        return
    if x.a >= 0:
        _collect_col_refs(st, x.a, out)
    if x.b >= 0:
        _collect_col_refs(st, x.b, out)
    if x.c >= 0:
        _collect_col_refs(st, x.c, out)
    for it in x.items:
        _collect_col_refs(st, it, out)


def _unique_out_name(base: String, mut seen: Dict[String, Bool]) -> String:
    if base not in seen:
        seen[base] = True
        return base
    var k = 1
    while True:
        var cand = base + "_" + String(k)
        if cand not in seen:
            seen[cand] = True
            return cand
        k += 1


def run_asof_sql[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String,
                             planner: P, opts: PlannerOptions) raises -> SqlResult:
    """Executes an `ASOF JOIN` SQL statement (including `EXPLAIN`, `EXPLAIN ANALYZE`, GPU/CPU binary search, and `VECTOR` pass-through)."""
    var t0 = perf_counter_ns()
    var src_l = catalog.find(st.table)
    if src_l < 0:
        var hint = closest(st.table, catalog.names())
        if st.table_is_file:
            raise sql_error(st.table_line, st.table_col, "the file '" + st.table + "' is not open: the `mx` command opens a file named in FROM; with the library, add it to the Catalog under that name")
        raise sql_error(st.table_line, st.table_col, "table `" + st.table + "` not found" +
                        ((" (did you mean `" + hint + "`?)") if hint.byte_length() > 0 else ""))
    var src_r = catalog.find(st.right_table)
    if src_r < 0:
        var hint = closest(st.right_table, catalog.names())
        if st.right_is_file:
            raise sql_error(st.right_line, st.right_col, "the file '" + st.right_table + "' is not open: the `mx` command opens a file named in FROM; with the library, add it to the Catalog under that name")
        raise sql_error(st.right_line, st.right_col, "table `" + st.right_table + "` not found" +
                        ((" (did you mean `" + hint + "`?)") if hint.byte_length() > 0 else ""))

    var l_name = catalog.sources[src_l].name
    var r_name = catalog.sources[src_r].name
    var l_alias = st.table_alias
    var r_alias = st.right_alias
    var same_src = lower_ascii(l_name) == lower_ascii(r_name)
    if same_src and (l_alias.byte_length() == 0 or r_alias.byte_length() == 0 or lower_ascii(l_alias) == lower_ascii(r_alias)):
        raise sql_error(st.right_line, st.right_col, "joining `" + l_name + "` with itself needs a different alias for each side (FROM t a ASOF JOIN t b ...)")
    if not same_src and lower_ascii(l_alias if l_alias.byte_length() > 0 else l_name) == lower_ascii(r_alias if r_alias.byte_length() > 0 else r_name):
        raise sql_error(st.right_line, st.right_col, "the name `" + (r_alias if r_alias.byte_length() > 0 else r_name) + "` is used for both tables")

    var lt = _realize_side_table(catalog, src_l, planner, opts)
    var rt = _realize_side_table(catalog, src_r, planner, opts)
    var l_shown = l_alias if l_alias.byte_length() > 0 else l_name
    var r_shown = r_alias if r_alias.byte_length() > 0 else r_name

    # 1. Resolve BY keys, ON / USING keys, direction & strictness, pre-filters, and TOLERANCE
    var l_by = List[Int]()
    var r_by = List[Int]()
    var using_cols = st.join_using.copy()

    for by_ast in st.asof_by:
        ref bx = st.exprs[by_ast]
        if bx.kind == X_COL and bx.text2.byte_length() == 0:
            var lc = -1
            var rc = -1
            for c in range(lt.columns()):
                if lower_ascii(lt.name(c)) == lower_ascii(bx.text):
                    lc = c
                    break
            for c in range(rt.columns()):
                if lower_ascii(rt.name(c)) == lower_ascii(bx.text):
                    rc = c
                    break
            if lc < 0 or rc < 0:
                raise _err(st, by_ast, "ASOF JOIN BY `" + bx.text + "`: column not found in `" + (l_shown if lc < 0 else r_shown) + "`")
            l_by.append(lc)
            r_by.append(rc)
            using_cols.append(bx.text)
        elif bx.kind == X_BIN and bx.text == "=" and st.exprs[bx.a].kind == X_COL and st.exprs[bx.b].kind == X_COL:
            var pa = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, bx.a, True)
            var pb = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, bx.b, True)
            if pa[0] == pb[0]:
                raise _err(st, by_ast, "ASOF JOIN BY equality must compare a column of `" + l_shown + "` with a column of `" + r_shown + "`")
            l_by.append(pa[1] if pa[0] == 0 else pb[1])
            r_by.append(pb[1] if pa[0] == 0 else pa[1])
        else:
            raise _err(st, by_ast, "ASOF JOIN BY expects a shared column name (`BY episode`) or a key equality (`BY l.ep = r.ep`)")

    var l_time = -1
    var r_time = -1
    var direction = st.asof_dir if st.asof_has_dir else ASOF_BACKWARD
    var strict = False
    var pre_l = List[Int]()
    var pre_r = List[Int]()
    var post_w = List[Int]()

    if len(st.join_using) > 0:
        var nu = len(st.join_using)
        for ui in range(nu):
            var un = st.join_using[ui]
            var lc = -1
            var rc = -1
            for c in range(lt.columns()):
                if lower_ascii(lt.name(c)) == lower_ascii(un):
                    lc = c
                    break
            for c in range(rt.columns()):
                if lower_ascii(rt.name(c)) == lower_ascii(un):
                    rc = c
                    break
            if lc < 0 or rc < 0:
                raise sql_error(st.right_line, st.right_col, "USING (" + un + "): the column is not in `" + (l_shown if lc < 0 else r_shown) + "`")
            if ui < nu - 1:
                l_by.append(lc)
                r_by.append(rc)
            else:
                l_time = lc
                r_time = rc

    if st.join_on >= 0:
        if _has_aggregate(st, st.join_on):
            raise _err(st, st.join_on, "aggregate functions are not allowed in ON")
        var on_conj = List[Int]()
        _split_and_expr(st, st.join_on, on_conj)
        var eq_l = List[Int]()
        var eq_r = List[Int]()
        var eq_ast = List[Int]()
        var ineq_count = 0
        for ci in range(len(on_conj)):
            var c_ast = on_conj[ci]
            ref cx = st.exprs[c_ast]
            if cx.kind == X_BIN and (cx.text == "=" or cx.text == ">=" or cx.text == ">" or cx.text == "<=" or cx.text == "<") and \
               st.exprs[cx.a].kind == X_COL and st.exprs[cx.b].kind == X_COL:
                var pa = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, cx.a, True)
                var pb = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, cx.b, True)
                if pa[0] != pb[0]:
                    var lc = pa[1] if pa[0] == 0 else pb[1]
                    var rc = pb[1] if pa[0] == 0 else pa[1]
                    var op = cx.text if pa[0] == 0 else _flip_cmp(cx.text)
                    if op == "=":
                        eq_l.append(lc)
                        eq_r.append(rc)
                        eq_ast.append(c_ast)
                    else:
                        ineq_count += 1
                        if ineq_count > 1:
                            raise _err(st, c_ast, "ASOF JOIN ON takes at most one inequality time condition")
                        l_time = lc
                        r_time = rc
                        var op_dir = ASOF_BACKWARD if (op == ">=" or op == ">") else ASOF_FORWARD
                        strict = (op == ">" or op == "<")
                        if st.asof_has_dir and st.asof_dir != op_dir:
                            var hint_eq = " (use `=` in ON or `USING (...)` for ASOF NEAREST)" if st.asof_dir == ASOF_NEAREST else ""
                            raise _err(st, c_ast, "ASOF " + asof_direction_name(st.asof_dir) + " JOIN conflicts with `" + cx.text + "` in ON" + hint_eq)
                        direction = op_dir
                    continue
            var m = _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, c_ast)
            if m == 2:
                pre_r.append(c_ast)
            elif m == 1 and st.join_kind == JK_INNER:
                pre_l.append(c_ast)
            elif st.join_kind == JK_INNER:
                post_w.append(c_ast)
            else:
                raise _err(st, c_ast, "ASOF LEFT JOIN ON supports BY equalities, one time comparison, and right-table filters")

        if l_time < 0:
            if len(eq_l) == 0:
                raise sql_error(st.right_line, st.right_col, "ASOF JOIN ON needs a time comparison between `" + l_shown + "` and `" + r_shown + "` (e.g. `ON l.ts >= r.ts` or `ON l.ts = r.ts`)")
            var last_eq = len(eq_l) - 1
            for k in range(last_eq):
                l_by.append(eq_l[k])
                r_by.append(eq_r[k])
            l_time = eq_l[last_eq]
            r_time = eq_r[last_eq]
        else:
            for k in range(len(eq_l)):
                l_by.append(eq_l[k])
                r_by.append(eq_r[k])

    if st.where >= 0:
        var w_conj = List[Int]()
        _split_and_expr(st, st.where, w_conj)
        for wc in w_conj:
            var m = _expr_sides(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, wc)
            if m == 1 and len(st.subs) == 0:
                pre_l.append(wc)
            else:
                post_w.append(wc)

    # Validate key types & TOLERANCE before EXPLAIN or execution
    var has_tol = st.asof_tol >= 0
    var tol_i64 = Int64(0)
    var tol_f64 = Float64(0.0)
    var tol_kind = DECIMAL if (lt.kind(l_time) == DECIMAL or rt.kind(r_time) == DECIMAL) else lt.kind(l_time)
    var target_scale = max(lt.scale(l_time) if lt.kind(l_time) == DECIMAL else 0,
                           rt.scale(r_time) if rt.kind(r_time) == DECIMAL else 0)
    if has_tol:
        var tv = _parse_tolerance(st, st.asof_tol, tol_kind, target_scale)
        tol_i64 = tv[0]
        tol_f64 = tv[1]

    var spec = AsofSpec(l_time, r_time, l_by.copy(), r_by.copy(), direction=direction, strict=strict,
                        left_outer=(st.join_kind == JK_LEFT), has_tol=has_tol, tol_i64=tol_i64, tol_f64=tol_f64)

    # Build human-readable plan header for EXPLAIN / EXPLAIN ANALYZE
    var by_desc = String()
    for b in range(len(l_by)):
        by_desc += (", " if b > 0 else "") + l_shown + "." + lt.name(l_by[b]) + " = " + r_shown + "." + rt.name(r_by[b])
    var cmp_sym = (">" if strict else ">=") if direction == ASOF_BACKWARD else ("<" if strict else "<=") if direction == ASOF_FORWARD else "~="
    var plan_hdr = String("ASOF ") + ("LEFT " if spec.left_outer else "INNER ") + asof_direction_name(direction) + \
                   " JOIN (binary search, zero hash tables): " + l_shown + "." + lt.name(l_time) + " " + cmp_sym + " " + r_shown + "." + rt.name(r_time)
    if by_desc.byte_length() > 0:
        plan_hdr += " BY (" + by_desc + ")"
    if has_tol:
        plan_hdr += " TOLERANCE " + st.render(st.asof_tol)

    var explain_mode = st.explain
    if explain_mode == EXPLAIN_PLAN:
        var out = SqlResult()
        var plan_text = plan_hdr + "\n  left: `" + l_shown + "` (" + commas(lt.rows()) + " rows)\n  right: `" + r_shown + "` (" + commas(rt.rows()) + " rows" + \
                        (", metadata-sorted" if rt.ordered_state(r_time) == 1 and len(r_by) == 0 else "") + ")\n"
        out.explain = plan_text
        var pt = Table.empty()
        var pc = pt.add_column("plan", TEXT)
        for line in plan_text.split("\n"):
            if line.byte_length() > 0:
                pt.append_text(pc, String(line))
        out.table = pt^
        out.ms = Float64(perf_counter_ns() - t0) / 1e6
        return out^

    # 2. Pre-filter left / right tables when single-table filters exist
    if len(pre_l) > 0:
        lt = _filter_side_table(lt, l_name, l_alias, st, pre_l, planner, opts)
    if len(pre_r) > 0:
        rt = _filter_side_table(rt, r_name, r_alias, st, pre_r, planner, opts)

    # 3. Expand `*` / `t.*` in `st.items` and collect every column read by the outer query
    var exp_items = List[SelectItem]()
    for it in st.items:
        if not it.star:
            exp_items.append(it.copy())
            continue
        var only = -1
        if it.alias.byte_length() > 0:
            var q = lower_ascii(it.alias)
            only = _side_named(q, l_name, l_alias, r_name, r_alias)
            if only < 0:
                raise sql_error(it.line, it.col, "unknown table or alias `" + it.alias + "` in `" + it.alias + ".*`")
        if only <= 0:
            for c in range(lt.columns()):
                st.exprs.append(SqlExpr(X_COL, lt.name(c), l_shown, -1, -1, -1, List[Int](), False, it.line, it.col))
                exp_items.append(SelectItem(len(st.exprs) - 1, String(), False, it.line, it.col))
        if only != 0:
            for c in range(rt.columns()):
                var skip = False
                if only < 0:
                    for un in st.join_using:
                        if lower_ascii(un) == lower_ascii(rt.name(c)):
                            skip = True
                            break
                if skip:
                    continue
                st.exprs.append(SqlExpr(X_COL, rt.name(c), r_shown, -1, -1, -1, List[Int](), False, it.line, it.col))
                exp_items.append(SelectItem(len(st.exprs) - 1, String(), False, it.line, it.col))
    st.items = exp_items^

    # Collect select-item aliases so unqualified `ORDER BY alias` is preserved
    var sel_aliases = Dict[String, Bool]()
    for it in st.items:
        if it.has_alias:
            sel_aliases[lower_ascii(it.alias)] = True

    var col_ast_list = List[Int]()
    for i in range(len(st.items)):
        ref it = st.items[i]
        if not it.has_alias and st.exprs[it.expr].kind == X_COL:
            st.items[i].alias = st.exprs[it.expr].text
            st.items[i].has_alias = True
        _collect_col_refs(st, it.expr, col_ast_list)
    for wc in post_w:
        _collect_col_refs(st, wc, col_ast_list)
    for ge in st.group_by:
        _collect_col_refs(st, ge, col_ast_list)
    if st.having >= 0:
        _collect_col_refs(st, st.having, col_ast_list)
    for oi in st.order_by:
        ref ox = st.exprs[oi.expr]
        if ox.kind == X_COL and ox.text2.byte_length() == 0 and lower_ascii(ox.text) in sel_aliases:
            continue
        _collect_col_refs(st, oi.expr, col_ast_list)
    if st.qualify >= 0:
        _collect_col_refs(st, st.qualify, col_ast_list)
    for w in st.wins:
        for pe in w.partition:
            _collect_col_refs(st, pe, col_ast_list)
        for oe in w.order:
            _collect_col_refs(st, oe.expr, col_ast_list)

    var use_l = List[Int](length=lt.columns(), fill=-1)
    var use_r = List[Int](length=rt.columns(), fill=-1)
    var l_cols = List[Int]()
    var r_cols = List[Int]()
    for ast in col_ast_list:
        var loc = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, ast, False)
        if loc[0] == 0:
            lt.refuse_unreadable(loc[1])
        else:
            rt.refuse_unreadable(loc[1])
        if loc[0] == 0 and use_l[loc[1]] < 0:
            use_l[loc[1]] = 0
            l_cols.append(loc[1])
        elif loc[0] == 1 and use_r[loc[1]] < 0:
            use_r[loc[1]] = 0
            r_cols.append(loc[1])

    var j_names = List[String]()
    var j_name_seen = Dict[String, Bool]()
    for k in range(len(l_cols)):
        var c = l_cols[k]
        use_l[c] = len(j_names)
        j_names.append(_unique_out_name("__l_" + lt.name(c), j_name_seen))
    for k in range(len(r_cols)):
        var c = r_cols[k]
        use_r[c] = len(j_names)
        j_names.append(_unique_out_name("__r_" + rt.name(c), j_name_seen))

    for ast in col_ast_list:
        var loc = _lookup_two(st, lt, rt, l_name, l_alias, r_name, r_alias, using_cols, ast, False)
        var j_idx = use_l[loc[1]] if loc[0] == 0 else use_r[loc[1]]
        st.exprs[ast].text = j_names[j_idx]
        st.exprs[ast].text2 = String()

    # 4. Run parallel binary-search ASOF match & column gather
    var t_match0 = perf_counter_ns()
    var budget = opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES
    var matches = asof_match(lt, rt, spec, device=opts.device, sort_budget=budget, threads=opts.threads, right_label=r_shown)
    var match_ms = Float64(perf_counter_ns() - t_match0) / 1e6

    var joined_tbl = gather_asof(lt, rt, l_cols, r_cols, j_names, matches, spec.left_outer, threads=opts.threads)
    var expected_rows = lt.rows() if spec.left_outer else matches.matched
    if joined_tbl.columns() == 0:
        var dc = joined_tbl.add_column("__asof_dummy", INT)
        joined_tbl.cols[dc].values = List[Int64](length=expected_rows, fill=0)

    # Disambiguate duplicate explicit output aliases (`SELECT *` where both l and r have `ts` -> `ts`, `ts_1`)
    var out_seen = Dict[String, Bool]()
    for i in range(len(st.items)):
        if st.items[i].has_alias:
            st.items[i].alias = _unique_out_name(st.items[i].alias, out_seen)

    # Check whether SELECT projects bare VECTOR columns (row queries carry them via `__asof_rid`)
    var has_agg_q = len(st.group_by) > 0 or st.having >= 0 or st.distinct
    if not has_agg_q:
        for it in st.items:
            if _has_aggregate(st, it.expr):
                has_agg_q = True
                break
    var vec_item_idx = List[Int]()
    var vec_jcol_idx = List[Int]()
    var vec_out_names = List[String]()
    if not has_agg_q:
        for i in range(len(st.items)):
            ref ix = st.exprs[st.items[i].expr]
            if ix.kind == X_COL and ix.text2.byte_length() == 0:
                var jc = joined_tbl.index(ix.text)
                if jc >= 0 and joined_tbl.kind(jc) == VECTOR:
                    vec_item_idx.append(i)
                    vec_jcol_idx.append(jc)
                    vec_out_names.append(st.items[i].alias if st.items[i].has_alias else ix.text)

    # ... and the row id that carries them has no order anyone asked for
    for oi in st.order_by:
        ref ox = st.exprs[oi.expr]
        for i in vec_item_idx:
            if (ox.kind == X_INT and not ox.flag and Int(parse_number(ox.text).value) == i + 1) or \
               (ox.kind == X_COL and ox.text2.byte_length() == 0 and lower_ascii(ox.text) == lower_ascii(st.items[i].alias)):
                raise _err(st, oi.expr, "ORDER BY `" + ox.text + "`: it is a VECTOR column, which has no order (order by an element, `v[1]`)")

    if len(vec_item_idx) > 0:
        var rid_col_name = _unique_out_name("__asof_rid", j_name_seen)
        var rc = joined_tbl.add_column(rid_col_name, INT)
        joined_tbl.cols[rc].values = List[Int64](length=expected_rows, fill=0)
        for r in range(expected_rows):
            joined_tbl.cols[rc].values[r] = Int64(r)
        for k in range(len(vec_item_idx)):
            var ii = vec_item_idx[k]
            st.exprs.append(SqlExpr(X_COL, rid_col_name, String(), -1, -1, -1, List[Int](), False, st.items[ii].line, st.items[ii].col))
            st.items[ii].expr = len(st.exprs) - 1

    # Rewrite `st` into a single-table query over `joined_tbl`
    var j_tab_name = String("__asof_joined")
    st.table = j_tab_name
    st.table_alias = String()
    st.table_is_file = False
    st.has_right = False
    st.right_table = String()
    st.right_alias = String()
    st.right_is_file = False
    st.join_on = -1
    st.join_using = List[String]()
    st.comma_join = False
    st.join_kind = JK_INNER
    st.is_asof = False
    st.asof_dir = 0
    st.asof_has_dir = False
    st.asof_by = List[Int]()
    st.asof_tol = -1
    st.where = _and_chain(st, post_w)
    st.explain = EXPLAIN_NONE

    var j_shared = joined_tbl^.share()
    var j_cat = catalog.copy()
    j_cat.add_table(j_tab_name, j_shared)
    var post_opts = opts.copy()
    if post_opts.device == GPU:
        post_opts.device = AUTO
    var res = _run_non_asof(j_cat, st^, text, planner, post_opts)

    # Splice carried VECTOR columns back into `res.table`
    if len(vec_item_idx) > 0:
        var m = res.table.rows()
        for k in range(len(vec_item_idx)):
            var out_c = vec_item_idx[k]
            var rids = List[Int32](length=m, fill=-1)
            for r in range(m):
                if not res.table.is_null(out_c, r):
                    rids[r] = Int32(res.table.get(out_c, r))
            var vcol = _gather_col_indexed(j_shared, vec_jcol_idx[k], vec_out_names[k], rids, False, opts.threads)
            res.table.cols[out_c] = vcol^
            res.table.by_name[vec_out_names[k]] = out_c
            _ = rids^

    # Record ASOF notes, device attribution, and EXPLAIN ANALYZE if requested
    var asof_note = "asof_join: " + commas(matches.matched) + " / " + commas(lt.rows()) + " left rows matched in " + _ms(match_ms) + " ms (" + \
                    ("GPU" if matches.used_gpu else "CPU") + \
                    (", right metadata-sorted" if matches.fast_meta else ", right sorted in place" if matches.sorted_right else ", right radix-sorted under budget") + ")"
    var clean_notes = List[String]()
    clean_notes.append(asof_note)
    if matches.used_gpu:
        clean_notes.append("device: GPU (" + ("GPU asked for" if opts.device == GPU else "AUTO") + ", ASOF binary search)")
        res.device = GPU
        res.fallback_reason = String()
    elif opts.device == CPU:
        clean_notes.append("device: CPU (device CPU was asked for)")
        res.device = CPU
    else:
        var why = matches.gpu_why if matches.gpu_why.byte_length() > 0 else "ASOF binary search ran on CPU"
        clean_notes.append("device: CPU (" + ("GPU asked for; " if opts.device == GPU else "AUTO: ") + why + ")")
        res.device = CPU
        res.fallback_reason = why
    for nt in res.notes:
        if not nt.startswith("device: "):
            clean_notes.append(nt)
    res.notes = clean_notes^
    res.ms = Float64(perf_counter_ns() - t0) / 1e6

    if explain_mode == EXPLAIN_ANALYZE:
        var exp_text = plan_hdr + "\nActual\n  " + asof_note + "\n  result: " + commas(res.table.rows()) + " rows in " + _ms(res.ms) + " ms\n"
        var out = SqlResult()
        out.notes = res.notes.copy()
        out.device = res.device
        out.explain = exp_text
        out.ms = res.ms
        var pt = Table.empty()
        var pc = pt.add_column("plan", TEXT)
        for line in exp_text.split("\n"):
            if line.byte_length() > 0:
                pt.append_text(pc, String(line))
        out.table = pt^
        return out^

    return res^
