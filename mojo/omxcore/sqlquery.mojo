"""Queries made of several statements (F-159): WITH, derived tables in FROM, subqueries as values, IN and EXISTS, UNION / INTERSECT / EXCEPT, QUALIFY.

`sql(catalog, text)` parses the text into a `SqlQuery` (sql.mojo: one `SqlStatement` per SELECT, kids first, the one the text ends with last). A query
of one plain statement goes straight to the engine, as before. Any other runs here, on a copy of the catalog (the sources are shared handles) that
collects the intermediate results under internal names (`__d3`, `__c1`):

- a derived table `FROM (SELECT ...) x` runs first, its table joins the catalog and the statement's FROM names it (alias `x` kept);
- a CTE `WITH c AS (...)` read once runs at its use (inlined); read more than once, it runs once at the first use and every use reads that table
  (the plan, EXPLAIN, says which); `AS MATERIALIZED` and `AS NOT MATERIALIZED` force either;
- a view of the catalog (`Catalog.view`) is a CTE that every query can read.

Each statement then goes to the engine as the one-SELECT statement it was before F-159: the joins, hashed and dense groups, DISTINCT, the sort
(F-167's spilling one included) and window functions are the existing paths, with no second copy of any of them. Subqueries are taken apart in
`subq.mojo`, set operations and QUALIFY below.
"""
from std.time import perf_counter_ns
from .table import Table, SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, F32_COLUMN
from .query import OVERFLOW_MESSAGE, GPU, AUTO
from .sql import (SqlStatement, SqlQuery, SqlExpr, SelectItem, TableRef, WinSpec, Cte, SubQuery, OrderItem, parse_query, sql_error, lower_ascii, EXPLAIN_NONE, EXPLAIN_ANALYZE,
                  SET_NONE, SET_UNION_ALL, SET_UNION, SET_INTERSECT, SET_EXCEPT, split_copy, CopyTo, CTE_AUTO, CTE_MATERIALIZED, CTE_INLINED,
                  X_SCALAR_Q, X_IN_Q, X_EXISTS_Q, X_SUBIN, X_EXISTS, X_NEG, X_NOT, X_COL, X_INT, X_NULL, X_CAST, X_TRUE, X_FALSE, X_IN, X_BIN, X_CALL, X_ISBOOL, X_PARAM, JK_INNER, JK_LEFT)
from .bind import Catalog, SRC_TABLE, _split_and_expr, _and_chain, _has_aggregate, _is_aggregate_name
from .subq import (SIDE_OUTER, side_of, Scope, scope_of, Flat, flatten, flat_source, clone_shell, collect, is_subquery_node, add_node, column_node, equal_node, and_node,
                   copy_expr, hidden_tag, find_entry, Correlation, set_items, set_literal, set_typed_null, literal_node, statement_is_correlated, analyze, build_exists_source, build_value_source, build_values_source, children_of, group_by_keys, key_name)
from .setops import union_all
from .planner import Planner, RulePlanner, PlannerOptions
from .sqlexec import SqlResult, run_plain
from .joincore import JoinKeys, MAX_I32_ROWS, normalize_keys, select_rows, gather_rows_table
from .kernels.hashjoin_cpu import hj_build, PM_SEMI
from .parquet import write_parquet, ZSTD, SNAPPY, UNCOMPRESSED, DEFAULT_ROW_GROUP
from .viewkey import view_key
from .sink import ResultSink
from std.memory.alloc import unsafe_alloc
from std.os.path import dirname, isdir


struct _Cte(Copyable, Movable):
    """A WITH name in scope: its statement, how many times the query reads it and, once it ran for a second reader, the catalog name of its table."""
    var name: String
    var kid: Int
    var uses: Int
    var hint: Int
    var columns: List[String]
    var table: String
    var hidden: Int                  # while its own body (or an earlier one's) runs, a name sees only the names before it
    var group_end: Int               # the end of the WITH clause it belongs to

    def __init__(out self, name: String, kid: Int, uses: Int, hint: Int, var columns: List[String], group_end: Int = 0):
        self.hidden = 0
        self.group_end = group_end
        self.name = name
        self.kid = kid
        self.uses = uses
        self.hint = hint
        self.columns = columns^
        self.table = String()


struct QueryRun(Movable):
    """One run of a query: the statements still to run (taken out of the store when they run), the CTEs in scope, the steps for EXPLAIN."""
    var stmts: List[SqlStatement]
    var ctes: List[_Cte]
    var steps: List[String]
    var next: Int
    var text: String
    var gpu_runs: Int                 # F-216: statements (the root too) whose result ran on the GPU
    var extra_params: List[List[Float32]]  # F-245: scalar VECTOR subquery results bound as X_PARAM

    def __init__(out self, mut q: SqlQuery, text: String):
        self.stmts = List[SqlStatement]()
        swap(self.stmts, q.stmts)
        self.ctes = List[_Cte]()
        self.steps = List[String]()
        self.next = 0
        self.text = text
        self.gpu_runs = 0
        self.extra_params = List[List[Float32]]()

    def fresh(mut self, prefix: String, catalog: Catalog) -> String:
        """The one place an internal name is made: a name no source or view of the catalog has (a user's table called `__d2` stays theirs)."""
        while True:
            self.next += 1
            var name = prefix + String(self.next)
            if catalog.find(name) < 0 and catalog.view_index(name) < 0:
                return name

    def take(mut self, idx: Int) -> SqlStatement:
        var st = SqlStatement(self.text)
        swap(st, self.stmts[idx])
        return st^

    def find_cte(self, name: String) -> Int:
        var key = lower_ascii(name)
        var i = len(self.ctes) - 1
        while i >= 0:
            if lower_ascii(self.ctes[i].name) == key and self.ctes[i].hidden == 0:
                return i
            i -= 1
        return -1


def expr_kids(st: SqlStatement) -> List[Int]:
    """The statements the expressions of `st` hold: its subqueries."""
    var out = List[Int]()
    for x in st.exprs:
        if x.kind == X_SCALAR_Q or x.kind == X_IN_Q or x.kind == X_EXISTS_Q:
            out.append(x.items[0])
    return out^


def _count_uses(run: QueryRun, idx: Int, name: String) -> Int:
    """How many times the statement `idx` and everything below it read the table `name` (a FROM entry that is not a file)."""
    ref st = run.stmts[idx]
    var n = 0
    var key = lower_ascii(name)
    if st.table_kid < 0 and not st.table_is_file and lower_ascii(st.table) == key:
        n += 1
    if st.has_right and st.right_kid < 0 and not st.right_is_file and lower_ascii(st.right_table) == key:
        n += 1
    for ex in st.extra:
        if ex.kid < 0 and not ex.is_file and lower_ascii(ex.name) == key:
            n += 1
    var kids = List[Int]()
    if st.table_kid >= 0:
        kids.append(st.table_kid)
    if st.right_kid >= 0:
        kids.append(st.right_kid)
    for ex in st.extra:
        if ex.kid >= 0:
            kids.append(ex.kid)
    for c in st.ctes:
        kids.append(c.kid)
    if st.set_op != SET_NONE:
        kids.append(st.set_left)
        kids.append(st.set_right)
    for k in expr_kids(st):
        kids.append(k)
    for k in kids:
        var shadowed = False
        for c in run.stmts[k].ctes:
            if lower_ascii(c.name) == key:
                shadowed = True
        if not shadowed:
            n += _count_uses(run, k, name)
    return n


def _rename_columns(mut t: Table, names: List[String], line: Int, col: Int) raises:
    if len(names) == 0:
        return
    if len(names) > t.columns():
        raise sql_error(line, col, "the column list names " + String(len(names)) + " columns, the query has " + String(t.columns()))
    t.by_name = Dict[String, Int]()
    for c in range(t.columns()):
        if c < len(names):
            t.cols[c].name = names[c]
        if t.cols[c].name in t.by_name:
            raise sql_error(line, col, "column `" + t.cols[c].name + "` is named twice")
        t.by_name[t.cols[c].name] = c


def _took(t0: Int) -> String:
    return ", " + String(Int(Float64(Int(perf_counter_ns()) - t0) / 1e6)) + " ms"


def _commas(n: Int) -> String:
    var s = String(n)
    var out = String()
    var k = 0
    for i in range(s.byte_length() - 1, -1, -1):
        var longer = String(s[byte=i:i + 1]) + out
        out = longer^
        k += 1
        if k % 3 == 0 and i > 0:
            var spaced = "," + out
            out = spaced^
    return out


def register_result(mut run: QueryRun, mut catalog: Catalog, mut r: SqlResult, prefix: String) raises -> String:
    """Puts a result's table in the catalog under a fresh internal name. A table holding a total past int64 (F-192) is refused with the int64 message:
    the later steps read int64s (a scalar subquery, which only reads the one value, takes it from the result itself)."""
    if r.table.any_wide():
        raise Error(OVERFLOW_MESSAGE)
    var name = run.fresh(prefix, catalog)
    catalog.add_table(name, r.take_table().share())
    return name


def _resolve_slot[P: Planner](mut run: QueryRun, mut catalog: Catalog, name: String, is_file: Bool, kid: Int, alias: String, line: Int, col: Int,
                              names: List[String], planner: P, opts: PlannerOptions) raises -> Tuple[String, String]:
    """A FROM entry: a derived table runs now; a CTE name runs (or reads the table it already made); anything else is left to the engine."""
    if kid >= 0:
        var t0 = Int(perf_counter_ns())
        var r = exec_statement(run, catalog, kid, planner, opts)
        _rename_columns(r.table, names, line, col)
        var rows = r.table.rows()
        var nm = register_result(run, catalog, r, "__d")
        run.steps.append("derived table " + (alias if alias.byte_length() > 0 else nm) + ": evaluated in place (" + _commas(rows) + " rows)" + _took(t0))      # (F-223: its time)
        return (nm, alias)
    if is_file:
        return (name, alias)
    var ci = run.find_cte(name)
    if ci < 0:
        var vi = catalog.view_index(name)
        if vi >= 0:
            return _view_slot(run, catalog, vi, name, alias, planner, opts)
        return (name, alias)
    var shown = alias if alias.byte_length() > 0 else run.ctes[ci].name
    var kept = run.ctes[ci].hint == CTE_MATERIALIZED or run.ctes[ci].uses >= 2     # (NOT MATERIALIZED read twice is kept too: a statement runs once)
    if kept and run.ctes[ci].table.byte_length() > 0:
        return (run.ctes[ci].table, shown)
    var kid2 = run.ctes[ci].kid
    var cols = run.ctes[ci].columns.copy()
    var cname = run.ctes[ci].name
    var uses = run.ctes[ci].uses
    for h in range(ci, run.ctes[ci].group_end):
        run.ctes[h].hidden += 1
    var r: SqlResult
    try:
        r = exec_statement(run, catalog, kid2, planner, opts)
    except e:
        for h in range(ci, run.ctes[ci].group_end):
            run.ctes[h].hidden -= 1
        raise e^
    for h in range(ci, run.ctes[ci].group_end):
        run.ctes[h].hidden -= 1
    _rename_columns(r.table, cols, line, col)
    var rows = r.table.rows()
    var nm = register_result(run, catalog, r, "__c" if kept else "__d")
    if kept:
        run.ctes[ci].table = nm
        run.steps.append("CTE " + cname + ": materialized once (" + String(uses) + " reads, " + _commas(rows) + " rows)")
    else:
        run.steps.append("CTE " + cname + ": inlined into its one read (" + _commas(rows) + " rows)")
    return (nm, shown)


def _view_slot[P: Planner](mut run: QueryRun, mut catalog: Catalog, vi: Int, name: String, alias: String, planner: P,
                           opts: PlannerOptions) raises -> Tuple[String, String]:
    """A named view of the catalog: its result comes from the catalog's cache when its plan and inputs are unchanged (F-160, `viewkey.mojo`), else its SQL
    runs (in a run of its own) and the result is kept; either way it is read as a table."""
    var inputs = List[SharedTable]()
    var key = view_key(catalog, vi, inputs)
    var nm = run.fresh("__v", catalog)
    var hit = catalog.cache[].find(key)
    if hit:
        catalog.add_table(nm, hit.value())
        run.steps.append("view " + name + ": read from the cache (" + _commas(hit.value().rows()) + " rows)")
        return (nm, alias if alias.byte_length() > 0 else name)
    var vcat = catalog.without_view(vi)
    var vopts = opts.copy()
    vopts.sink = None                                   # a view's rows are a table, whatever file the outer query writes
    var r = sql_with(vcat, catalog.view_text(vi), planner, vopts)
    if r.table.any_wide():                              # (as register_result: the steps after a view read int64s)
        raise Error(OVERFLOW_MESSAGE)
    var shared = r.take_table().share()
    var rows = shared.rows()
    catalog.cache[].put(key^, shared, inputs^)
    catalog.add_table(nm, shared)
    run.steps.append("view " + name + ": evaluated in place (" + _commas(rows) + " rows)")
    return (nm, alias if alias.byte_length() > 0 else name)


def exec_statement[P: Planner](mut run: QueryRun, mut catalog: Catalog, idx: Int, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """Runs statement `idx` of the query: its WITH names come into scope, the statements it reads run first, then the engine runs it."""
    var st = run.take(idx)
    var mark = len(run.ctes)
    for c in st.ctes:
        run.ctes.append(_Cte(c.name, c.kid, 0, c.hint, c.columns.copy(), mark + len(st.ctes)))
    for i in range(mark, len(run.ctes)):                                        # reads of a name: the statement's body and the CTEs after it
        var n = _count_uses_in(run, st, run.ctes[i].name)
        for j in range(i + 1, len(run.ctes)):
            n += _count_uses(run, run.ctes[j].kid, run.ctes[i].name)
        run.ctes[i].uses = n
    var explain = st.explain
    st.explain = EXPLAIN_NONE
    var r: SqlResult
    try:
        r = _exec_body(run, catalog, st^, planner, opts, explain)
    except e:
        run.ctes.shrink(mark)
        raise e^
    run.ctes.shrink(mark)
    if r.device == GPU:
        run.gpu_runs += 1
    return r^


def _count_uses_in(run: QueryRun, st: SqlStatement, name: String) -> Int:
    """Reads of `name` by a statement that is not in the store (it was taken out to run) and what it reads."""
    var n = 0
    var key = lower_ascii(name)
    if st.table_kid < 0 and not st.table_is_file and lower_ascii(st.table) == key:
        n += 1
    if st.has_right and st.right_kid < 0 and not st.right_is_file and lower_ascii(st.right_table) == key:
        n += 1
    for ex in st.extra:
        if ex.kid < 0 and not ex.is_file and lower_ascii(ex.name) == key:
            n += 1
    var kids = List[Int]()
    if st.table_kid >= 0:
        kids.append(st.table_kid)
    if st.right_kid >= 0:
        kids.append(st.right_kid)
    for ex in st.extra:
        if ex.kid >= 0:
            kids.append(ex.kid)
    if st.set_op != SET_NONE:
        kids.append(st.set_left)
        kids.append(st.set_right)
    for k in expr_kids(st):
        kids.append(k)
    for k in kids:
        var shadowed = False
        for c in run.stmts[k].ctes:
            if lower_ascii(c.name) == key:
                shadowed = True
        if not shadowed:
            n += _count_uses(run, k, name)
    return n


def _exec_body[P: Planner](mut run: QueryRun, mut catalog: Catalog, var st: SqlStatement, planner: P, opts: PlannerOptions,
                           explain: Int) raises -> SqlResult:
    var inner = opts.copy()                                    # (the sink of sql_to_parquet takes the last statement's rows only)
    inner.sink = None
    if st.set_op != SET_NONE:
        var left = exec_statement(run, catalog, st.set_left, planner, inner)
        var right = exec_statement(run, catalog, st.set_right, planner, inner)
        var lt = left.take_table()
        var rt = right.take_table()
        var names = List[String]()
        for c in range(lt.columns()):
            names.append(lt.name(c))
        var combined = union_all(lt, rt, st.table_line, st.table_col)
        var op = st.set_op
        var line = st.table_line
        var col = st.table_col
        st.set_op = SET_NONE
        var plain_union = op == SET_UNION_ALL and len(st.order_by) == 0 and st.limit < 0 and st.offset == 0
        var nrows = combined.rows()
        if op != SET_UNION_ALL:
            combined = distinct_rows(run, catalog, combined^, names, op, rt.rows(), planner, inner)
        run.steps.append(_set_name(op) + ": " + _commas(nrows) + " rows in, " + _commas(combined.rows()) + " out")
        if plain_union or (len(st.order_by) == 0 and st.limit < 0 and st.offset == 0):
            var out = SqlResult()
            out.table = combined^
            out.explain = String()
            if explain != EXPLAIN_NONE:
                out = _explained_steps(run, out)
            return out^
        st.table = register_table(run, catalog, combined^, "__u")
        st.table_alias = String()
        st.table_is_file = False
        st.items.append(SelectItem(-1, String(), False, line, col, True))
    if st.no_from:                                             # constants: a one-row table under a name no query wrote
        var one = Table.empty()
        var oc = one.add_column("__c", INT)
        one.append(oc, 1)
        var nm = run.fresh("__n", catalog)
        catalog.add_table(nm, one^.share())
        st.table = nm
        st.no_from = False
    _ = try_inline(run, catalog, st, planner, inner)
    _resolve_slots(run, catalog, st, planner, inner)
    var steps = lower_subqueries(run, catalog, st, planner, inner)
    if len(steps) > 0:
        return run_stages(run, catalog, st^, steps^, planner, inner, opts, explain)
    if st.qualify >= 0:
        return qualify_run(run, catalog, st^, planner, inner, opts, explain)
    var r = run_plain_explained(run, catalog, st^, planner, opts, explain)
    return r^


def _resolve_slots[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, planner: P, opts: PlannerOptions) raises:
    """The FROM entries of a statement that are derived tables, CTEs or views run (or are read) now and the statement names the tables they made."""
    if st.set_op != SET_NONE:
        return
    var slot = _resolve_slot(run, catalog, st.table, st.table_is_file, st.table_kid, st.table_alias, st.table_line, st.table_col, st.table_cols, planner, opts)
    st.table = slot[0]
    st.table_alias = slot[1]
    st.table_is_file = False
    st.table_kid = -1
    if st.has_right:
        var rs = _resolve_slot(run, catalog, st.right_table, st.right_is_file, st.right_kid, st.right_alias, st.right_line, st.right_col, st.right_cols, planner, opts)
        st.right_table = rs[0]
        st.right_alias = rs[1]
        st.right_is_file = False
        st.right_kid = -1
    for i in range(len(st.extra)):
        var xs = _resolve_slot(run, catalog, st.extra[i].name, st.extra[i].is_file, st.extra[i].kid, st.extra[i].alias, st.extra[i].line, st.extra[i].col, st.extra[i].cols, planner, opts)
        st.extra[i].name = xs[0]
        st.extra[i].alias = xs[1]
        st.extra[i].is_file = False
        st.extra[i].kid = -1


def _set_name(op: Int) -> String:
    if op == SET_UNION_ALL:
        return "UNION ALL"
    if op == SET_UNION:
        return "UNION"
    if op == SET_INTERSECT:
        return "INTERSECT"
    return "EXCEPT"


def run_plain_explained[P: Planner](mut run: QueryRun, mut catalog: Catalog, var st: SqlStatement, planner: P, opts: PlannerOptions,
                                    explain: Int) raises -> SqlResult:
    """The engine runs the statement; for EXPLAIN the steps that ran before it come first in the plan."""
    st.explain = explain
    var o2 = opts.copy()
    for p in run.extra_params:
        o2.params.append(p.copy())
    var r = run_plain(catalog, st^, run.text, planner, o2)
    if explain != EXPLAIN_NONE and len(run.steps) > 0:
        var shown = Table.empty()
        try:
            var c = shown.add_column("plan", TEXT)
            shown.append_text(c, "Steps (they ran first, to learn the columns the query reads)")
            for s in run.steps:
                shown.append_text(c, "  " + s)
            shown.append_text(c, "Query")
            for k in range(r.table.rows()):
                shown.append_text(c, "  " + r.table.text_of(0, Int(r.table.get(0, k))))
            r.table = shown^
            r.explain = String()
            for k in range(r.table.rows()):
                r.explain += r.table.text_of(0, Int(r.table.get(0, k))) + "\n"
        except e:
            pass
    return r^


def register_table(mut run: QueryRun, mut catalog: Catalog, var t: Table, prefix: String) raises -> String:
    if t.any_wide():
        raise Error(OVERFLOW_MESSAGE)
    var name = run.fresh(prefix, catalog)
    catalog.add_table(name, t^.share())
    return name


def _quote(name: String) -> String:
    return '"' + name.replace('"', '""') + '"'


def _explained_steps(run: QueryRun, r: SqlResult) raises -> SqlResult:
    """For EXPLAIN of a query the engine did not plan as one statement: the steps are the plan."""
    var out = SqlResult()
    var shown = Table.empty()
    var c = shown.add_column("plan", TEXT)
    for s in run.steps:
        shown.append_text(c, s)
    out.table = shown^
    for s in run.steps:
        out.explain += s + "\n"
    return out^


def distinct_rows[P: Planner](mut run: QueryRun, mut catalog: Catalog, var combined: Table, names: List[String], op: Int, right_rows: Int, planner: P,
                              opts: PlannerOptions) raises -> Table:
    """UNION / INTERSECT / EXCEPT of the rows `combined` holds (the left operand's rows first, then the right's): the rows of the answer, each once, by
    GROUP BY over every column, which puts all NULLs in one group, as these operations do."""
    var n = combined.columns()
    var left_rows = combined.rows() - right_rows
    for c in range(n):                                       # every column is renamed first: the user's names cannot meet the ones below
        combined.cols[c].name = "c" + String(c)
    combined.by_name = Dict[String, Int]()
    for c in range(n):
        combined.by_name[combined.cols[c].name] = c
    # side column: 0 for the left operand's rows, 1 for the right's
    var side = combined.add_column("__side", INT)
    for r in range(combined.rows()):
        combined.append(side, Int64(0 if r < left_rows else 1))
    var cols = String()
    var name = register_table(run, catalog, combined^, "__u")
    for c in range(n):
        cols += ("" if c == 0 else ", ") + "c" + String(c)
    var text: String
    if op == SET_UNION:
        text = "SELECT " + cols + " FROM " + name + " GROUP BY " + cols
    else:
        var having = "l > 0 AND r > 0" if op == SET_INTERSECT else "l > 0 AND r = 0"
        text = ("SELECT " + cols + " FROM (SELECT " + cols + ", sum(CASE WHEN __side = 0 THEN 1 ELSE 0 END) AS l, sum(CASE WHEN __side = 1 THEN 1 ELSE 0 END) AS r FROM " +
                name + " GROUP BY " + cols + ") AS g WHERE " + having)
    var res = sql_with(catalog, text, planner, opts)
    var t = res.take_table()
    t.by_name = Dict[String, Int]()
    for c in range(t.columns()):
        t.cols[c].name = names[c]
        t.by_name[names[c]] = c
    return t^


def qualify_run[P: Planner](mut run: QueryRun, mut catalog: Catalog, var st: SqlStatement, planner: P, opts: PlannerOptions,
                            final_opts: PlannerOptions, explain: Int) raises -> SqlResult:
    """`QUALIFY cond`: the select list and the condition are computed with their window functions, the rows whose condition is true stay, and DISTINCT, ORDER BY,
    LIMIT and OFFSET run over what stays (a query over the first one's table, like any filter on a window result)."""
    var q = st.qualify
    st.qualify = -1
    var order = st.order_by.copy()
    var limit = st.limit
    var offset = st.offset
    var distinct = st.distinct
    st.order_by = List[OrderItem]()
    st.limit = -1
    st.offset = 0
    st.distinct = False
    var line = st.exprs[q].line
    var col = st.exprs[q].col
    var known = List[String]()
    var has_star = False
    for it in st.items:
        if it.star:
            has_star = True
        elif it.has_alias:
            known.append(lower_ascii(it.alias))
        elif st.exprs[it.expr].kind == X_COL:
            known.append(lower_ascii(st.exprs[it.expr].text))
    var under = List[Int]()
    collect(st, q, under)
    for u in under:                                  # a select item's alias in the condition means the item
        if st.exprs[u].kind == X_COL and st.exprs[u].text2.byte_length() == 0:
            for it in st.items:
                if it.has_alias and lower_ascii(it.alias) == lower_ascii(st.exprs[u].text):
                    st.exprs[u] = st.exprs[it.expr].copy()
                    break
    st.items.append(SelectItem(q, String("__q"), True, line, col))
    var frags = List[String]()                    # the ORDER BY's keys as text; "#n" is output column n, resolved when the columns are known
    var hidden = 1
    for k in range(len(order)):
        var ex = st.exprs[order[k].expr].copy()
        var frag: String
        if ex.kind == X_INT and not ex.flag:
            frag = "#" + ex.text
        elif ex.kind == X_COL and ex.text2.byte_length() == 0 and (has_star or lower_ascii(ex.text) in known):
            frag = _quote(ex.text)
        else:
            st.items.append(SelectItem(order[k].expr, "__o" + String(k), True, ex.line, ex.col))
            frag = "@" + String(hidden)                 # (the hidden columns follow the visible ones, in this order: they are found by position, never by name)
            hidden += 1
        frags.append(frag)
    var inner_explain = explain
    var r = run_plain_explained(run, catalog, st^, planner, opts, inner_explain)
    if explain != EXPLAIN_NONE:
        return r^
    var t = r.take_table()
    var nvis = t.columns() - hidden
    var text = String("SELECT ") + ("DISTINCT " if distinct else "")
    for c in range(nvis):
        text += ("" if c == 0 else ", ") + _quote(t.name(c))
    var vis_names = List[String]()
    var taken = List[String]()
    for c in range(nvis):
        vis_names.append(t.name(c))
        taken.append(lower_ascii(t.name(c)))
    var hidden_names = List[String]()                   # names for the hidden columns that no visible column has
    for h in range(hidden):
        var base = String("__q") if h == 0 else "__o" + String(h)
        var nm = base
        var n = 0
        while lower_ascii(nm) in taken:
            n += 1
            nm = base + "_" + String(n)
        taken.append(lower_ascii(nm))
        hidden_names.append(nm)
        t.cols[nvis + h].name = nm
    t.by_name = Dict[String, Int]()
    for c in range(t.columns()):
        t.by_name[t.cols[c].name] = c
    var tname = register_table(run, catalog, t^, "__q")
    text += " FROM " + _quote(tname) + " WHERE " + _quote(hidden_names[0])
    if len(order) > 0:
        text += " ORDER BY "
        for k in range(len(order)):
            var f = frags[k]
            if f.startswith("@"):
                f = _quote(hidden_names[Int(String(f[byte=1:]))])
            elif f.startswith("#"):
                var n = Int(String(f[byte=1:]))
                if n < 1 or n > nvis:
                    raise sql_error(line, col, "ORDER BY position " + String(n) + " is not in the select list")
                f = _quote(vis_names[n - 1])
            text += ("" if k == 0 else ", ") + f + (" DESC" if order[k].desc else "") + (" NULLS FIRST" if order[k].nulls == 1 else (" NULLS LAST" if order[k].nulls == 0 else ""))
    if limit >= 0:
        text += " LIMIT " + String(limit)
    if offset > 0:
        text += " OFFSET " + String(offset)
    return sql_with(catalog, text, planner, final_opts)


def _numeric_column(catalog: Catalog, table: String, name: String) -> Bool:
    var i = catalog.find(table)
    if i < 0:
        return False
    var c = catalog.sources[i].table.index(name)
    if c < 0:
        return False
    var k = catalog.sources[i].table.kind(c)
    return k == INT or k == DECIMAL or k == FLOAT


# ── subqueries ───────────────────────────────────────────────────────────────────────────────────────

struct Step(Movable):
    """One condition of a WHERE that holds a correlated (or IN) subquery, ready to run on the outer rows: the condition (an expression of the outer statement's
    pool), the table D it joins (empty for none), the join's condition and whether the join is a LEFT one.

    A correlated step's D is not run when the step is made: `kid` is D's statement, `pd` the name its table will have, and `run_pending` runs it when the
    step's stage comes, against the outer rows the stages before it left (see there). `rk_inner` are the bare key columns of D's table, `rk_outer` the
    outer statement's nodes for the same keys."""
    var conj: Int
    var d: String
    var join_on: Int
    var left: Bool
    var kid: Int
    var pd: String
    var rk_inner: List[String]
    var rk_joined: List[String]      # F-202: the key columns of a D whose table is joined to others, "qualifier\x01name" (the cut is an IN list of the outer rows' keys, not an EXISTS)
    var rk_outer: List[Int]
    var note_pre: String
    var note_post: String
    var vname: String
    var fix: Int
    var alt_node: Int                # an EXISTS the statement reads as a semi join of the inner table itself (F-154); when D is run, the node reads D instead (alt_sub)
    var alt_sub: Int

    def __init__(out self, conj: Int, d: String, join_on: Int, left: Bool):
        self.conj = conj
        self.d = d
        self.join_on = join_on
        self.left = left
        self.kid = -1
        self.pd = String()
        self.rk_inner = List[String]()
        self.rk_joined = List[String]()
        self.rk_outer = List[Int]()
        self.note_pre = String()
        self.note_post = String()
        self.vname = String()
        self.fix = -1
        self.alt_node = -1
        self.alt_sub = -1

    def pend(mut self, kid: Int, pd: String, rk_inner: List[String], rk_outer: List[Int], note_pre: String, note_post: String):
        self.kid = kid
        self.pd = pd
        self.rk_inner = rk_inner.copy()
        self.rk_outer = rk_outer.copy()
        self.note_pre = note_pre
        self.note_post = note_post

    def copy_of(self, conj: Int = -2) -> Step:
        var c = Step(self.conj if conj == -2 else conj, self.d, self.join_on, self.left)
        c.pend(self.kid, self.pd, self.rk_inner, self.rk_outer, self.note_pre, self.note_post)
        c.rk_joined = self.rk_joined.copy()
        c.vname = self.vname
        c.fix = self.fix
        c.alt_node = self.alt_node
        c.alt_sub = self.alt_sub
        return c^


def _bare_keys(k: SqlStatement, cor: Correlation) -> List[String]:
    """The names of the key columns of D's table when every key is one (the keys a reduction can use), else none."""
    var out = List[String]()
    if k.has_right or len(k.extra) > 0 or k.table_kid >= 0 or len(k.ctes) > 0:
        return out^
    for e in range(len(k.exprs)):
        if is_subquery_node(k.exprs[e].kind) or k.exprs[e].kind == X_SUBIN or k.exprs[e].kind == X_EXISTS:
            return List[String]()
    for ke in cor.key_in:
        if k.exprs[ke].kind != X_COL:
            return List[String]()
        out.append(k.exprs[ke].text)
    return out^


def _joined_keys(k: SqlStatement, cor: Correlation) -> List[String]:
    """F-202: `_bare_keys` for a D whose table is joined to others: the first key as "qualifier\x01name" (the cut is an IN list, which needs no subquery beside the join)."""
    var out = List[String]()
    if not (k.has_right or len(k.extra) > 0) or k.table_kid >= 0 or len(k.ctes) > 0 or len(cor.key_in) == 0:
        return out^
    for e in range(len(k.exprs)):
        if is_subquery_node(k.exprs[e].kind) or k.exprs[e].kind == X_SUBIN or k.exprs[e].kind == X_EXISTS:
            return List[String]()
    var ke = cor.key_in[0]
    if k.exprs[ke].kind != X_COL:
        return List[String]()
    out.append(k.exprs[ke].text2 + "\x01" + k.exprs[ke].text)
    return out^


# D is cut to the keys the outer rows have when those are fewer than half of D's source rows: a semi join of D's table with the outer rows (presence marks
# built on the few, the many probe), before D groups or distincts what is left.
comptime REDUCE_DEN = 2
comptime REDUCE_DEN_ALT = 8                  # a semi join with the inner table itself is replaced by D (cut) only when the outer rows are fewer than an eighth of the inner table's


def run_pending[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, s: Step, cur: String, planner: P, opts: PlannerOptions) raises:
    """Runs the D of a step that was left pending, against `cur`, the table of the outer rows the step applies to (the stages before it have filtered it)."""
    if s.kid < 0:
        return
    var t0 = Int(perf_counter_ns())
    var k = run.take(s.kid)
    var reduced = False
    var ci = catalog.find(cur)
    var ki = catalog.find(k.table)
    var den = REDUCE_DEN_ALT if s.alt_node >= 0 else REDUCE_DEN
    if s.alt_node >= 0 and not (ci >= 0 and ki >= 0 and catalog.sources[ci].rows() * den < catalog.sources[ki].rows()):
        run.stmts[s.kid] = k^                                                   # (the semi join with the inner table itself stays: D would not be cut)
        return
    if len(s.rk_inner) > 0 and ci >= 0 and ki >= 0 and catalog.sources[ci].rows() * den < catalog.sources[ki].rows():
        var sub = SubQuery()
        sub.table = cur
        sub.line = k.table_line
        sub.col = k.table_col
        var on = -1
        var ok = True
        for i in range(1):                                                      # the first key only: a cut is a superset filter, and several keys would be packed on every row of D's table
            # (after a flatten the node's text is the flat table's own column name, `name_2` when two tables had one of that name, so the lookup in `cur` is
            # exact; a name `cur` lacks skips the cut and D stays whole, which is only slower)
            var oname = st.exprs[s.rk_outer[i]].text
            var has = False
            for c in range(catalog.sources[ci].table.columns()):
                if lower_ascii(catalog.sources[ci].table.name(c)) == lower_ascii(oname):
                    has = True
            if not has:
                ok = False
                break
            var a = column_node(k, s.rk_inner[i], "#0", k.table_line, k.table_col)
            var b = column_node(k, oname, "#1", k.table_line, k.table_col)
            on = and_node(k, on, equal_node(k, a, b, k.table_line, k.table_col))
        if ok:
            sub.where = on
            k.subs.append(sub^)
            k.exprs.append(SqlExpr(X_EXISTS, String("EXISTS"), String(), -1, -1, -1, List[Int](), False, k.table_line, k.table_col))
            k.exprs[len(k.exprs) - 1].items.append(len(k.subs) - 1)
            k.where = and_node(k, k.where, len(k.exprs) - 1)
            reduced = True
    if not reduced and len(s.rk_joined) > 0 and len(s.rk_inner) == 0 and ci >= 0 and ki >= 0 and catalog.sources[ci].rows() * den < catalog.sources[ki].rows():
        # Wave 3D: D's table is joined to others (e.g. Q2's partsupp with supplier/nation/region): direct presence semi-join on the inner table
        # before the joins (works at any key cardinality, avoids building huge AST IN lists, and prunes unused columns like ps_comment).
        var parts = s.rk_joined[0].split("\x01")
        var oname = st.exprs[s.rk_outer[0]].text
        var oc = -1
        for c in range(catalog.sources[ci].table.columns()):
            if lower_ascii(catalog.sources[ci].table.name(c)) == lower_ascii(oname):
                oc = c
        if (oc >= 0 and len(parts) == 2 and k.join_kind == JK_INNER and not k.is_asof
                and catalog.sources[ci].kind == SRC_TABLE and len(catalog.sources[ci].overlay.mask) == 0 and len(catalog.sources[ci].overlay.delta) == 0):
            var sc_k = scope_of(k, catalog)
            var fe = find_entry(sc_k, String(parts[0]), String(parts[1]))
            var ke = fe[0]
            var kc = fe[1]
            if ke >= 0 and kc >= 0:
                var tt = _entry_table(k, ke)
                var ti = catalog.find(tt[0])
                var okind = catalog.sources[ci].table.kind(oc)
                var kkind = catalog.sources[ti].table.kind(kc) if ti >= 0 else VECTOR
                var key_compat = (okind == kkind and okind != VECTOR) or (okind == INT and kkind == DECIMAL) or (okind == DECIMAL and kkind == INT)
                var has_ambig = False
                if ti >= 0 and key_compat:
                    var skip_sub = List[Bool](length=len(k.exprs), fill=False)
                    for sub_k in k.subs:
                        for xi in sub_k.inner:
                            skip_sub[xi] = True
                    for ni in range(len(k.exprs)):
                        if k.exprs[ni].kind == X_COL and not skip_sub[ni]:
                            if find_entry(sc_k, k.exprs[ni].text2, k.exprs[ni].text)[0] == -2:
                                has_ambig = True
                                break
                if (ti >= 0 and key_compat and not has_ambig and catalog.sources[ti].kind == SRC_TABLE
                        and len(catalog.sources[ti].overlay.mask) == 0 and len(catalog.sources[ti].overlay.delta) == 0
                        and catalog.sources[ci].rows() * 4 < catalog.sources[ti].rows()):
                    var has_star = False
                    for it in k.items:
                        if it.star:
                            has_star = True
                    var keep_c = List[Int]()
                    if has_star:
                        for c in range(catalog.sources[ti].table.columns()):
                            keep_c.append(c)
                    else:
                        keep_c = _read_columns(k, sc_k, ke)
                    var has_vec = False
                    for c in keep_c:
                        if catalog.sources[ti].table.kind(c) == VECTOR:
                            has_vec = True
                            break
                    if not has_vec:
                        var rkeys = JoinKeys()
                        var bkl = List[Int](); bkl.append(oc)
                        var pkl = List[Int](); pkl.append(kc)
                        normalize_keys(catalog.sources[ci].table, catalog.sources[ti].table, bkl, pkl, rkeys, opts.threads)
                        if not rkeys.verify and catalog.sources[ci].rows() < MAX_I32_ROWS:
                            var rm = hj_build(rkeys.bk_addr, rkeys.bo_addr, catalog.sources[ci].rows(), opts.threads, True, False, rkeys.bk_dtype)
                            var rpick = select_rows(rm, rkeys, catalog.sources[ti].rows(), PM_SEMI, opts.threads)
                            if rpick.n * 2 < catalog.sources[ti].rows():
                                var compact = gather_rows_table(catalog.sources[ti].table, keep_c, rpick, opts.threads)
                                var nm = run.fresh("__t", catalog)
                                catalog.add_table(nm, compact^.share())
                                var shown_k = _shown(tt[0], tt[1])
                                if ke == 0:
                                    k.table = nm
                                    k.table_alias = shown_k
                                    k.table_is_file = False
                                elif ke == 1:
                                    k.right_table = nm
                                    k.right_alias = shown_k
                                    k.right_is_file = False
                                else:
                                    k.extra[ke - 2].name = nm
                                    k.extra[ke - 2].alias = shown_k
                                    k.extra[ke - 2].is_file = False
                                reduced = True
        if not reduced and oc >= 0 and catalog.sources[ci].kind == SRC_TABLE and catalog.sources[ci].table.kind(oc) == INT and len(parts) == 2:     # (a Frame's base rows are not the rows it holds)
            var seen = Dict[Int, Bool]()
            var vals = List[Int64]()
            var usable = True
            ref ct = catalog.sources[ci].table
            for r0 in range(ct.rows()):
                if ct.is_null(oc, r0):
                    continue
                var v = ct.get(oc, r0)
                if v < 0:
                    usable = False
                    break
                if Int(v) not in seen:
                    seen[Int(v)] = True
                    vals.append(v)
                    if len(vals) > MAX_IN_LIST:
                        usable = False
                        break
            if usable and len(vals) > 0:
                var colx = column_node(k, String(parts[1]), String(parts[0]), k.table_line, k.table_col)
                var items = List[Int]()
                for v in vals:
                    k.exprs.append(SqlExpr(X_INT, String(Int(v)), String(), -1, -1, -1, List[Int](), False, k.table_line, k.table_col))
                    items.append(len(k.exprs) - 1)
                k.exprs.append(SqlExpr(X_IN, String(), String(), colx, -1, -1, items^, False, k.table_line, k.table_col))
                k.where = and_node(k, k.where, len(k.exprs) - 1)
                reduced = True
    run.stmts[s.kid] = k^
    if s.alt_node >= 0:
        st.exprs[s.alt_node].items[0] = s.alt_sub
    var r = exec_statement(run, catalog, s.kid, planner, opts)
    var rows = r.table.rows()
    if r.table.any_wide():
        raise Error(OVERFLOW_MESSAGE)
    catalog.add_table(s.pd, r.take_table().share())
    run.steps.append(s.note_pre + s.pd + " (" + _commas(rows) + s.note_post + (" (cut to the keys of the " + _commas(catalog.sources[ci].rows()) + " outer rows)" if reduced else "") + _took(t0))
    if s.fix >= 0 and _numeric_column(catalog, s.pd, s.vname):
        # `x = D.__v` between columns of two tables would be taken for a join key (and an INT against a FLOAT cannot be one): `__v + 0` is an expression
        var line = st.exprs[s.fix].line
        var col = st.exprs[s.fix].col
        st.exprs.append(st.exprs[s.fix].copy())
        st.exprs.append(SqlExpr(X_INT, String("0"), String(), -1, -1, -1, List[Int](), False, line, col))
        st.exprs[s.fix] = SqlExpr(X_BIN, String("+"), String(), len(st.exprs) - 2, len(st.exprs) - 1, -1, List[Int](), False, line, col)


def _prepare_kid[P: Planner](mut run: QueryRun, mut catalog: Catalog, kid: Int, planner: P, opts: PlannerOptions) raises:
    """Runs the derived tables and CTEs in the FROM of a subquery, so that its columns are known; the subquery stays where it is."""
    if run.stmts[kid].set_op != SET_NONE or len(run.stmts[kid].ctes) > 0:
        return
    var k = run.take(kid)
    try:
        _resolve_slots(run, catalog, k, planner, opts)
    except e:
        run.stmts[kid] = k^
        raise e^
    run.stmts[kid] = k^


def _is_correlated[P: Planner](mut run: QueryRun, mut catalog: Catalog, outer: Scope, kid: Int, planner: P, opts: PlannerOptions) raises -> Bool:
    if run.stmts[kid].set_op != SET_NONE or len(run.stmts[kid].ctes) > 0:
        return False
    _prepare_kid(run, catalog, kid, planner, opts)
    var inner = scope_of(run.stmts[kid], catalog)
    return statement_is_correlated(run.stmts[kid], inner, outer)


def _run_kid[P: Planner](mut run: QueryRun, mut catalog: Catalog, kid: Int, planner: P, opts: PlannerOptions) raises -> Table:
    var r = exec_statement(run, catalog, kid, planner, opts)
    return r.take_table()


def _exists_reads_no_columns(mut k: SqlStatement):
    """EXISTS asks only whether rows come back: `SELECT *` (no GROUP BY, HAVING or set operation) becomes `SELECT 1`, so a column no path reads (a
    VECTOR, F-224 review) does not refuse a query that never reads it, as DuckDB accepts it."""
    if k.set_op != SET_NONE or len(k.group_by) > 0 or k.having >= 0 or len(k.items) == 0:
        return
    for it in k.items:
        if not it.star:
            return
    var line = k.items[0].line
    var col = k.items[0].col
    k.exprs.append(SqlExpr(X_INT, "1", String(), -1, -1, -1, List[Int](), False, line, col))
    k.items = [SelectItem(len(k.exprs) - 1, "__exists", True, line, col)]


def _substitute[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, n: Int, planner: P, opts: PlannerOptions) raises:
    """An uncorrelated subquery runs once and its answer takes its place in the expression: a value, TRUE or FALSE, or a list of values."""
    var kid = st.exprs[n].items[0]
    var kind = st.exprs[n].kind
    var line = st.exprs[n].line
    var col = st.exprs[n].col
    var neg = st.exprs[n].flag
    var tm = Int(perf_counter_ns())
    if kind == X_EXISTS_Q:
        _exists_reads_no_columns(run.stmts[kid])
    var t = _run_kid(run, catalog, kid, planner, opts)
    if kind == X_EXISTS_Q:
        var has = t.rows() > 0
        st.exprs[n] = SqlExpr(X_TRUE if (has != neg) else X_FALSE, String("true") if (has != neg) else String("false"), String(), -1, -1, -1, List[Int](), False, line, col)
        run.steps.append("subquery EXISTS: " + ("rows" if has else "no rows") + ", a constant")
        return
    if t.columns() != 1:
        raise sql_error(line, col, "a subquery in " + ("IN" if kind == X_IN_Q else "a value position") + " must return one column, this one returns " + String(t.columns()))
    if kind == X_SCALAR_Q:
        if t.rows() > 1:
            raise sql_error(line, col, "the scalar subquery returned " + _commas(t.rows()) + " rows: a scalar subquery must return at most one row")
        if t.kind(0) == VECTOR:
            if t.rows() == 0 or t.is_null(0, 0):
                raise sql_error(line, col, "the scalar VECTOR subquery returned NULL: dot() needs a finite query vector")
            var dim = t.dim(0)
            var vec = List[Float32](capacity=dim)
            var vp = t.cols[0].vecs.unsafe_ptr()
            for d in range(dim):
                vec.append(vp[d])
            var pidx = len(opts.params) + len(run.extra_params)
            run.extra_params.append(vec^)
            st.exprs[n] = SqlExpr(X_PARAM, "?", String(), pidx, -1, -1, List[Int](), False, line, col)
            run.steps.append("scalar VECTOR subquery: " + String(dim) + "-d vector bound as query parameter" + _took(tm))
            return
        if t.rows() == 0:
            set_typed_null(st, n, t.kind(0), t.scale(0), line, col)
        else:
            set_literal(st, n, t, 0, 0)
        run.steps.append("scalar subquery: " + _commas(t.rows()) + " row, a constant" + _took(tm))
        return
    if t.rows() > MAX_IN_LIST:
        raise sql_error(line, col, "IN (SELECT ...) here returned " + _commas(t.rows()) + " rows, more than the " + _commas(MAX_IN_LIST) +
                        " a list takes (a column on the left of IN, in a condition of WHERE, makes it a semi join)")
    var items = List[Int]()
    for r in range(t.rows()):
        items.append(literal_node(st, t, r, 0, line, col))
    st.exprs[n].kind = X_IN
    st.exprs[n].items = items^
    run.steps.append("subquery IN: a list of " + _commas(t.rows()) + " values")


comptime MAX_IN_LIST = 10000


def _is_simple(k: SqlStatement) -> Bool:
    """A subquery of the shape F-154 lifts into a semi (anti) join as it stands: one table, a select item, a WHERE, nothing else."""
    if k.no_from or k.set_op != SET_NONE or len(k.ctes) > 0 or k.has_right or len(k.extra) > 0 or k.table_kid >= 0 or k.table_is_file or k.join_on >= 0:
        return False
    if len(k.group_by) > 0 or k.having >= 0 or k.limit >= 0 or k.offset > 0 or len(k.wins) > 0 or k.qualify >= 0:
        return False
    for i in range(len(k.exprs)):
        if is_subquery_node(k.exprs[i].kind):
            return False
    if len(k.items) != 1:
        return False
    if k.items[0].expr >= 0 and _has_aggregate(k, k.items[0].expr):
        return False
    if k.where >= 0 and _has_aggregate(k, k.where):
        return False
    var conj = List[Int]()
    _split_and_expr(k, k.where, conj)
    for c in conj:                                  # (a condition of no column, `1 = 0`, is not one a semi join's ON takes)
        var under = List[Int]()
        collect(k, c, under)
        var has_col = False
        for u in under:
            if k.exprs[u].kind == X_COL:
                has_col = True
        if not has_col:
            return False
    return True


def _native_sub(mut st: SqlStatement, k: SqlStatement, n: Int, with_item: Bool, inner: Scope, outer: Scope) -> Int:
    """The subquery as F-154 reads it: its table, its selected expression (IN) and its WHERE, copied into the statement's pool. The references that mean the
    subquery's table and the ones that mean the outer statement's are told apart (`SubQuery.inner`, `.outer`)."""
    var sub = SubQuery()
    var first = len(st.exprs)
    sub.table = k.table
    sub.alias = k.table_alias
    sub.line = st.exprs[n].line
    sub.col = st.exprs[n].col
    if with_item:
        sub.sel = copy_expr(k, k.items[0].expr, st)
    if k.where >= 0:
        sub.where = copy_expr(k, k.where, st)
    for e in range(first, len(st.exprs)):
        if st.exprs[e].kind == X_COL:
            if side_of(st.exprs[e], inner, outer) == SIDE_OUTER:
                sub.outer.append(e)
            else:
                sub.inner.append(e)
    st.subs.append(sub^)
    return len(st.subs) - 1


def _native_in[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, n: Int, planner: P, opts: PlannerOptions) raises:
    """`x [NOT] IN (SELECT c ...)` that reads no outer column: the subquery runs, and the condition is the semi (anti) join with its table, as F-154 has it."""
    var kid = st.exprs[n].items[0]
    var line = st.exprs[n].line
    var col = st.exprs[n].col
    if _is_simple(run.stmts[kid]) and not run.stmts[kid].items[0].star:
        var at = _native_sub(st, run.stmts[kid], n, True, scope_of(run.stmts[kid], catalog), Scope())
        st.exprs[n].kind = X_SUBIN
        st.exprs[n].items = List[Int]()
        st.exprs[n].items.append(at)
        run.steps.append("subquery IN: " + run.stmts[kid].table + ", a semi join")
        return
    var tm = Int(perf_counter_ns())
    var r = exec_statement(run, catalog, kid, planner, opts)
    if r.table.columns() != 1:
        raise sql_error(line, col, "a subquery in IN must return one column, this one returns " + String(r.table.columns()))
    var cname = r.table.name(0)
    var rows = r.table.rows()
    var d = register_result(run, catalog, r, "__d")
    run.steps.append("subquery IN: " + d + " (" + _commas(rows) + " rows" + _took(tm) + "), a semi join")
    var sub = SubQuery()
    sub.table = d
    sub.line = line
    sub.col = col
    sub.sel = column_node(st, cname, String(), line, col)
    st.subs.append(sub^)
    st.exprs[n].kind = X_SUBIN
    st.exprs[n].items = List[Int]()
    st.exprs[n].items.append(len(st.subs) - 1)


def _correlated_exists[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, n: Int, negated: Bool, sc: Scope, planner: P,
                                   opts: PlannerOptions) raises -> Step:
    var tag = hidden_tag(sc)
    var kid = st.exprs[n].items[0]
    var line = st.exprs[n].line
    var col = st.exprs[n].col
    var flag = st.exprs[n].flag
    if _is_simple(run.stmts[kid]):
        var inner0 = scope_of(run.stmts[kid], catalog)
        var cor0 = analyze(run.stmts[kid], inner0, sc, True, "EXISTS")
        var bare = True
        for ke in cor0.key_in:
            if run.stmts[kid].exprs[ke].kind != X_COL:
                bare = False
        if cor0.theta_in < 0 and bare:                                          # equalities between columns only: F-154's semi (anti) join takes the subquery as it is
            var at = _native_sub(st, run.stmts[kid], n, False, inner0, sc)
            st.exprs[n].kind = X_EXISTS
            st.exprs[n].items = List[Int]()
            st.exprs[n].items.append(at)
            run.steps.append("subquery EXISTS: " + run.stmts[kid].table + ", a semi join")
            var native = Step(-1, String(), -1, False)
            if len(cor0.inner_conj) > 0 and len(_bare_keys(run.stmts[kid], cor0)) > 0:
                # The inner table has a filter of its own, so that semi join would first write the filtered table. When the outer rows turn out to be few
                # (run_pending), D, the inner table's distinct keys among theirs, replaces it: the inner table is scanned and probed, nothing is written.
                var k2 = run.take(kid)
                var cor2 = analyze(k2, scope_of(k2, catalog), sc, True, "EXISTS")
                var rk2 = _bare_keys(k2, cor2)
                build_exists_source(k2, cor2, tag)
                run.stmts[kid] = k2^
                var d2 = run.fresh("__d", catalog)
                var dsub = SubQuery()
                dsub.table = d2
                dsub.line = line
                dsub.col = col
                var on2 = -1
                var okeys2 = List[Int]()
                for i in range(len(cor2.key_in)):
                    var dk = column_node(st, key_name(i, tag), d2, line, col)
                    var oc = column_node(st, cor2.key_name[i], cor2.key_qual[i], line, col)
                    okeys2.append(oc)
                    on2 = and_node(st, on2, equal_node(st, dk, oc, line, col))
                dsub.where = on2
                st.subs.append(dsub^)
                native.pend(kid, d2, rk2, okeys2, "subquery EXISTS: ", " keys), a semi join")
                native.alt_node = n
                native.alt_sub = len(st.subs) - 1
            return native^
    var k = run.take(kid)
    var inner = scope_of(k, catalog)
    var cor = analyze(k, inner, sc, True, "EXISTS")
    var rk = _bare_keys(k, cor)
    build_exists_source(k, cor, tag)
    run.stmts[kid] = k^
    var keys = len(cor.key_in)
    var rows = 0
    var lo = -1
    var hi = -1
    var d: String
    if keys > 0:                                                                # D runs when its stage comes (run_pending), cut to the outer rows' keys
        d = run.fresh("__d", catalog)
    else:                                                                       # no key: D is one row, its two values are constants
        var r = exec_statement(run, catalog, kid, planner, opts)
        rows = r.table.rows()
        lo = literal_node(st, r.table, 0, 0, line, col)
        hi = literal_node(st, r.table, 0, 1, line, col)
        d = register_result(run, catalog, r, "__d")
    var okeys = List[Int]()
    if cor.theta_in < 0:                                                        # keys only: the semi (anti) join of F-154 against D
        var sub = SubQuery()
        sub.table = d
        sub.line = line
        sub.col = col
        var on = -1
        for i in range(keys):
            var dk = column_node(st, key_name(i, tag), d, line, col)
            var oc = column_node(st, cor.key_name[i], cor.key_qual[i], line, col)
            okeys.append(oc)
            on = and_node(st, on, equal_node(st, dk, oc, line, col))
        sub.where = on
        st.subs.append(sub^)
        st.exprs[n].kind = X_EXISTS
        st.exprs[n].items = List[Int]()
        st.exprs[n].items.append(len(st.subs) - 1)
        var step = Step(-1, String(), -1, False)
        step.pend(kid, d, rk, okeys, "subquery EXISTS: ", " keys), a semi join")
        return step^
    # one inequality: D holds the min and max of the inner side per key; the outer row is kept by what they say
    var o = column_node(st, cor.theta_name, cor.theta_qual, line, col)
    var cond: Int
    var dlo = lo if keys == 0 else column_node(st, "__lo" + tag, d, line, col)
    var dhi = hi if keys == 0 else column_node(st, "__hi" + tag, d, line, col)
    var op = cor.theta_op
    if op == "<>":
        var a = add_node(st, X_BIN, "<>", dlo, o, line, col)
        var o2 = column_node(st, cor.theta_name, cor.theta_qual, line, col)
        var b = add_node(st, X_BIN, "<>", dhi, o2, line, col)
        cond = add_node(st, X_BIN, "OR", a, b, line, col)
    elif op == "<" or op == "<=":
        cond = add_node(st, X_BIN, op, dlo, o, line, col)
    else:
        cond = add_node(st, X_BIN, op, dhi, o, line, col)
    var on = -1
    for i in range(keys):
        var dk = column_node(st, key_name(i, tag), d, line, col)
        var oc = column_node(st, cor.key_name[i], cor.key_qual[i], line, col)
        okeys.append(oc)
        on = and_node(st, on, equal_node(st, oc, dk, line, col))
    var absent = flag != negated
    var pre = "subquery " + ("NOT EXISTS" if absent else "EXISTS") + ": "
    var post = " keys with their min and max), a " + ("left join" if absent else "join")
    var step: Step
    if absent:
        st.exprs.append(SqlExpr(X_ISBOOL, String("TRUE"), String(), cond, -1, -1, List[Int](), True, line, col))
        step = Step(len(st.exprs) - 1, d if keys > 0 else String(), on, True)
    else:
        step = Step(cond, d if keys > 0 else String(), on, False)
    if keys > 0:
        step.pend(kid, d, rk, okeys, pre, post)
    else:
        run.steps.append(pre + d + " (" + _commas(rows) + post)
    return step^


def _correlated_in[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, n: Int, negated: Bool, sc: Scope, planner: P,
                               opts: PlannerOptions) raises -> Step:
    var tag = hidden_tag(sc)
    var kid = st.exprs[n].items[0]
    var line = st.exprs[n].line
    var col = st.exprs[n].col
    if st.exprs[n].flag or negated:
        raise sql_error(line, col, "a correlated NOT IN (SELECT ...) is not supported yet (NOT EXISTS says it without the NULL rule)")
    var left = st.exprs[n].a
    if st.exprs[left].kind != X_COL:
        raise sql_error(line, col, "a correlated IN (SELECT ...) needs a column on its left side")
    var k = run.take(kid)
    if len(k.items) != 1 or k.items[0].star:
        raise sql_error(line, col, "a subquery in IN must return one column")
    var inner = scope_of(k, catalog)
    var cor = analyze(k, inner, sc, False, "IN")
    var rk = _bare_keys(k, cor)
    build_value_source(k, cor, k.items[0].expr, tag)
    k.distinct = True
    run.stmts[kid] = k^
    var d = run.fresh("__d", catalog)                                           # D runs when its stage comes (run_pending)
    var sub = SubQuery()
    sub.table = d
    sub.line = line
    sub.col = col
    var on = -1
    var okeys = List[Int]()
    for i in range(len(cor.key_in)):
        var dk = column_node(st, key_name(i, tag), d, line, col)
        var oc = column_node(st, cor.key_name[i], cor.key_qual[i], line, col)
        okeys.append(oc)
        on = and_node(st, on, equal_node(st, dk, oc, line, col))
    var dv = column_node(st, "__v" + tag, d, line, col)
    on = and_node(st, on, equal_node(st, dv, left, line, col))
    sub.where = on
    st.subs.append(sub^)
    st.exprs[n].kind = X_EXISTS
    st.exprs[n].items = List[Int]()
    st.exprs[n].items.append(len(st.subs) - 1)
    st.exprs[n].flag = False
    var step = Step(-1, String(), -1, False)
    step.pend(kid, d, rk, okeys, "subquery IN: ", " rows), a semi join on the correlation and the value")
    return step^


def _aggregates_of(k: SqlStatement, e: Int, mut out: List[Int]):
    """The aggregate calls of an expression, outermost first (none is inside another)."""
    if k.exprs[e].kind == X_CALL and _is_aggregate_name(k.exprs[e].text):
        out.append(e)
        return
    for ch in children_of(k, e):
        _aggregates_of(k, ch, out)


def _null_on_empty(k: SqlStatement, e: Int) -> Bool:
    """True when the expression is surely NULL over a group with no rows: an aggregate but COUNT, or arithmetic on one. False when unsure."""
    ref x = k.exprs[e]
    if x.kind == X_CALL:
        return _is_aggregate_name(x.text) and x.text != "COUNT"
    if x.kind == X_NEG or x.kind == X_CAST:
        return _null_on_empty(k, x.a)
    if x.kind == X_BIN and (x.text == "+" or x.text == "-" or x.text == "*" or x.text == "/" or x.text == "//" or x.text == "%"):
        return _null_on_empty(k, x.a) or _null_on_empty(k, x.b)
    return False


def _correlated_scalar[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, n: Int, conj: Int, sc: Scope, planner: P,
                                   opts: PlannerOptions) raises -> Step:
    var tag = hidden_tag(sc)
    var kid = st.exprs[n].items[0]
    var line = st.exprs[n].line
    var col = st.exprs[n].col
    var k = run.take(kid)
    if len(k.items) != 1 or k.items[0].star:
        raise sql_error(line, col, "a scalar subquery must return one column")
    var value = k.items[0].expr
    if not _has_aggregate(k, value):
        raise sql_error(line, col, "a correlated scalar subquery must be an aggregate (without one it can return several rows per outer row)")
    var is_count = k.exprs[value].kind == X_CALL and k.exprs[value].text == "COUNT"
    var inner = scope_of(k, catalog)
    var cor = analyze(k, inner, sc, False, "scalar subquery")
    var under = List[Int]()
    collect(k, value, under)
    var calls = 0
    for a in under:
        if k.exprs[a].kind == X_CALL and k.exprs[a].text == "COUNT":
            calls += 1
    # F-287: an outer row with no inner rows still gets the expression's value over an empty group (COALESCE(SUM(x), 0) is 0). When that value may
    # be other than NULL, D carries the aggregates alone and the expression is computed on the joined row, after a left join.
    var lift = not is_count and (calls > 0 or not _null_on_empty(k, value))
    var aggs = List[Int]()
    var agg_items = List[Int]()
    if lift:
        _aggregates_of(k, value, aggs)
        # the expression leaves K, so a subquery in it (outside the aggregates, which stay) runs here and leaves its value
        var kept = List[Bool](length=len(k.exprs), fill=False)
        for a in aggs:
            var inside = List[Int]()
            collect(k, a, inside)
            for u in inside:
                kept[u] = True
        for u in under:
            if is_subquery_node(k.exprs[u].kind) and not kept[u]:
                if _is_correlated(run, catalog, inner, k.exprs[u].items[0], planner, opts):
                    raise sql_error(k.exprs[u].line, k.exprs[u].col, "a subquery that reads an outer column inside another subquery's select list is not supported yet")
                _substitute(run, catalog, k, u, planner, opts)
        for a in aggs:
            k.exprs.append(k.exprs[a].copy())
            agg_items.append(len(k.exprs) - 1)
    var rk = _bare_keys(k, cor)
    var rkj = _joined_keys(k, cor)
    var d = run.fresh("__d", catalog)                                           # D runs when its stage comes (run_pending)
    if lift:
        for i in range(len(aggs)):
            var is_cnt = k.exprs[aggs[i]].text == "COUNT"
            k.exprs[aggs[i]] = SqlExpr(X_COL, "__v" + tag + "_" + String(i), d, -1, -1, -1, List[Int](), False, line, col)
            if is_cnt:
                k.exprs.append(k.exprs[aggs[i]].copy())
                k.exprs.append(SqlExpr(X_INT, String("0"), String(), -1, -1, -1, List[Int](), False, line, col))
                var both: List[Int] = [len(k.exprs) - 2, len(k.exprs) - 1]
                k.exprs[aggs[i]] = SqlExpr(X_CALL, String("COALESCE"), String(), 0, -1, -1, both^, False, line, col)
        var lifted = copy_expr(k, value, st)
        st.exprs[n] = st.exprs[lifted].copy()
        for i in range(len(aggs)):                                              # (the subquery's own expression is put back: nothing in D names D)
            k.exprs[aggs[i]] = k.exprs[agg_items[i]].copy()
        build_values_source(k, cor, agg_items, tag)
    else:
        build_value_source(k, cor, value, tag)
    group_by_keys(k, cor)
    run.stmts[kid] = k^
    var on = -1
    var okeys = List[Int]()
    for i in range(len(cor.key_in)):
        var dk = column_node(st, key_name(i, tag), d, line, col)
        var oc = column_node(st, cor.key_name[i], cor.key_qual[i], line, col)
        okeys.append(oc)
        on = and_node(st, on, equal_node(st, oc, dk, line, col))
    var cmp = st.exprs[conj].kind == X_BIN and (st.exprs[conj].text == "=" or st.exprs[conj].text == "<>" or st.exprs[conj].text == "<" or
                                                 st.exprs[conj].text == "<=" or st.exprs[conj].text == ">" or st.exprs[conj].text == ">=") and \
          (st.exprs[conj].a == n or st.exprs[conj].b == n)
    var left = is_count or lift or not cmp
    var vnode = SqlExpr(X_COL, "__v" + tag, d, -1, -1, -1, List[Int](), False, line, col)
    if is_count:
        st.exprs.append(vnode^)
        var zero = SqlExpr(X_INT, String("0"), String(), -1, -1, -1, List[Int](), False, line, col)
        st.exprs.append(zero^)
        var items = List[Int]()
        items.append(len(st.exprs) - 2)
        items.append(len(st.exprs) - 1)
        st.exprs[n] = SqlExpr(X_CALL, String("COALESCE"), String(), 0, -1, -1, items^, False, line, col)
    elif not lift:
        st.exprs[n] = vnode^
    var step = Step(conj, d, on, left)
    step.pend(kid, d, rk, okeys, "correlated scalar subquery: ", " keys), a " + ("left join" if left else "join"))
    step.rk_joined = rkj^
    if not is_count and not lift and cmp and st.exprs[conj].text == "=":
        step.fix = n                                                            # (once D is known: an `=` against a numeric D.__v is written `__v + 0`, run_pending)
        step.vname = "__v" + tag
    return step^


def lower_subqueries[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, planner: P, opts: PlannerOptions) raises -> List[Step]:
    """Takes the subqueries of a statement apart (module doc of subq.mojo). Uncorrelated ones run now and become constants, lists or a semi join; correlated
    ones become a derived table and a Step each. On return the statement's WHERE holds only the conditions that need no step."""
    var steps = List[Step]()
    var nodes = List[Int]()
    for i in range(len(st.exprs)):
        if is_subquery_node(st.exprs[i].kind):
            nodes.append(i)
    if len(nodes) == 0:
        return steps^
    var sc = scope_of(st, catalog)
    var conj = List[Int]()
    _split_and_expr(st, st.where, conj)
    var owner = List[Int](length=len(st.exprs), fill=-1)
    for ci in range(len(conj)):
        var under = List[Int]()
        collect(st, conj[ci], under)
        for u in under:
            owner[u] = ci
    var correlated = List[Bool]()
    for n in nodes:
        correlated.append(_is_correlated(run, catalog, sc, st.exprs[n].items[0], planner, opts))
    # nodes outside the WHERE's conjuncts, and uncorrelated ones that are not an IN condition of their own, run first
    var form_node = List[Int](length=len(conj), fill=-1)
    var form_not = List[Bool](length=len(conj), fill=False)
    for ci in range(len(conj)):
        var e = conj[ci]
        if st.exprs[e].kind == X_NOT and (st.exprs[st.exprs[e].a].kind == X_EXISTS_Q or st.exprs[st.exprs[e].a].kind == X_IN_Q):
            form_node[ci] = st.exprs[e].a
            form_not[ci] = True
        elif st.exprs[e].kind == X_EXISTS_Q or st.exprs[e].kind == X_IN_Q:
            form_node[ci] = e
    for j in range(len(nodes)):
        var n = nodes[j]
        var ci = owner[n]
        if ci < 0:
            if correlated[j]:
                raise sql_error(st.exprs[n].line, st.exprs[n].col, "a correlated subquery outside WHERE is not supported yet")
            _substitute(run, catalog, st, n, planner, opts)
        elif not correlated[j] and not (form_node[ci] == n and st.exprs[n].kind == X_IN_Q and st.exprs[st.exprs[n].a].kind == X_COL):
            _substitute(run, catalog, st, n, planner, opts)         # (an IN whose left side is no column cannot be a semi join: its values become a list)
    var plain = List[Int]()
    for ci in range(len(conj)):
        var rest = List[Int]()
        var under = List[Int]()
        collect(st, conj[ci], under)
        for u in under:
            if is_subquery_node(st.exprs[u].kind):
                rest.append(u)
        if len(rest) == 0:
            plain.append(conj[ci])
            continue
        if len(rest) > 1:
            raise sql_error(st.exprs[rest[1]].line, st.exprs[rest[1]].col, "more than one subquery that reads an outer column in one condition is not supported yet: put each in a condition of its own")
        var n = rest[0]
        var kind = st.exprs[n].kind
        if form_node[ci] == n and kind == X_IN_Q and not _node_is_correlated(nodes, correlated, n):
            _native_in(run, catalog, st, n, planner, opts)
            steps.append(Step(conj[ci], String(), -1, False))
        elif form_node[ci] == n and kind == X_EXISTS_Q:
            var s = _correlated_exists(run, catalog, st, n, form_not[ci], sc, planner, opts)
            steps.append(s.copy_of(conj[ci] if s.conj < 0 else s.conj))
        elif form_node[ci] == n and kind == X_IN_Q:
            var s = _correlated_in(run, catalog, st, n, form_not[ci], sc, planner, opts)
            steps.append(s.copy_of(conj[ci]))
        elif kind == X_SCALAR_Q:
            steps.append(_correlated_scalar(run, catalog, st, n, conj[ci], sc, planner, opts))
        else:
            raise sql_error(st.exprs[n].line, st.exprs[n].col, "a subquery that reads an outer column is supported as a condition of its own (EXISTS, IN, or a comparison with a scalar subquery), not inside OR, NOT or an expression")
    st.where = _and_chain(st, plain)
    return steps^


def _node_is_correlated(nodes: List[Int], correlated: List[Bool], n: Int) -> Bool:
    for j in range(len(nodes)):
        if nodes[j] == n:
            return correlated[j]
    return False


def _shown(table: String, alias: String) -> String:
    return alias if alias.byte_length() > 0 else table


# A step is pushed down to the one outer table it reads when its table D is small beside that table: the table is filtered (and joined to D) before the
# outer tables are joined, so what the joins read is the few rows that pass instead of every row (Q18: 624 orders of 15,000,000, not a 60,000,000-row join).
comptime PUSH_DEN = 16


def _step_entries(st: SqlStatement, sc: Scope, s: Step) -> List[Int]:
    """The tables of the outer FROM (their entries in the scope) that a step reads; -2 among them when a column names more than one table."""
    var refs = List[Int]()
    collect(st, s.conj, refs)
    if s.join_on >= 0:
        collect(st, s.join_on, refs)
    var under = List[Int]()
    collect(st, s.conj, under)
    for u in under:
        if st.exprs[u].kind == X_SUBIN or st.exprs[u].kind == X_EXISTS:
            ref sub = st.subs[st.exprs[u].items[0]]
            for o in sub.outer:
                refs.append(o)
            if len(sub.inner) == 0:                                             # D's own subquery: its condition names the outer columns (and D's, which find nothing)
                collect(st, sub.where, refs)
    var out = List[Int]()
    for r in refs:
        if st.exprs[r].kind != X_COL:
            continue
        var f = find_entry(sc, st.exprs[r].text2, st.exprs[r].text)
        if f[0] == -1:
            continue
        var seen = False
        for o in out:
            if o == f[0]:
                seen = True
        if not seen:
            out.append(f[0])
    return out^


def _entry_table(st: SqlStatement, e: Int) -> Tuple[String, String, Bool, Int, Int]:
    if e == 0:
        return (st.table, st.table_alias, st.table_is_file, st.table_line, st.table_col)
    if e == 1:
        return (st.right_table, st.right_alias, st.right_is_file, st.right_line, st.right_col)
    ref x = st.extra[e - 2]
    return (x.name, x.alias, x.is_file, x.line, x.col)


def _only_reads(st: SqlStatement, sc: Scope, c: Int, e: Int) -> Bool:
    var under = List[Int]()
    collect(st, c, under)
    var any = False
    for u in under:
        if st.exprs[u].kind == X_COL:
            var f = find_entry(sc, st.exprs[u].text2, st.exprs[u].text)
            if f[0] != e:
                return False
            any = True
    return any


def _read_columns(st: SqlStatement, sc: Scope, e: Int) -> List[Int]:
    """The columns of table `e` of the FROM that any expression of the statement reads (the first column when none: a stage needs one to carry its rows).
    A `*` in the select list reads every column, in the table's order (F-287)."""
    for it in st.items:
        if it.star:
            var every = List[Int]()
            for c in range(len(sc.cols[e])):
                every.append(c)
            return every^
    var skip = List[Bool](length=len(st.exprs), fill=False)
    for sub in st.subs:
        for x in sub.inner:
            skip[x] = True
    var cols = List[Int]()
    for n in range(len(st.exprs)):
        if st.exprs[n].kind != X_COL or skip[n]:
            continue
        var f = find_entry(sc, st.exprs[n].text2, st.exprs[n].text)
        if f[0] == e:
            var seen = False
            for c in cols:
                if c == f[1]:
                    seen = True
            if not seen:
                cols.append(f[1])
    for u in st.join_using:                                                     # JOIN ... USING (k): the key is read by the join, not by an expression
        var key = lower_ascii(u)
        for c in range(len(sc.cols[e])):
            if sc.cols[e][c] == key:
                var seen = False
                for x in cols:
                    if x == c:
                        seen = True
                if not seen:
                    cols.append(c)
    if len(cols) == 0:
        cols.append(0)
    return cols^


def _push_steps[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, mut steps: List[Step], planner: P, opts: PlannerOptions) raises:
    """Steps that read one table of a joined FROM, and whose D is small beside it, run on that table before the joins: the stage is the table's own
    filters and the step (joined to D), over the columns the statement reads; the statement then reads the stage's table in its place."""
    if not (st.has_right or len(st.extra) > 0) or len(steps) == 0 or st.join_kind != JK_INNER or st.is_asof:
        return                                                                  # (a table of an outer or ASOF join is filtered after the join, not before)
    for it in st.items:
        if it.star:
            return
    var keep = List[Bool]()
    for si in range(len(steps)):
        keep.append(True)
        var sc = scope_of(st, catalog)
        var es = _step_entries(st, sc, steps[si])
        if len(es) != 1 or es[0] < 0:
            continue
        var e = es[0]
        var tt = _entry_table(st, e)
        var ti = catalog.find(tt[0])
        var small = steps[si].d                                                 # the table the step reads besides this one: D, or the subquery's table
        if small.byte_length() == 0:
            var under = List[Int]()
            collect(st, steps[si].conj, under)
            for u in under:
                if st.exprs[u].kind == X_SUBIN or st.exprs[u].kind == X_EXISTS:
                    small = st.subs[st.exprs[u].items[0]].table
        var di = catalog.find(small)
        if ti < 0 or di < 0 or catalog.sources[di].rows() * PUSH_DEN >= catalog.sources[ti].rows():
            continue
        var cols = _read_columns(st, sc, e)
        var shown = _shown(tt[0], tt[1])
        var stage = SqlStatement(st.text)
        stage.exprs = st.exprs.copy()
        stage.subs = st.subs.copy()
        stage.table = tt[0]
        stage.table_alias = tt[1]
        stage.table_is_file = tt[2]
        stage.table_line = tt[3]
        stage.table_col = tt[4]
        var exprs = List[Int]()
        var names = List[String]()
        for c in cols:
            exprs.append(column_node(stage, sc.real[e][c], shown, tt[3], tt[4]))
            names.append(sc.real[e][c])
        set_items(stage, exprs, names)
        var plain = List[Int]()
        _split_and_expr(st, st.where, plain)
        var rest = List[Int]()
        var w = steps[si].conj
        for p in plain:
            if _only_reads(st, sc, p, e):
                w = and_node(stage, p, w)
            else:
                rest.append(p)
        st.where = _and_chain(st, rest)
        stage.where = w
        if steps[si].d.byte_length() > 0:
            stage.has_right = True
            stage.right_table = steps[si].d
            stage.join_kind = JK_LEFT if steps[si].left else JK_INNER
            stage.join_on = steps[si].join_on
        var r = run_plain(catalog, stage^, run.text, planner, opts)
        var rows = r.table.rows()
        var nm = register_result(run, catalog, r, "__t")
        run.steps.append("subquery step on " + shown + ": " + nm + " (" + _commas(rows) + " rows), before the tables are joined")
        if e == 0:
            st.table = nm
            st.table_alias = shown
            st.table_is_file = False
        elif e == 1:
            st.right_table = nm
            st.right_alias = shown
            st.right_is_file = False
        else:
            st.extra[e - 2].name = nm
            st.extra[e - 2].alias = shown
            st.extra[e - 2].is_file = False
        keep[si] = False
    var left = List[Step]()
    for si in range(len(steps)):
        if keep[si]:
            left.append(steps[si].copy_of())
    steps = left^



def run_stages[P: Planner](mut run: QueryRun, mut catalog: Catalog, var st: SqlStatement, var steps_in: List[Step], planner: P, opts: PlannerOptions,
                           final_opts: PlannerOptions, explain: Int) raises -> SqlResult:
    """The statement with correlated subqueries, one step at a time over the outer rows: with several tables the outer rows are first made one table; each step is a
    query over the table the step before made (joined with its D when it has one); the last step joins the statement's own query."""
    var steps = List[Step]()                                                    # the steps that need no D run first (they filter the outer rows D is then cut to)
    for i in range(len(steps_in)):
        if steps_in[i].kid < 0:
            steps.append(steps_in[i].copy_of())
    for i in range(len(steps_in)):
        if steps_in[i].kid >= 0:
            steps.append(steps_in[i].copy_of())
    _push_steps(run, catalog, st, steps, planner, opts)
    if len(steps) == 0:
        return run_plain_explained(run, catalog, st^, planner, final_opts, explain)
    var plain = List[Int]()
    _split_and_expr(st, st.where, plain)
    var flattened = st.has_right or len(st.extra) > 0
    if flattened:
        var tm0 = Int(perf_counter_ns())
        var orig = clone_shell(st)
        var sc = scope_of(st, catalog)
        var flat = Flat()
        flatten(st, sc, flat, plain)
        var t0 = flat_source(orig, flat, plain)
        t0.text = st.text
        var r0 = run_plain(catalog, t0^, run.text, planner, opts)
        var rows0 = r0.table.rows()
        var cols0 = r0.table.columns()
        var name0 = register_result(run, catalog, r0, "__t")
        run.steps.append("outer tables read by a subquery: " + name0 + " (" + _commas(rows0) + " rows, " + String(cols0) + (" column" if cols0 == 1 else " columns") + _took(tm0) + ")")
        for si in range(len(st.subs)):                                          # a subquery's outer references name the flat table (its own columns may share a name)
            for e in st.subs[si].outer:
                st.exprs[e].text2 = name0
        st.table = name0
        st.table_alias = String()
        st.table_is_file = False
        st.has_right = False
        st.right_table = String()
        st.right_alias = String()
        st.join_on = -1
        st.join_using = List[String]()
        st.comma_join = False
        st.join_kind = JK_INNER
        st.is_asof = False
        st.asof_dir = 0
        st.asof_has_dir = False
        st.asof_by = List[Int]()
        st.asof_tol = -1
        st.extra = List[TableRef]()
        plain = List[Int]()
    if not flattened and len(plain) > 0:
        # a step with a D to cut wants the outer rows after the statement's own filters: they are written first when few (D's cut is then to those rows' keys)
        # (each step is judged by its own inner table and its own threshold; the count is skipped when the outer table is already small against it,
        # since D is then cut by the table's own keys, and when no step has an inner table big enough to gain)
        var outer_rows = 0
        var ot = catalog.find(st.table)
        if ot >= 0:
            outer_rows = catalog.sources[ot].rows()
        var inner_rows = 0                                                      # the most outer rows a step's own inner table and threshold let a written-first outer have
        var already = False
        for i in range(len(steps)):
            if steps[i].kid >= 0 and len(steps[i].rk_inner) > 0:
                var kt = catalog.find(run.stmts[steps[i].kid].table)
                if kt >= 0:
                    var den = REDUCE_DEN_ALT if steps[i].alt_node >= 0 else REDUCE_DEN
                    var rows_i = catalog.sources[kt].rows()
                    if outer_rows * den < rows_i:
                        already = True
                    inner_rows = max(inner_rows, (rows_i - 1) // den)
        if already:
            inner_rows = 0
        if inner_rows > 0:
            var cs = SqlStatement(st.text)
            cs.exprs = st.exprs.copy()
            cs.subs = st.subs.copy()
            cs.table = st.table
            cs.table_alias = st.table_alias
            cs.table_is_file = st.table_is_file
            cs.table_line = st.table_line
            cs.table_col = st.table_col
            cs.exprs.append(SqlExpr(X_CALL, String("COUNT"), String(), 1, -1, -1, List[Int](), False, st.table_line, st.table_col))
            cs.items.append(SelectItem(len(cs.exprs) - 1, String("c"), True, st.table_line, st.table_col))
            cs.where = _and_chain(cs, plain)
            var tmc = Int(perf_counter_ns())
            var c_opts = opts.copy()
            if c_opts.device == GPU:
                c_opts.device = AUTO
            var rc = run_plain(catalog, cs^, run.text, planner, c_opts)
            var cnt = Int(rc.table.get(0, 0))
            if cnt < inner_rows:
                var ps = clone_shell(st)
                ps.wins = List[WinSpec]()
                var sc0 = scope_of(st, catalog)
                var pcols = _read_columns(st, sc0, 0)
                var pexprs = List[Int]()
                var pnames = List[String]()
                var shown0 = _shown(st.table, st.table_alias)
                for c in pcols:
                    pexprs.append(column_node(ps, sc0.real[0][c], shown0, st.table_line, st.table_col))
                    pnames.append(sc0.real[0][c])
                set_items(ps, pexprs, pnames)
                ps.where = _and_chain(ps, plain)
                var rp = run_plain(catalog, ps^, run.text, planner, opts)
                var np = register_result(run, catalog, rp, "__t")
                run.steps.append("outer rows after the statement's filters: " + np + " (" + _commas(cnt) + " rows" + _took(tmc) + "), written first so that a subquery's table is cut to their keys")
                st.table = np
                st.table_alias = shown0
                st.table_is_file = False
                plain = List[Int]()
    var carried = String() if flattened else _shown(st.table, st.table_alias)
    var merge_last = True
    for it in st.items:
        if it.star:
            merge_last = False
    var stages = len(steps) - (1 if merge_last else 0)
    for i in range(stages):
        run_pending(run, catalog, st, steps[i], String(st.table), planner, opts)
        var tm1 = Int(perf_counter_ns())
        var stage = clone_shell(st)
        stage.wins = List[WinSpec]()
        var shown = _shown(st.table, st.table_alias)
        stage.table_alias = st.table_alias
        if merge_last and not flattened:
            var sc_s = scope_of(st, catalog)
            var pcols = _read_columns(st, sc_s, 0)
            var pexprs = List[Int]()
            var pnames = List[String]()
            for c in pcols:
                pexprs.append(column_node(stage, sc_s.real[0][c], shown, st.table_line, st.table_col))
                pnames.append(sc_s.real[0][c])
            set_items(stage, pexprs, pnames)
        else:
            stage.items.append(SelectItem(-1, shown if (steps[i].d.byte_length() > 0) else String(), False, st.table_line, st.table_col, True))
        var w = steps[i].conj
        if i == 0:
            for p in plain:
                w = and_node(stage, w, p) if w >= 0 else p
        stage.where = w
        if steps[i].d.byte_length() > 0:
            stage.has_right = True
            stage.right_table = steps[i].d
            stage.right_alias = String()
            stage.join_kind = JK_LEFT if steps[i].left else JK_INNER
            stage.join_on = steps[i].join_on
        var r = run_plain(catalog, stage^, run.text, planner, opts)
        var rows = r.table.rows()
        var nm = register_result(run, catalog, r, "__t")
        run.steps.append("subquery step " + String(i + 1) + ": " + nm + " (" + _commas(rows) + " rows" + _took(tm1) + ")")
        st.table = nm
        st.table_alias = carried
    var rest = List[Int]()
    if stages == 0:
        for p in plain:
            rest.append(p)
    if merge_last:
        var last = len(steps) - 1
        run_pending(run, catalog, st, steps[last], String(st.table), planner, opts)
        rest.append(steps[last].conj)
        if steps[last].d.byte_length() > 0:
            st.has_right = True
            st.right_table = steps[last].d
            st.right_alias = String()
            st.join_kind = JK_LEFT if steps[last].left else JK_INNER
            st.join_on = steps[last].join_on
    st.where = _and_chain(st, rest)
    return run_plain_explained(run, catalog, st^, planner, final_opts, explain)


# ── inlining ─────────────────────────────────────────────────────────────────────────────────────────

def _inlinable(k: SqlStatement) -> Bool:
    """A derived table or CTE that is only a filter and a projection of one source, or (F-223) of an inner join of named tables:
    `SELECT cols | expressions FROM t [, u ... | JOIN u ON ...] [WHERE p]`."""
    if k.no_from or k.set_op != SET_NONE or len(k.ctes) > 0 or k.table_kid >= 0:
        return False
    if k.has_right and (k.is_asof or k.join_kind != JK_INNER or len(k.join_using) > 0 or k.right_kid >= 0 or k.right_is_file or len(k.right_cols) > 0 or k.from_subquery):
        return False
    for x in k.extra:
        if x.kid >= 0 or x.is_file or len(x.cols) > 0:
            return False
    if len(k.group_by) > 0 or k.having >= 0 or k.distinct or len(k.order_by) > 0 or k.limit >= 0 or k.offset > 0 or len(k.wins) > 0 or k.qualify >= 0:
        return False
    for i in range(len(k.exprs)):
        if is_subquery_node(k.exprs[i].kind):
            return False
    for it in k.items:
        if it.star:
            if len(k.items) != 1 or it.alias.byte_length() > 0:
                return False
        elif _has_aggregate(k, it.expr):
            return False
    if k.where >= 0 and _has_aggregate(k, k.where):
        return False
    return True


def _out_name(k: SqlStatement, i: Int) -> String:
    """The name the select item `i` of a query shows (the binder's rule: the alias, a column's own name, else the expression as written)."""
    ref it = k.items[i]
    if it.has_alias:
        return it.alias
    if k.exprs[it.expr].kind == X_COL:
        return k.exprs[it.expr].text
    return k.render(it.expr)


def try_inline[P: Planner](mut run: QueryRun, mut catalog: Catalog, mut st: SqlStatement, planner: P, opts: PlannerOptions) raises -> Bool:
    """A statement over one derived table (or a CTE read once) that is just a filter and a projection of a source reads that source: the filter joins the statement's
    WHERE and the statement's references to the derived table's columns become the expressions behind them. Nothing is materialized, and a Parquet scan under it is
    filtered as it streams. Returns whether it did (the statement is untouched when it did not)."""
    if st.set_op != SET_NONE or st.has_right or len(st.extra) > 0 or len(st.subs) > 0 or len(st.table_cols) > 0:
        return False
    for i in range(len(st.exprs)):
        if is_subquery_node(st.exprs[i].kind):                  # (a subquery may read the derived table's columns through its own pool)
            return False
    var kid = -1
    var ci = -1
    var shown = st.table_alias
    if st.table_kid >= 0:
        kid = st.table_kid
    elif not st.table_is_file:
        ci = run.find_cte(st.table)
        if ci < 0:
            return False
        if run.ctes[ci].uses != 1 or run.ctes[ci].hint == CTE_MATERIALIZED or len(run.ctes[ci].columns) > 0:
            return False
        kid = run.ctes[ci].kid
        if shown.byte_length() == 0:
            shown = run.ctes[ci].name
    if kid < 0:
        return False
    var inner_taken = run.take(kid)                     # a derived table of the derived table folds into it first
    var hide_to = run.ctes[ci].group_end if ci >= 0 else 0
    for h in range(ci if ci >= 0 else 0, hide_to):      # (a CTE's own body does not see its name, nor the names after it)
        run.ctes[h].hidden += 1
    try:
        _ = try_inline(run, catalog, inner_taken, planner, opts)
    except e:
        for h in range(ci if ci >= 0 else 0, hide_to):
            run.ctes[h].hidden -= 1
        run.stmts[kid] = inner_taken^
        raise e^
    for h in range(ci if ci >= 0 else 0, hide_to):
        run.ctes[h].hidden -= 1
    run.stmts[kid] = inner_taken^
    ref k = run.stmts[kid]
    if not _inlinable(k) or k.table_is_file:
        return False
    if k.table_kid >= 0 or run.find_cte(k.table) >= 0 or catalog.view_index(k.table) >= 0:
        return False
    var star_kid = len(k.items) == 1 and k.items[0].star
    if k.has_right:                                             # F-223: an inner join's other tables are named tables too (a CTE or a view is read on its own)
        if star_kid or run.find_cte(k.right_table) >= 0 or catalog.view_index(k.right_table) >= 0:
            return False
        for x in k.extra:
            if run.find_cte(x.name) >= 0 or catalog.view_index(x.name) >= 0:
                return False
    var key = lower_ascii(shown)
    for it in st.items:
        if it.star and not star_kid and it.alias.byte_length() > 0 and lower_ascii(it.alias) != key:
            return False
    # which column references mean the derived table's columns (and which expression each is)
    var names = List[String]()
    var real = List[String]()
    var exprs = List[Int]()
    if not star_kid:
        for i in range(len(k.items)):
            real.append(_out_name(k, i))
            names.append(lower_ascii(real[i]))
            exprs.append(k.items[i].expr)
    var own_aliases = List[String]()
    for it in st.items:
        if it.has_alias:
            own_aliases.append(lower_ascii(it.alias))
    # F-223 (review): kept in place when a name would mean something else once inlined: two of the derived table's columns share a name (the first is
    # the one read), an alias of the statement's is also a name of the derived table's (ORDER BY reads the alias first, the rewrite would read the column),
    # or a column of a table under it (GROUP BY and WHERE would read that column, or find the name ambiguous)
    for j in range(len(names)):
        for i in range(j):
            if names[i] == names[j]:
                return False
        if names[j] in own_aliases:
            return False
    var under_tables = List[String]()
    under_tables.append(k.table)
    if k.has_right:
        under_tables.append(k.right_table)
        for x in k.extra:
            under_tables.append(x.name)
    for tn in under_tables:
        var si = catalog.find(tn)
        if si < 0:
            return False
        ref tt = catalog.sources[si].table
        for c in range(tt.columns()):
            if lower_ascii(tt.name(c)) in own_aliases:
                return False
    var before = len(st.exprs)
    var pick = List[Int](length=before, fill=-1)
    for n in range(before):
        if st.exprs[n].kind != X_COL:
            continue
        var q = lower_ascii(st.exprs[n].text2)
        var nm = lower_ascii(st.exprs[n].text)
        if q.byte_length() > 0 and q != key:
            return False
        if star_kid:
            continue
        var at = -1
        for j in range(len(names)):
            if names[j] == nm:
                at = j
        if at < 0:
            if q.byte_length() == 0 and nm in own_aliases:
                continue
            return False
        pick[n] = at
    # an item without an alias that reads the derived table's columns is named after what it reads (an aggregate's name is the engine's own and cannot be kept)
    for i in range(len(st.items)):
        if st.items[i].star or st.items[i].has_alias or st.exprs[st.items[i].expr].kind == X_COL:
            continue
        var under = List[Int]()
        collect(st, st.items[i].expr, under)
        var touched = False
        for u in under:
            if u < before and st.exprs[u].kind == X_COL and (pick[u] >= 0 or (star_kid and st.exprs[u].text2.byte_length() > 0)):
                touched = True
        if touched and _has_aggregate(st, st.items[i].expr):
            return False
    # nothing can fail from here on
    for i in range(len(st.items)):
        if st.items[i].star and star_kid:
            st.items[i].alias = k.table_alias                   # `x.*` is the source's `*`
        elif st.items[i].star or st.items[i].has_alias:
            pass
        elif st.exprs[st.items[i].expr].kind == X_COL:
            if not star_kid and pick[st.items[i].expr] >= 0:
                st.items[i].alias = real[pick[st.items[i].expr]]    # the column keeps the name the derived table gave it
                st.items[i].has_alias = True
        elif not _has_aggregate(st, st.items[i].expr):
            var shown = st.render(st.items[i].expr)
            st.items[i].alias = shown^         # an expression keeps the name it had over the derived table
            st.items[i].has_alias = True
    var kcopy = k.where
    for n in range(before):
        if st.exprs[n].kind != X_COL:
            continue
        if star_kid:
            st.exprs[n].text2 = k.table_alias
        elif pick[n] >= 0:
            var root = copy_expr(k, exprs[pick[n]], st)
            st.exprs[n] = st.exprs[root].copy()
    if not star_kid:                                             # `*` over a projection is the projection's columns
        var items = List[SelectItem]()
        for i in range(len(st.items)):
            if st.items[i].star:
                for j in range(len(real)):
                    items.append(SelectItem(copy_expr(k, exprs[j], st), real[j], True, st.items[i].line, st.items[i].col))
            else:
                items.append(st.items[i].copy())
        st.items = items^
    var kw = -1
    if kcopy >= 0:
        kw = copy_expr(k, kcopy, st)
    if k.join_on >= 0:                                           # an inner join's ON is a conjunct of the WHERE
        kw = and_node(st, copy_expr(k, k.join_on, st), kw)
    st.where = and_node(st, kw, st.where)
    var table = k.table
    var talias = k.table_alias
    st.table = table
    st.table_alias = talias
    st.table_is_file = False
    st.table_kid = -1
    if k.has_right:                                              # F-223: the derived table's tables become the statement's, joined as before (inner joins, their conditions in the WHERE)
        var rt = k.right_table
        var ra = k.right_alias
        st.has_right = True
        st.right_table = rt
        st.right_alias = ra
        st.right_is_file = False
        st.right_line = k.right_line
        st.right_col = k.right_col
        st.right_kid = -1
        st.comma_join = True
        st.join_kind = JK_INNER
        st.join_on = -1
        st.extra = k.extra.copy()
    if ci >= 0:
        run.steps.append("CTE " + run.ctes[ci].name + ": inlined into the query that reads it (its filter and columns merged, nothing materialized)")
    else:
        run.steps.append("derived table " + (shown if shown.byte_length() > 0 else String("")) + ": inlined into the query that reads it (its filter and columns merged, nothing materialized)")
    return True


def _copy_to[P: Planner](mut catalog: Catalog, cp: CopyTo, planner: P, options: PlannerOptions) raises -> SqlResult:
    """F-160: `COPY (query) TO 'file.parquet' [(FORMAT PARQUET, COMPRESSION zstd|snappy|uncompressed, ROW_GROUP_SIZE n)]`: `sql_to_parquet` for the query. The result
    is one row, `Count`: the rows written, as DuckDB's COPY says."""
    var dir = dirname(cp.path)
    if dir.byte_length() > 0 and not isdir(dir):                  # (Mojo's open would create the folders: COPY, like DuckDB's, does not)
        raise Error("couldn't write `" + cp.path + "`: the directory `" + dir + "` does not exist")
    var codec = ZSTD
    if cp.compression == "snappy":
        codec = SNAPPY
    elif cp.compression == "uncompressed":
        codec = UNCOMPRESSED
    var r = sql_to_parquet_with(catalog, cp.query, cp.path, planner, options, "", codec, cp.row_group_rows if cp.row_group_rows > 0 else DEFAULT_ROW_GROUP)
    r.notes.append("COPY: " + _commas(r.rows_written) + " rows written to " + cp.path)
    var out = Table.empty()
    var c = out.add_column("Count", INT)
    out.append(c, Int64(r.rows_written))
    r.table = out^
    r.rows_written = -1
    return r^


def _gpu_steps_note(mut r: SqlResult, earlier: Int):
    """F-216: the device note says how many earlier steps (a CTE, a subquery, a derived table, a UNION's legs) ran on the GPU, so a statement whose last stage
    ran on the CPU does not hide the GPU work and its uploads. A view's own steps are its own query's: they are not counted here."""
    if earlier <= 0:
        return
    var said = String(earlier) + (" earlier step ran" if earlier == 1 else " earlier steps ran") + " on the GPU"
    for i in range(len(r.notes)):
        if r.notes[i].startswith("device: "):
            r.notes[i] += "; " + said
            return
    r.notes.append("device: CPU (the statement's last stage); " + said)        # (a UNION's result has no device note of its own)


def sql_with[P: Planner](mut catalog: Catalog, text: String, planner: P, options: PlannerOptions = PlannerOptions()) raises -> SqlResult:
    """`sql` with the physical planner of your choice (anything that implements `Planner`)."""
    var cp = split_copy(text)
    if cp:
        return _copy_to(catalog, cp.value(), planner, options)
    var q = parse_query(text)
    var plain = len(q.stmts) == 1
    if plain:
        ref st = q.stmts[0]
        plain = len(st.ctes) == 0 and st.qualify < 0 and st.set_op == SET_NONE and not catalog.reads_a_view(st) and not st.no_from
    if plain:
        return run_plain(catalog, q.stmts.pop(), text, planner, options)
    var work = catalog.copy()
    var root = len(q.stmts) - 1
    var run = QueryRun(q, text)
    var t0 = perf_counter_ns()
    var r = exec_statement(run, work, root, planner, options)
    _gpu_steps_note(r, run.gpu_runs - (1 if r.device == GPU else 0))
    for step in run.steps:
        r.notes.append("step: " + step)
    r.ms = Float64(perf_counter_ns() - t0) / 1e6
    return r^


def sql(mut catalog: Catalog, text: String, options: PlannerOptions = PlannerOptions()) raises -> SqlResult:
    """Runs one SELECT (or EXPLAIN SELECT, WITH, UNION ...) over the catalog's sources with the rule-based planner. The result owns its table."""
    return sql_with(catalog, text, RulePlanner(), options)


def sql_params(mut catalog: Catalog, text: String, params: List[List[Float32]], options: PlannerOptions = PlannerOptions()) raises -> SqlResult:
    """F-225: `sql` with values for the query's parameters `?`, in the order they are written: a float32 query vector each, as in
    `SELECT id, dot(v, ?) AS s FROM t WHERE ... ORDER BY s DESC LIMIT 10` (docs/omxcore-mojo-api.md, Vectors)."""
    var o = options.copy()
    o.params = params.copy()
    return sql_with(catalog, text, RulePlanner(), o)


def preview(mut catalog: Catalog, name: String, rows: Int = 100, options: PlannerOptions = PlannerOptions()) raises -> SqlResult:
    """F-160: the first `rows` rows of view `name` (the sheet's preview of one step). The LIMIT goes into the view's own query, so the engine stops
    there (a scan stops reading, a sort keeps a top-N) instead of building the whole view first; the views it reads come from the cache when unchanged.
    The preview itself is not kept. A view that has a LIMIT or OFFSET of its own is wrapped (`SELECT * FROM (...) LIMIT n`), so the answer is the same."""
    var vi = catalog.view_index(name)
    if vi < 0:
        raise Error("`" + name + "` is not a view of this catalog: add it with Catalog.view(name, sql)")
    if rows < 0:
        raise Error("preview takes 0 or more rows, found " + String(rows))
    var text = catalog.view_text(vi)
    var q = parse_query(text)
    var body = String(text.strip())
    while body.endswith(";"):
        var shorter = String(body[byte=:body.byte_length() - 1].rstrip())
        body = shorter^
    var limited = False
    if len(q.stmts) > 0:
        ref root = q.stmts[len(q.stmts) - 1]
        limited = root.limit >= 0 or root.offset > 0 or root.explain != EXPLAIN_NONE
    var pushed = body + "\nLIMIT " + String(rows) if not limited else "SELECT * FROM (" + body + "\n) AS preview LIMIT " + String(rows)
    var vcat = catalog.without_view(vi)
    var r = sql_with(vcat, pushed, RulePlanner(), options)
    r.notes.append("preview " + name + ": LIMIT " + String(rows) + " pushed into the view's query")
    return r^


def sql_to_parquet_with[P: Planner](mut catalog: Catalog, text: String, path: String, planner: P, options: PlannerOptions = PlannerOptions(),
                                    metadata: String = "", compression: Int = ZSTD, row_group_rows: Int = DEFAULT_ROW_GROUP) raises -> SqlResult:
    """F-167: `sql_to_parquet` with the planner of your choice."""
    if row_group_rows < 8 or row_group_rows % 8 != 0:
        raise Error("row_group_rows must be a positive multiple of 8, got " + String(row_group_rows))
    var counter = unsafe_alloc[Int64](1)
    counter[0] = -1
    var opts = options.copy()
    opts.sink = ResultSink(path, metadata, compression, row_group_rows, Int(counter))
    var r = SqlResult()
    try:
        r = sql_with(catalog, text, planner, opts)
        if counter[0] < 0:                                   # not streamed (the rows fitted the sort budget, or the query is not a sorting row query)
            write_parquet(path, r.table, metadata, compression, row_group_rows, options.job)
            counter[0] = Int64(r.table.rows())
    except e:
        counter.unsafe_free()
        raise e^
    r.rows_written = Int(counter[0])
    counter.unsafe_free()
    return r^


def sql_to_parquet(mut catalog: Catalog, text: String, path: String, options: PlannerOptions = PlannerOptions(), metadata: String = "",
                   compression: Int = ZSTD, row_group_rows: Int = DEFAULT_ROW_GROUP) raises -> SqlResult:
    """Runs one SELECT and writes its rows to a Parquet file, atomically (a temporary file renamed into place; an error or a cancel leaves
    `path` as it was). `ORDER BY` over rows bigger than the sort budget (`PlannerOptions.sort_budget`) is sorted in runs on disk and the merged
    rows go straight into row groups of `row_group_rows`: a file bigger than memory sorted into a new file. The result's `table` is then
    the empty table of the result's columns; `rows_written` says how many rows the file has."""
    return sql_to_parquet_with(catalog, text, path, RulePlanner(), options, metadata, compression, row_group_rows)
