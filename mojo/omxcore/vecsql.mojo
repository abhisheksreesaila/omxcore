"""Vectors in SQL (F-225 / F-245): nearest-k (`VEC_ROWS`, `VEC_GROUP_MAX`, `VEC_GROUP_MEAN`), scalar element extraction and list
reductions (`v[i]`, `array_extract(v, i)`, `length(v)`, `list_avg` / `list_min` / `list_max` / `list_sum`), and element-wise vector
aggregates (`avg(v)`, `min(v)`, `max(v)`, `sum(v)`, `unit_mean(v)`, `group_vector(v, episode)`).

Nearest-k shapes (`ORDER BY ... DESC LIMIT k`, k <= 512):
    SELECT id, dot(v, ?) AS s FROM t WHERE robot = 'aloha' ORDER BY s DESC LIMIT 10                     -- rows (VEC_ROWS)
    SELECT episode, max(dot(v, ?)) AS s FROM t WHERE ... GROUP BY episode ORDER BY s DESC LIMIT 5       -- best row a group (VEC_GROUP_MAX)
    SELECT episode, dot(mean_by(v, episode), ?) AS s FROM t WHERE ... ORDER BY s DESC LIMIT 5           -- normalised mean a group (VEC_GROUP_MEAN)
    SELECT episode, dot(unit_mean(v), ?) AS s FROM t WHERE ... GROUP BY episode ORDER BY s DESC LIMIT 5 -- normalised mean a group (VEC_GROUP_MEAN)
"""
from .addr import ptr_at
from std.collections import Dict
from std.math import ceildiv, sqrt
from std.time import perf_counter_ns
from std.bit import pop_count
from std.memory import ArcPointer
from max.gpu.host import DeviceContext
from .table import Table, SharedTable, Column, INT, TEXT, FLOAT, VECTOR, F32_COLUMN, take_rows
from .sql import (SqlStatement, SqlExpr, SelectItem, OrderItem, sql_error, lower_ascii, X_COL, X_CALL, X_PARAM, X_INT, X_NEG, X_NULL,
                  X_CAST, X_SUBIN, X_IN_Q, X_EXISTS, X_EXISTS_Q, X_SCALAR_Q, EXPLAIN_NONE, SET_NONE, parse_query)
from .bind import Catalog, SqlSource, SRC_TABLE, SRC_FRAME, SRC_SCAN, bind_statement, parse_number, DOT_REFUSAL
from .planner import Planner, PlannerOptions, RulePlanner, commas
from .query import CPU, GPU, AUTO
from .gpu_age import old_gpu_note
from .gpu import HAS_GPU, NO_GPU_MESSAGE, gpu_available, DeviceTable, no_gpu_message
from .vector import (Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, search_host, search_host_group_mean, search_device,
                     search_device_grouped, search_device_group_mean, search_device_group_mean_host_groups, upload_vectors, check_query)
from .vgroups import GroupLayout
from .holistic import float_key
from .sqleval import float_bits
from .kernels._fpenv import core_count, par_n
from .sqlexec import SqlResult, run_sql
from .rows import FILTER_ON_GPU, gpu_filter_table

comptime SCORE_COL = "__vec_score"
comptime RANK_COL = "__vec_rank"


def calls_dot(st: SqlStatement) -> Bool:
    """Does the statement call dot() (the nearest-k runner takes it)?"""
    for i in range(len(st.exprs)):
        if st.exprs[i].kind == X_CALL and st.exprs[i].text == "DOT":
            return True
    return False


def _commas(n: Int) -> String:
    return commas(n)


struct _Shape(Movable):
    """What the statement asks: the dot node, its column and parameter, the unit, k."""
    var dot: Int                     # the dot() node the ORDER BY ranks by
    var score: Int                   # the node that becomes the score: the dot (rows / group mean) or the max() around it
    var vcol: Int                    # the VECTOR column (in the source table)
    var param: Int                   # the parameter's number
    var unit: Int
    var gcol: Int                    # VEC_GROUP_MAX / VEC_GROUP_MEAN: the grouping column (source table), -1 otherwise
    var k: Int                       # LIMIT + OFFSET
    var offset: Int

    def __init__(out self):
        self.dot = -1
        self.score = -1
        self.vcol = -1
        self.param = -1
        self.unit = VEC_ROWS
        self.gcol = -1
        self.k = 0
        self.offset = 0


def _err(st: SqlStatement, e: Int, msg: String) -> Error:
    if e >= 0 and e < len(st.exprs):
        return sql_error(st.exprs[e].line, st.exprs[e].col, msg)
    return sql_error(st.table_line, st.table_col, msg)


def _kids(x: SqlExpr) -> List[Int]:
    """The child expressions of a node (sql.mojo's X_* layouts)."""
    var out = List[Int]()
    if x.kind == X_CALL:                                            # a: 1 for (*), a: 2 for e[i], c: a window: not expressions
        for i in x.items:
            out.append(i)
        return out^
    if x.kind == X_PARAM or x.kind == X_COL:
        return out^
    if x.kind == X_CAST or x.kind == X_SUBIN or x.kind == X_IN_Q or x.kind == X_EXISTS or x.kind == X_EXISTS_Q or x.kind == X_SCALAR_Q:
        if x.a >= 0:                                                # (b, c: a type's numbers; items: subqueries)
            out.append(x.a)
        return out^
    if x.a >= 0:
        out.append(x.a)
    if x.b >= 0:
        out.append(x.b)
    if x.c >= 0:
        out.append(x.c)
    for i in x.items:
        out.append(i)
    return out^


def _is_agg(name: String) -> Bool:
    return name == "SUM" or name == "COUNT" or name == "MIN" or name == "MAX" or name == "AVG" or name == "MEAN" or name == "MEDIAN" or \
           name == "QUANTILE_DISC" or name == "STDDEV" or name == "STDDEV_SAMP" or name == "STDDEV_POP" or name == "VARIANCE" or name == "VAR_SAMP" or name == "VAR_POP" or \
           name == "MEAN_BY" or name == "UNIT_MEAN" or name == "GROUP_VECTOR"


def _walk(st: SqlStatement, e: Int, mut out: List[Int]):
    """Every node under (and including) e."""
    if e < 0:
        return
    out.append(e)
    for k in _kids(st.exprs[e]):
        _walk(st, k, out)


def _resolve_col_single(st: SqlStatement, t: SharedTable, ce: Int) raises -> Int:
    var cname = st.exprs[ce].text
    var qual = st.exprs[ce].text2
    if qual.byte_length() > 0:
        var shown = st.table_alias if st.table_alias.byte_length() > 0 else st.table
        if lower_ascii(qual) != lower_ascii(shown):
            raise _err(st, ce, "no table `" + qual + "` in FROM (the query reads `" + shown + "`)")
    var c = -1
    for i in range(t.columns()):
        if lower_ascii(t.name(i)) == lower_ascii(cname):
            c = i
    if c < 0:
        raise _err(st, ce, "column `" + cname + "` not found in table `" + st.table + "`")
    t.refuse_unreadable(c)
    return c


def _same_dot_arg(st: SqlStatement, a: Int, b: Int, params: List[List[Float32]]) -> Bool:
    ref xa = st.exprs[a]
    ref xb = st.exprs[b]
    if xa.kind != xb.kind or lower_ascii(xa.text) != lower_ascii(xb.text) or lower_ascii(xa.text2) != lower_ascii(xb.text2):
        return False
    if xa.kind == X_PARAM:
        return xa.a == xb.a or (xa.a < len(params) and xb.a < len(params) and params[xa.a] == params[xb.a])
    if len(xa.items) != len(xb.items):
        return False
    for k in range(len(xa.items)):
        if not _same_dot_arg(st, xa.items[k], xb.items[k], params):
            return False
    return True


def _shape(st: SqlStatement, t: SharedTable, params: List[List[Float32]]) raises -> _Shape:
    var sh = _Shape()
    if len(st.order_by) != 1:
        raise _err(st, -1, DOT_REFUSAL + "; this query has " + String(len(st.order_by)) + " ORDER BY keys")
    var oe = st.order_by[0].expr
    ref ox = st.exprs[oe]
    var target = oe
    if ox.kind == X_INT:                                             # ORDER BY 2
        var n = Int(ox.text)
        if n < 1 or n > len(st.items) or st.items[n - 1].star:
            raise _err(st, oe, "ORDER BY " + ox.text + ": the select list has no such item")
        target = st.items[n - 1].expr
    elif ox.kind == X_COL and ox.text2.byte_length() == 0:          # ORDER BY an alias
        var named = 0
        for it in st.items:
            if it.has_alias and lower_ascii(it.alias) == lower_ascii(ox.text):
                target = it.expr
                named += 1
        if named > 1:
            raise _err(st, oe, "ORDER BY " + ox.text + " is ambiguous: " + String(named) + " items of the select list are called `" + ox.text + "`")
    ref tx = st.exprs[target]
    var grouped = len(st.group_by) > 0
    if tx.kind == X_CALL and tx.text == "MAX" and len(tx.items) == 1 and st.exprs[tx.items[0]].kind == X_CALL and st.exprs[tx.items[0]].text == "DOT":
        if not grouped:
            raise _err(st, oe, "max(dot(v, ?)) needs GROUP BY one column")
        sh.score = target
        sh.dot = tx.items[0]
        sh.unit = VEC_GROUP_MAX
    elif tx.kind == X_CALL and tx.text == "DOT":
        sh.dot = target
        sh.score = target
    else:
        if grouped:
            raise _err(st, oe, "nearest-k per group ranks by max(dot(v, ?)), dot(mean_by(v, g), ?), or dot(unit_mean(v), ?) DESC with GROUP BY one column")
        raise _err(st, oe, DOT_REFUSAL)
    if not st.order_by[0].desc:
        raise _err(st, oe, "nearest-k ranks the highest dot product first: ORDER BY dot(v, ?) DESC (ascending is not supported)")
    if st.limit < 1:
        raise _err(st, oe, "nearest-k needs LIMIT k (1 .. " + String(VEC_MAX_K) + ")")
    sh.offset = st.offset
    sh.k = st.limit + st.offset
    if sh.k > VEC_MAX_K:
        raise _err(st, oe, "nearest-k takes at most " + String(VEC_MAX_K) + " rows (LIMIT + OFFSET), found " + String(sh.k))
    # dot(v_or_mean, ?) or dot(?, v_or_mean)
    ref dx = st.exprs[sh.dot]
    if len(dx.items) != 2:
        raise _err(st, sh.dot, "dot() takes two arguments, a VECTOR expression and a parameter `?`, found " + String(len(dx.items)))
    var ve = -1
    var pe = -1
    for a in dx.items:
        if st.exprs[a].kind == X_PARAM:
            pe = a
        else:
            ve = a
    if ve < 0 or pe < 0:
        raise _err(st, sh.dot, "dot() takes a VECTOR column (or mean_by(v, g) / unit_mean(v)) and a parameter `?` (or scalar VECTOR subquery)")
    var ce = -1
    var mean_ge = -1
    ref vx = st.exprs[ve]
    if vx.kind == X_COL:
        if grouped and sh.unit != VEC_GROUP_MAX:
            raise _err(st, ve, "nearest-k per group ranks by max(dot(v, ?)), dot(mean_by(v, g), ?), or dot(unit_mean(v), ?) DESC")
        ce = ve
    elif vx.kind == X_CALL and vx.text == "MEAN_BY":
        if sh.unit == VEC_GROUP_MAX:
            raise _err(st, ve, "write dot(mean_by(v, g), ?) directly (without max()) for group-mean nearest-k")
        if len(vx.items) != 2 or st.exprs[vx.items[0]].kind != X_COL or st.exprs[vx.items[1]].kind != X_COL:
            raise _err(st, ve, "mean_by(v, group_col) takes a VECTOR column and a grouping column")
        ce = vx.items[0]
        mean_ge = vx.items[1]
        sh.unit = VEC_GROUP_MEAN
    elif vx.kind == X_CALL and vx.text == "UNIT_MEAN":
        if sh.unit == VEC_GROUP_MAX:
            raise _err(st, ve, "write dot(unit_mean(v), ?) directly (without max()) for group-mean nearest-k")
        if not grouped:
            raise _err(st, ve, "dot(unit_mean(v), ?) requires GROUP BY one column (or write dot(mean_by(v, group_col), ?))")
        if len(vx.items) != 1 or st.exprs[vx.items[0]].kind != X_COL:
            raise _err(st, ve, "unit_mean(v) takes one VECTOR column")
        ce = vx.items[0]
        sh.unit = VEC_GROUP_MEAN
    else:
        raise _err(st, sh.dot, "dot() takes a VECTOR column, mean_by(v, g), or unit_mean(v), and a parameter `?`")
    var c = _resolve_col_single(st, t, ce)
    if t.kind(c) != VECTOR:
        raise _err(st, ce, "dot(): column `" + t.name(c) + "` is " + String(t.kind(c)) + ", not a VECTOR")
    sh.vcol = c
    if mean_ge >= 0:
        var mg = _resolve_col_single(st, t, mean_ge)
        if t.kind(mg) == VECTOR:
            raise _err(st, mean_ge, "mean_by(): grouping column `" + t.name(mg) + "` cannot be a VECTOR")
        sh.gcol = mg
    sh.param = st.exprs[pe].a
    if sh.param >= len(params):
        raise _err(st, pe, "dot(" + t.name(c) + ", ?): parameter " + String(sh.param + 1) + " has no value (" + String(len(params)) +
                   " given: pass the query vector with sql_params)")
    if len(params[sh.param]) != t.dim(c):
        raise _err(st, pe, "dot(" + t.name(c) + ", ?): the query vector has " + String(len(params[sh.param])) + " values, column `" + t.name(c) +
                   "` is a VECTOR of " + String(t.dim(c)))
    try:
        check_query(params[sh.param])
    except e:
        raise _err(st, pe, "dot(" + t.name(c) + ", ?): " + String(e))
    # every other dot() must be the same call (one search a query)
    for i in range(len(st.exprs)):
        if st.exprs[i].kind == X_CALL and st.exprs[i].text == "DOT" and i != sh.dot:
            var same = len(st.exprs[i].items) == 2 and (
                (_same_dot_arg(st, st.exprs[i].items[0], dx.items[0], params) and _same_dot_arg(st, st.exprs[i].items[1], dx.items[1], params)) or
                (_same_dot_arg(st, st.exprs[i].items[0], dx.items[1], params) and _same_dot_arg(st, st.exprs[i].items[1], dx.items[0], params))
            )
            if not same:
                raise _err(st, i, "nearest-k runs one search: every dot() of the query must be the ORDER BY's (" + st.render(sh.dot) + ")")
    if grouped:
        if len(st.group_by) != 1 or st.exprs[st.group_by[0]].kind != X_COL:
            raise _err(st, st.group_by[0], "nearest-k per group takes GROUP BY one column")
        var gb_col = _resolve_col_single(st, t, st.group_by[0])
        if t.kind(gb_col) == VECTOR:
            raise _err(st, st.group_by[0], "GROUP BY a VECTOR column is not supported")
        if sh.gcol >= 0 and sh.gcol != gb_col:
            raise _err(st, st.group_by[0], "mean_by(" + t.name(sh.vcol) + ", " + t.name(sh.gcol) + ") groups by `" + t.name(sh.gcol) +
                       "`, but GROUP BY names `" + t.name(gb_col) + "`")
        sh.gcol = gb_col
    if st.having >= 0:
        raise _err(st, st.having, "nearest-k per group does not take HAVING yet")
    return sh^


def _keep_from_where[P: Planner](catalog: Catalog, st: SqlStatement, t: SharedTable, vcol: Int, text: String, planner: P, opts: PlannerOptions,
                                 mut notes: List[String], device: Int = CPU) raises -> Tuple[List[UInt8], Int]:
    """The row bitmap of the rows a search may answer: WHERE (the engine's filter, F-205 flags) and a non-NULL vector (when vcol >= 0). Empty: every row.
    `device` GPU: on the card when the table's DeviceTable is attached and the condition is one its programs run (F-273), else the CPU."""
    var n = t.rows()
    var keep = List[UInt8]()
    var valid = t._table[].cols[vcol].validity.copy() if vcol >= 0 else List[UInt8]()
    if st.where >= 0:
        var fs = SqlStatement(st.text)
        fs.exprs = st.exprs.copy()
        fs.table = st.table
        fs.table_alias = st.table_alias
        fs.table_line = st.table_line
        fs.table_col = st.table_col
        fs.where = st.where
        fs.exprs.append(SqlExpr(X_INT, "1", String(), -1, -1, -1, List[Int](), False, st.table_line, st.table_col))
        fs.items.append(SelectItem(len(fs.exprs) - 1, "__k", True, st.table_line, st.table_col))
        var mut_cat = catalog.copy()
        _ = lower_vector_scalars(mut_cat, fs, text)
        var q = bind_statement(mut_cat, fs^, text)
        q.keep_flags = True
        var o2 = opts.copy()
        o2.device = GPU if device == GPU and gpu_filter_table(t, opts) else CPU
        var t0 = perf_counter_ns()
        keep = _zero_words(n)
        o2.keep_at = Int(keep.unsafe_ptr())
        o2.keep_bits = True
        var r = run_sql(mut_cat, q, planner, o2)
        var on_gpu = False
        for nt in r.notes:
            on_gpu = on_gpu or nt == FILTER_ON_GPU
        for nt in r.notes:
            if not (nt.startswith("device: ") or nt == FILTER_ON_GPU):
                notes.append("filter: " + nt)
        var kept = _and_count(keep, n, valid)
        notes.append("filter: " + (String(FILTER_ON_GPU) if on_gpu else String("ran on the CPU")) + ", " + String(Float64(perf_counter_ns() - t0) / 1e6) + " ms")
        return (keep^, kept)
    if len(valid) > 0:
        var kept = _count_bits(valid, n)
        return (valid^, kept)
    return (keep^, n)


def where_mask(catalog: Catalog, table: String, where: String, opts: PlannerOptions = PlannerOptions()) raises -> List[UInt8]:
    """F-237: the rows of catalog table `table` where the SQL boolean `where` holds, as a row bitmap (Arrow layout: bit i of byte
    i // 8; a NULL condition is false), by the engine's own filter on the CPU (no row copied)."""
    var text = "SELECT 1 AS __k FROM \"" + table.replace("\"", "\"\"") + "\" WHERE " + where
    var q = parse_query(text)
    if len(q.stmts) != 1:
        raise sql_error(1, 1, "a where condition is one boolean over the table's columns (no subquery, UNION or second statement)")
    var st = q.stmts.pop()
    if (st.where < 0 or len(st.group_by) > 0 or st.having >= 0 or len(st.order_by) > 0 or st.limit >= 0 or st.offset > 0 or st.has_right
            or len(st.extra) > 0 or len(st.subs) > 0 or len(st.ctes) > 0 or st.set_op != SET_NONE or st.qualify >= 0 or st.distinct
            or st.explain != EXPLAIN_NONE or lower_ascii(st.table) != lower_ascii(table) or st.table_kid >= 0 or len(st.wins) > 0 or len(st.items) != 1):
        raise sql_error(1, 1, "a where condition is one boolean over the table's columns, with nothing after it (no GROUP BY, ORDER BY, LIMIT, join or window)")
    var src = catalog.find(table)
    if src < 0:
        raise Error("where_mask: no table `" + table + "` in the catalog")
    var n = catalog.sources[src].table.rows()
    if n == 0:
        return List[UInt8]()
    var mut_cat = catalog.copy()
    _ = lower_vector_scalars(mut_cat, st, text)
    var b = bind_statement(mut_cat, st^, text)
    b.keep_flags = True
    var keep = _zero_words(n)
    var o2 = opts.copy()
    o2.device = CPU
    o2.keep_at = Int(keep.unsafe_ptr())
    o2.keep_bits = True
    _ = run_sql(mut_cat, b, RulePlanner(), o2)
    return keep^


def _count_bits(bits: List[UInt8], n: Int) -> Int:
    var full = n // 8
    var c = 0
    for b in range(full):
        c += Int(pop_count(bits[b]))
    if n & 7 != 0:
        c += Int(pop_count(bits[full] & ((UInt8(1) << UInt8(n & 7)) - 1)))
    return c


def _zero_words(n: Int) -> List[UInt8]:
    """A row bitmap of n bits, all 0, in whole 4-byte words (`PlannerOptions.keep_bits` writes words)."""
    return List[UInt8](length=max(ceildiv(n, 32), 1) * 4, fill=0)


def _and_count(mut keep: List[UInt8], n: Int, valid: List[UInt8]) -> Int:
    """ANDs the validity (empty: every row has a value) into the bitmap `keep` and counts what is left, a thread per slice of bytes."""
    var nb = (n + 7) // 8
    var tasks = max(1, min(core_count(), nb // 65536))
    var cnt = List[Int](length=tasks, fill=0)
    var k_a = Int(keep.unsafe_ptr())
    var v_a = Int(valid.unsafe_ptr()) if len(valid) > 0 else 0
    var c_a = Int(cnt.unsafe_ptr())

    def work(t: Int) {imm}:
        var kp = ptr_at[Pointer[UInt8, MutAnyOrigin]](k_a)
        var vp = ptr_at[Pointer[UInt8, MutAnyOrigin]](v_a)
        var c = 0
        for b in range(nb * t // tasks, nb * (t + 1) // tasks):
            if v_a != 0:
                kp[b] &= vp[b]
            c += Int(pop_count(kp[b]))
        ptr_at[Pointer[Int, MutAnyOrigin]](c_a)[t] = c

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)
    var kept = 0
    for t in range(tasks):
        kept += cnt[t]
    _ = cnt^
    return kept


def _group_layout(t: SharedTable, c: Int) raises -> ArcPointer[GroupLayout]:
    """The groups of GROUP BY column c (vgroups.mojo): built on the first query and kept with the table, so later queries reuse them."""
    var hit = t._table[].groups[].find(c)
    if hit and len(hit.value()[].ids) == t.rows():
        return hit.value()
    if hit:
        return ArcPointer(_build_groups(t, c))
    return t._table[].groups[].put(c, _build_groups(t, c))


def _build_groups(t: SharedTable, c: Int) raises -> GroupLayout:
    """A dense id per row for column c, first seen first; NULL is a group of its own; a FLOAT's -0.0 and 0.0 are one group and every NaN one."""
    if t.is_wide(c):
        raise Error("nearest-k per group: GROUP BY a DECIMAL column holding values past int64 (`" + t.name(c) + "`) is not supported yet")
    var n = t.rows()
    var cv = t.col_view(c)
    var validity = t._table[].cols[c].validity.copy()
    var nullable = len(validity) > 0
    var is_float = t.kind(c) == FLOAT
    var ids = List[Int32](length=n, fill=0)
    var lo = Int64.MAX
    var hi = Int64.MIN
    for r in range(n):
        if nullable and (validity[r >> 3] >> UInt8(r & 7)) & 1 == 0:
            continue
        var raw = cv.get(r)
        var v = float_key(raw) if is_float else raw
        lo = min(lo, v)
        hi = max(hi, v)
    var null_id = -1
    var next = 0
    var span = Int(hi - lo) if hi >= lo and hi - lo >= 0 and hi - lo < Int64(4 * n + 4096) else -1
    if span >= 0:
        var slot = List[Int32](length=span + 1, fill=-1)
        for r in range(n):
            if nullable and (validity[r >> 3] >> UInt8(r & 7)) & 1 == 0:
                if null_id < 0:
                    null_id = next
                    next += 1
                ids[r] = Int32(null_id)
                continue
            var raw = cv.get(r)
            var v = float_key(raw) if is_float else raw
            var at = Int(v - lo)
            if slot[at] < 0:
                slot[at] = Int32(next)
                next += 1
            ids[r] = slot[at]
    else:
        var seen = Dict[Int64, Int]()
        for r in range(n):
            if nullable and (validity[r >> 3] >> UInt8(r & 7)) & 1 == 0:
                if null_id < 0:
                    null_id = next
                    next += 1
                ids[r] = Int32(null_id)
                continue
            var raw = cv.get(r)
            var v = float_key(raw) if is_float else raw
            var g = seen.get(v, -1)
            if g < 0:
                g = next
                seen[v] = g
                next += 1
            ids[r] = Int32(g)
    return GroupLayout(ids^, next)


def _device_for(t: SharedTable, vcol: Int, opts: PlannerOptions) raises -> Tuple[Int, String]:
    """Where the search runs, and the words EXPLAIN says: (CPU or GPU, how the vectors reach the device)."""
    var attached = False
    if opts.device_table:
        var dt = opts.device_table.value()
        attached = dt.mirrors(t) and dt.vector_address(vcol) != 0
    if opts.device == CPU:
        return (CPU, "CPU (asked)")
    if opts.device == GPU:
        if not gpu_available():
            raise Error(no_gpu_message())
        return (GPU, "the attached DeviceTable's vectors" if attached else "vectors uploaded for this query (attach a DeviceTable to keep them on the GPU)")
    if attached and gpu_available():
        return (GPU, "AUTO: the attached DeviceTable's vectors")
    if t.rows() >= opts.gpu_min_rows:
        if gpu_available():
            return (GPU, "AUTO: " + _commas(t.rows()) + " rows, vectors uploaded for this query")
        return (CPU, "AUTO: no GPU" + (old_gpu_note() if HAS_GPU else String(" on this build")))
    return (CPU, "AUTO: " + _commas(t.rows()) + " rows (the GPU is used from " + _commas(opts.gpu_min_rows) + " rows, or with a DeviceTable attached)")


def _search(t: SharedTable, sh: _Shape, q: List[Float32], keep: List[UInt8], layout: Optional[ArcPointer[GroupLayout]], device: Int,
            opts: PlannerOptions) raises -> List[Hit]:
    var n = t.rows()
    var dim = t.dim(sh.vcol)
    var data = t._table[].cols[sh.vcol].vecs.unsafe_ptr()
    if device == CPU:
        if sh.unit == VEC_GROUP_MEAN:
            ref lay = layout.value()[]
            return search_host_group_mean(data.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), n, dim, q, sh.k, keep,
                                          lay.order, lay.offs, lay.n_groups)
        if sh.unit == VEC_GROUP_MAX:
            ref lay = layout.value()[]
            return search_host(data.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), n, dim, q, sh.k, sh.unit, keep, List[UInt8](),
                               List[Int](), lay.order, lay.offs, lay.n_groups)
        return search_host(data.unsafe_mut_cast[True]().unsafe_origin_cast[MutAnyOrigin](), n, dim, q, sh.k, sh.unit, keep, List[UInt8](),
                           List[Int](), List[Int32](), List[Int32](), 0)
    comptime if HAS_GPU:
        if opts.device_table:
            var dt = opts.device_table.value()
            if dt.mirrors(t) and dt.vector_address(sh.vcol) != 0:
                var ctx = dt.context()
                if sh.unit == VEC_GROUP_MEAN:
                    ref lay = layout.value()[]
                    var gb = dt.group_buffers(sh.gcol, lay)
                    return search_device_group_mean(ctx, dt.vector_address(sh.vcol), n, dim, q, sh.k, keep, gb[1], gb[2], lay.n_groups)
                if sh.unit == VEC_GROUP_MAX:                         # the groups stay on the device with the table (F-225 review)
                    ref lay = layout.value()[]
                    var gb = dt.group_buffers(sh.gcol, lay)
                    return search_device(ctx, dt.vector_address(sh.vcol), n, dim, q, sh.k, sh.unit, keep, List[UInt8](), gb[0], gb[1], gb[2],
                                         lay.n_groups)
                return search_device(ctx, dt.vector_address(sh.vcol), n, dim, q, sh.k, sh.unit, keep, List[UInt8](), 0, 0, 0, 0)
        var ctx = DeviceContext()
        var buf = upload_vectors(ctx, data, n * dim)
        var hits = List[Hit]()
        if sh.unit == VEC_GROUP_MEAN:
            ref lay = layout.value()[]
            hits = search_device_group_mean_host_groups(ctx, Int(buf.unsafe_ptr()), n, dim, q, sh.k, keep, lay.order, lay.offs, lay.n_groups)
        elif sh.unit == VEC_GROUP_MAX:
            ref lay = layout.value()[]
            hits = search_device_grouped(ctx, Int(buf.unsafe_ptr()), n, dim, q, sh.k, sh.unit, keep, lay.ids, lay.order, lay.offs, lay.n_groups)
        else:
            hits = search_device(ctx, Int(buf.unsafe_ptr()), n, dim, q, sh.k, sh.unit, keep, List[UInt8](), 0, 0, 0, 0)
        _ = buf^
        return hits^
    else:
        raise Error(NO_GPU_MESSAGE)


def _under_dot(st: SqlStatement, root: Int, target: Int) -> Bool:
    """Is `target` a descendant of a `DOT(...)` call inside `root`?"""
    var dot_nodes = List[Int]()
    var all_nodes = List[Int]()
    _walk(st, root, all_nodes)
    for y in all_nodes:
        if st.exprs[y].kind == X_CALL and st.exprs[y].text == "DOT":
            _walk(st, y, dot_nodes)
    for d in dot_nodes:
        if d == target:
            return True
    return False


def _rewrite(mut st: SqlStatement, sh: _Shape, t: SharedTable, mut vec_items: List[Int], mut vec_cols: List[Int]) raises:
    """The select list over the gathered rows: the score node becomes the score column, `*` the table's columns, a bare VECTOR column a
    rank placeholder filled after the query (its item index and column in `vec_items` / `vec_cols`)."""
    var items = List[SelectItem]()
    for it in st.items:
        if it.star:
            for c in range(t.columns()):
                st.exprs.append(SqlExpr(X_COL, t.name(c), String(), -1, -1, -1, List[Int](), False, it.line, it.col))
                items.append(SelectItem(len(st.exprs) - 1, String(), False, it.line, it.col))
        else:
            items.append(it.copy())
    for i in range(len(items)):                                     # an item holding the score is named as written (`dot(v, ?)`)
        var nodes = List[Int]()
        _walk(st, items[i].expr, nodes)
        var has_score = False
        for nd in nodes:
            if nd == sh.score or (st.exprs[nd].kind == X_CALL and st.exprs[nd].text == "DOT"):
                has_score = True
        if has_score and not items[i].has_alias:
            items[i].alias = st.render(items[i].expr)
            items[i].has_alias = True
    var gname = lower_ascii(t.name(sh.gcol)) if sh.gcol >= 0 else String()
    for i in range(len(items)):
        var nodes = List[Int]()
        _walk(st, items[i].expr, nodes)
        for nd in nodes:
            ref x = st.exprs[nd]
            if nd == sh.score or _under_dot(st, items[i].expr, nd):
                continue
            if x.kind == X_CALL and _is_agg(x.text):
                var inner_dot = len(x.items) == 1 and st.exprs[x.items[0]].kind == X_CALL and st.exprs[x.items[0]].text == "DOT"
                if sh.unit == VEC_ROWS:
                    raise _err(st, nd, "nearest-k returns rows, not aggregates: for the best row of each group write GROUP BY g with max(dot(v, ?))")
                if not (sh.unit == VEC_GROUP_MAX and inner_dot and x.text == "MAX"):
                    raise _err(st, nd, "nearest-k per group: the select list holds the grouping column and the score (other aggregates are not supported yet)")
            if sh.unit != VEC_ROWS and x.kind == X_COL and lower_ascii(x.text) != gname:
                raise _err(st, nd, "column `" + x.text + "` must appear in the GROUP BY clause or be used in an aggregate function")
    # the score node (and every copy of the same dot()) becomes the score column
    for i in range(len(st.exprs)):
        var is_dot = st.exprs[i].kind == X_CALL and st.exprs[i].text == "DOT"
        if i == sh.score or (sh.unit != VEC_GROUP_MAX and is_dot) or (sh.unit == VEC_GROUP_MAX and st.exprs[i].kind == X_CALL and st.exprs[i].text == "MAX" and
                len(st.exprs[i].items) == 1 and st.exprs[st.exprs[i].items[0]].kind == X_CALL and st.exprs[st.exprs[i].items[0]].text == "DOT"):
            st.exprs[i].kind = X_COL
            st.exprs[i].text = SCORE_COL
            st.exprs[i].text2 = String()
            st.exprs[i].items = List[Int]()
            st.exprs[i].a = -1
            st.exprs[i].b = -1
            st.exprs[i].c = -1
    for i in range(len(items)):
        if st.exprs[items[i].expr].kind != X_COL:
            continue
        var xname = lower_ascii(st.exprs[items[i].expr].text)
        for c in range(t.columns()):
            if t.kind(c) == VECTOR and lower_ascii(t.name(c)) == xname:
                t.refuse_unreadable(c)                                  # (its vectors are copied from the table below, past the binder)
                vec_items.append(i)
                vec_cols.append(c)
                if not items[i].has_alias:
                    items[i].alias = t.name(c)
                    items[i].has_alias = True
                st.exprs.append(SqlExpr(X_COL, RANK_COL, String(), -1, -1, -1, List[Int](), False, items[i].line, items[i].col))
                items[i].expr = len(st.exprs) - 1
    st.items = items^


def run_nearest[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """Runs a statement that calls dot(): nearest-k over one table's VECTOR column (VEC_ROWS, VEC_GROUP_MAX, or VEC_GROUP_MEAN)."""
    var t0 = perf_counter_ns()
    if st.has_right or len(st.extra) > 0 or len(st.subs) > 0 or st.table_kid >= 0 or st.set_op != SET_NONE or len(st.ctes) > 0:
        raise _err(st, -1, "nearest-k reads one table: no joins or subqueries in a query that calls dot() yet")
    if len(st.wins) > 0 or st.qualify >= 0:
        raise _err(st, -1, "nearest-k does not take window functions or QUALIFY")
    if st.distinct:
        raise _err(st, -1, "nearest-k does not take SELECT DISTINCT")
    var si = catalog.find(st.table)
    if si < 0:
        if st.table_is_file:
            raise _err(st, -1, "nearest-k reads a table registered with Catalog.add_table, not a file named in FROM: read_parquet the file and add it")
        raise _err(st, -1, "table `" + st.table + "` not found")
    if catalog.sources[si].kind != SRC_TABLE:
        var what = "a Parquet scan" if catalog.sources[si].kind == SRC_SCAN else "a Frame"
        raise _err(st, -1, "nearest-k reads a table registered with Catalog.add_table; `" + st.table + "` is " + what +
                   " (a scan or a Frame cannot hold VECTOR columns yet: read_parquet the file)")
    var t = catalog.sources[si].table
    var sh = _shape(st, t, opts.params)
    var notes = List[String]()
    var dev = _device_for(t, sh.vcol, opts)
    var plan = List[String]()
    var unit_text: String
    if sh.unit == VEC_ROWS:
        unit_text = String("rows: each row by dot(" + t.name(sh.vcol) + ", ?) (VEC_ROWS)")
    elif sh.unit == VEC_GROUP_MAX:
        unit_text = String("groups of `" + t.name(sh.gcol) + "`: each group by its best row, max(dot(" + t.name(sh.vcol) + ", ?)) (VEC_GROUP_MAX)")
    else:
        unit_text = String("groups of `" + t.name(sh.gcol) + "`: each group by its normalised mean vector, dot(mean_by(" + t.name(sh.vcol) + ", " +
                           t.name(sh.gcol) + "), ?) (VEC_GROUP_MEAN)")
    plan.append("Nearest-k (F-225): the top " + String(sh.k) + (" (OFFSET " + String(sh.offset) + ")" if sh.offset > 0 else "") +
                " by dot product, best first, ties to the lower " + ("row" if sh.unit == VEC_ROWS else "group"))
    plan.append("  source: table `" + catalog.sources[si].name + "`, " + _commas(t.rows()) + " rows, VECTOR `" + t.name(sh.vcol) + "` of " +
                String(t.dim(sh.vcol)) + " float32")
    plan.append("  unit: " + unit_text)
    plan.append("  filter: " + (("WHERE " + st.render(st.where) + " -> a row bitmap by the engine's row filter (" +
                ("on the GPU when its programs run the condition, else the CPU" if dev[0] == GPU and gpu_filter_table(t, opts) else "CPU") + ")") if st.where >= 0 else
                String("none")) + "; rows with a NULL vector never answer, nor rows whose score is NaN or -inf (a NaN or infinite value in the vector)")
    if dev[0] == GPU:
        plan.append("  search: GPU, VectorIndex kernels (one warp a row, exact top-k by bitonic 2,048-entry tiles); " + dev[1])
    else:
        plan.append("  search: CPU, VectorIndex's SIMD dot products and top-k; " + dev[1])
    plan.append("  select list: an ordinary query over the " + ("rows" if sh.unit == VEC_ROWS else "groups' rows") + " found, the score as dot(...)")
    var explain_text = String()
    for l in plan:
        explain_text += l + "\n"
    if st.explain != EXPLAIN_NONE:
        var shown = Table.empty()
        var c = shown.add_column("plan", TEXT)
        for l in plan:
            shown.append_text(c, l)
        var r = SqlResult()
        r.table = shown^
        r.explain = explain_text
        r.device = dev[0]
        r.notes.append("vector: nearest-k on the " + ("GPU" if dev[0] == GPU else "CPU"))
        return r^
    var kk = _keep_from_where(catalog, st, t, sh.vcol, text, planner, opts, notes, dev[0])
    var layout = Optional[ArcPointer[GroupLayout]]()
    if sh.unit != VEC_ROWS:
        layout = _group_layout(t, sh.gcol)
    var t_s = perf_counter_ns()
    var hits = List[Hit]()
    if kk[1] > 0 and t.rows() > 0:
        hits = _search(t, sh, opts.params[sh.param], kk[0], layout, dev[0], opts)
    var search_ms = Float64(perf_counter_ns() - t_s) / 1e6
    # the rows the select list reads: the hits after OFFSET (a group's first row stands for it)
    var rows = List[Int]()
    var scores = List[Float32]()
    for j in range(sh.offset, len(hits)):
        rows.append(hits[j].id if sh.unit == VEC_ROWS else layout.value()[].first_row(hits[j].id))
        scores.append(hits[j].score)
    var g = take_rows(t, rows)
    var sc = g.add_column(SCORE_COL, FLOAT)
    var rc = g.add_column(RANK_COL, INT)
    for j in range(len(rows)):
        g.append_float(sc, Float64(scores[j]))
        g.append(rc, Int64(j))
    var cat2 = Catalog()
    cat2.add_table(catalog.sources[si].name, g^.share())
    var ps = SqlStatement(st.text)
    ps.exprs = st.exprs.copy()
    ps.items = st.items.copy()
    ps.table = catalog.sources[si].name
    ps.table_alias = st.table_alias
    ps.table_line = st.table_line
    ps.table_col = st.table_col
    var vec_items = List[Int]()
    var vec_cols = List[Int]()
    _rewrite(ps, sh, t, vec_items, vec_cols)
    _ = lower_vector_scalars(cat2, ps, text)
    ps.exprs.append(SqlExpr(X_COL, RANK_COL, String(), -1, -1, -1, List[Int](), False, st.table_line, st.table_col))
    ps.order_by.append(OrderItem(len(ps.exprs) - 1, False, -1))
    var pq = bind_statement(cat2, ps^, text)
    var o3 = opts.copy()
    o3.device = CPU
    o3.device_table = None
    var r = run_sql(cat2, pq, planner, o3)
    # bare VECTOR items: the placeholder holds each output row's rank; the column becomes the vectors of those rows
    for i in range(len(vec_items)):
        var oc = vec_items[i]
        var vc = vec_cols[i]
        var dim = t.dim(vc)
        var col = Column(r.table.cols[oc].name, VECTOR, 0, dim)
        for rr in range(r.table.rows()):
            var src_row = rows[Int(r.table.get(oc, rr))]
            col.push(0, not t.is_null(vc, src_row))
            var vp = t._table[].cols[vc].vecs.unsafe_ptr() + src_row * dim
            for d in range(dim):
                col.vecs.append(vp[d])
        r.table.cols[oc] = col^
    r.table.check()
    r.device = dev[0]
    r.explain = explain_text
    for nt in notes:
        r.notes.append(nt)
    r.notes.append("vector: nearest-k on the " + ("GPU" if dev[0] == GPU else "CPU") + " (" + dev[1] + "): " + _commas(kk[1]) + " of " + _commas(t.rows()) +
                   " rows searchable, " + String(len(hits)) + " found, search " + String(search_ms) + " ms")
    r.ms = Float64(perf_counter_ns() - t0) / 1e6
    return r^


# ---- F-245: scalar VECTOR operations (`v[i]`, `length(v)`, `list_avg` / `list_min` / `list_max` / `list_sum`) -----------

def _is_vec_scalar_fn(name: String) -> Bool:
    return name == "ARRAY_EXTRACT" or name == "ARRAY_LENGTH" or name == "VECTOR_DIM" or name == "LENGTH" or name == "LEN" or \
           name == "LIST_AVG" or name == "LIST_MEAN" or name == "LIST_MIN" or name == "LIST_MAX" or name == "LIST_SUM"


def _parse_const_idx(st: SqlStatement, e: Int) -> Tuple[Bool, Bool, Int]:
    """Returns (is_const, is_null, idx_val). Supports X_INT, X_NEG(X_INT), and X_NULL."""
    ref x = st.exprs[e]
    if x.kind == X_NULL:
        return (True, True, 0)
    if x.kind == X_INT:
        try:
            return (True, False, Int(x.text))
        except:
            return (False, False, 0)
    if x.kind == X_NEG and x.a >= 0 and st.exprs[x.a].kind == X_INT:
        try:
            return (True, False, -Int(st.exprs[x.a].text))
        except:
            return (False, False, 0)
    return (False, False, 0)


def _shadow_without_vecs(t: SharedTable) raises -> Table:
    """Clones `t`'s non-VECTOR columns (sharing TEXT dictionaries) and keeps VECTOR columns without their `vecs` so `run_sql`
    never touches `vecs` while `bind_statement` still enforces `vector_refusal` on bare `v`."""
    var out = Table()
    for c in range(t.columns()):
        ref sc = t._table[].cols[c]
        if sc.kind == VECTOR:
            var vc = out.add_vector_column(sc.name, sc.dim)      # its rows and NULL flags stay: a table's row count is its first column's
            out.cols[vc].copy_values_from(sc)
            out.cols[vc].validity = sc.validity.copy()
            out.cols[vc].nulls = sc.nulls
        else:
            var oc = out.add_column(sc.name, sc.kind, scale=sc.scale)
            ref dc = out.cols[oc]
            dc.copy_values_from(sc)
            dc.high = sc.high.copy()
            dc.validity = sc.validity.copy()
            dc.nulls = sc.nulls
            if sc.kind == TEXT:
                dc.dict = sc.dict
    return out^


def _unused_col_name(t: Table, mut seq: Int, prefix: String = "__vs_") -> String:
    while True:
        var nm = prefix + String(seq)
        seq += 1
        var clash = False
        for c in range(t.columns()):
            if lower_ascii(t.name(c)) == lower_ascii(nm):
                clash = True
        if not clash:
            return nm


def _extract_const_col(t: SharedTable, vc: Int, col_name: String, is_null_idx: Bool, idx: Int) -> Column:
    var n = t.rows()
    var dim = t.dim(vc)
    var col = Column(col_name, FLOAT, F32_COLUMN)
    var d = -1
    if not is_null_idx:
        if idx >= 1 and idx <= dim:
            d = idx - 1
        elif idx < 0 and -idx <= dim:
            d = dim + idx
    if d < 0 or n == 0:
        for _ in range(n):
            col.push(0, False)
        return col^
    ref sc = t._table[].cols[vc]
    col.validity = sc.validity.copy()
    col.nulls = sc.nulls
    col.values = List[Int64](length=n, fill=0)
    var vp = sc.vecs.unsafe_ptr()
    var outp = col.values.unsafe_ptr()
    for r in range(n):
        outp[r] = float_bits(Float64(vp[r * dim + d]))
    return col^


def _extract_dyn_col(t: SharedTable, vc: Int, col_name: String, idx_table: Table) -> Column:
    var n = t.rows()
    var dim = t.dim(vc)
    var col = Column(col_name, FLOAT, F32_COLUMN)
    if n == 0:
        return col^
    ref sc = t._table[].cols[vc]
    var vp = sc.vecs.unsafe_ptr()
    for r in range(n):
        if sc.is_null(r) or idx_table.is_null(0, r):
            col.push(0, False)
            continue
        var idx = Int(idx_table.get(0, r))
        var d = -1
        if idx >= 1 and idx <= dim:
            d = idx - 1
        elif idx < 0 and -idx <= dim:
            d = dim + idx
        if d < 0:
            col.push(0, False)
        else:
            col.push(float_bits(Float64(vp[r * dim + d])), True)
    return col^


def _length_col(t: SharedTable, vc: Int, col_name: String) -> Column:
    var n = t.rows()
    var dim = t.dim(vc)
    var col = Column(col_name, INT, 0)
    ref sc = t._table[].cols[vc]
    col.validity = sc.validity.copy()
    col.nulls = sc.nulls
    col.values = List[Int64](length=n, fill=Int64(dim))
    return col^


def _list_reduce_col(t: SharedTable, vc: Int, col_name: String, fn_name: String) -> Column:
    var n = t.rows()
    var dim = t.dim(vc)
    var scale = F32_COLUMN if (fn_name == "LIST_MIN" or fn_name == "LIST_MAX") else 0
    var col = Column(col_name, FLOAT, scale)
    if n == 0:
        return col^
    ref sc = t._table[].cols[vc]
    col.validity = sc.validity.copy()
    col.nulls = sc.nulls
    col.values = List[Int64](length=n, fill=0)
    var vp = sc.vecs.unsafe_ptr()
    var outp = col.values.unsafe_ptr()
    var nullable = len(sc.validity) > 0
    for r in range(n):
        if nullable and sc.is_null(r):
            continue
        var base = r * dim
        if fn_name == "LIST_SUM" or fn_name == "LIST_AVG" or fn_name == "LIST_MEAN":
            var acc = Float64(0)
            for d in range(dim):
                acc += Float64(vp[base + d])
            if fn_name != "LIST_SUM":
                acc /= Float64(dim)
            outp[r] = float_bits(acc)
        elif fn_name == "LIST_MIN":
            var best_f = Float64(vp[base])
            var best_k = float_key(float_bits(best_f))
            for d in range(1, dim):
                var f = Float64(vp[base + d])
                var k = float_key(float_bits(f))
                if k < best_k:
                    best_k = k
                    best_f = f
            outp[r] = float_bits(best_f)
        else:                                                            # LIST_MAX
            var best_f = Float64(vp[base])
            var best_k = float_key(float_bits(best_f))
            for d in range(1, dim):
                var f = Float64(vp[base + d])
                var k = float_key(float_bits(f))
                if k > best_k:
                    best_k = k
                    best_f = f
            outp[r] = float_bits(best_f)
    return col^


def _resolve_vec_entry(catalog: Catalog, st: SqlStatement, t_names: List[String], t_aliases: List[String], ce: Int) raises -> Tuple[Int, Int]:
    """Resolves an X_COL `ce` to `(entry_index, column_index)` when it names a `VECTOR` column of a `SRC_TABLE` in `FROM`, else `(-1, -1)`."""
    if st.exprs[ce].kind != X_COL:
        return (-1, -1)
    var cname = lower_ascii(st.exprs[ce].text)
    var qual = lower_ascii(st.exprs[ce].text2)
    var hit_e = -1
    var hit_c = -1
    var matches = 0
    for e in range(len(t_names)):
        var shown = lower_ascii(t_aliases[e]) if t_aliases[e].byte_length() > 0 else lower_ascii(t_names[e])
        if qual.byte_length() > 0 and qual != shown and qual != lower_ascii(t_names[e]):
            continue
        var si = catalog.find(t_names[e])
        if si < 0 or catalog.sources[si].kind != SRC_TABLE:
            continue
        ref tbl = catalog.sources[si].table
        for c in range(tbl.columns()):
            if lower_ascii(tbl.name(c)) == cname:
                hit_e = e
                hit_c = c
                matches += 1
    if matches > 1:
        raise _err(st, ce, "column `" + st.exprs[ce].text + "` is ambiguous")
    if matches == 1:
        var si = catalog.find(t_names[hit_e])
        if catalog.sources[si].table.kind(hit_c) == VECTOR:
            catalog.sources[si].table.refuse_unreadable(hit_c)
            return (hit_e, hit_c)
    return (-1, -1)


def lower_vector_scalars(mut catalog: Catalog, mut st: SqlStatement, text: String) raises -> Bool:
    """F-245: lowers scalar expressions on `VECTOR` columns (`v[i]` / `array_extract(v, i)`, `length(v)` / `len(v)` / `array_length(v)` /
    `vector_dim(v)`, `list_avg` / `list_mean` / `list_min` / `list_max` / `list_sum`) into derived columns on lightweight shadow tables in
    `catalog`. Returns `True` when at least one expression was lowered."""
    var has_cand = False
    for i in range(len(st.exprs)):
        if st.exprs[i].kind == X_CALL and st.exprs[i].c < 0 and _is_vec_scalar_fn(st.exprs[i].text):
            has_cand = True
            break
    if not has_cand:
        return False
    var t_names = List[String]()
    var t_aliases = List[String]()
    t_names.append(st.table)
    t_aliases.append(st.table_alias)
    if st.has_right:
        t_names.append(st.right_table)
        t_aliases.append(st.right_alias)
    for ex in st.extra:
        t_names.append(ex.name)
        t_aliases.append(ex.alias)

    # Identify every call node whose first argument is a VECTOR column of a FROM entry.
    var call_nodes = List[Int]()
    var call_entry = List[Int]()
    var call_vcol = List[Int]()
    for i in range(len(st.exprs)):
        ref x = st.exprs[i]
        if x.kind != X_CALL or x.c >= 0 or not _is_vec_scalar_fn(x.text):
            continue
        if len(x.items) == 0:
            continue
        var resolved = _resolve_vec_entry(catalog, st, t_names, t_aliases, x.items[0])
        if resolved[0] < 0:
            continue
        if x.text == "ARRAY_EXTRACT" and len(x.items) != 2:
            raise _err(st, i, "array_extract(v, i) takes 2 arguments, found " + String(len(x.items)))
        if x.text != "ARRAY_EXTRACT" and len(x.items) != 1:
            raise _err(st, i, lower_ascii(x.text) + "(v) takes 1 argument, found " + String(len(x.items)))
        if x.flag:
            raise _err(st, i, lower_ascii(x.text) + "() does not take DISTINCT")
        call_nodes.append(i)
        call_entry.append(resolved[0])
        call_vcol.append(resolved[1])
    if len(call_nodes) == 0:
        return False

    # Preserve unaliased SelectItem display names before mutating `st.exprs`.
    for k in range(len(st.items)):
        if not st.items[k].star and not st.items[k].has_alias:
            var sub = List[Int]()
            _walk(st, st.items[k].expr, sub)
            var hits_any = False
            for u in sub:
                for cn in call_nodes:
                    if u == cn:
                        hits_any = True
            if hits_any:
                var shown = st.render(st.items[k].expr)
                st.items[k].alias = shown^
                st.items[k].has_alias = True

    var shadows = List[Optional[Table]]()
    for _ in range(len(t_names)):
        shadows.append(None)
    var seq = 0
    var cache_key = List[String]()
    var cache_col = List[String]()
    var cache_qual = List[String]()

    for idx in range(len(call_nodes)):
        var nd = call_nodes[idx]
        var e = call_entry[idx]
        var vc = call_vcol[idx]
        var si = catalog.find(t_names[e])
        var orig_t = catalog.sources[si].table
        if not shadows[e]:
            shadows[e] = _shadow_without_vecs(orig_t)
        var fn_name = st.exprs[nd].text
        var shown_qual = t_aliases[e] if t_aliases[e].byte_length() > 0 else (t_names[e] if len(t_names) > 1 else String())
        var key = String(e) + ":" + String(vc) + ":" + fn_name
        var cinfo = (False, False, 0)
        if fn_name == "ARRAY_EXTRACT":
            cinfo = _parse_const_idx(st, st.exprs[nd].items[1])
            if cinfo[0]:
                key += ":N" if cinfo[1] else (":I:" + String(cinfo[2]))
            else:
                key += ":D:" + String(nd)
        var found = -1
        for ck in range(len(cache_key)):
            if cache_key[ck] == key:
                found = ck
                break
        var col_nm: String
        if found >= 0:
            col_nm = cache_col[found]
        else:
            col_nm = _unused_col_name(shadows[e].value(), seq)
            if fn_name == "ARRAY_EXTRACT":
                if cinfo[0]:
                    shadows[e].value().cols.append(_extract_const_col(orig_t, vc, col_nm, cinfo[1], cinfo[2]))
                else:
                    # Dynamic integer index expression over table entry `e`
                    var idx_expr_sql = st.render(st.exprs[nd].items[1])
                    var sub_cat = Catalog()
                    var base_sh = _shadow_without_vecs(orig_t)
                    var qtbl = t_aliases[e] if t_aliases[e].byte_length() > 0 else t_names[e]
                    sub_cat.add_table(qtbl, base_sh^.share())
                    var sub_text = "SELECT (" + idx_expr_sql + ") AS __idx FROM \"" + qtbl.replace("\"", "\"\"") + "\""
                    var sub_q = parse_query(sub_text)
                    var sub_b = bind_statement(sub_cat, sub_q.stmts.pop(), sub_text)
                    if sub_b.rexprs[sub_b.routs[0]].kind != INT.value and sub_b.rexprs[sub_b.routs[0]].op != 3:
                        raise _err(st, st.exprs[nd].items[1], "array subscript must be an integer, not " + String(orig_t.kind(vc)))
                    var sub_o = PlannerOptions()
                    sub_o.device = CPU
                    var sub_r = run_sql(sub_cat, sub_b, RulePlanner(), sub_o)
                    shadows[e].value().cols.append(_extract_dyn_col(orig_t, vc, col_nm, sub_r.table))
            elif fn_name == "LENGTH" or fn_name == "LEN" or fn_name == "ARRAY_LENGTH" or fn_name == "VECTOR_DIM":
                shadows[e].value().cols.append(_length_col(orig_t, vc, col_nm))
            else:
                shadows[e].value().cols.append(_list_reduce_col(orig_t, vc, col_nm, fn_name))
            shadows[e].value().by_name[col_nm] = len(shadows[e].value().cols) - 1
            cache_key.append(key)
            cache_col.append(col_nm)
            cache_qual.append(shown_qual)
        st.exprs[nd] = SqlExpr(X_COL, col_nm, shown_qual, -1, -1, -1, List[Int](), False, st.exprs[nd].line, st.exprs[nd].col)

    # Register modified shadow tables in `catalog`. When multiple FROM entries read the same base table name (a self-join),
    # give each modified entry its own internal source name while preserving its alias so `a.col` / `b.col` resolve cleanly.
    var multi_same = False
    for i in range(len(t_names)):
        for j in range(i):
            if lower_ascii(t_names[i]) == lower_ascii(t_names[j]):
                multi_same = True
    for e in range(len(t_names)):
        if not shadows[e]:
            continue
        var sh_tbl = shadows[e].take()
        if not multi_same:
            catalog.add_table(t_names[e], sh_tbl^.share())
        else:
            var fresh_nm = "__vst_" + String(e)
            while catalog.find(fresh_nm) >= 0:
                seq += 1
                fresh_nm = "__vst_" + String(seq)
            var carry_alias = t_aliases[e] if t_aliases[e].byte_length() > 0 else t_names[e]
            catalog.add_table(fresh_nm, sh_tbl^.share())
            if e == 0:
                st.table = fresh_nm
                st.table_alias = carry_alias
                st.table_is_file = False
            elif e == 1:
                st.right_table = fresh_nm
                st.right_alias = carry_alias
                st.right_is_file = False
            else:
                st.extra[e - 2].name = fresh_nm
                st.extra[e - 2].alias = carry_alias
                st.extra[e - 2].is_file = False
    return True


# ---- F-245: element-wise VECTOR aggregates (`avg`, `min`, `max`, `sum`, `unit_mean`, `group_vector`) -------------------

def _is_vec_agg_fn(name: String) -> Bool:
    return name == "AVG" or name == "MEAN" or name == "MIN" or name == "MAX" or name == "SUM" or name == "UNIT_MEAN" or name == "GROUP_VECTOR"


def calls_vector_agg(catalog: Catalog, st: SqlStatement) -> Bool:
    """Does `st` call an element-wise aggregate over a `VECTOR` column of its single `SRC_TABLE`?"""
    if st.has_right or len(st.extra) > 0:
        return False
    var si = catalog.find(st.table)
    if si < 0 or catalog.sources[si].kind != SRC_TABLE:
        return False
    ref t = catalog.sources[si].table
    for i in range(len(st.exprs)):
        ref x = st.exprs[i]
        if x.kind != X_CALL or x.c >= 0 or not _is_vec_agg_fn(x.text) or len(x.items) == 0:
            continue
        if st.exprs[x.items[0]].kind != X_COL:
            continue
        var cname = lower_ascii(st.exprs[x.items[0]].text)
        for c in range(t.columns()):
            if lower_ascii(t.name(c)) == cname and t.kind(c) == VECTOR:
                return True
    return False


@fieldwise_init
struct _VecAggSpec(Copyable, Movable):
    var node: Int
    var fn_name: String
    var vcol: Int
    var gcol: Int          # >= 0 for GROUP_VECTOR(v, gcol), -1 otherwise
    var dim: Int


def _compute_vec_agg_for_group(t: SharedTable, spec: _VecAggSpec, rows: List[Int]) -> Tuple[Bool, List[Float32]]:
    """Computes `spec` over `rows` (already filtered by WHERE). Returns `(is_valid, vec_of_dim)`."""
    var dim = spec.dim
    var out = List[Float32](length=dim, fill=0)
    ref vc = t._table[].cols[spec.vcol]
    var vp = vc.vecs.unsafe_ptr()
    var nullable = len(vc.validity) > 0

    if spec.fn_name == "GROUP_VECTOR":
        # Mean of each distinct subgroup's L2-normalised mean vector, L2-normalised (`VectorIndex.group_vector`).
        ref gc = t._table[].cols[spec.gcol]
        var g_nullable = len(gc.validity) > 0
        var g_float = gc.kind == FLOAT
        var sub_map = Dict[Int64, Int]()
        var null_sub = -1
        var sub_rows = List[List[Int]]()
        for r in rows:
            if nullable and vc.is_null(r):
                continue
            var sg: Int
            if g_nullable and gc.is_null(r):
                if null_sub < 0:
                    null_sub = len(sub_rows)
                    sub_rows.append(List[Int]())
                sg = null_sub
            else:
                var raw = gc.get(r)
                var kv = float_key(raw) if g_float else raw
                sg = sub_map.get(kv, -1)
                if sg < 0:
                    sg = len(sub_rows)
                    sub_map[kv] = sg
                    sub_rows.append(List[Int]())
            sub_rows[sg].append(r)
        if len(sub_rows) == 0:
            return (False, out^)
        var q_acc = List[Float64](length=dim, fill=0)
        var g_acc = List[Float64](length=dim, fill=0)
        var used_groups = 0
        for sg in range(len(sub_rows)):
            for d in range(dim):
                g_acc[d] = 0
            for r in sub_rows[sg]:
                var base = r * dim
                for d in range(dim):
                    g_acc[d] += Float64(vp[base + d])
            var gnorm = Float64(0)
            for d in range(dim):
                gnorm += g_acc[d] * g_acc[d]
            gnorm = sqrt(gnorm)
            if gnorm != gnorm or gnorm == Float64.MAX or gnorm > 1e300:
                continue
            used_groups += 1
            for d in range(dim):
                var gm_d = Float32(g_acc[d] / gnorm) if gnorm > 0 else Float32(0)
                q_acc[d] += Float64(gm_d)
        if used_groups == 0:
            return (False, out^)
        var qnorm = Float64(0)
        for d in range(dim):
            qnorm += q_acc[d] * q_acc[d]
        qnorm = sqrt(qnorm)
        for d in range(dim):
            out[d] = Float32(q_acc[d] / qnorm) if qnorm > 0 else Float32(0)
        return (True, out^)

    if spec.fn_name == "MIN" or spec.fn_name == "MAX":
        var best_f = List[Float32](length=dim, fill=0)
        var best_k = List[Int64](length=dim, fill=0)
        var count = 0
        var want_max = spec.fn_name == "MAX"
        for r in rows:
            if nullable and vc.is_null(r):
                continue
            var base = r * dim
            if count == 0:
                for d in range(dim):
                    var x = vp[base + d]
                    best_f[d] = x
                    best_k[d] = float_key(float_bits(Float64(x)))
            else:
                for d in range(dim):
                    var x = vp[base + d]
                    var k = float_key(float_bits(Float64(x)))
                    if (k > best_k[d]) if want_max else (k < best_k[d]):
                        best_k[d] = k
                        best_f[d] = x
            count += 1
        if count == 0:
            return (False, out^)
        return (True, best_f^)

    # AVG / MEAN / SUM / UNIT_MEAN
    var acc = List[Float64](length=dim, fill=0)
    var count = 0
    for r in rows:
        if nullable and vc.is_null(r):
            continue
        var base = r * dim
        for d in range(dim):
            acc[d] += Float64(vp[base + d])
        count += 1
    if count == 0:
        return (False, out^)
    if spec.fn_name == "SUM":
        for d in range(dim):
            out[d] = Float32(acc[d])
        return (True, out^)
    if spec.fn_name == "UNIT_MEAN":
        var norm = Float64(0)
        for d in range(dim):
            norm += acc[d] * acc[d]
        norm = sqrt(norm)
        if norm != norm or norm == Float64.MAX or norm > 1e300:
            return (False, out^)
        for d in range(dim):
            out[d] = Float32(acc[d] / norm) if norm > 0 else Float32(0)
        return (True, out^)
    var inv = 1.0 / Float64(count)
    for d in range(dim):
        out[d] = Float32(acc[d] * inv)
    return (True, out^)


def _resolve_group_names(mut st: SqlStatement, t: SharedTable, node_to_spec: List[Int]) raises:
    """`GROUP BY 1` and `GROUP BY alias` name select items, as in every other statement (bind.mojo): the rows are grouped here, before the
    binder sees them, so they are resolved here too."""
    for g in range(len(st.group_by)):
        var ast = st.group_by[g]
        var gx = st.exprs[ast].copy()
        var target = ast
        if gx.kind == X_INT and not gx.flag:
            for it in st.items:
                if it.star:
                    raise _err(st, ast, "GROUP BY " + gx.text + " with `*` in the select list is not supported here: name the column")
            var n = Int(parse_number(gx.text).value)
            if n < 1 or n > len(st.items):
                raise _err(st, ast, "GROUP BY " + gx.text + " is out of range: the select list has " + String(len(st.items)) + " items")
            target = st.items[n - 1].expr
        elif gx.kind == X_COL and gx.text2.byte_length() == 0:
            var is_column = False
            for c in range(t.columns()):
                if lower_ascii(t.name(c)) == lower_ascii(gx.text):
                    is_column = True
            if not is_column:
                for it in st.items:
                    if not it.star and it.has_alias and lower_ascii(it.alias) == lower_ascii(gx.text):
                        target = it.expr
                        break
        if target != ast:
            var sub = List[Int]()
            _walk(st, target, sub)
            for u in sub:
                if (u < len(node_to_spec) and node_to_spec[u] >= 0) or (st.exprs[u].kind == X_CALL and _is_agg(st.exprs[u].text)):
                    raise _err(st, ast, "GROUP BY " + gx.text + " refers to an aggregate")
            if st.exprs[target].kind == X_INT:           # a constant item: a bare number here would be read as another position
                var lit = st.exprs[target].copy()
                lit.flag = True
                st.exprs.append(lit^)
                target = len(st.exprs) - 1
            st.group_by[g] = target


def _vector_item_err(st: SqlStatement, ast: Int, item: Int) -> Error:
    var shown = st.render(st.items[item].expr)
    return _err(st, ast, "`" + st.exprs[ast].text + "` names the VECTOR aggregate `" + shown + "`, which returns a VECTOR: it cannot order or " +
                "filter the groups. Index an element instead (`" + shown + "[1]`)")


def _refuse_vector_alias(st: SqlStatement, ast: Int, vec_items: List[Int]) raises:
    """Refuses an alias of a VECTOR select item in HAVING / ORDER BY. An aggregate's own arguments are the table's columns, not aliases."""
    if ast < 0 or len(vec_items) == 0:
        return
    ref x = st.exprs[ast]
    if x.kind == X_COL:
        if x.text2.byte_length() == 0:
            for k in vec_items:
                if st.items[k].has_alias and lower_ascii(st.items[k].alias) == lower_ascii(x.text):
                    raise _vector_item_err(st, ast, k)
        return
    if x.kind == X_CALL and _is_agg(x.text):
        return
    for kid in _kids(x):
        _refuse_vector_alias(st, kid, vec_items)


def run_vector_agg[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """F-245: executes a statement with element-wise `VECTOR` aggregates (`avg(v)`, `min(v)`, `max(v)`, `sum(v)`, `unit_mean(v)`,
    `group_vector(v, episode)`), ungrouped or with `GROUP BY`, alongside any ordinary scalar aggregates, `WHERE`, `HAVING`, `ORDER BY`, and `LIMIT`."""
    var t0 = perf_counter_ns()
    if len(st.wins) > 0 or st.qualify >= 0:
        raise _err(st, -1, "VECTOR aggregates do not take window functions or QUALIFY yet")
    var si = catalog.find(st.table)
    var t = catalog.sources[si].table

    # Collect all vector aggregate calls in `st.exprs`.
    var specs = List[_VecAggSpec]()
    var node_to_spec = List[Int](length=len(st.exprs), fill=-1)
    for i in range(len(st.exprs)):
        ref x = st.exprs[i]
        if x.kind != X_CALL or x.c >= 0 or not _is_vec_agg_fn(x.text) or len(x.items) == 0:
            continue
        if st.exprs[x.items[0]].kind != X_COL:
            continue
        var vc = _resolve_col_single(st, t, x.items[0])
        if t.kind(vc) != VECTOR:
            continue
        if x.flag:
            raise _err(st, i, lower_ascii(x.text) + "(DISTINCT v) on a VECTOR column is not supported")
        var gc = -1
        if x.text == "GROUP_VECTOR":
            if len(x.items) != 2 or st.exprs[x.items[1]].kind != X_COL:
                raise _err(st, i, "group_vector(v, group_col) takes a VECTOR column and a grouping column")
            gc = _resolve_col_single(st, t, x.items[1])
            if t.kind(gc) == VECTOR:
                raise _err(st, x.items[1], "group_vector(): grouping column `" + t.name(gc) + "` cannot be a VECTOR")
        elif len(x.items) != 1:
            raise _err(st, i, lower_ascii(x.text) + "(v) takes 1 argument, found " + String(len(x.items)))
        node_to_spec[i] = len(specs)
        specs.append(_VecAggSpec(i, x.text, vc, gc, t.dim(vc)))

    if st.explain != EXPLAIN_NONE:
        var shown = Table.empty()
        var pc = shown.add_column("plan", TEXT)
        var line1 = "Vector aggregate (F-245): " + String(len(specs)) + " VECTOR aggregate(s) over `" + catalog.sources[si].name + "` (" + _commas(t.rows()) + " rows)"
        shown.append_text(pc, line1)
        var er = SqlResult()
        er.table = shown^
        er.explain = line1 + "\n"
        er.device = CPU
        er.notes.append("vector: element-wise aggregate on CPU")
        return er^

    _resolve_group_names(st, t, node_to_spec)

    # `v[i]`, `length(v)`, ... of the rows (F-278): read from the real table before any copy without its vectors is made. `base` is `t` with
    # those as columns; the aggregates themselves read `t`.
    var cat0 = catalog.copy()
    _ = lower_vector_scalars(cat0, st, text)
    var base = cat0.sources[cat0.find(st.table)].table

    # Preserve unaliased SelectItem names before rewriting expressions.
    for k in range(len(st.items)):
        if not st.items[k].star and not st.items[k].has_alias:
            var sub = List[Int]()
            _walk(st, st.items[k].expr, sub)
            var touches = False
            for u in sub:
                if u < len(node_to_spec) and node_to_spec[u] >= 0:
                    touches = True
            if touches:
                var shown = st.render(st.items[k].expr)
                st.items[k].alias = shown^
                st.items[k].has_alias = True

    # Validate how each vector aggregate node is used: either as a top-level SelectItem (returning VECTOR) or inside `agg(v)[const_int]`.
    var extract_parents = List[Int]()
    var extract_spec = List[Int]()
    var extract_null = List[Bool]()
    var extract_idx = List[Int]()
    for p in range(len(st.exprs)):
        ref px = st.exprs[p]
        if px.kind == X_CALL and px.text == "ARRAY_EXTRACT" and len(px.items) == 2:
            var a0 = px.items[0]
            if a0 < len(node_to_spec) and node_to_spec[a0] >= 0:
                var ci = _parse_const_idx(st, px.items[1])
                if not ci[0]:
                    raise _err(st, px.items[1], "subscript of a VECTOR aggregate must be a constant integer")
                extract_parents.append(p)
                extract_spec.append(node_to_spec[a0])
                extract_null.append(ci[1])
                extract_idx.append(ci[2])

    var top_vec_item = List[Int]()
    var top_vec_spec = List[Int]()
    for k in range(len(st.items)):
        if not st.items[k].star and st.items[k].expr < len(node_to_spec) and node_to_spec[st.items[k].expr] >= 0:
            if st.distinct:
                raise _err(st, st.items[k].expr, "SELECT DISTINCT on a VECTOR aggregate is not supported")
            top_vec_item.append(k)
            top_vec_spec.append(node_to_spec[st.items[k].expr])

    # Check no bare vector aggregate node sits inside any other expression (e.g. HAVING avg(v) > 0 or ORDER BY avg(v)).
    var allowed_bare = List[Bool](length=len(st.exprs), fill=False)
    for k in top_vec_item:
        allowed_bare[st.items[k].expr] = True
    for p in extract_parents:
        allowed_bare[st.exprs[p].items[0]] = True
    var roots = List[Int]()
    for it in st.items:
        if not it.star:
            roots.append(it.expr)
    if st.where >= 0:
        var wnodes = List[Int]()
        _walk(st, st.where, wnodes)
        for wn in wnodes:
            if wn < len(node_to_spec) and node_to_spec[wn] >= 0:
                raise _err(st, wn, "aggregate function `" + lower_ascii(st.exprs[wn].text) + "` is not allowed in WHERE")
    for ge in st.group_by:
        roots.append(ge)
    if st.having >= 0:
        roots.append(st.having)
    for oi in st.order_by:
        roots.append(oi.expr)
    for rt in roots:
        var sub = List[Int]()
        _walk(st, rt, sub)
        for u in sub:
            if u < len(node_to_spec) and node_to_spec[u] >= 0 and not allowed_bare[u]:
                raise _err(st, u, "VECTOR aggregate `" + st.render(u) + "` returns a VECTOR: select it directly, index an element (`" +
                           st.render(u) + "[1]`), or pass a scalar subquery to dot(..., (SELECT ...))")

    # HAVING and ORDER BY may name a select item by its alias or number: a VECTOR has no order and no truth, and the item is rewritten to a
    # row id below, so say no here.
    if st.having >= 0:
        _refuse_vector_alias(st, st.having, top_vec_item)
    for oi in st.order_by:
        ref ox = st.exprs[oi.expr]
        if ox.kind == X_INT and not ox.flag:
            for k in top_vec_item:
                if k + 1 == Int(parse_number(ox.text).value):
                    raise _vector_item_err(st, oi.expr, k)
        _refuse_vector_alias(st, oi.expr, top_vec_item)

    # Filter rows via WHERE.
    var notes = List[String]()
    var kk = _keep_from_where(cat0, st, base, -1, text, planner, opts, notes)
    var keep = kk[0].copy()
    var n = t.rows()
    var has_keep = len(keep) > 0

    # Partition kept rows into groups and identify each group's minimum row index (`rep_row == MIN(__vrow_id)`).
    var group_rows = List[List[Int]]()
    var group_reps = List[Int]()
    var rep_to_gid = Dict[Int, Int]()

    if len(st.group_by) == 0:
        var all_kept = List[Int]()
        for r in range(n):
            if not has_keep or (keep[r >> 3] >> UInt8(r & 7)) & 1 == 1:
                all_kept.append(r)
        var rep = all_kept[0] if len(all_kept) > 0 else -1
        group_rows.append(all_kept^)
        group_reps.append(rep)
        if rep >= 0:
            rep_to_gid[rep] = 0
    elif len(st.group_by) == 1 and st.exprs[st.group_by[0]].kind == X_COL:
        var gcol = _resolve_col_single(st, base, st.group_by[0])
        if base.kind(gcol) == VECTOR:
            raise _err(st, st.group_by[0], "GROUP BY a VECTOR column is not supported")
        var lay_arc = _group_layout(base, gcol)
        ref lay = lay_arc[]
        for g in range(lay.n_groups):
            var grows = List[Int]()
            var rep = -1
            for j in range(Int(lay.offs[g]), Int(lay.offs[g + 1])):
                var r = Int(lay.order[j])
                if not has_keep or (keep[r >> 3] >> UInt8(r & 7)) & 1 == 1:
                    if rep < 0 or r < rep:
                        rep = r
                    grows.append(r)
            if rep >= 0:
                rep_to_gid[rep] = len(group_rows)
                group_reps.append(rep)
                group_rows.append(grows^)
    else:
        # Multi-column or expression GROUP BY: evaluate group keys on kept rows via the SQL engine.
        var gcat = Catalog()
        var gsh = _shadow_without_vecs(base)
        var gseq = 0
        var rid_nm = _unused_col_name(gsh, gseq, "__vrid_")
        var rid_c = gsh.add_column(rid_nm, INT)
        for r in range(n):
            gsh.append(rid_c, Int64(r))
        gcat.add_table(catalog.sources[si].name, gsh^.share())
        var ks = SqlStatement(st.text)
        ks.exprs = st.exprs.copy()
        ks.table = catalog.sources[si].name
        ks.table_alias = st.table_alias
        ks.table_line = st.table_line
        ks.table_col = st.table_col
        ks.where = st.where
        ks.exprs.append(SqlExpr(X_COL, rid_nm, String(), -1, -1, -1, List[Int](), False, st.table_line, st.table_col))
        ks.items.append(SelectItem(len(ks.exprs) - 1, rid_nm, True, st.table_line, st.table_col))
        for gi in range(len(st.group_by)):
            ks.items.append(SelectItem(st.group_by[gi], "__gk_" + String(gi), True, st.table_line, st.table_col))
        var kb = bind_statement(gcat, ks^, text)
        var ko = opts.copy()
        ko.device = CPU
        var kr = run_sql(gcat, kb, planner, ko)
        ref kt = kr.table
        var key_map = Dict[String, Int]()
        for rr in range(kt.rows()):
            var orig_r = Int(kt.get(0, rr))
            var kstr = String()
            for kc in range(1, kt.columns()):
                if kt.is_null(kc, rr):
                    kstr += "N;"
                elif kt.kind(kc) == FLOAT:
                    kstr += "F" + String(float_key(kt.get(kc, rr))) + ";"
                else:
                    kstr += "V" + String(kt.get(kc, rr)) + ";"
            var gid = key_map.get(kstr, -1)
            if gid < 0:
                gid = len(group_rows)
                key_map[kstr] = gid
                group_rows.append(List[Int]())
                group_reps.append(orig_r)
            else:
                if orig_r < group_reps[gid]:
                    group_reps[gid] = orig_r
            group_rows[gid].append(orig_r)
        for gid in range(len(group_reps)):
            rep_to_gid[group_reps[gid]] = gid

    # Compute each spec's result vector per group.
    var G = len(group_rows)
    var res_valid = List[List[Bool]]()
    var res_vecs = List[List[Float32]]()
    for s_idx in range(len(specs)):
        var dim = specs[s_idx].dim
        var v_ok = List[Bool](length=G, fill=False)
        var v_flat = List[Float32](length=G * dim, fill=0)
        for gid in range(G):
            var ans = _compute_vec_agg_for_group(t, specs[s_idx], group_rows[gid])
            v_ok[gid] = ans[0]
            if ans[0]:
                for d in range(dim):
                    v_flat[gid * dim + d] = ans[1][d]
        res_valid.append(v_ok^)
        res_vecs.append(v_flat^)

    # Build the shadow table for the outer SQL execution: `__vrow_id` (`0 .. n-1`) plus one column per `agg(v)[const_int]`.
    var sh_tbl = _shadow_without_vecs(base)
    var seq = 0
    var row_id_col_name = _unused_col_name(sh_tbl, seq, "__vrow_")
    var rc_idx = sh_tbl.add_column(row_id_col_name, INT)
    for r in range(n):
        sh_tbl.append(rc_idx, Int64(r))

    var elem_col_names = List[String]()
    for ep_i in range(len(extract_parents)):
        var s_idx = extract_spec[ep_i]
        var dim = specs[s_idx].dim
        var is_null_i = extract_null[ep_i]
        var idx_v = extract_idx[ep_i]
        var d = -1
        if not is_null_i:
            if idx_v >= 1 and idx_v <= dim:
                d = idx_v - 1
            elif idx_v < 0 and -idx_v <= dim:
                d = dim + idx_v
        var enm = _unused_col_name(sh_tbl, seq, "__velem_")
        var ec = Column(enm, FLOAT, F32_COLUMN)
        for r in range(n):
            var gid = rep_to_gid.get(r, -1)
            if gid >= 0 and d >= 0 and res_valid[s_idx][gid]:
                ec.push(float_bits(Float64(res_vecs[s_idx][gid * dim + d])), True)
            else:
                ec.push(0, False)
        sh_tbl.cols.append(ec^)
        sh_tbl.by_name[enm] = len(sh_tbl.cols) - 1
        elem_col_names.append(enm)

    # Rewrite `st` to replace `agg(v)[idx]` with `MIN(__velem_k)` and top-level `agg(v)` items with `MIN(__vrow_id)`.
    var shown_qual = st.table_alias if st.table_alias.byte_length() > 0 else String()
    for ep_i in range(len(extract_parents)):
        var pnode = extract_parents[ep_i]
        var ln = st.exprs[pnode].line
        var cl = st.exprs[pnode].col
        st.exprs.append(SqlExpr(X_COL, elem_col_names[ep_i], shown_qual, -1, -1, -1, List[Int](), False, ln, cl))
        var args = List[Int]()
        args.append(len(st.exprs) - 1)
        st.exprs[pnode] = SqlExpr(X_CALL, "MIN", String(), 0, -1, -1, args^, False, ln, cl)

    for tv_i in range(len(top_vec_item)):
        var ik = top_vec_item[tv_i]
        var ln = st.items[ik].line
        var cl = st.items[ik].col
        st.exprs.append(SqlExpr(X_COL, row_id_col_name, shown_qual, -1, -1, -1, List[Int](), False, ln, cl))
        var args = List[Int]()
        args.append(len(st.exprs) - 1)
        st.exprs.append(SqlExpr(X_CALL, "MIN", String(), 0, -1, -1, args^, False, ln, cl))
        st.items[ik].expr = len(st.exprs) - 1

    var cat2 = catalog.copy()
    cat2.add_table(catalog.sources[si].name, sh_tbl^.share())
    var bq = bind_statement(cat2, st^, text)
    var o2 = opts.copy()
    o2.device = CPU
    o2.device_table = None
    var r = run_sql(cat2, bq, planner, o2)

    # Splice computed VECTOR(dim) columns into `r.table` for top-level vector aggregate items.
    var ungrouped = len(bq.keys) == 0
    for tv_i in range(len(top_vec_item)):
        var oc = top_vec_item[tv_i]
        var s_idx = top_vec_spec[tv_i]
        var dim = specs[s_idx].dim
        var vcol_out = Column(r.table.cols[oc].name, VECTOR, 0, dim)
        for rr in range(r.table.rows()):
            var gid = 0 if ungrouped else (rep_to_gid.get(Int(r.table.get(oc, rr)), -1) if not r.table.is_null(oc, rr) else -1)
            if gid >= 0 and gid < G and res_valid[s_idx][gid]:
                vcol_out.push(0, True)
                for d in range(dim):
                    vcol_out.vecs.append(res_vecs[s_idx][gid * dim + d])
            else:
                vcol_out.push(0, False)
                for _ in range(dim):
                    vcol_out.vecs.append(Float32(0))
        r.table.cols[oc] = vcol_out^
    r.table.check()
    for nt in notes:
        r.notes.append(nt)
    r.notes.append("vector: element-wise aggregate (" + String(len(specs)) + " expression(s))")
    r.ms = Float64(perf_counter_ns() - t0) / 1e6
    return r^
