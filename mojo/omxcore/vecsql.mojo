"""Nearest-k in SQL (F-225): `ORDER BY dot(v, ?) DESC LIMIT k` over a VECTOR column, run by VectorIndex's kernels.

    SELECT id, dot(v, ?) AS s FROM t WHERE robot = 'aloha' ORDER BY s DESC LIMIT 10          -- rows (VEC_ROWS)
    SELECT episode, max(dot(v, ?)) AS s FROM t WHERE ... GROUP BY episode ORDER BY s DESC LIMIT 5   -- each group's best row (VEC_GROUP_MAX)

The query vector is a bound parameter (`sql_params(catalog, text, params)`: a float32 list per `?`, in the order the `?`s are written).
`run_plain` hands a statement that calls dot() here before binding. The steps, each the engine's own machinery:
1. WHERE (on ordinary columns, anything the engine filters) runs as a row query with F-205's flags: one byte a row, no rows
   copied; with the vector column's validity it becomes the row bitmap the search masks with (a NULL vector never answers).
2. The search: `search_host` (CPU, SIMD) or `search_device` / `search_device_grouped` (the GPU: one warp a row, bitonic top-k), over
   the column's own float32 buffer (no copy on the CPU; on the GPU a DeviceTable's upload when one is attached, else one upload
   for the query). Ties go to the lower row (group); k is at most VEC_MAX_K (512).
3. The select list: the k rows (one representative row a group) are gathered with their scores and run as an ordinary query over
   them, so any expression of ordinary columns works and `dot(v, ?)` / `max(dot(v, ?))` is the score; a bare VECTOR column (or `*`)
   comes back as a VECTOR column.
EXPLAIN says which unit, filter and device ran. Shapes outside these raise a clear error naming what is supported.
"""
from std.collections import Dict
from std.time import perf_counter_ns
from max.gpu.host import DeviceContext
from .table import Table, SharedTable, Column, INT, TEXT, FLOAT, VECTOR, take_rows
from .sql import (SqlStatement, SqlExpr, SelectItem, OrderItem, sql_error, lower_ascii, X_COL, X_CALL, X_PARAM, X_INT, X_CAST, X_SUBIN, X_IN_Q, X_EXISTS,
                  X_EXISTS_Q, X_SCALAR_Q, EXPLAIN_NONE, SET_NONE, parse_query)
from .bind import Catalog, SRC_TABLE, SRC_FRAME, SRC_SCAN, bind_statement, DOT_REFUSAL
from .planner import Planner, PlannerOptions, RulePlanner, commas
from .query import CPU, GPU, AUTO
from .gpu import HAS_GPU, NO_GPU_MESSAGE, gpu_available, DeviceTable
from .vector import (Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_MAX_K, search_host, search_device, search_device_grouped, upload_vectors, check_query)
from .vgroups import GroupLayout
from .holistic import float_key
from .kernels._fpenv import core_count, par_n
from std.bit import pop_count
from std.memory import ArcPointer
from .sqlexec import SqlResult, run_sql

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
    var score: Int                   # the node that becomes the score: the dot (rows) or the max() around it (groups)
    var vcol: Int                    # the VECTOR column (in the source table)
    var param: Int                   # the parameter's number
    var unit: Int
    var gcol: Int                    # VEC_GROUP_MAX: the GROUP BY column (source table), -1 otherwise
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
    if x.kind == X_CALL:                                            # a: 1 for (*), c: a window: not expressions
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
           name == "QUANTILE_DISC" or name == "STDDEV" or name == "STDDEV_SAMP" or name == "STDDEV_POP" or name == "VARIANCE" or name == "VAR_SAMP" or name == "VAR_POP"


def _walk(st: SqlStatement, e: Int, mut out: List[Int]):
    """Every node under (and including) e."""
    if e < 0:
        return
    out.append(e)
    for k in _kids(st.exprs[e]):
        _walk(st, k, out)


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
    if grouped:
        if not (tx.kind == X_CALL and tx.text == "MAX" and len(tx.items) == 1 and st.exprs[tx.items[0]].kind == X_CALL and st.exprs[tx.items[0]].text == "DOT"):
            raise _err(st, oe, "nearest-k per group ranks by max(dot(v, ?)): ORDER BY max(dot(v, ?)) DESC (or its alias) with GROUP BY one column")
        sh.score = target
        sh.dot = tx.items[0]
        sh.unit = VEC_GROUP_MAX
    else:
        if not (tx.kind == X_CALL and tx.text == "DOT"):
            raise _err(st, oe, DOT_REFUSAL)
        sh.dot = target
        sh.score = target
    if not st.order_by[0].desc:
        raise _err(st, oe, "nearest-k ranks the highest dot product first: ORDER BY dot(v, ?) DESC (ascending is not supported)")
    if st.limit < 1:
        raise _err(st, oe, "nearest-k needs LIMIT k (1 .. " + String(VEC_MAX_K) + ")")
    sh.offset = st.offset
    sh.k = st.limit + st.offset
    if sh.k > VEC_MAX_K:
        raise _err(st, oe, "nearest-k takes at most " + String(VEC_MAX_K) + " rows (LIMIT + OFFSET), found " + String(sh.k))
    # dot(column, ?) or dot(?, column)
    ref dx = st.exprs[sh.dot]
    if len(dx.items) != 2:
        raise _err(st, sh.dot, "dot() takes two arguments, a VECTOR column and a parameter `?`, found " + String(len(dx.items)))
    var ce = -1
    var pe = -1
    for a in dx.items:
        if st.exprs[a].kind == X_COL:
            ce = a
        elif st.exprs[a].kind == X_PARAM:
            pe = a
    if ce < 0 or pe < 0:
        raise _err(st, sh.dot, "dot() takes a VECTOR column and a parameter `?` (the query vector): dot(v, ?)")
    var cname = st.exprs[ce].text
    var qual = st.exprs[ce].text2
    if qual.byte_length() > 0:                                       # dot(x.v, ?): x names the table (its alias, or its name when it has none)
        var shown = st.table_alias if st.table_alias.byte_length() > 0 else st.table
        if lower_ascii(qual) != lower_ascii(shown):
            raise _err(st, ce, "no table `" + qual + "` in FROM (the query reads `" + shown + "`)")
    var c = -1
    for i in range(t.columns()):
        if lower_ascii(t.name(i)) == lower_ascii(cname):
            c = i
    if c < 0:
        raise _err(st, ce, "column `" + cname + "` not found in table `" + st.table + "`")
    if t.kind(c) != VECTOR:
        raise _err(st, ce, "dot(): column `" + t.name(c) + "` is " + String(t.kind(c)) + ", not a VECTOR")
    sh.vcol = c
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
            var same = len(st.exprs[i].items) == 2
            if same:
                for j in range(2):
                    ref a = st.exprs[st.exprs[i].items[j]]
                    ref b = st.exprs[dx.items[j]]
                    if a.kind != b.kind or lower_ascii(a.text) != lower_ascii(b.text):
                        same = False
                    elif a.kind == X_PARAM and a.a != b.a and not (a.a < len(params) and params[a.a] == params[b.a]):
                        same = False                        # (two `?`s with the same vector are one search)
            if not same:
                raise _err(st, i, "nearest-k runs one search: every dot() of the query must be the ORDER BY's (" + st.render(sh.dot) + ")")
    if grouped:
        if len(st.group_by) != 1 or st.exprs[st.group_by[0]].kind != X_COL:
            raise _err(st, st.group_by[0], "nearest-k per group takes GROUP BY one column")
        var gname = st.exprs[st.group_by[0]].text
        for i in range(t.columns()):
            if lower_ascii(t.name(i)) == lower_ascii(gname):
                sh.gcol = i
        if sh.gcol < 0:
            raise _err(st, st.group_by[0], "column `" + gname + "` not found in table `" + st.table + "`")
        if t.kind(sh.gcol) == VECTOR:
            raise _err(st, st.group_by[0], "GROUP BY a VECTOR column is not supported")
        if st.having >= 0:
            raise _err(st, st.having, "nearest-k per group does not take HAVING yet")
    return sh^


def _keep_from_where[P: Planner](catalog: Catalog, st: SqlStatement, t: SharedTable, vcol: Int, text: String, planner: P, opts: PlannerOptions,
                                 mut notes: List[String]) raises -> Tuple[List[UInt8], Int]:
    """The row bitmap of the rows a search may answer: WHERE (the engine's filter, F-205 flags) and a non-NULL vector. Empty: every row."""
    var n = t.rows()
    var keep = List[UInt8]()
    var valid = t._table[].cols[vcol].validity.copy()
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
        var q = bind_statement(catalog, fs^, text)
        q.keep_flags = True
        var flags = List[UInt8](length=max(n, 1), fill=0)
        var o2 = opts.copy()
        o2.device = CPU
        o2.keep_at = Int(flags.unsafe_ptr())
        var mut_cat = catalog.copy()
        var r = run_sql(mut_cat, q, planner, o2)
        for nt in r.notes:
            notes.append("filter: " + nt)
        var bk = _bits_from_flags(flags, n, valid)
        _ = flags^
        return bk^
    if len(valid) > 0:
        var kept = _count_bits(valid, n)
        return (valid^, kept)
    return (keep^, n)


def where_mask(catalog: Catalog, table: String, where: String, opts: PlannerOptions = PlannerOptions()) raises -> List[UInt8]:
    """F-237: the rows of catalog table `table` where the SQL boolean `where` holds, as a row bitmap (Arrow layout: bit i of byte
    i // 8; a NULL condition is false), by the engine's own filter (F-205's flags: one byte a row, no row copied), the same path a
    nearest-k query's WHERE takes. `where` is one condition over the table's columns, as after `WHERE` (any expression the engine
    filters with: comparisons, LIKE, IN lists, AND / OR / NOT, functions); a subquery, a second statement or a clause after it is
    refused (the text is the caller's, so it can only narrow this one table). An empty table gives an empty bitmap."""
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
    var b = bind_statement(catalog, st^, text)
    b.keep_flags = True
    var flags = List[UInt8](length=n, fill=0)
    var o2 = opts.copy()
    o2.device = CPU
    o2.keep_at = Int(flags.unsafe_ptr())
    var mut_cat = catalog.copy()
    _ = run_sql(mut_cat, b, RulePlanner(), o2)
    var bk = _bits_from_flags(flags, n, List[UInt8]())
    _ = flags^
    return bk[0].copy()


def _count_bits(bits: List[UInt8], n: Int) -> Int:
    var full = n // 8
    var c = 0
    for b in range(full):
        c += Int(pop_count(bits[b]))
    if n & 7 != 0:
        c += Int(pop_count(bits[full] & ((UInt8(1) << UInt8(n & 7)) - 1)))
    return c


def _bits_from_flags(flags: List[UInt8], n: Int, valid: List[UInt8]) -> Tuple[List[UInt8], Int]:
    """The filter's flags (a byte a row) as a row bitmap ANDed with the validity, and its count: one pass, a thread per slice of bytes
    (F-225 review: two serial passes were 13 ms of a 15 ms query over 2M rows)."""
    var nb = (n + 7) // 8
    var keep = List[UInt8](length=max(nb, 1), fill=0)
    var tasks = max(1, min(core_count(), nb // 8192))
    var cnt = List[Int](length=tasks, fill=0)
    var f_a = Int(flags.unsafe_ptr())
    var k_a = Int(keep.unsafe_ptr())
    var v_a = Int(valid.unsafe_ptr()) if len(valid) > 0 else 0
    var c_a = Int(cnt.unsafe_ptr())

    def work(t: Int) {imm}:
        var lo = nb * t // tasks
        var hi = nb * (t + 1) // tasks
        var fp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=f_a)
        var kp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=k_a)
        var vp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=v_a)
        var c = 0
        for b in range(lo, hi):
            var byte = UInt8(0)
            var r0 = b * 8
            for j in range(min(8, n - r0)):
                if fp[r0 + j] != 0:
                    byte |= UInt8(1) << UInt8(j)
            if v_a != 0:
                byte &= vp[b]
            kp[b] = byte
            c += Int(pop_count(byte))
        UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=c_a)[t] = c

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)
    var kept = 0
    for t in range(tasks):
        kept += cnt[t]
    _ = cnt^
    if nb == 0:
        keep = List[UInt8]()
    return (keep^, kept)


def _group_layout(t: SharedTable, c: Int) raises -> ArcPointer[GroupLayout]:
    """The groups of GROUP BY column c (vgroups.mojo): built on the first query and kept with the table, so later queries reuse them."""
    var hit = t._table[].groups[].find(c)
    if hit and len(hit.value()[].ids) == t.rows():
        return hit.value()
    if hit:                                                          # (a shared table never changes: built fresh, not kept, if one did)
        return ArcPointer(_build_groups(t, c))
    return t._table[].groups[].put(c, _build_groups(t, c))


def _build_groups(t: SharedTable, c: Int) raises -> GroupLayout:
    """A dense id per row for column c, first seen first; NULL is a group of its own; a FLOAT's -0.0 and 0.0 are one group and every NaN one
    (`float_key`, as the engine's GROUP BY). Keys in a range up to a few times the row count are looked up in an array, others in a Dict."""
    if t.is_wide(c):
        raise Error("nearest-k per group: GROUP BY a DECIMAL column holding values past int64 (`" + t.name(c) + "`) is not supported yet")
    var n = t.rows()
    var vals = t.values(c)
    var validity = t._table[].cols[c].validity.copy()
    var nullable = len(validity) > 0
    var is_float = t.kind(c) == FLOAT
    var ids = List[Int32](length=n, fill=0)
    var lo = Int64.MAX
    var hi = Int64.MIN
    for r in range(n):
        if nullable and (validity[r >> 3] >> UInt8(r & 7)) & 1 == 0:
            continue
        var v = float_key(vals[r]) if is_float else vals[r]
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
            var v = float_key(vals[r]) if is_float else vals[r]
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
            var v = float_key(vals[r]) if is_float else vals[r]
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
            raise Error(NO_GPU_MESSAGE if not HAS_GPU else "device GPU: no GPU found")
        return (GPU, "the attached DeviceTable's vectors" if attached else "vectors uploaded for this query (attach a DeviceTable to keep them on the GPU)")
    if attached and gpu_available():
        return (GPU, "AUTO: the attached DeviceTable's vectors")
    if gpu_available() and t.rows() >= opts.gpu_min_rows:
        return (GPU, "AUTO: " + _commas(t.rows()) + " rows, vectors uploaded for this query")
    return (CPU, "AUTO: " + _commas(t.rows()) + " rows (the GPU is used from " + _commas(opts.gpu_min_rows) + " rows, or with a DeviceTable attached)")


def _search(t: SharedTable, sh: _Shape, q: List[Float32], keep: List[UInt8], layout: Optional[ArcPointer[GroupLayout]], device: Int,
            opts: PlannerOptions) raises -> List[Hit]:
    var n = t.rows()
    var dim = t.dim(sh.vcol)
    var data = t._table[].cols[sh.vcol].vecs.unsafe_ptr()
    var grouped = sh.unit == VEC_GROUP_MAX
    if device == CPU:
        if grouped:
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
                if grouped:                                          # the groups stay on the device with the table (F-225 review)
                    ref lay = layout.value()[]
                    var gb = dt.group_buffers(sh.gcol, lay)
                    return search_device(ctx, dt.vector_address(sh.vcol), n, dim, q, sh.k, sh.unit, keep, List[UInt8](), gb[0], gb[1], gb[2],
                                         lay.n_groups)
                return search_device(ctx, dt.vector_address(sh.vcol), n, dim, q, sh.k, sh.unit, keep, List[UInt8](), 0, 0, 0, 0)
        var ctx = DeviceContext()
        var buf = upload_vectors(ctx, data, n * dim)
        var hits = List[Hit]()
        if grouped:
            ref lay = layout.value()[]
            hits = search_device_grouped(ctx, Int(buf.unsafe_ptr()), n, dim, q, sh.k, sh.unit, keep, lay.ids, lay.order, lay.offs, lay.n_groups)
        else:
            hits = search_device(ctx, Int(buf.unsafe_ptr()), n, dim, q, sh.k, sh.unit, keep, List[UInt8](), 0, 0, 0, 0)
        _ = buf^
        return hits^
    else:
        raise Error(NO_GPU_MESSAGE)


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
            if nd == sh.score:
                continue
            if x.kind == X_CALL and _is_agg(x.text):
                var inner_dot = len(x.items) == 1 and st.exprs[x.items[0]].kind == X_CALL and st.exprs[x.items[0]].text == "DOT"
                if sh.unit == VEC_ROWS:
                    raise _err(st, nd, "nearest-k returns rows, not aggregates: for the best row of each group write GROUP BY g with max(dot(v, ?))")
                if not inner_dot or x.text != "MAX":
                    raise _err(st, nd, "nearest-k per group: the select list holds the GROUP BY column and max(dot(v, ?)) (other aggregates are not supported yet)")
            if sh.unit == VEC_GROUP_MAX and x.kind == X_COL and lower_ascii(x.text) != gname:
                var inside = False                                   # (the dot's own column argument)
                for y in nodes:
                    if st.exprs[y].kind == X_CALL and st.exprs[y].text == "DOT":
                        for a in st.exprs[y].items:
                            if a == nd:
                                inside = True
                if not inside:
                    raise _err(st, nd, "column `" + x.text + "` must appear in the GROUP BY clause or be used in an aggregate function")
    # the score node (and every copy of the same dot()) becomes the score column
    for i in range(len(st.exprs)):
        var is_dot = st.exprs[i].kind == X_CALL and st.exprs[i].text == "DOT"
        if i == sh.score or (sh.unit == VEC_ROWS and is_dot) or (sh.unit == VEC_GROUP_MAX and st.exprs[i].kind == X_CALL and st.exprs[i].text == "MAX" and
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
                vec_items.append(i)
                vec_cols.append(c)
                if not items[i].has_alias:
                    items[i].alias = t.name(c)
                    items[i].has_alias = True
                st.exprs.append(SqlExpr(X_COL, RANK_COL, String(), -1, -1, -1, List[Int](), False, items[i].line, items[i].col))
                items[i].expr = len(st.exprs) - 1
    st.items = items^


def run_nearest[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """Runs a statement that calls dot(): nearest-k over one table's VECTOR column (see the module's notes)."""
    var t0 = perf_counter_ns()
    if st.has_right or len(st.extra) > 0 or len(st.subs) > 0 or st.table_kid >= 0 or st.set_op != SET_NONE or len(st.ctes) > 0:
        raise _err(st, -1, "nearest-k reads one table: no joins or subqueries in a query that calls dot() yet")
    if len(st.wins) > 0 or st.qualify >= 0:
        raise _err(st, -1, "nearest-k does not take window functions or QUALIFY")
    if st.distinct:
        raise _err(st, -1, "nearest-k does not take SELECT DISTINCT")
    if st.table_is_file:
        raise _err(st, -1, "nearest-k reads a table registered with Catalog.add_table, not a file named in FROM: read_parquet the file and add it")
    var si = catalog.find(st.table)
    if si < 0:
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
    var unit_text = String("rows: each row by dot(" + t.name(sh.vcol) + ", ?) (VEC_ROWS)") if sh.unit == VEC_ROWS else \
                    String("groups of `" + t.name(sh.gcol) + "`: each group by its best row, max(dot(" + t.name(sh.vcol) + ", ?)) (VEC_GROUP_MAX)")
    plan.append("Nearest-k (F-225): the top " + String(sh.k) + (" (OFFSET " + String(sh.offset) + ")" if sh.offset > 0 else "") +
                " by dot product, best first, ties to the lower " + ("row" if sh.unit == VEC_ROWS else "group"))
    plan.append("  source: table `" + catalog.sources[si].name + "`, " + _commas(t.rows()) + " rows, VECTOR `" + t.name(sh.vcol) + "` of " +
                String(t.dim(sh.vcol)) + " float32")
    plan.append("  unit: " + unit_text)
    plan.append("  filter: " + (("WHERE " + st.render(st.where) + " -> a row bitmap by the engine's row filter (F-205 flags, CPU)") if st.where >= 0 else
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
    var kk = _keep_from_where(catalog, st, t, sh.vcol, text, planner, opts, notes)
    var layout = Optional[ArcPointer[GroupLayout]]()
    if sh.unit == VEC_GROUP_MAX:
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
