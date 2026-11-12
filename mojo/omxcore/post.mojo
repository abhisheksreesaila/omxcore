"""The stage after aggregation (F-152): HAVING, the select list, ORDER BY and LIMIT as a row query over the groups.

Aggregation leaves one row per group: the group keys and the aggregates' values. What the query does with them next is the same
thing a row query does with a table's rows, so the executor runs it the same way: the groups become a small Table (`groups`),
the post-aggregate expressions (`BoundQuery.pexprs`, whose leaves are `B_KEY` and `B_AGG`) are rewritten as ordinary expressions
over its columns, HAVING becomes the WHERE, and the select list, ORDER BY, OFFSET and LIMIT run through `rows.mojo` (the kernel
program, the materialize sink, the stable radix sort or the top-k heaps). There is no second expression evaluator.

FLOAT values (AVG, `/`) are float registers in the program. An integer or decimal leaf that meets a FLOAT is read from a shadow
column (its value converted to a double here, exactly as DuckDB casts it), so an aggregate past 2^53 does not stop the kernel's
integer-to-float conversion.
"""
from .table import Table, SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT
from .bind import (decimal_to_float, BoundQuery, BExpr, SqlSource, SortKey, B_COL, B_LIT, B_KEY, B_AGG, B_ADD, B_SUB, B_MUL, B_DIV, B_CMP, B_NEG, B_I2F, B_WLIT, F_SUM)
from .plan import build_plan
from .planner import RulePlanner, PlannerOptions, commas, Stats, plan_sinks
from .sqlprog import DictAccess
from .sqleval import ValCol, float_bits
from .exec import _put_column, _inputs, make_stats
from .rows import prepare_rows, execute_rows
from .query import OVERFLOW_MESSAGE
from .wide import wide_to_float
from .postwide import WideRewrite, wide_prepass, fix_wide


comptime LAZY_MIN_GROUPS = 4096


def _refs_of(q2: BoundQuery, node: Int) -> Int:
    """How many places read expression `node`: other expressions, the select list, ORDER BY, WHERE."""
    var c = 0
    for i in range(len(q2.rexprs)):
        ref x = q2.rexprs[i]
        if x.a == node:
            c += 1
        if x.b == node:
            c += 1
        for it in x.items:
            if it == node:
                c += 1
    for o in q2.routs:
        if o == node:
            c += 1
    for k in q2.rorder:
        if k.expr == node:
            c += 1
    if q2.where == node:
        c += 1
    return c


def _is_number(kind: Int) -> Bool:
    return kind == INT.value or kind == DECIMAL.value


struct _Shadows(Movable):
    var of_col: List[Int]            # the groups' column that is shadowed
    var node: List[Int]              # the expression node reading its shadow

    def __init__(out self):
        self.of_col = List[Int]()
        self.node = List[Int]()


def _shadow(mut q2: BoundQuery, mut sh: _Shadows, ncols: Int, operand: Int) -> Int:
    """The node to read for `operand` in a FLOAT context (after aggregation the binder leaves integers and decimals unconverted): for a leaf
    holding an integer or decimal, a FLOAT column holding the same number converted to a double; for another integer or decimal expression, the
    kernel's conversion (`B_I2F`); a FLOAT is read as it is."""
    var leaf = q2.rexprs[operand].copy()
    if not _is_number(leaf.kind):
        return operand
    if leaf.op != B_COL:                                          # an expression: the program converts it (float(v) / 10^scale)
        q2.rexprs.append(BExpr(B_I2F, FLOAT.value, 0, operand, -1, Int64(leaf.scale), "", leaf.line, leaf.col))
        return len(q2.rexprs) - 1
    var col = Int(leaf.value)
    for i in range(len(sh.of_col)):
        if sh.of_col[i] == col:
            return sh.node[i]
    var at = ncols + len(sh.of_col)
    q2.rexprs.append(BExpr(B_COL, FLOAT.value, 0, -1, -1, Int64(at), leaf.text, leaf.line, leaf.col))
    sh.of_col.append(col)
    sh.node.append(len(q2.rexprs) - 1)
    return len(q2.rexprs) - 1


def _reads_wide_literal(q: BoundQuery) -> Bool:
    """A constant past int64 among the expressions the stage evaluates (HAVING, the select list, ORDER BY). F-220: a comparison with a finer constant is
    rewritten to a 64-bit one at bind time, which leaves the wide node behind with nothing reading it (or still read elsewhere: an alias, BETWEEN)."""
    var seen = List[Bool](length=len(q.pexprs), fill=False)
    var todo = List[Int]()
    if q.having >= 0:
        todo.append(q.having)
    for o in q.outputs:
        todo.append(o)
    for k in q.order:
        todo.append(k.expr)
    while len(todo) > 0:
        var e = todo.pop()
        if e < 0 or e >= len(q.pexprs) or seen[e]:
            continue
        seen[e] = True
        ref x = q.pexprs[e]
        if x.op == B_WLIT:
            return True
        todo.append(x.a)
        todo.append(x.b)
        for i in x.items:
            todo.append(i)
    return False


def run_post(q: BoundQuery, keys: List[ValCol], aggs: List[ValCol], dicts: DictAccess, opts: PlannerOptions, n: Int,
             mut notes: List[String]) raises -> Table:
    """The result table of `q` from its `n` groups' key and aggregate values. F-192: the kernel's registers are int64, so a total past int64 (a wide
    SUM, or an expression over totals that passes int64) runs the stage again with `postwide.mojo` taking the expressions that read totals; the first
    try is the plain one, and only an int64 overflow (or a total that is already wide) asks for the second."""
    var wide = False
    for a in aggs:
        if a.is_wide():
            wide = True
    if _reads_wide_literal(q):                                       # (a constant past int64 is only ever read here)
        wide = True
    if not wide:
        var attempt = notes.copy()
        var failed = False
        var table = Table.empty()
        try:
            table = _run_post(q, keys, aggs, dicts, opts, n, attempt, False)
        except e:
            if String(e) != OVERFLOW_MESSAGE:
                raise e^
            failed = True
        if not failed:
            notes = attempt^
            return table^
        notes.append("stage after aggregation: a value passed int64; ran again in 128 bits")
    else:
        notes.append("stage after aggregation: in 128 bits (a total or a constant past int64)")     # F-220: say so when it starts there
    return _run_post(q, keys, aggs, dicts, opts, n, notes, True)


def _run_post(q: BoundQuery, keys: List[ValCol], aggs: List[ValCol], dicts: DictAccess, opts: PlannerOptions, n: Int,
              mut notes: List[String], wide: Bool) raises -> Table:
    var nk = len(keys)
    var ncols = nk + len(aggs)
    var q2 = BoundQuery()
    q2.rows = True
    q2.source = 0
    q2.text = q.text
    q2.line = q.line
    q2.col = q.col
    q2.rexprs = q.pexprs.copy()
    for i in range(len(q2.rexprs)):                                  # leaves: the groups' columns
        if q2.rexprs[i].op == B_KEY or q2.rexprs[i].op == B_AGG:
            var col = Int(q2.rexprs[i].value) + (nk if q2.rexprs[i].op == B_AGG else 0)
            q2.rexprs[i].op = B_COL
            q2.rexprs[i].value = Int64(col)
            if q2.rexprs[i].kind == TEXT.value:
                q2.rexprs[i].src = col
    q2.where = q.having
    q2.where_text = q.having_text
    q2.routs = q.outputs.copy()
    q2.rorder = q.order.copy()
    var rw = WideRewrite(ncols)
    if wide:
        wide_prepass(q2, nk, keys, aggs, n, rw)
    var nh = len(rw.hidden)
    var sh = _Shadows()
    for i in range(len(q2.rexprs)):                                  # numbers that meet a FLOAT are read as doubles
        var x = q2.rexprs[i].copy()
        var float_ctx = False
        if x.op == B_DIV:
            float_ctx = True
        elif (x.op == B_ADD or x.op == B_SUB or x.op == B_MUL) and x.kind == FLOAT.value:
            float_ctx = True
        elif x.op == B_CMP and (q2.rexprs[x.a].kind == FLOAT.value or q2.rexprs[x.b].kind == FLOAT.value):
            float_ctx = True
        if float_ctx:
            var a = _shadow(q2, sh, ncols + nh, x.a)
            var b = _shadow(q2, sh, ncols + nh, x.b)
            q2.rexprs[i].a = a
            q2.rexprs[i].b = b
    q2.out_names = q.out_names.copy()
    q2.out_text = q.out_text.copy()
    q2.order_text = q.order_text.copy()
    q2.limit = q.limit
    q2.offset = q.offset
    # F-202: with ORDER BY ... LIMIT over many groups, a TEXT key that the select list only passes through is not put into the groups' table (its dictionary
    # would take every group's word, 380,000 of them for TPC-H Q10, to keep 20): a placeholder travels, with the group's number, and the words of the
    # rows that survive are looked up afterwards
    var lazy = List[Int](length=len(q2.routs), fill=-1)              # per output: the TEXT key it passes through
    var n_lazy = 0
    if not wide and q.limit >= 0 and len(q.order) > 0 and q.having < 0 and n >= LAZY_MIN_GROUPS:
        for o in range(len(q2.routs)):
            var node = q2.routs[o]
            if q2.rexprs[node].op == B_COL and q2.rexprs[node].kind == TEXT.value and Int(q2.rexprs[node].value) < nk and _refs_of(q2, node) == 1:
                var readers = 0                                      # (another node reading the same key, such as ORDER BY's own, makes it needed)
                for i in range(len(q2.rexprs)):
                    if q2.rexprs[i].op == B_COL and q2.rexprs[i].value == q2.rexprs[node].value:
                        readers += 1
                if readers == 1:
                    lazy[o] = Int(q2.rexprs[node].value)
                    n_lazy += 1
    var is_lazy_key = List[Bool](length=nk, fill=False)
    for o in range(len(lazy)):
        if lazy[o] >= 0:
            is_lazy_key[lazy[o]] = True
    # the groups as a table
    var g = Table.empty()
    for k in range(nk):
        if is_lazy_key[k]:
            var ph = ValCol(TEXT.value, 0, n)
            ph.nul = List[UInt8](length=n, fill=1)
            _put_column(g, "k" + String(k), ph, dicts)
        else:
            _put_column(g, "k" + String(k), keys[k], dicts)
    for a in range(len(aggs)):
        _put_column(g, "a" + String(a), aggs[a], dicts)
    for h in range(nh):
        _put_column(g, "w" + String(h), rw.hidden[h], dicts)
    for s in range(len(sh.of_col)):
        var src_col = sh.of_col[s]
        var v = keys[src_col].copy() if src_col < nk else aggs[src_col - nk].copy()
        var f = ValCol(FLOAT.value, 0, v.n())
        var of_sum = src_col >= nk and q.aggs[src_col - nk].func == F_SUM and not q.aggs[src_col - nk].hol      # F-192: DuckDB's SUM is a DECIMAL(38) / HUGEINT, cast by its own rule
        for i in range(v.n()):
            if v.is_null(i):
                f.v[i] = 0
            elif of_sum:
                f.v[i] = float_bits(wide_to_float(v.wide_at(i), v.scale))
            else:
                f.v[i] = float_bits(decimal_to_float(v.v[i], v.scale))
        f.nul = v.nul.copy()
        _put_column(g, "f" + String(s), f, dicts)
    if g.columns() == 0:                                             # no key and no aggregate (`SELECT 1 HAVING true`): the rows of a table with no column are none, so a column carries the groups
        _put_column(g, "n", ValCol(INT.value, 0, n), dicts)
    var gi_col = -1
    if n_lazy > 0:                                                   # the group's number, as one more output
        var gi = ValCol(INT.value, 0, n)
        for i in range(n):
            gi.v[i] = Int64(i)
        gi_col = g.columns()
        _put_column(g, "gi", gi, dicts)
        q2.rexprs.append(BExpr(B_COL, INT.value, 0, -1, -1, Int64(gi_col), "gi", 0, 0))
        q2.routs.append(len(q2.rexprs) - 1)
        q2.out_names.append("gi")
        q2.out_text.append("gi")
    var shared = g^.share()
    var src = SqlSource("groups", shared)
    var dicts2 = DictAccess(shared, None, List[List[String]]())
    var st = make_stats(src, q2, dicts2, True)
    var plan = RulePlanner().plan(q2, st, opts)
    var lp2 = build_plan(q2, "groups")
    plan_sinks(lp2, q2, st, opts, plan)
    var inp = _inputs(src, q2, True)
    var scratch = List[String]()
    var stage = prepare_rows(src, q2, plan, dicts2, inp, scratch, False)
    var table = execute_rows(src, q2, plan, opts, dicts2, scratch, inp, stage^, True)
    if wide:
        fix_wide(table, q2, rw)
    if n_lazy > 0:
        var gcol = table.columns() - 1
        for o in range(len(lazy)):
            if lazy[o] < 0:
                continue
            ref kv = keys[lazy[o]]
            var vals = List[Int64]()
            var valid = List[Bool]()
            for r in range(table.rows()):
                var at = Int(table.get(gcol, r))
                if kv.is_null(at):
                    vals.append(0)
                    valid.append(False)
                else:
                    vals.append(Int64(table.add_word(o, dicts.word(kv.src, Int(kv.v[at])))))
                    valid.append(True)
            table.cols[o].values = List[Int64]()
            table.cols[o].validity = List[UInt8]()
            table.cols[o].nulls = 0
            for r in range(len(vals)):
                table.cols[o].push(vals[r], valid[r])
        var dropped = table.cols.pop()
        _ = table.by_name.pop(dropped.name)
    var selected = n
    for note in scratch:
        if note.startswith("rows: ") and " rows selected" in note:
            var digits = String()
            for b in String(note[byte=6:]).as_bytes():
                if UInt8(48) <= b <= UInt8(57):
                    digits += chr(Int(b))
                elif b != UInt8(44):
                    break
            if digits.byte_length() > 0:
                selected = Int(digits)
    if len(q.order) > 0:
        if plan.top_k > 0:
            notes.append("order: top-" + commas(plan.top_k) + " by per-worker heaps over " + commas(n) + " groups")
        else:
            notes.append("order: sorted " + commas(selected) + " groups by " + String(len(q.order)) + (" key" if len(q.order) == 1 else " keys") +
                         " (stable radix passes)")
    if q.having >= 0 and plan.top_k == 0:
        notes.append("having: " + commas(selected) + " of " + commas(n) + " groups kept")
    return table^
