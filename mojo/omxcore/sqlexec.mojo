"""Running SQL (F-150): `sql(catalog, text)` -> `SqlResult` holding a Table.

    var cat = Catalog()
    cat.add_table("orders", orders)              # or add_frame(name, frame), add_scan(name, scan)
    var r = sql(cat, "SELECT region, sum(revenue) FROM orders WHERE qty > 2 GROUP BY region ORDER BY 2 DESC LIMIT 5")
    r.table; r.notes; r.explain; r.ms

The steps: parse and bind (`bind.mojo`), plan from statistics (`planner.mojo`: dense or hashed groups, with the reason),
lower to one kernel program (`sqlprog.mojo`), run it over the source's chunks and merge their partial results,
then finish in the SQL way (`sqleval.mojo` for HAVING / ORDER BY / select expressions), producing an owned `Table`.

Chunks: a table is one chunk; a frame is its shared table with the changed rows masked out plus a small table of
the changed and appended rows; a scan is one chunk per row group. Each chunk's partial result (sums and counts add,
min / max combine; hashed groups merge by key) folds into one.
"""
from std.time import perf_counter_ns
from std.math import exp, log
from std.bit import count_leading_zeros
from .table import Table, SharedTable, Column, ColumnKind, ColumnView, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, TIMESTAMP, F32_COLUMN, VECTOR, COL_DT_I32, COL_DT_I64, COL_DT_U8, col_elem_bytes
from .frame import NULL_EDIT, text_ranks, _radix_order
from .job import JobCtl, STAGE_PLAN, STAGE_AGGREGATE, STAGE_FINISH      # F-175
from .query import (Program, QueryResult, _run_cpu, _run_cpu_job, _run_cpu_chunks, _run_mat, _key_from_reg0, _make_result, _merge_partial, _identity_partial, _ScanMask, _group_mask,
                    OVERFLOW_MESSAGE, overflow_message, CPU, GPU, AUTO, MAGIC, DT_F64, OP_LOAD_CONST, OP_LOADI, OP_IADD, OP_ISUB, OP_IMUL, OP_AND, OP_OR, OP_NOT, OP_SELECT,
                    OP_ISNULL, OP_IDIV, OP_IMOD, OP_IMIN, OP_IMAX, OP_ICMP, OP_AGG_ISUM, OP_AGG_MIN, OP_AGG_MAX, OP_AGG_IMIN, OP_AGG_IMAX, OP_F2I, _run_gpu, _run_gpu_pieces, _run_metal_jit_table, A_MIN, A_MAX, A_FSUM, MORSEL_ROWS, JOB_RANGE_ROWS, WINDOW_BYTES, SRC_WORDS, fold_float, slot_identity)
from .metal_jit import (metal_jit_available, metal_jit_supported, metal_jit_join_supported,
                        run_metal_jit_join_agg, metal_jit_hashed_supported, run_metal_jit_hashed,
                        metal_jit_free_buf)
from .kernels._fpenv import core_count, par_n
from .kernels.pipeline_cpu import IP, LP, FP, BP, VEC, E_OVERFLOW, _no_front, _no_keys, pipeline_keyed
from .kernels.hashagg_cpu import hash_aggregate
from .holistic import (HolStates, HolSpec, HolResult, A_DISTINCT, A_PCT, A_MEDIAN, A_QEDGE, A_VAR_POP, A_VAR_SAMP, A_STDDEV_POP, A_STDDEV_SAMP, window_blocks,
                           float_key)
from .sql import sql_error, parse_sql, SqlStatement, EXPLAIN_NONE, EXPLAIN_ANALYZE
from .bind import (copy_query, Catalog, SqlSource, BoundQuery, SortKey, bind_sql, bind_statement, SRC_TABLE, SRC_FRAME, SRC_SCAN, B_COL, F_COUNT_STAR,
                   F_COUNT, F_SUM, F_MIN, F_MAX, F_AVG, F_COUNT_DISTINCT, F_MEDIAN, F_STDDEV_SAMP, F_STDDEV_POP, F_VAR_SAMP, F_VAR_POP, F_QEDGE, B_QBIN, B_LIT, B_NULL, B_STR, B_AGG, B_AND, B_CMP, C_EQ,
                   B_ADD, B_SUB, B_MUL, B_NEG, B_RESCALE, B_CASE, B_COALESCE, BExpr, AggSpec, KeySpec, pow10_checked)
from .plan import LogicalPlan, build_plan, executable
from .post import run_post
from .join import (needed_columns, live_columns, side_query, joined_query, virtual_schema, all_needed, needed_after, table_of_column, filter_query, final_query, count_query,
                   with_probe_filter, final_needed, virtual_schema_multi, star_query)
from .joincore import check_row_id_limit, JoinKeys, JoinSide, KeyPlan, make_key_plan, column_ndv, normalize_keys, materialize_probe_pack2, unmatchable_not_null, join_pairs, select_rows, gather_join, gather_rows_table, JoinPairs, JOIN_BUDGET_BYTES, build_budget_error, count_flags, apply_build_keep, compact_side
from .kernels.hashjoin_cpu import hj_build, JoinMap, MODE_BITS, PM_SEMI, PM_ANTI, PM_ANTI_NA, PM_NONE
from .kargs import KernelRun
from .winsql import plan_windows, finish_windows, point_wide_columns, fix_wide_columns, WIN_TABLE
from .jfront import EXPAND_MAX_REP, pred_reads_probe_only, pred_splits, FusedJoin, StageData, StreamStage, ProbeStream, chunk_join, stream_template, front_spec, jf_front
from std.memory import ArcPointer
from max.gpu.host import DeviceContext, DeviceBuffer
from .gpu import DeviceTable, HAS_GPU, gpu_available, gpu_free_bytes
from .cuda_jit import (cuda_jit_available, cuda_jit_join_supported, run_cuda_jit_join_agg,
                       cuda_jit_hashed_supported, run_cuda_jit_hashed,
                       CUDA_JIT_BLOCK_DIM, CUDA_JIT_RPT)
from .kernels.pipeline_gpu import (run_pipeline_join_gpu, join_scratch_words, int_word_program_ok, APPLE_GPU,
                                   MAX_JOIN_STAGES, JOIN_STAGE_WORDS, HDR as GPU_HDR, MAX_CONSTS as GPU_MAX_CONSTS,
                                   run_pipeline_hashed_gpu, run_init_hashed_vals_gpu, run_collect_hashed_slots_gpu,
                                   run_gather_hashed_gpu, MAX_HASH_KEYS)
from .query import _compact_registers_split, DT_I64
from .rows import RowStage, prepare_rows, execute_rows, _Item
from .sink import ResultSink                  # F-167
from .vecsql import calls_dot, run_nearest, calls_vector_agg, run_vector_agg, lower_vector_scalars     # F-225 / F-245
from .asof_sql import run_asof_sql                                                                       # F-249
from .parquet import write_parquet, ZSTD, DEFAULT_ROW_GROUP
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from .sqlprog import lower_rows
from .planner import (plan_sinks, Planner, RulePlanner, PlannerOptions, PhysicalPlan, Stats, ColStat, G_NONE, G_DENSE, G_HASHED, commas, JoinStats, JoinPlan, JoinStep,
                      BUILD_AUTO, BUILD_LEFT, BUILD_RIGHT, GROUP_AUTO)
from .sqlprog import SqlProgram, DictAccess, lower_sql, collect_columns, PHASE_ALL, PHASE_PLAIN, PHASE_HOL
from .sqleval import ValCol, float_bits, avg_div
from .wide import wide_text
from .exec import (_read_ahead, _table_addresses, _column_range, _is_range_kind, _key_columns, prepare_ranges, _alias_lists, _delta_nulls, make_stats,
                   delta_table, _gather, _sort_keys, _order_rows, _SortCols, _top_rows, _fill_column, _unique_name, _to_table, _ones_mask,
                   _Chunks, _open_chunks, _load_chunk, chunk_rows_total, LIE, _check_footer, _all, _Inputs, _inputs)


struct SqlResult(Movable):
    var table: Table
    var explain: String              # the plan as text (always filled; EXPLAIN returns it as the table too)
    var ms: Float64
    var device: Int                  # CPU (the SQL path runs on the CPU in F-150)
    var fallback_reason: String
    var notes: List[String]          # what the planner decided and what ran, one line each: tests assert them
    var actuals: List[String]        # F-155: what each operator really did (rows, milliseconds), one line each: EXPLAIN ANALYZE prints them
    var rows_written: Int            # F-167: `sql_to_parquet`: the rows written to the file (-1 for a plain `sql`)

    def __init__(out self):
        self.actuals = List[String]()
        self.rows_written = -1
        self.table = Table.empty()
        self.explain = String()
        self.ms = 0.0
        self.device = CPU
        self.fallback_reason = String()
        self.notes = List[String]()

    def take_table(mut self) -> Table:
        """The result table, moved out (the result keeps an empty one)."""
        var t = self.table^
        self.table = Table.empty()
        return t^


# ── partial results ──────────────────────────────────────────────────────────────────────────────────

struct Partial(Movable):
    var slots: List[List[Int]]       # [slot][group]
    var counts: List[Int]            # rows per group
    var kw: List[List[Int64]]        # hashed: [key word][group]
    var unordered: Bool              # F-222: runs of equal keys were asked for and the rows were not in key order (hashed groups answered)

    def __init__(out self):
        self.slots = List[List[Int]]()
        self.counts = List[Int]()
        self.kw = List[List[Int64]]()
        self.unordered = False

    def groups(self) -> Int:
        return len(self.counts)


def _mix(h: UInt64) -> UInt64:
    var x = h ^ (h >> 33)
    x *= 0xFF51AFD7ED558CCD
    x ^= x >> 33
    x *= 0xC4CEB9FE1A85EC53
    x ^= x >> 33
    return x


def _hash_group(kw: List[List[Int64]], g: Int) -> UInt64:
    var h = UInt64(0x9E3779B97F4A7C15)
    for k in range(len(kw)):
        h = _mix(h ^ UInt64(kw[k][g]))
    return h


comptime TWO_PHASE_DECLINED = "count(DISTINCT): too many (keys, value) groups for two phases"     # F-206: raised by the first phase, caught where the query is run
comptime TWO_PHASE_MIN_ROWS = 262144         # F-206: a first phase over fewer rows has at most this many groups: it needs no trial
comptime TWO_PHASE_MAX_GROUPS = 2000000      # F-206: more (keys, value) groups than this, or more than 1/3 of the rows that reach the groups (a pair for almost every row), and the pair set of the holistic path is the cheaper way ...
comptime TWO_PHASE_MIN_GROUPS = 65536        # F-206: ... but this many is always fine (a pair for every row of a small dense key is as cheap in the pair set)
comptime TWO_PHASE_SHARE = 3
comptime TWO_PHASE_DENSE_MAX = 65536          # F-206: the first phase is dense only up to this many slots (the planner is told: a table of 300,000 slots for 7,000 groups costs more than the groups)
comptime MERGE_PART_BITS = 8                  # 256 partitions: each is merged by one worker, with no sharing and no locks


struct _PartData(Movable):
    """One partition of a streamed hashed aggregate's groups: their slots, counts and key words, and the table that finds a group by its key words."""
    var slots: List[List[Int]]
    var counts: List[Int]
    var kw: List[List[Int64]]
    var hashes: List[UInt64]
    var table: List[Int32]
    var mask: Int

    def __init__(out self, n_slots: Int, nkw: Int):
        self.slots = List[List[Int]]()
        for _ in range(n_slots):
            self.slots.append(List[Int]())
        self.counts = List[Int]()
        self.kw = List[List[Int64]]()
        for _ in range(nkw):
            self.kw.append(List[Int64]())
        self.hashes = List[UInt64]()
        self.table = List[Int32](length=16, fill=-1)
        self.mask = 15

    def grow(mut self):
        var cap = len(self.table) * 2
        self.table = List[Int32](length=cap, fill=-1)
        self.mask = cap - 1
        for g in range(len(self.counts)):
            var pos = Int(self.hashes[g]) & self.mask
            while self.table[pos] >= 0:
                pos = (pos + 1) & self.mask
            self.table[pos] = Int32(g)

    def fold(mut self, other: Partial, o: Int, h: UInt64, ops: List[Int]) -> Bool:
        """Folds group `o` of `other` (hash `h`) into this partition; False when an integer total passes int64."""
        if 2 * (len(self.counts) + 1) > len(self.table):
            self.grow()
        var pos = Int(h) & self.mask
        var found = -1
        while self.table[pos] >= 0:
            var g = Int(self.table[pos])
            if self.hashes[g] == h:
                var same = True
                for k in range(len(self.kw)):
                    if self.kw[k][g] != other.kw[k][o]:
                        same = False
                        break
                if same:
                    found = g
                    break
            pos = (pos + 1) & self.mask
        if found < 0:
            found = len(self.counts)
            for sl in range(len(self.slots)):
                self.slots[sl].append(other.slots[sl][o])
            self.counts.append(other.counts[o])
            for k in range(len(self.kw)):
                self.kw[k].append(other.kw[k][o])
            self.hashes.append(h)
            self.table[pos] = Int32(found)
            return True
        for sl in range(len(self.slots)):
            var a = self.slots[sl][found]
            var b = other.slots[sl][o]
            if ops[sl] >= A_FSUM:
                self.slots[sl][found] = fold_float(ops[sl], a, b)
            elif ops[sl] == A_MIN:
                self.slots[sl][found] = min(a, b)
            elif ops[sl] == A_MAX:
                self.slots[sl][found] = max(a, b)
            else:
                var x = Int64(a)
                var y = Int64(b)
                var t = x + y
                if ((x ^ t) & (y ^ t)) < 0:
                    return False
                self.slots[sl][found] = Int(t)
        self.counts[found] += other.counts[o]
        return True


struct PartAcc(Movable):
    """The groups of a streamed hashed aggregate (a scan's row groups, a frame's base and delta), merged as each chunk's partial arrives: the first partial is
    kept whole, from the second on the groups live in 256 hash partitions and a partial's groups are routed by their hash and folded by the workers, one
    partition each (no sharing, no locks), so the merge costs the chunk's groups over the workers, not a serial pass over a growing table. Integer totals are
    exact (a total past int64 raises); the groups come back partition by partition."""
    var first: Partial
    var batches: Int
    var parts: List[_PartData]
    var n_slots: Int
    var nkw: Int
    var unordered: Bool              # F-222: a batch asked for runs of equal keys and got hashed groups

    def __init__(out self):
        self.first = Partial()
        self.batches = 0
        self.parts = List[_PartData]()
        self.n_slots = 0
        self.nkw = 0
        self.unordered = False

    def _route(mut self, batch: Partial, ops: List[Int], threads: Int) raises:
        var og = batch.groups()
        if og == 0:
            return
        var np = 1 << MERGE_PART_BITS
        var hashes = List[UInt64](length=og, fill=0)
        var hp = hashes.unsafe_ptr()
        var T = max(1, min(threads if threads > 0 else core_count(), og // 32768 + 1))

        def hash_range(t: Int) {imm}:
            for o in range(og * t // T, og * (t + 1) // T):
                hp[o] = _hash_group(batch.kw, o)

        par_n(hash_range, T, T)
        var start = List[Int](length=np + 1, fill=0)
        for o in range(og):
            start[Int(hashes[o] >> UInt64(64 - MERGE_PART_BITS)) + 1] += 1
        for p in range(np):
            start[p + 1] += start[p]
        var fill = List[Int](length=np, fill=0)
        var order = List[Int32](length=og, fill=0)
        for o in range(og):
            var p = Int(hashes[o] >> UInt64(64 - MERGE_PART_BITS))
            order[start[p] + fill[p]] = Int32(o)
            fill[p] += 1
        var bad = List[Int](length=1, fill=0)
        var badp = bad.unsafe_ptr()
        var pp = self.parts.unsafe_ptr()
        var op = order.unsafe_ptr()
        var sp = start.unsafe_ptr()
        var W = max(1, min(threads if threads > 0 else core_count(), np))

        def fold_parts(w: Int) {imm}:
            for p in range(w, np, W):
                for i in range(sp[p], sp[p + 1]):
                    var o = Int(op[i])
                    if not pp[p].fold(batch, o, hp[o], ops):
                        badp[0] = 1
                        return

        par_n(fold_parts, W, W)
        _ = order^                                                    # (the closure read them through addresses: alive until the workers are done)
        _ = start^
        _ = hashes^                                                   # (F-231f: fold_parts reads hp[o]; its last use was the order loop above)
        if bad[0] != 0:
            raise Error(OVERFLOW_MESSAGE)

    def add(mut self, var batch: Partial, ops: List[Int], threads: Int) raises:
        self.unordered = self.unordered or batch.unordered
        if batch.groups() == 0:
            return
        if self.batches == 0:
            self.n_slots = len(batch.slots)
            self.nkw = len(batch.kw)
            self.first = batch^
            self.batches = 1
            return
        if self.batches == 1:
            for _ in range(1 << MERGE_PART_BITS):
                self.parts.append(_PartData(self.n_slots, self.nkw))
            var f = self.first^
            self.first = Partial()
            self._route(f, ops, threads)
        self._route(batch, ops, threads)
        self.batches += 1

    def group_count(self) -> Int:
        """The groups held so far (F-206: how many (keys, value) groups the first phase of a COUNT(DISTINCT) has made)."""
        if self.batches <= 1:
            return self.first.groups()
        var total = 0
        for p in range(len(self.parts)):
            total += len(self.parts[p].counts)
        return total

    def passed_count(self) -> Int:
        """The rows the groups hold so far."""
        var total = 0
        if self.batches <= 1:
            for c in self.first.counts:
                total += c
            return total
        for p in range(len(self.parts)):
            for c in self.parts[p].counts:
                total += c
        return total

    def finish(mut self) -> Partial:
        if self.batches <= 1:
            var f = self.first^
            self.first = Partial()
            return f^
        var out = Partial()
        var total = 0
        for p in range(len(self.parts)):
            total += len(self.parts[p].counts)
        for sl in range(self.n_slots):
            var col = List[Int]()
            col.reserve(total)
            for p in range(len(self.parts)):
                col.extend(self.parts[p].slots[sl].copy())
            out.slots.append(col^)
        out.counts.reserve(total)
        for p in range(len(self.parts)):
            out.counts.extend(self.parts[p].counts.copy())
        for k in range(self.nkw):
            var col = List[Int64]()
            col.reserve(total)
            for p in range(len(self.parts)):
                col.extend(self.parts[p].kw[k].copy())
            out.kw.append(col^)
        self.parts = List[_PartData]()
        return out^


comptime COPY_BLOCK = 131072                  # groups per copy task


def _hashed_result(run: KernelRun, res_r: Int, n_slots: Int, nkw: Int) -> Partial:
    """The groups hash_aggregate found, from the addresses it left in the run's result region (the run is a parameter: alive here)."""
    var res = run.i64(res_r)
    var out = Partial()
    var g = Int(res[0])
    var stride = max(g, 1)
    var vals_a = Int(res[1])
    var cnt_a = Int(res[2])
    var kw_a = List[Int]()
    for k in range(nkw):
        kw_a.append(Int(res[3 + k]))
    # F-203: the groups' words are copied as blocks by several threads (the first touch of 15M groups' pages is most of the time), not appended one by one
    var dst = List[Int]()
    var src = List[Int]()
    for s in range(n_slots):
        out.slots.append(List[Int](unsafe_uninit_length=g))
        dst.append(Int(out.slots[s].unsafe_ptr()))
        src.append(vals_a + s * stride * 8)
    out.counts = List[Int](unsafe_uninit_length=g)
    dst.append(Int(out.counts.unsafe_ptr()))
    src.append(cnt_a)
    for k in range(nkw):
        out.kw.append(List[Int64](unsafe_uninit_length=g))
        dst.append(Int(out.kw[k].unsafe_ptr()))
        src.append(kw_a[k])
    var nblk = (g + COPY_BLOCK - 1) // COPY_BLOCK
    var ncol = len(dst)
    var dp = dst.unsafe_ptr()
    var sp = src.unsafe_ptr()

    def copy_block(i: Int) {imm}:
        var c = i % ncol
        var at = (i // ncol) * COPY_BLOCK
        _ = external_call["memcpy", Int](dp[c] + at * 8, sp[c] + at * 8, min(COPY_BLOCK, g - at) * 8)

    if nblk > 0:
        par_n(copy_block, nblk * ncol, min(core_count(), nblk * ncol))
    _ = dst^
    _ = src^
    for k in range(nkw):
        UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=kw_a[k]).free()
    UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=vals_a).free()
    UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=cnt_a).free()
    return out^


def _run_hashed(t: SharedTable, sp: SqlProgram, mask_addr: Int, nkw: Int, threads: Int, fj: Optional[ArcPointer[FusedJoin]],
                row0: Int = 0, rows: Int = -1, runs: Bool = False, having_a: Int = 0, n_having: Int = 0) raises -> Partial:
    """The kernel with hashed groups (hashagg_cpu.hash_aggregate): each worker numbers the key tuples of its rows in a local
    table, the partitions are merged in parallel, and the result is the groups with their key words, slots and counts."""
    var n_rows = t.rows() if rows < 0 else rows                   # F-175: rows row0 .. row0 + n_rows (a multiple of 8 from row0) of the chunk
    var run = KernelRun(sp.p, sp.set_bytes, sp.set_meta, t, mask_addr, 1, row0, n_rows)
    var res_r = run.region(3 + max(nkw, 1))

    def keyw(c: Int, i0: Int, sl: IP, nsel: Int, use_sel: Bool, dst: LP, rg: FP, wsp: BP) {imm} -> Bool:
        for k in range(nkw):
            var src = LP(unsafe_from_address=Int(rg) + k * VEC * 8)
            var o = dst + k * VEC
            for j in range(nsel):
                o[j] = src[j]
        return True

    var rc: Int
    if fj:
        var fs = front_spec(run, fj.value()[], sp.p)
        if row0 != 0:
            fs.keys_a += col_elem_bytes(fs.keys_dt) * row0             # probe keys respect physical compact dtype (UInt8 / Int32 / Int64)
            if fs.ok_a != 0:
                fs.ok_a += row0
            var st_p = LP(unsafe_from_address=fs.stages_a)
            for k in range(fs.n_stages):
                var sk_dt = Int32(st_p[16 * k + 15])
                st_p[16 * k + 13] += Int64(col_elem_bytes(sk_dt) * row0)
                if st_p[16 * k + 14] != 0:
                    st_p[16 * k + 14] += Int64(row0)

        def front(k: Int, i0: Int, n: Int, sel: IP, ws: BP) {imm} -> Int:
            return jf_front(fs, i0, n, sel, ws)

        rc = run.hashed_fused(keyw, front, fs.ws_bytes, nkw, n_rows, threads, res_r)
    else:
        rc = run.hashed(keyw, nkw, n_rows, threads, res_r, runs, having_a, n_having)
    var unordered = False
    if rc == -8:                                                  # F-222: the rows were not in key order: the groups are hashed
        unordered = True
        rc = run.hashed(keyw, nkw, n_rows, threads, res_r)
    if rc == -7 or rc == E_OVERFLOW:
        raise Error(overflow_message(sp.p.conv_text()))
    if rc != 0:
        raise Error("the hashed group-by kernel failed with code " + String(rc))
    var out = _hashed_result(run, res_r, sp.p.n_slots, nkw)
    out.unordered = unordered
    return out^


# ── text for EXPLAIN ─────────────────────────────────────────────────────────────────────────────────

def _explain_text(lp: LogicalPlan, notes: List[String]) -> String:
    var out = String("Logical plan\n")
    var lines = lp.tree()
    for i in range(len(lines)):
        out += "  " * (1 + lines[i][0]) + lines[i][1] + "\n"
    out += "Physical plan\n"
    for n in notes:
        out += "  " + n + "\n"
    return out^


struct _Cond(Copyable, Movable):
    """F-203: one `aggregate <op> constant` conjunct of HAVING, read straight off the groups' partial slots."""
    var slot: Int                    # the accumulator slot holding the value (-1: the group's row count)
    var nul: Int                     # the slot counting NULL arguments (-1: none)
    var code: Int                    # B_CMP's code: 20 <, 21 <=, 22 >, 23 >=, 24 =, 25 <>
    var lit: Int64
    var ps: Int                      # the addresses of the slot lists, set by _arm (0: none)
    var pn: Int
    var ph: Int
    var pc: Int
    var hi: Int                      # a SUM's slot of upper halves (F-192; the total is hi * 2^32 + the slot), -1 for none

    def __init__(out self, slot: Int, nul: Int, code: Int, lit: Int64, hi: Int):
        self.slot = slot
        self.nul = nul
        self.code = code
        self.lit = lit
        self.hi = hi
        self.ps = 0
        self.pn = 0
        self.ph = 0
        self.pc = 0


def _conds(q: BoundQuery, sp: SqlProgram, at: Int, mut out: List[_Cond]) -> Bool:
    """HAVING as a conjunction of `integer or decimal aggregate <op> constant of the same scale` (the aggregate: COUNT, SUM, MIN, MAX with no wide or
    float state); False for any other shape, which the stage after aggregation decides as before."""
    ref x = q.pexprs[at]
    if x.op == B_AND:
        return _conds(q, sp, x.a, out) and _conds(q, sp, x.b, out)
    if x.op != B_CMP or x.a < 0 or x.b < 0:
        return False
    var leaf = x.a
    var lit = x.b
    var code = Int(x.value)
    if q.pexprs[leaf].op != B_AGG:                                # `300 < sum(x)` is `sum(x) > 300`
        leaf = x.b
        lit = x.a
        code = 23 if code == 21 else 22 if code == 20 else 21 if code == 23 else 20 if code == 22 else code
    ref c = q.pexprs[lit]
    if q.pexprs[leaf].op != B_AGG or c.op != B_LIT or c.kind == FLOAT.value or c.kind == TEXT.value or c.kind == BOOL.value:
        return False
    ref ag = q.aggs[Int(q.pexprs[leaf].value)]
    if ag.scale != c.scale or ag.kind != c.kind:
        return False
    var cond = _Cond(-1, -1, code, c.value, -1)
    if not _leaf_cond(q, sp, leaf, cond):
        return False
    out.append(cond^)
    return True


def _leaf_cond(q: BoundQuery, sp: SqlProgram, leaf: Int, mut out: _Cond) -> Bool:
    """Where the aggregate leaf `leaf` keeps its value in the partial slots, when it is an integer / decimal / date COUNT, SUM, MIN or MAX."""
    ref ag = q.aggs[Int(q.pexprs[leaf].value)]
    var a = Int(q.pexprs[leaf].value)
    if ag.hol or ag.kind == FLOAT.value or ag.kind == TEXT.value or ag.kind == BOOL.value:
        return False
    if ag.arg >= 0 and q.rexprs[ag.arg].kind == FLOAT.value:
        return False
    var f = ag.func
    if f == F_COUNT_STAR:
        out.slot = -1
        out.nul = -1
        out.hi = -1
    elif f == F_COUNT:
        out.slot = -1
        out.nul = sp.agg_nul_slot[a]
        out.hi = -1
    elif f == F_SUM or f == F_MIN or f == F_MAX:
        out.slot = sp.agg_val_slot[a]
        out.nul = sp.agg_nul_slot[a]
        out.hi = sp.agg_hi_slot[a] if f == F_SUM else -1
    else:
        return False
    return True


def _arm(acc: Partial, mut c: _Cond):
    """Takes the addresses of the slot lists `c` reads, so a pass over millions of groups indexes raw memory."""
    c.pc = Int(acc.counts.unsafe_ptr())
    c.ps = Int(acc.slots[c.slot].unsafe_ptr()) if c.slot >= 0 else 0
    c.pn = Int(acc.slots[c.nul].unsafe_ptr()) if c.nul >= 0 else 0
    c.ph = Int(acc.slots[c.hi].unsafe_ptr()) if c.hi >= 0 else 0


@always_inline
def _cond_value(c: _Cond, g: Int, mut is_null: Bool) -> Int128:
    """The aggregate's value for group `g` from its slots (`_arm` first); `is_null` is set when it is NULL (SUM / MIN / MAX over no value)."""
    var rows = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=c.pc)[g]
    var nulls = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=c.pn)[g] if c.pn != 0 else 0
    if c.slot < 0:
        return Int128(rows - nulls)
    if rows - nulls == 0:
        is_null = True
        return Int128(0)
    var v = Int128(Int64(UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=c.ps)[g]))
    if c.ph != 0:
        v += Int128(Int64(UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=c.ph)[g])) << Int128(32)
    return v


def _having_groups(q: BoundQuery, plan: PhysicalPlan, sp: SqlProgram, acc: Partial, mut gids: List[Int]) -> Int:
    """F-203: when HAVING is a conjunction of `aggregate <op> constant`, decides it on the partial slots of every group and keeps only the survivors in
    `gids` (TPC-H Q18's inner step: 624 of 15M groups), so the finish builds columns for those alone. the number of groups there were; -1 (gids untouched) for any other HAVING."""
    var conds = List[_Cond]()
    if plan.group == G_NONE or q.having < 0 or not _conds(q, sp, q.having, conds):
        return -1
    if len(acc.counts) == 0 or len(acc.slots) == 0:     # no row reached the groups: the partial holds no slot lists, and no group survives
        return 0
    for i in range(len(conds)):
        _arm(acc, conds[i])
    var total = plan.domain if plan.group == G_DENSE else acc.groups()
    var existing = 0
    for g in range(total):
        var rows = acc.counts[g]
        if rows == 0:
            continue
        existing += 1
        var keep = True
        for i in range(len(conds)):
            var is_null = False
            var v = _cond_value(conds[i], g, is_null)
            if is_null:
                keep = False
                break
            var c = conds[i].code
            var y = Int128(conds[i].lit)
            if not (v < y if c == 20 else v <= y if c == 21 else v > y if c == 22 else v >= y if c == 23 else v == y if c == 24 else v != y):
                keep = False
                break
        if keep:
            gids.append(g)
    return existing


comptime TOPK_MIN_GROUPS = 1024
comptime TOPK_MAX = 4096                     # F-203: the most rows (LIMIT + OFFSET) kept on the slots; past it the stage after aggregation sorts as before


def _topk_groups(q: BoundQuery, sp: SqlProgram, acc: Partial, mut gids: List[Int]):
    """F-203: ORDER BY an aggregate with LIMIT: keeps the groups whose first sort value is as good as the LIMIT + OFFSET'th best (ties included), so the
    finish builds columns for those alone and the stage after aggregation sorts them by every key and cuts as before. A NULL aggregate (a SUM / MIN / MAX
    of no value) counts as the best or the worst value by NULLS FIRST / LAST (F-207: a sentinel past every Int128 sum); an unreadable first key leaves `gids` untouched."""
    var m = q.limit + q.offset
    if q.limit <= 0 or len(q.order) == 0 or m <= 0 or m > TOPK_MAX or len(gids) <= 4 * m or len(gids) < TOPK_MIN_GROUPS:
        return
    var o = q.order[0].copy()
    if q.pexprs[o.expr].op != B_AGG:
        return
    var cond = _Cond(-1, -1, 0, 0, -1)
    if not _leaf_cond(q, sp, o.expr, cond):
        return
    _arm(acc, cond)
    var desc = o.desc
    var null_v = (Int128.MAX if desc else Int128.MIN) if o.nulls_first else (Int128.MIN if desc else Int128.MAX)       # a NULL: better than every value, or worse
    # a heap of the m best values so far; its root is the worst of them
    var hv = List[Int128]()
    hv.reserve(m)
    for i in range(len(gids)):
        var is_null = False
        var v = _cond_value(cond, gids[i], is_null)
        if is_null:
            v = null_v
        if len(hv) < m:
            hv.append(v)
            var c = len(hv) - 1
            while c > 0:
                var par = (c - 1) // 2
                if (hv[c] < hv[par]) if desc else (hv[c] > hv[par]):
                    var t = hv[c]
                    hv[c] = hv[par]
                    hv[par] = t
                    c = par
                else:
                    break
        elif (v > hv[0]) if desc else (v < hv[0]):
            hv[0] = v
            var c = 0
            while True:
                var l = 2 * c + 1
                var r = l + 1
                var w = c
                if l < m and ((hv[l] < hv[w]) if desc else (hv[l] > hv[w])):
                    w = l
                if r < m and ((hv[r] < hv[w]) if desc else (hv[r] > hv[w])):
                    w = r
                if w == c:
                    break
                var t = hv[c]
                hv[c] = hv[w]
                hv[w] = t
                c = w
    var thr = hv[0]
    var keep = List[Int]()
    for i in range(len(gids)):
        var is_null = False
        var v = _cond_value(cond, gids[i], is_null)
        if is_null:
            v = null_v
        if (v >= thr) if desc else (v <= thr):
            keep.append(gids[i])
    gids = keep^


def _finish(q: BoundQuery, plan: PhysicalPlan, sp: SqlProgram, acc: Partial, hres: HolResult, hol_of: List[Int],
            dicts: DictAccess, opts: PlannerOptions, mut notes: List[String]) raises -> Table:
    # the groups that exist: only non-empty ones, except the one row of a query with no GROUP BY
    var t_a = perf_counter_ns()
    var gids = List[Int]()
    var having_total = -1 if q.fold_keys >= 0 else _having_groups(q, plan, sp, acc, gids)        # F-203: -1 when HAVING is not a plain comparison of aggregates with constants (F-206: the groups are not the query's yet)
    if plan.group == G_NONE:
        gids.append(0)
    elif having_total >= 0:
        notes.append("having: " + commas(len(gids)) + " of " + commas(having_total) + " groups kept (decided on the groups' partial slots, only the survivors' columns built)")
    elif plan.group == G_DENSE:
        for g in range(plan.domain):
            if acc.counts[g] > 0:
                gids.append(g)
    else:
        for g in range(acc.groups()):
            gids.append(g)
    if plan.group != G_NONE and q.limit >= 0 and (q.having < 0 or having_total >= 0) and q.fold_keys < 0:
        var before = len(gids)
        _topk_groups(q, sp, acc, gids)
        if len(gids) < before:
            notes.append("order: top " + commas(q.limit + q.offset) + " found on the groups' partial slots, " + commas(len(gids)) + " of " + commas(before) + " groups kept")
    var n = len(gids)
    var t_b = perf_counter_ns()
    # group keys
    var keys = List[ValCol]()
    var kwat = 0
    for k in range(len(plan.keys)):
        ref lay = plan.keys[k]
        var vc = ValCol(lay.kind, lay.scale, n)
        vc.src = lay.src if lay.src >= 0 else q.rexprs[lay.expr].src          # a derived TEXT key (lower(s), CASE ...): its own dictionary
        for i in range(n):
            if plan.group == G_DENSE:
                var part = (gids[i] // lay.stride) % lay.radix
                if lay.nullable:
                    if part == 0:
                        vc.set_null(i)
                        continue
                    part -= 1
                vc.v[i] = Int64(part) + (0 if ((lay.kind == TEXT.value or lay.kind == BOOL.value) and not lay.fixed) else lay.lo)
            else:
                if lay.nullable and acc.kw[kwat + 1][gids[i]] != 0:
                    vc.set_null(i)
                    continue
                vc.v[i] = acc.kw[kwat][gids[i]]
        kwat += lay.words
        keys.append(vc^)
    # aggregates
    var aggs = List[ValCol]()
    for a in range(len(q.aggs)):
        ref sp_a = q.aggs[a]
        var vc = ValCol(sp_a.kind, sp_a.scale, n)
        var vs = sp.agg_val_slot[a]
        var ns = sp.agg_nul_slot[a]
        var h = hol_of[a]
        for i in range(n):
            var g = gids[i]
            var rows = acc.counts[g]
            var nonnull = rows - (acc.slots[ns][g] if ns >= 0 else 0)
            var f = sp_a.func
            var arg_float = sp_a.arg >= 0 and q.rexprs[sp_a.arg].kind == FLOAT.value
            if sp_a.hol:                                          # the holistic states: count(DISTINCT), median, quantile_disc, min / max of TEXT
                var present = hres.counts[h][g] >= (2 if f == F_STDDEV_SAMP or f == F_VAR_SAMP else 1)       # (the sample variants need two values)
                if f == F_COUNT_DISTINCT:
                    vc.v[i] = Int64(hres.vals[h][g])
                elif not present:
                    vc.set_null(i)
                elif f == F_MEDIAN and sp_a.kind == FLOAT.value and not arg_float:
                    vc.v[i] = float_bits(Float64(hres.vals[h][g]) / 10.0)
                elif f == F_MEDIAN and arg_float and q.rexprs[sp_a.arg].scale == F32_COLUMN:       # median of REAL is a REAL: the interpolation rounded to 32 bits
                    vc.v[i] = float_bits(Float64(Float32(Float64(from_bits=UInt64(Int64(hres.vals[h][g]))))))
                else:
                    vc.v[i] = Int64(hres.vals[h][g])
            elif f == F_COUNT_STAR:
                vc.v[i] = Int64(rows)
            elif f == F_COUNT:
                vc.v[i] = Int64(nonnull)
            elif f == F_SUM or f == F_MIN or f == F_MAX:
                if nonnull == 0:
                    vc.set_null(i)
                elif f == F_SUM and sp.agg_hi_slot[a] >= 0:         # F-192: the total is the sum of the upper halves times 2^32 plus the lower ones
                    vc.set_wide(i, (Int128(Int64(acc.slots[sp.agg_hi_slot[a]][g])) << Int128(32)) + Int128(Int64(acc.slots[vs][g])))
                elif arg_float and f != F_SUM:                       # NaN is above every number: MAX is NaN when there is one, MIN only when there is nothing else
                    var nans = acc.slots[sp.agg_nan_slot[a]][g]
                    if (f == F_MAX and nans > 0) or (f == F_MIN and nonnull - nans == 0):
                        vc.v[i] = Int64(0x7FF8000000000000)
                    else:
                        vc.v[i] = Int64(acc.slots[vs][g])
                else:
                    vc.v[i] = Int64(acc.slots[vs][g])
            elif f == F_AVG:
                if nonnull == 0:
                    vc.set_null(i)
                elif arg_float:                                      # a sum of doubles over the count, in doubles
                    vc.v[i] = float_bits(Float64(from_bits=UInt64(Int64(acc.slots[vs][g]))) / Float64(nonnull))
                else:
                    var sc = q.rexprs[sp_a.arg].scale
                    _ = pow10_checked(sc)                           # overflow guard: raises for a scale with no Int128 power of ten
                    if sp.agg_hi_slot[a] >= 0:
                        vc.v[i] = float_bits(avg_div((Int128(Int64(acc.slots[sp.agg_hi_slot[a]][g])) << Int128(32)) + Int128(Int64(acc.slots[vs][g])), Int(nonnull), sc))
                    else:
                        vc.v[i] = float_bits(avg_div(Int128(Int64(acc.slots[vs][g])), Int(nonnull), sc))
        if sp_a.kind == TEXT.value:
            vc.src = q.rexprs[sp_a.arg].src
        aggs.append(vc^)
    var t_c = perf_counter_ns()
    if q.fold_keys >= 0:                                                   # F-206: the groups of (keys, value) become the query's groups
        var folded = _fold_distinct(q, keys, aggs, n)
        notes.append("count(DISTINCT): two phases: " + commas(n) + " groups of (keys, value) folded into " + commas(folded.n) + " groups in " + _ms(Float64(perf_counter_ns() - t_c) / 1e6) + " ms")
        n = folded.n
        swap(keys, folded.keys)
        swap(aggs, folded.aggs)
    # HAVING, the select list, ORDER BY, OFFSET and LIMIT: a row query over the groups (post.mojo)
    var table = run_post(q, keys, aggs, dicts, opts, n, notes)
    notes.append("finish: groups " + _ms(Float64(t_b - t_a) / 1e6) + " ms, columns " + _ms(Float64(t_c - t_b) / 1e6) + " ms, then HAVING, ORDER BY and the select list over the groups " +
                 _ms(Float64(perf_counter_ns() - t_c) / 1e6) + " ms")
    return table^


# ── F-206: COUNT(DISTINCT e) GROUP BY g as two phases ────────────────────────────────────────────────────

struct _Folded(Movable):
    var keys: List[ValCol]
    var aggs: List[ValCol]
    var n: Int

    def __init__(out self):
        self.keys = List[ValCol]()
        self.aggs = List[ValCol]()
        self.n = 0


@always_inline
def _fold_word(vc: ValCol, i: Int) -> Int64:
    """A key's value as the word that decides equality: a float64's bits with -0.0 = 0.0 and every NaN one value (the groups of a FLOAT key are those of `float_key`)."""
    return float_key(vc.v[i]) if vc.kind == FLOAT.value else vc.v[i]


def _fold_distinct(q: BoundQuery, keys: List[ValCol], aggs: List[ValCol], n: Int) -> _Folded:
    """Phase two: the groups of (g, e) -- g the first `q.fold_keys` keys, e the last key -- folded into the groups of g. A COUNT(DISTINCT e) is the number of
    its g's groups whose e is not NULL (each (g, e) group is one distinct value), a COUNT(*) or COUNT(col) the sum of the groups' counts. One pass, one open-addressing
    table of g's words; the groups of g are in the order their first (g, e) group came."""
    var nk = q.fold_keys
    var cap = 16
    while cap < 2 * n:
        cap *= 2
    var mask = cap - 1
    var table = List[Int32](length=cap, fill=-1)
    var rep = List[Int]()                                               # the first (g, e) group of each group of g
    var dist = List[Int64]()                                            # its e's that are not NULL
    var is_dist = List[Bool](length=len(aggs), fill=False)
    for a in q.fold_dist:
        is_dist[a] = True
    var sums = List[List[Int64]]()                                      # per aggregate that is not a COUNT(DISTINCT): the sum of the counts
    for a in range(len(aggs)):
        sums.append(List[Int64]())
    for i in range(n):
        var h = UInt64(0x9E3779B97F4A7C15)
        for k in range(nk):
            var w = UInt64(0x51ED270B) if keys[k].is_null(i) else UInt64(_fold_word(keys[k], i))
            h = (h ^ w) * 0xD6E8FEB86659FD93
            h = h ^ (h >> 32)
        var slot = Int(h) & mask
        var id = -1
        while True:
            var at = Int(table[slot])
            if at < 0:
                break
            var j = rep[at]
            var same = True
            for k in range(nk):
                var na = keys[k].is_null(i)
                var nb = keys[k].is_null(j)
                if na != nb or (not na and _fold_word(keys[k], i) != _fold_word(keys[k], j)):
                    same = False
                    break
            if same:
                id = at
                break
            slot = (slot + 1) & mask
        if id < 0:
            id = len(rep)
            table[slot] = Int32(id)
            rep.append(i)
            dist.append(0)
            for a in range(len(aggs)):
                if not is_dist[a]:
                    sums[a].append(0)
        if not keys[nk].is_null(i):
            dist[id] += 1
        for a in range(len(aggs)):
            if not is_dist[a]:
                sums[a][id] += aggs[a].v[i]
    var out = _Folded()
    out.n = len(rep)
    for k in range(nk):
        var vc = ValCol(keys[k].kind, keys[k].scale, out.n)
        vc.src = keys[k].src
        for o in range(out.n):
            if keys[k].is_null(rep[o]):
                vc.set_null(o)
            else:
                vc.v[o] = keys[k].v[rep[o]]
        out.keys.append(vc^)
    for a in range(len(aggs)):
        var vc = ValCol(aggs[a].kind, aggs[a].scale, out.n)
        for o in range(out.n):
            vc.v[o] = dist[o] if is_dist[a] else sums[a][o]
        out.aggs.append(vc^)
    return out^


def _two_phase_agg(q: BoundQuery) -> Int:
    """The COUNT(DISTINCT e) a query can run in two phases: it has GROUP BY keys, that is its only holistic aggregate, and the others are COUNT(*) or COUNT(col)
    (their counts add up over the groups of e). -1 for any other query: it keeps the holistic path."""
    if q.rows or q.distinct or q.fold_keys >= 0 or len(q.keys) == 0:
        return -1
    var d = -1
    for a in range(len(q.aggs)):
        var f = q.aggs[a].func
        if f == F_COUNT_DISTINCT:
            if d >= 0:
                return -1
            d = a
        elif f != F_COUNT_STAR and f != F_COUNT:
            return -1
    if d < 0 or q.aggs[d].arg < 0:
        return -1
    var op = q.rexprs[q.aggs[d].arg].op
    if op == B_LIT or op == B_NULL or op == B_STR:
        return -1
    return d


def _two_phase_query(q: BoundQuery, d: Int) -> BoundQuery:
    """The first phase: the same query grouped by one more key, the distinct value; the COUNT(DISTINCT) becomes a COUNT(*) that nothing reads (the groups are
    counted by `_fold_distinct`)."""
    var q2 = copy_query(q)
    var sd = q.aggs[d].copy()
    q2.fold_keys = len(q.keys)
    var shown = sd.name                                                # the key is named after the value: count(DISTINCT l_shipmode) groups by `l_shipmode`
    if shown.startswith("count(DISTINCT ") and shown.endswith(")"):
        var inner = String(shown[byte=15:shown.byte_length() - 1])
        shown = inner^
    q2.keys.append(KeySpec(sd.arg, shown, "distinct " + sd.canon))
    q2.aggs[d] = AggSpec(F_COUNT_STAR, -1, 0.0, sd.kind, sd.scale, sd.name, sd.canon)
    q2.fold_dist.append(d)
    return q2^


# ── running ──────────────────────────────────────────────────────────────────────────────────────────

def _holistic_states(q: BoundQuery, groups: Int, sp: SqlProgram, dicts: DictAccess, rows: Int) raises -> HolStates:
    var specs = List[HolSpec]()
    var ranks = List[List[Int64]]()
    var scales = List[Int](length=sp.n_src, fill=0)                # the decimal places of a stddev / variance source
    for _ in range(sp.n_src):
        ranks.append(List[Int64]())
    for a in range(len(q.aggs)):
        if sp.agg_src[a] < 0:
            continue
        ref sa = q.aggs[a]
        var kind = A_DISTINCT if sa.func == F_COUNT_DISTINCT else A_MEDIAN if sa.func == F_MEDIAN else A_PCT
        if sa.func == F_STDDEV_SAMP:
            kind = A_STDDEV_SAMP
        elif sa.func == F_STDDEV_POP:
            kind = A_STDDEV_POP
        elif sa.func == F_VAR_SAMP:
            kind = A_VAR_SAMP
        elif sa.func == F_VAR_POP:
            kind = A_VAR_POP
        if sa.func == F_QEDGE:
            kind = A_QEDGE
        specs.append(HolSpec(a, kind, sa.p, sa.bins if sa.func == F_QEDGE else 0, sp.agg_src[a]))
        if kind >= A_VAR_POP and kind <= A_STDDEV_SAMP and q.rexprs[sa.arg].kind == DECIMAL.value:
            scales[sp.agg_src[a]] = q.rexprs[sa.arg].scale
        if sa.func != F_COUNT_DISTINCT and q.rexprs[sa.arg].kind == TEXT.value and len(ranks[sp.agg_src[a]]) == 0:
            var c = q.rexprs[sa.arg].src                       # (a derived TEXT value: its own dictionary)
            var words = List[String]()
            for k in range(dicts.count(c)):
                words.append(dicts.word(c, k))
            ranks[sp.agg_src[a]] = text_ranks(words)
    return HolStates(groups, specs^, ranks^, rows, sp.p.src_float.copy(), scales^)


def _run_dense_fused(t: SharedTable, sp: SqlProgram, mask_addr: Int, threads: Int, fj: ArcPointer[FusedJoin], start: Int = 0, stop: Int = -1) raises -> QueryResult:
    """The dense / global aggregate over the rows the join's front stage lets through (the kernel call of query.mojo's `_run_cpu`, fused)."""
    ref p = sp.p
    var run = KernelRun(p, sp.set_bytes, sp.set_meta, t, mask_addr, p.groups)
    var fs = front_spec(run, fj[], p)

    def front(k: Int, i0: Int, n: Int, sel: IP, ws: BP) {imm} -> Int:
        return jf_front(fs, i0, n, sel, ws)

    var rc: Int
    var end = t.rows() if stop < 0 else stop
    if p.keyed:
        rc = run.fused(_key_from_reg0, front, fs.ws_bytes, True, p.groups, start, end, threads)
    else:
        rc = run.fused(_no_keys, front, fs.ws_bytes, False, 1, start, end, threads)
    if rc == E_OVERFLOW:
        raise Error(overflow_message(p.conv_text()))
    if rc != 0:
        raise Error("the CPU kernel failed with code " + String(rc))
    return _make_result(p, run.out_vals, run.out_cnt)


# ── F-191: the device ─────────────────────────────────────────────────────────────────────────────────────────

struct _Gpu(Movable):
    """Where a single-table aggregate runs: the decision made before it runs (`use`, or `why` it does not), and what happened (`ran`)."""
    var asked: Int                   # PlannerOptions.device
    var use: Bool                    # the builder's GPU programs run this query's aggregate stage on the GPU
    var why: String                  # the CPU: the reason
    var dt: Optional[DeviceTable]
    var uploaded: Bool               # the table was uploaded for this query (no DeviceTable was attached)
    var metal_zero_copy: Bool        # Wave 7A (Apple Silicon): reads SharedTable directly in unified memory with MSL JIT
    var ran: Bool
    var declined: String             # the GPU was tried and the CPU answered: why

    def __init__(out self, asked: Int):
        self.asked = asked
        self.use = False
        self.why = String()
        self.dt = None
        self.uploaded = False
        self.metal_zero_copy = False
        self.ran = False
        self.declined = String()

    def on_cpu(self) -> Bool:
        return not self.ran

    def reason(self) -> String:
        """Why the CPU answered (empty when the GPU did or the CPU was asked for)."""
        if self.ran or self.asked == CPU:
            return String()
        return self.declined if self.declined.byte_length() > 0 else self.why

    def note(self) -> String:
        var who = String("GPU asked for") if self.asked == GPU else String("AUTO")
        if self.ran:
            if self.metal_zero_copy:
                return "device: GPU (" + who + ", unified memory zero-copy)"
            return "device: GPU (" + who + (", the table uploaded for this query" if self.uploaded else ", the attached DeviceTable") + ")"
        if self.asked == CPU:
            return "device: CPU (device CPU was asked for)"
        return "device: CPU (" + who + (": " if self.asked == AUTO else "; ") + self.reason() + ")"


comptime OP_SUBF = 11    # float64 x - y (three-valued logic: 1.0 - unknown), the kernel's OP_SUB
comptime OP_LT = 20      # query.mojo has no names for the kernel's float64 compares OP_LT .. OP_NE (20 .. 25). SQL emits them on 0 / 1 predicate registers and on
comptime OP_NE = 25      # float constants (0.0, 0.5, 1.0) for NULL / unknown handling (three-valued AND / OR); the GPU kernel compares them as float64 like the CPU
                         # (pipeline_gpu.mojo OP_LT .. OP_NE). A FLOAT column and I2F never reach here: `_gpu_blocker` declines them.


def _gpu_op_ok(op: Int) -> Bool:
    """The integer instructions the builder's GPU kernel runs with the CPU's meaning (kernels_aot/pipeline_gpu.mojo)."""
    return (op == OP_LOAD_CONST or op == OP_LOADI or op == OP_IADD or op == OP_ISUB or op == OP_IMUL or op == OP_AND or op == OP_OR or op == OP_NOT or
            op == OP_SELECT or op == OP_ISNULL or op == OP_IDIV or op == OP_IMOD or op == OP_IMIN or op == OP_IMAX or op == OP_ICMP or
            op == OP_AGG_ISUM or op == OP_AGG_IMIN or op == OP_AGG_IMAX or (op >= OP_LT and op <= OP_NE) or op == OP_F2I or op == OP_SUBF or
            op == 37 or op == 47 or op == 48 or op == 49 or op == 56 or op == 19)


def _bad_op(ins: List[Int32]) -> Int:
    """The first instruction in `ins` the GPU kernel does not run (-1: none)."""
    for i in range(len(ins) // 5):
        if not _gpu_op_ok(Int(ins[i * 5])):
            return Int(ins[i * 5])
    return -1


def _gpu_blocker(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, sp: SqlProgram, two_pass: Bool, fj: Bool, scan_resident: Bool = False) -> String:
    """Why the GPU programs cannot run this query's aggregate stage ("" when they can)."""
    if q.rows:
        return "a query without aggregates runs on the CPU"
    if not fj and src.kind != SRC_TABLE and not (src.kind == SRC_SCAN and scan_resident):
        return "a " + ("frame" if src.kind == SRC_FRAME else "Parquet or CSV scan") + " runs on the CPU (the GPU runs a table or an attached DeviceTable(scan))"
    if plan.group == G_HASHED:
        if (APPLE_GPU and not metal_jit_available()) or plan.runs or plan.key_words() < 1 or plan.key_words() > MAX_HASH_KEYS:
            return "hashed groups run on the CPU (sorted runs, too many keys, or Apple GPU)"
    if sp.p.mat or two_pass or q.fold_keys >= 0:
        return "count(DISTINCT), median, quantiles and min / max of TEXT run on the CPU"
    if sp.p.has_float or sp.p.repro:
        return "a FLOAT column or float arithmetic runs on the CPU (a float64 sum has one defined order there)"
    for d in sp.p.dtypes:
        if Int(d) == DT_F64:
            return "a FLOAT column runs on the CPU"
    var bad = max(_bad_op(sp.p.pred), max(_bad_op(sp.p.body), _bad_op(sp.p.aggs)))
    if bad >= 0:
        return "the program uses an instruction the GPU kernel does not run (opcode " + String(bad) + ": text, dates, IN lists, casts or float arithmetic)"
    return String()


def _stream_join_gpu_ok(ps: ProbeStream, dt: DeviceTable) -> Bool:
    """W6.2: True when a streamed join's probe is a resident scan-backed DeviceTable and every join stage
    uses GPU-direct probe keys (single own column or null-free 2-key pack)."""
    if not dt.is_resident() or ps.src.kind != SRC_SCAN or len(ps.src.overlay.mask) > 0 or len(ps.src.overlay.delta) > 0:
        return False
    if len(ps.stages) < 1 or len(ps.stages) > MAX_JOIN_STAGES:
        return False
    for s in range(len(ps.stages)):
        ref kpl = ps.stages[s].plan
        ref pcols = ps.stages[s].pcols
        if kpl.own and len(pcols) == 1:
            continue
        if (kpl.packed and kpl.nk == 2 and len(pcols) == 2 and
            len(kpl.pmuls) >= 2 and kpl.pmuls[0] == 1 and kpl.pmuls[1] == 1 and
            len(kpl.translates) >= 2 and len(kpl.translates[0]) == 0 and len(kpl.translates[1]) == 0 and
            dt.validity_address(pcols[0]) == 0 and dt.validity_address(pcols[1]) == 0):
            continue
        return False
    return True


def _pick_device(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, sp: SqlProgram, opts: PlannerOptions, two_pass: Bool,
                 fj: Optional[ArcPointer[FusedJoin]] = None) -> _Gpu:
    """CPU never touches the GPU. AUTO runs on the CPU unless a DeviceTable of this table or scan is attached (its data is resident: uploading per query costs more than
    the CPU's answer), the source has `opts.gpu_min_rows` rows (the builder's rule) and the GPU programs run the query. GPU runs what the programs run, uploading
    a table for the query when none is attached. Everything else is the CPU with the reason."""
    var g = _Gpu(opts.device)
    if opts.device == CPU:
        return g^
    var has_fj = Bool(fj)
    if has_fj:
        ref f = fj.value()[]
        if Bool(f.stream):
            ref psv = f.stream.value()[]
            var sfound = _find_device_table_src(psv.src, opts)
            if not sfound or not _stream_join_gpu_ok(psv, sfound.value()) or sfound.value().rows() < 500_000:
                g.why = "a streamed or wide join runs on the CPU"
                return g^
            var blocker = _gpu_blocker(src, q, plan, sp, two_pass, True, True)
            if blocker.byte_length() > 0:
                g.why = blocker^
                return g^
            comptime if HAS_GPU:
                if not gpu_available():
                    g.why = "no GPU found"
                    return g^
                g.use = True
                g.uploaded = False
            else:
                g.why = "no GPU on this build"
            return g^
        if len(f.stages) > MAX_JOIN_STAGES:
            g.why = "a streamed or wide join runs on the CPU"
            return g^
        var blocker = _gpu_blocker(src, q, plan, sp, two_pass, True)
        if blocker.byte_length() > 0:
            g.why = blocker^
            return g^
        var found = _find_device_table(f.probe, opts)
        var metal_fj_ok = False
        comptime if HAS_GPU and APPLE_GPU:
            if metal_jit_available() and (f.probe.rows() >= 500_000 or (opts.device == GPU and f.probe.rows() >= opts.gpu_min_rows)):
                metal_fj_ok = True
        if not metal_fj_ok and (not found or not found.value().has_device_buffers() or f.probe.rows() < 500_000):
            g.why = "a join runs on the CPU"
            return g^
        comptime if HAS_GPU:
            if metal_fj_ok:
                g.use = True
                g.uploaded = False
                if not found or found.value().metal_pin() == 0:
                    g.metal_zero_copy = True
                return g^
            if not gpu_available():
                g.why = "no GPU found"
                return g^
            g.use = True
            g.uploaded = False
        else:
            g.why = "no GPU on this build"
        return g^
    var attached_dt = _find_device_table_src(src, opts)
    var attached = Bool(attached_dt)
    var scan_resident = src.kind == SRC_SCAN and attached and attached_dt.value().is_resident()
    if opts.device == AUTO and (src.kind == SRC_TABLE or scan_resident) and src.rows() < opts.gpu_min_rows:
        g.why = "the table has " + String(src.rows()) + " rows, under the " + String(opts.gpu_min_rows) + " AUTO runs on the GPU"
        return g^
    var blocker = _gpu_blocker(src, q, plan, sp, two_pass, False, scan_resident)
    if blocker.byte_length() > 0:
        g.why = blocker^
        return g^
    var can_metal_hash = False
    comptime if HAS_GPU and APPLE_GPU:
        if plan.group == G_HASHED and src.kind == SRC_TABLE and metal_jit_available():
            if src.rows() >= 500_000 or (opts.device == GPU and src.rows() >= opts.gpu_min_rows):
                can_metal_hash = True
    if plan.group == G_HASHED and not can_metal_hash and (not attached or not attached_dt.value().has_device_buffers() or src.rows() < 500_000):
        g.why = "hashed groups on a non-resident or small table run on the CPU"
        return g^
    var can_metal_zc = False
    comptime if HAS_GPU and APPLE_GPU:
        if can_metal_hash and (not attached or attached_dt.value().metal_pin() == 0):
            can_metal_zc = True
        elif src.kind == SRC_TABLE and not attached and plan.group != G_HASHED and metal_jit_available():
            can_metal_zc = metal_jit_supported(sp.p.pred, sp.p.body, sp.p.aggs, sp.p.dtypes, len(sp.p.cols), sp.p.groups, sp.p.n_slots, sp.p.keyed)
    if opts.device == AUTO and not attached and not can_metal_zc:
        g.why = "no table resident on the GPU (attach a DeviceTable, or --device gpu uploads it for the query)"
        return g^
    comptime if HAS_GPU:
        if can_metal_zc:
            g.use = True
            g.uploaded = False
            g.metal_zero_copy = True
        else:
            if not gpu_available():
                g.why = "no GPU found"
                return g^
            g.use = True
            g.uploaded = not attached
    else:
        g.why = "no GPU on this build"
    return g^


def _find_device_table(t: SharedTable, opts: PlannerOptions) -> Optional[DeviceTable]:
    if Bool(opts.device_table) and opts.device_table.value().is_live() and opts.device_table.value().mirrors(t):
        return opts.device_table.value()
    for i in range(len(opts.device_tables)):
        if opts.device_tables[i].is_live() and opts.device_tables[i].mirrors(t):
            return opts.device_tables[i]
    return None


def _find_device_table_src(src: SqlSource, opts: PlannerOptions) -> Optional[DeviceTable]:
    """W6.2: finds a live attached DeviceTable for `src` (either a `SRC_TABLE` or an unedited `SRC_SCAN`)."""
    if src.kind == SRC_TABLE:
        return _find_device_table(src.table, opts)
    if src.kind == SRC_SCAN and Bool(src.scan) and len(src.overlay.mask) == 0 and len(src.overlay.delta) == 0 and not src.scan.value().is_csv():
        ref sc = src.scan.value()
        if Bool(opts.device_table) and opts.device_table.value().is_live() and opts.device_table.value().mirrors_scan(sc) and opts.device_table.value().scan_unchanged():
            return opts.device_table.value()
        for i in range(len(opts.device_tables)):
            if opts.device_tables[i].is_live() and opts.device_tables[i].mirrors_scan(sc) and opts.device_tables[i].scan_unchanged():
                return opts.device_tables[i]
    return None


def _attached(src: SqlSource, opts: PlannerOptions) -> Bool:
    """A live DeviceTable made from this source's table or scan is attached."""
    return Bool(_find_device_table_src(src, opts))


def _side_opts(opts: PlannerOptions) -> PlannerOptions:
    """F-216: the options a join's side sub-queries (filter counts, filtered reads) run with. The join runs on the CPU, so a forced GPU is AUTO there: a side
    uses the GPU only when its table is already on it (an attached DeviceTable), never an upload to count or filter rows the CPU then joins."""
    var o = opts.copy()
    if o.device == GPU:
        o.device = AUTO
    return o^


def _key_from_probe(catalog: Catalog, q: BoundQuery, build_t: Int) -> BoundQuery:
    """F-219: an inner join's rows have equal keys on both sides, so a read of the build side's key column reads the probe side's partner instead, and a build
    side read for nothing else stays a bitmap of its keys (TPC-H Q17's outer join read `p_partkey`: a hash table of part with a gathered column, 147 ms over
    lineitem at SF10, against 63 ms for the bitmap). Only integer-like keys of one kind and scale: TEXT codes belong to each table's dictionary, a FLOAT has
    -0.0 and NaN."""
    var q2 = copy_query(q)
    ref bk = q.jk_l if build_t == 0 else q.jk_r
    ref pk = q.jk_r if build_t == 0 else q.jk_l
    var bt = catalog.sources[q.sources[build_t]].table
    var pt = catalog.sources[q.sources[1 - build_t]].table
    for k in range(len(bk)):
        var bc = bk[k] - q.tab_start[build_t]
        var pc = pk[k] - q.tab_start[1 - build_t]
        var kb = bt.kind(bc)
        if kb != pt.kind(pc) or bt.scale(bc) != pt.scale(pc) or not (kb == INT or kb == DECIMAL or kb == DATE or kb == TIMESTAMP):
            continue
        for i in range(len(q2.rexprs)):
            if q2.rexprs[i].op == B_COL and Int(q2.rexprs[i].value) == bk[k]:
                q2.rexprs[i].value = Int64(pk[k])
    return q2^


def _map_keys(m: JoinMap) -> Int:
    """F-217: the distinct keys of a join's build side: counted by a presence bitmap, else the usable rows when no key repeats (a presence-only map of another
    kind keeps one mark per key but counts its rows: unknown, -1)."""
    if m.distinct >= 0:
        return m.distinct
    if m.unique and not m.presence:
        return m.nvalid
    return -1


def _join_rows_out(opts: PlannerOptions, defer_probe: Int, lrows: Int, rrows: Int, kind: Int, unique: Bool, np: Int, nkeys: Int, lo: Int64, hi: Int64) -> Int:
    """F-217: the rows a fused join is estimated to give its aggregate (-1: unknown, the probe's rows stand): the multi-way planner's estimate for its last join,
    else the counted rows of a probe side whose filter runs in the pipeline, when no probe row can have two partners (unique build keys, or a semi / anti join).
    An inner join on unique keys or a semi join then keeps a probe row only when its key is one of the build's `nkeys`, which lie in `lo .. hi`: when they are
    few for that range the rows are cut by that share (TPC-H Q17's average over the 2,044 parts of one brand, spread over 2,000,000 keys). The share assumes the
    probe's keys spread over the range as evenly as the build's: a foreign key into a sparse primary key (ids 1000, 2000, ...) matches every row and is cut
    anyway. The estimate only chooses dense or hashed groups (planner.mojo), so a wrong one costs speed, never an answer."""
    if opts.join_est_rows >= 0:
        return opts.join_est_rows
    var est = -1
    if defer_probe >= 0 and (unique or kind >= 2):
        est = lrows if defer_probe == 0 else rrows
    var span = Int(hi) - Int(lo) + 1
    if (kind == 0 or kind == 2) and unique and nkeys > 0 and span > nkeys:
        var base = est if est >= 0 else np
        est = (base * nkeys + span - 1) // span
    return est


def _gpu_open(src: SqlSource, opts: PlannerOptions, mut g: _Gpu, fj: Optional[ArcPointer[FusedJoin]] = None) raises:
    """The device copy of the table or scan: the attached one, else the table is uploaded for this query (every column: `DeviceTable` takes a whole table). A table that
    does not fit stays unresident (it runs in pieces). A copy uploaded by an earlier run of this query (the 128-bit retry) is released first."""
    g.dt = None
    if g.metal_zero_copy:
        return
    if fj:
        if fj.value()[].stream:
            var found = _find_device_table_src(fj.value()[].stream.value()[].src, opts)
            if found:
                g.dt = found.value()
            return
        var found = _find_device_table(fj.value()[].probe, opts)
        if found:
            g.dt = found.value()
        return
    var found = _find_device_table_src(src, opts)
    if found:
        g.dt = found.value()
    elif src.kind == SRC_TABLE:
        g.dt = DeviceTable(src.table)


def _gpu_chunk(chunk: SharedTable, sp: SqlProgram, mut g: _Gpu, job: JobCtl, col_map: List[Int] = List[Int]()) raises -> Optional[QueryResult]:
    """The program over the chunk on the GPU, or None (the CPU answers; `g.declined` says why). Same program, same answer."""
    comptime if HAS_GPU:
        var none = List[UInt8]()
        if g.metal_zero_copy:
            var got_m = _run_metal_jit_table(chunk, sp.p, none, sp.set_bytes, sp.set_meta, col_map)
            if not got_m:
                g.declined = "Metal JIT declined this program"
                return None
            g.ran = True
            return got_m.take()
        var fb = String()
        var dt = g.dt.value()
        var r = QueryResult()
        if dt.is_resident():
            var got = _run_gpu(dt, chunk, sp.p, none, False, fb, sp.set_bytes, sp.set_meta, col_map)
            if not got:
                g.declined = fb^
                return None
            r = got.take()
        elif dt.is_scan():
            g.declined = "the attached scan DeviceTable is not resident in VRAM"
            return None
        else:
            r = _run_gpu_pieces(dt, chunk, sp.p, none, False, fb, job, sp.set_bytes, sp.set_meta)
        g.ran = True
        return r^
    return None


def _is_gpu_resident(t: SharedTable, opts: PlannerOptions) -> Bool:
    if not HAS_GPU or opts.device == CPU:
        return False
    var dt = _find_device_table(t, opts)
    return Bool(dt) and dt.value().has_device_buffers()


def _ensure_fj_probe_keys(fj: Optional[ArcPointer[FusedJoin]], chunk: SharedTable, threads: Int):
    if not fj:
        return
    ref fjv = fj.value()[]
    if len(fjv.stages) > 0:
        for s in range(len(fjv.stages)):
            materialize_probe_pack2(fjv.stages[s].keys, chunk, threads)
    else:
        materialize_probe_pack2(fjv.keys, chunk, threads)


def _pk_dt_code(dt: Int32) -> Int:
    """Encodes a DeviceTable col_dtype into st[5] bits: 0=Int64, 1=Int32, 2=UInt8."""
    if dt == 0:
        return 1
    if dt == 4:
        return 2
    return 0


def _sample_col_max_abs(t: SharedTable, c: Int) -> Int128:
    var n = t.rows()
    if n <= 0 or c < 0 or c >= t.columns():
        return Int128(0)
    var cv = t.col_view(c)
    var step = max(n // 1024, 1)
    var best = Int128(0)
    var i = 0
    while i < n:
        var v = Int128(cv.get(i))
        var av = -v if v < 0 else v
        if av > best:
            best = av
        i += step
    var last = Int128(cv.get(n - 1))
    var al = -last if last < 0 else last
    if al > best:
        best = al
    return best


def _capped_product(a: Int128, b: Int128, cap: Int128) -> Int128:
    """min(a * b, cap) for a, b > 0 and a cap up to 2^100, without a 128-bit division (it links ___divti3, which Apple's libSystem lacks:
    scripts/check_mac_link.sh). The product of an m-bit and an n-bit number is at least 2^(m + n - 2): past 126 bits it is over the cap, else it fits."""
    var bits = 256 - Int(count_leading_zeros(a)) - Int(count_leading_zeros(b))
    return cap if bits > 126 else min(a * b, cap)


def _expr_max_abs(rexprs: List[BExpr], idx: Int, src: SqlSource, depth: Int = 0) -> Int128:
    if idx < 0 or depth > 16:
        return Int128(0)
    comptime CAP: Int128 = Int128(1) << Int128(100)
    ref x = rexprs[idx]
    if x.op == B_LIT:
        var v = Int128(x.value)
        return -v if v < 0 else v
    if x.op == B_COL:
        if src.kind == SRC_TABLE:
            return _sample_col_max_abs(src.table, Int(x.value))
        if src.kind == SRC_SCAN and Bool(src.scan):
            var r = src.scan.value().column_range(Int(x.value))
            if r[0] and r[1] <= r[2]:
                var lo = Int128(r[1])
                var hi = Int128(r[2])
                var alo = -lo if lo < 0 else lo
                var ahi = -hi if hi < 0 else hi
                return max(alo, ahi)
        return Int128(0)
    if x.op == B_NEG:
        return _expr_max_abs(rexprs, x.a, src, depth + 1)
    if x.op == B_RESCALE:
        var a = _expr_max_abs(rexprs, x.a, src, depth + 1)
        if a <= 0 or x.value <= 0 or x.value > 18:
            return a
        var p10 = Int128(1)
        for _ in range(Int(x.value)):
            p10 *= 10
        return _capped_product(a, p10, CAP)
    if x.op == B_ADD or x.op == B_SUB:
        var a = _expr_max_abs(rexprs, x.a, src, depth + 1)
        var b = _expr_max_abs(rexprs, x.b, src, depth + 1)
        if a == 0 or b == 0:
            return max(a, b)
        return min(a + b, CAP)
    if x.op == B_MUL:
        var a = _expr_max_abs(rexprs, x.a, src, depth + 1)
        var b = _expr_max_abs(rexprs, x.b, src, depth + 1)
        if a == 0 or b == 0:
            return Int128(0)
        return _capped_product(a, b, CAP)
    if x.op == B_CASE or x.op == B_COALESCE:
        var best = Int128(0)
        var step = 2 if x.op == B_CASE else 1
        var start = 1 if x.op == B_CASE else 0
        var i = start
        while i < len(x.items):
            var v = _expr_max_abs(rexprs, x.items[i], src, depth + 1)
            if v > best:
                best = v
            i += step
        if x.op == B_CASE and len(x.items) % 2 == 1:
            var v = _expr_max_abs(rexprs, x.items[len(x.items) - 1], src, depth + 1)
            if v > best:
                best = v
        return best
    return Int128(0)


def _needs_wide_sums(src: SqlSource, q: BoundQuery, plan: PhysicalPlan) -> Bool:
    """Wave 4A: predicts when an integer/DECIMAL SUM on a very large table (>=100M rows) will overflow int64,
    avoiding a doomed first pass over the whole table before retrying in 128-bit split-sum mode."""
    if (src.kind != SRC_TABLE and src.kind != SRC_SCAN) or src.rows() < 100_000_000 or not _sums_integers(q):
        return False
    var divs = max(plan.domain if plan.group == G_DENSE else 1, 1)
    var most = Int128(Int64.MAX // Int64(max(src.rows() // divs, 1)))      # (an int64 division: a 128-bit one links ___divti3, which Apple's libSystem lacks)
    for a in q.aggs:
        if (a.func == F_SUM or a.func == F_AVG) and (a.kind == INT.value or a.kind == DECIMAL.value) and a.arg >= 0:
            var m = _expr_max_abs(q.rexprs, a.arg, src)
            if m > most:
                return True
    return False


def _collect_metal_pins(opts: PlannerOptions, g: _Gpu) -> List[Int]:
    var pins = List[Int]()
    if g.dt and g.dt.value().metal_pin() != 0:
        pins.append(g.dt.value().metal_pin())
    if opts.device_table and opts.device_table.value().metal_pin() != 0:
        pins.append(opts.device_table.value().metal_pin())
    for i in range(len(opts.device_tables)):
        var hp = opts.device_tables[i].metal_pin()
        if hp != 0:
            pins.append(hp)
    return pins^


def _fill_metal_join_stages(
    probe: SharedTable, fj: FusedJoin, n_stages: Int,
    mut stages_host: List[Int64], mut stage_buf_bytes: List[UInt64],
):
    var n_rows = probe.rows()
    var is_star = len(fj.stages) > 0
    for s in range(n_stages):
        var m_arc = fj.stages[s].map if is_star else fj.map
        ref m = m_arc[]
        var own_pc_s = fj.stages[s].keys.own_pcol if is_star else fj.keys.own_pcol
        var pk_addr_s = fj.stages[s].keys.pk_addr if is_star else fj.keys.pk_addr
        var pk_dtype_s: Int32 = fj.stages[s].keys.pk_dtype if is_star else fj.keys.pk_dtype
        var po_addr_s = fj.stages[s].keys.po_addr if is_star else fj.keys.po_addr
        var p2_c0 = fj.stages[s].keys.pack2_col0 if is_star else fj.keys.pack2_col0
        var p2_c1 = fj.stages[s].keys.pack2_col1 if is_star else fj.keys.pack2_col1
        var p2_lo0: Int64 = fj.stages[s].keys.pack2_lo0 if is_star else fj.keys.pack2_lo0
        var p2_sp0: UInt64 = fj.stages[s].keys.pack2_span0 if is_star else fj.keys.pack2_span0
        var p2_lo1: Int64 = fj.stages[s].keys.pack2_lo1 if is_star else fj.keys.pack2_lo1
        var p2_sp1: UInt64 = fj.stages[s].keys.pack2_span1 if is_star else fj.keys.pack2_span1
        var fmode_s = 0 if is_star else fj.fmode
        var pk_a = 0
        var pk_b: UInt64 = 0
        var pk2_a = 0
        var pk2_b: UInt64 = 0
        var pk_dt = 0
        var pk2_dt = 0
        var po_a = 0
        var po_b: UInt64 = 0
        var ok_is_bits = 0
        if p2_c0 >= 0 and p2_c1 >= 0:
            var cv0 = probe.col_view(p2_c0)
            var cv1 = probe.col_view(p2_c1)
            pk_a = cv0.addr
            pk_b = UInt64(n_rows * col_elem_bytes(cv0.dtype))
            pk_dt = _pk_dt_code(cv0.dtype)
            pk2_a = cv1.addr
            pk2_b = UInt64(n_rows * col_elem_bytes(cv1.dtype))
            pk2_dt = _pk_dt_code(cv1.dtype)
        else:
            var matched_col = -1
            if own_pc_s >= 0 and own_pc_s < probe.columns():
                var cv = probe.col_view(own_pc_s)
                pk_a = cv.addr
                pk_b = UInt64(n_rows * col_elem_bytes(cv.dtype))
                pk_dt = _pk_dt_code(cv.dtype)
                matched_col = own_pc_s
            else:
                for c in range(probe.columns()):
                    var cv = probe.col_view(c)
                    if pk_addr_s == cv.addr:
                        pk_a = cv.addr
                        pk_b = UInt64(n_rows * col_elem_bytes(cv.dtype))
                        pk_dt = _pk_dt_code(cv.dtype)
                        matched_col = c
                        break
            if pk_a == 0 and pk_addr_s != 0 and n_rows > 0:
                pk_a = pk_addr_s
                pk_dt = _pk_dt_code(pk_dtype_s)
                pk_b = UInt64(n_rows * col_elem_bytes(pk_dtype_s))
            if po_addr_s != 0 and n_rows > 0:
                if matched_col >= 0 and probe._table[].cols[matched_col].validity_address() != 0:
                    po_a = probe._table[].cols[matched_col].validity_address()
                    po_b = UInt64((n_rows + 7) // 8)
                    ok_is_bits = 1
                else:
                    po_a = po_addr_s
                    po_b = UInt64(n_rows)
        var bm_a = m.bitmap if (m.bitmap != 0 and m.span > 0) else 0
        var bm_b = UInt64((m.span + 7) // 8 + 8) if bm_a != 0 else UInt64(0)
        var bl_a = m.bloom if m.bloom != 0 else 0
        var bl_b = UInt64((Int(m.bmask) + 1) * 8) if bl_a != 0 else UInt64(0)
        var dir_a = (m.u if m.unique else m.s) if (m.mode == 1 and m.span > 0) else 0
        var dir_b = UInt64(m.span * 4) if dir_a != 0 else UInt64(0)
        var eoff_a = m.eoff if (m.mode == 2 and m.eoff != 0 and m.ent != 0) else 0
        var npart = 1 << m.pbits
        var eoff_b = UInt64((npart + 1) * 8) if eoff_a != 0 else UInt64(0)
        var ent_a = 0
        var ent_b: UInt64 = 0
        if eoff_a != 0:
            var tot_ent = Int(LP(unsafe_from_address=m.eoff)[npart])
            if tot_ent > 0:
                ent_a = m.ent
                ent_b = UInt64(16 * tot_ent)
        var csr_a = m.r if (not m.unique and m.r != 0 and m.nvalid > 0) else 0
        var csr_b = UInt64(m.nvalid * 4) if csr_a != 0 else UInt64(0)

        var base_s = s * JOIN_STAGE_WORDS
        stages_host[base_s + 0] = Int64(m.mode)
        stages_host[base_s + 1] = Int64(fmode_s)
        stages_host[base_s + 2] = Int64(1 if m.unique else 0)
        stages_host[base_s + 3] = Int64(pk_a)
        stages_host[base_s + 4] = Int64(po_a)
        stages_host[base_s + 5] = Int64(ok_is_bits | (pk_dt << 8) | (pk2_dt << 16))
        stages_host[base_s + 6] = m.lo
        stages_host[base_s + 7] = Int64(UInt64(m.hi) - UInt64(m.lo))
        stages_host[base_s + 8] = Int64(bm_a)
        stages_host[base_s + 9] = Int64(bl_a)
        stages_host[base_s + 10] = Int64(m.bmask)
        stages_host[base_s + 11] = Int64(dir_a)
        stages_host[base_s + 12] = Int64(eoff_a)
        stages_host[base_s + 13] = Int64(ent_a)
        stages_host[base_s + 14] = Int64(m.pbits)
        stages_host[base_s + 15] = Int64(csr_a)
        stages_host[base_s + 16] = Int64(pk2_a)
        stages_host[base_s + 17] = p2_lo0
        stages_host[base_s + 18] = Int64(p2_sp0)
        stages_host[base_s + 19] = p2_lo1
        stages_host[base_s + 20] = Int64(p2_sp1)
        stages_host[base_s + 21] = Int64(p2_sp0)

        var bb = s * 9
        stage_buf_bytes[bb + 0] = pk_b
        stage_buf_bytes[bb + 1] = po_b
        stage_buf_bytes[bb + 2] = bm_b
        stage_buf_bytes[bb + 3] = bl_b
        stage_buf_bytes[bb + 4] = dir_b
        stage_buf_bytes[bb + 5] = eoff_b
        stage_buf_bytes[bb + 6] = ent_b
        stage_buf_bytes[bb + 7] = csr_b
        stage_buf_bytes[bb + 8] = pk2_b


def _run_metal_dense_fused(
    probe: SharedTable, sp: SqlProgram, fj: FusedJoin,
    opts: PlannerOptions, mut g: _Gpu, col_map: List[Int] = List[Int](),
) raises -> Optional[QueryResult]:
    """Wave 7C.3: Zero-copy Apple Silicon Metal JIT for fused joins (global & dense group-by)."""
    ref p = sp.p
    if p.has_float or p.repro or Bool(fj.stream):
        return None
    var n_stages = len(fj.stages) if len(fj.stages) > 0 else 1
    if n_stages < 1 or n_stages > MAX_JOIN_STAGES:
        return None
    var split_mode = 0
    if fj.pred_first and p.pred_reg >= 0 and pred_reads_probe_only(p, fj.n_probe_cols):
        split_mode = 1
    elif pred_splits(p, fj.n_probe_cols):
        split_mode = 2
    var ins = p.pred.copy()
    ins.extend(p.body.copy())
    ins.extend(p.aggs.copy())
    var comp = _compact_registers_split(p.pred_reg, p.pre_reg, p.post_reg, ins)
    var n_regs = comp[0]
    var new_pred = comp[1]
    var new_pre = comp[2]
    var new_post = comp[3]
    var np_i = len(p.pred) // 5
    var nb_i = len(p.body) // 5
    var na_i = len(p.aggs) // 5
    var c_pred = List[Int32](capacity=np_i * 5)
    for i in range(np_i * 5):
        c_pred.append(ins[i])
    var c_body = List[Int32](capacity=nb_i * 5)
    for i in range(nb_i * 5):
        c_body.append(ins[np_i * 5 + i])
    var c_aggs = List[Int32](capacity=na_i * 5)
    for i in range(na_i * 5):
        c_aggs.append(ins[(np_i + nb_i) * 5 + i])

    var n_rows = probe.rows()
    var n_cols = len(p.cols)
    var col_addrs = List[UInt64](length=n_cols, fill=0)
    var col_bytes = List[UInt64](length=n_cols, fill=0)
    var cstage = List[Int32](length=n_cols, fill=Int32(-1))
    var dtypes = p.dtypes.copy()
    for i in range(n_cols):
        var c = p.cols[i]
        var dt_i = Int(dtypes[i]) & 255
        if dt_i == 7:
            cstage[i] = Int32(fj.partner_stage[c - fj.n_probe_cols]) if c >= fj.n_probe_cols else Int32(-1)
        elif c >= fj.n_probe_cols:
            var p_idx = c - fj.n_probe_cols
            cstage[i] = Int32(fj.partner_stage[p_idx])
            var ptbl = fj.partner_table[p_idx]
            var pv = ptbl.col_view(fj.partner[p_idx])
            col_addrs[i] = UInt64(pv.addr)
            col_bytes[i] = UInt64(ptbl.rows() * col_elem_bytes(pv.dtype))
            if dt_i == DT_I64 or dt_i == 8:
                dtypes[i] = (dtypes[i] & ~Int32(255)) | pv.dtype
        elif c >= 0:
            var sc = col_map[c] if len(col_map) > 0 else c
            var cv = probe.col_view(sc)
            col_addrs[i] = UInt64(cv.addr)
            col_bytes[i] = UInt64(n_rows * col_elem_bytes(cv.dtype))
            if dt_i == DT_I64 or dt_i == 8:
                dtypes[i] = (dtypes[i] & ~Int32(255)) | cv.dtype
        elif c == -1_000_000 or c == -5_000_000:
            pass
        else:
            var tc = -1 - c
            if tc >= fj.n_probe_cols:
                var p_idx = tc - fj.n_probe_cols
                cstage[i] = Int32(fj.partner_stage[p_idx])
                var ptbl = fj.partner_table[p_idx]
                var va = ptbl.col_view(fj.partner[p_idx]).validity
                if va != 0:
                    col_addrs[i] = UInt64(va)
                    col_bytes[i] = UInt64((ptbl.rows() + 7) // 8)
            else:
                var sc = col_map[tc] if len(col_map) > 0 else tc
                var va = probe.col_view(sc).validity
                if va != 0:
                    col_addrs[i] = UInt64(va)
                    col_bytes[i] = UInt64((n_rows + 7) // 8)

    var stages_host = List[Int64](length=n_stages * JOIN_STAGE_WORDS, fill=0)
    var stage_buf_bytes = List[UInt64](length=n_stages * 9, fill=0)
    _fill_metal_join_stages(probe, fj, n_stages, stages_host, stage_buf_bytes)

    var A = p.n_slots
    var G = p.groups
    var out_vals_i64 = List[Int64](length=max(A * G, 1), fill=0)
    var out_cnt = List[Int64](length=G, fill=0)
    var out_ovf: Int64 = 0
    var pins = _collect_metal_pins(opts, g)
    var rc = run_metal_jit_join_agg(
        c_pred, c_body, c_aggs, new_pred, split_mode, p.pre_n, new_pre, new_post,
        n_regs, dtypes, col_addrs, col_bytes, cstage, n_stages, stages_host, stage_buf_bytes,
        p.consts, sp.set_bytes, sp.set_meta, n_rows, G, A, p.keyed, pins,
        out_vals_i64, out_cnt, out_ovf,
    )
    _ = probe.rows()
    if rc != 0:
        g.declined = "Metal JIT join declined (code " + String(rc) + ")"
        return None
    if out_ovf != 0:
        raise Error(OVERFLOW_MESSAGE)
    var out_vals = List[Float64](length=A * G, fill=0.0)
    for i in range(A * G):
        out_vals[i] = Float64(from_bits=UInt64(out_vals_i64[i]))
    g.ran = True
    return _make_result(p, out_vals, out_cnt)


def _run_metal_hashed(
    chunk: SharedTable, sp: SqlProgram, nkw: Int, est_groups: Int,
    fj: Optional[ArcPointer[FusedJoin]], opts: PlannerOptions, mut g: _Gpu,
    col_map: List[Int] = List[Int](),
) raises -> Optional[Partial]:
    """Wave 7C.3: Zero-copy Apple Silicon Metal 3.2 JIT for lock-free hashed group-by (plain or fused join)."""
    ref p = sp.p
    if p.has_float or p.repro or nkw < 1 or nkw > MAX_HASH_KEYS:
        return None
    var has_fj = Bool(fj)
    if has_fj and Bool(fj.value()[].stream):
        return None
    var n_stages = 0
    if has_fj:
        n_stages = len(fj.value()[].stages) if len(fj.value()[].stages) > 0 else 1
        if n_stages < 1 or n_stages > MAX_JOIN_STAGES:
            return None
    var split_mode = 0
    if has_fj:
        if fj.value()[].pred_first and p.pred_reg >= 0 and pred_reads_probe_only(p, fj.value()[].n_probe_cols):
            split_mode = 1
        elif pred_splits(p, fj.value()[].n_probe_cols):
            split_mode = 2
    var ins = p.pred.copy()
    ins.extend(p.body.copy())
    ins.extend(p.aggs.copy())
    var comp = _compact_registers_split(p.pred_reg, p.pre_reg, p.post_reg, ins, nkw)
    var n_regs = comp[0]
    var new_pred = comp[1]
    var new_pre = comp[2]
    var new_post = comp[3]
    var np_i = len(p.pred) // 5
    var nb_i = len(p.body) // 5
    var na_i = len(p.aggs) // 5
    var c_pred = List[Int32](capacity=np_i * 5)
    for i in range(np_i * 5):
        c_pred.append(ins[i])
    var c_body = List[Int32](capacity=nb_i * 5)
    for i in range(nb_i * 5):
        c_body.append(ins[np_i * 5 + i])
    var c_aggs = List[Int32](capacity=na_i * 5)
    for i in range(na_i * 5):
        c_aggs.append(ins[(np_i + nb_i) * 5 + i])

    var n_rows = chunk.rows()
    var n_cols = len(p.cols)
    var col_addrs = List[UInt64](length=n_cols, fill=0)
    var col_bytes = List[UInt64](length=n_cols, fill=0)
    var cstage = List[Int32](length=n_cols, fill=Int32(-1))
    var dtypes = p.dtypes.copy()
    var stages_host = List[Int64](length=max(n_stages, 1) * JOIN_STAGE_WORDS, fill=0)
    var stage_buf_bytes = List[UInt64](length=max(n_stages, 1) * 9, fill=0)
    if has_fj:
        ref fjv = fj.value()[]
        for i in range(n_cols):
            var c = p.cols[i]
            var dt_i = Int(dtypes[i]) & 255
            if dt_i == 7:
                if c >= fjv.n_probe_cols:
                    var p_idx = c - fjv.n_probe_cols
                    cstage[i] = Int32(fjv.partner_stage[p_idx])
                    var ptbl = fjv.partner_table[p_idx]
                    var va = ptbl.col_view(fjv.partner[p_idx]).validity
                    if va != 0:
                        col_addrs[i] = UInt64(va)
                        col_bytes[i] = UInt64((ptbl.rows() + 7) // 8)
                else:
                    var sc = col_map[c] if len(col_map) > 0 else c
                    var va = chunk.col_view(sc).validity
                    if va != 0:
                        col_addrs[i] = UInt64(va)
                        col_bytes[i] = UInt64((n_rows + 7) // 8)
            elif c >= fjv.n_probe_cols:
                var p_idx = c - fjv.n_probe_cols
                cstage[i] = Int32(fjv.partner_stage[p_idx])
                var ptbl = fjv.partner_table[p_idx]
                var pv = ptbl.col_view(fjv.partner[p_idx])
                col_addrs[i] = UInt64(pv.addr)
                col_bytes[i] = UInt64(ptbl.rows() * col_elem_bytes(pv.dtype))
                if dt_i == DT_I64 or dt_i == 8:
                    dtypes[i] = (dtypes[i] & ~Int32(255)) | pv.dtype
            elif c >= 0:
                var sc = col_map[c] if len(col_map) > 0 else c
                var cv = chunk.col_view(sc)
                col_addrs[i] = UInt64(cv.addr)
                col_bytes[i] = UInt64(n_rows * col_elem_bytes(cv.dtype))
                if dt_i == DT_I64 or dt_i == 8:
                    dtypes[i] = (dtypes[i] & ~Int32(255)) | cv.dtype
            elif c == -1_000_000 or c == -5_000_000:
                pass
            else:
                var tc = -1 - c
                if tc >= fjv.n_probe_cols:
                    var p_idx = tc - fjv.n_probe_cols
                    cstage[i] = Int32(fjv.partner_stage[p_idx])
                    var ptbl = fjv.partner_table[p_idx]
                    var va = ptbl.col_view(fjv.partner[p_idx]).validity
                    if va != 0:
                        col_addrs[i] = UInt64(va)
                        col_bytes[i] = UInt64((ptbl.rows() + 7) // 8)
                else:
                    var sc = col_map[tc] if len(col_map) > 0 else tc
                    var va = chunk.col_view(sc).validity
                    if va != 0:
                        col_addrs[i] = UInt64(va)
                        col_bytes[i] = UInt64((n_rows + 7) // 8)
        _fill_metal_join_stages(chunk, fjv, n_stages, stages_host, stage_buf_bytes)
    else:
        for i in range(n_cols):
            var c = p.cols[i]
            var dt_i = Int(dtypes[i]) & 255
            if c >= 0:
                var sc = col_map[c] if len(col_map) > 0 else c
                var cv = chunk.col_view(sc)
                col_addrs[i] = UInt64(cv.addr)
                col_bytes[i] = UInt64(n_rows * col_elem_bytes(cv.dtype))
                if dt_i == DT_I64 or dt_i == 8:
                    dtypes[i] = (dtypes[i] & ~Int32(255)) | cv.dtype
            elif c == -1_000_000 or c == -5_000_000:
                pass
            else:
                var tc = -1 - c
                var sc = col_map[tc] if len(col_map) > 0 else tc
                var va = chunk.col_view(sc).validity
                if va != 0:
                    col_addrs[i] = UInt64(va)
                    col_bytes[i] = UInt64((n_rows + 7) // 8)

    var A = p.n_slots
    var max_ht_cap = 4_194_304
    if not has_fj and est_groups > (max_ht_cap * 3) // 4:
        g.declined = "estimated " + String(est_groups) + " groups exceeds Metal hash cap"
        return None
    var ht_cap = _next_pow2(max(min(max(est_groups, 16_384) * 2, max_ht_cap), 65_536))
    var pins = _collect_metal_pins(opts, g)

    while True:
        var ng64: Int64 = 0
        var full64: Int64 = 0
        var ovf64: Int64 = 0
        var kw_p = 0
        var vals_p = 0
        var cnt_p = 0
        var rc = run_metal_jit_hashed(
            c_pred, c_body, c_aggs, new_pred, split_mode, p.pre_n, new_pre, new_post,
            n_regs, dtypes, col_addrs, col_bytes, cstage, n_stages, stages_host, stage_buf_bytes,
            p.consts, sp.set_bytes, sp.set_meta, n_rows, nkw, A, ht_cap, pins,
            ng64, full64, ovf64, kw_p, vals_p, cnt_p,
        )
        _ = chunk.rows()
        if rc != 0:
            metal_jit_free_buf(kw_p); metal_jit_free_buf(vals_p); metal_jit_free_buf(cnt_p)
            g.declined = "Metal JIT hashed declined (code " + String(rc) + ")"
            return None
        if ovf64 != 0:
            metal_jit_free_buf(kw_p); metal_jit_free_buf(vals_p); metal_jit_free_buf(cnt_p)
            raise Error(OVERFLOW_MESSAGE)
        if full64 != 0:
            metal_jit_free_buf(kw_p); metal_jit_free_buf(vals_p); metal_jit_free_buf(cnt_p)
            if ht_cap < max_ht_cap:
                ht_cap = min(ht_cap * 4, max_ht_cap)
                continue
            g.declined = "the Metal hash table filled past " + String(ht_cap) + " slots"
            return None
        var ng = Int(ng64)
        var out = Partial()
        for _ in range(A):
            out.slots.append(List[Int](unsafe_uninit_length=ng))
        out.counts = List[Int](unsafe_uninit_length=ng)
        for _ in range(nkw):
            out.kw.append(List[Int64](unsafe_uninit_length=ng))
        if ng > 0:
            for k in range(nkw):
                _ = external_call["memcpy", Int](Int(out.kw[k].unsafe_ptr()), kw_p + k * ng * 8, ng * 8)
            for a in range(A):
                _ = external_call["memcpy", Int](Int(out.slots[a].unsafe_ptr()), vals_p + a * ng * 8, ng * 8)
            _ = external_call["memcpy", Int](Int(out.counts.unsafe_ptr()), cnt_p, ng * 8)
        metal_jit_free_buf(kw_p); metal_jit_free_buf(vals_p); metal_jit_free_buf(cnt_p)
        g.ran = True
        return out^


def _bits_to_device(ctx: DeviceContext, addr: Int, nbytes: Int) raises -> DeviceBuffer[DType.uint8]:
    """`nbytes` of a host bitmap on the device, with 8 zero bytes after them for a kernel that reads a word past the end. Only the host's own
    bytes are read (F-287: the copy used to read the 8 extra ones too)."""
    var buf = ctx.enqueue_create_buffer[DType.uint8](nbytes + 8)
    ctx.enqueue_memset(buf, 0)
    var dst = buf.create_sub_buffer[DType.uint8](0, nbytes)
    ctx.enqueue_copy(dst_buf=dst, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=addr))
    return buf^


def _run_dense_fused_gpu(probe: SharedTable, sp: SqlProgram, fj: FusedJoin,
                         opts: PlannerOptions, mut g: _Gpu, col_map: List[Int] = List[Int]()) raises -> Optional[QueryResult]:
    """Wave 2B / W6.2: Runs a dense/global fused join (single inner/left/semi/anti or multi-dimension star) on the GPU
    against a resident probe DeviceTable (table-backed or scan-backed), uploading only compact JoinMaps and needed build-side columns."""
    comptime if HAS_GPU:
        comptime if APPLE_GPU:
            if metal_jit_available() and (g.metal_zero_copy or (g.dt and g.dt.value().metal_pin() != 0)):
                return _run_metal_dense_fused(probe, sp, fj, opts, g, col_map)
            g.declined = "the Apple GPU join kernel requires unified-memory Metal JIT"
            return None
        ref p = sp.p
        var is_stream = Bool(fj.stream)
        var n_stages = len(fj.stream.value()[].stages) if is_stream else (len(fj.stages) if len(fj.stages) > 0 else 1)
        if n_stages < 1 or n_stages > MAX_JOIN_STAGES or not g.dt.value().has_device_buffers():
            return None
        var ctx = g.dt.value().context()
        var split_mode = 0
        if fj.pred_first and p.pred_reg >= 0 and pred_reads_probe_only(p, fj.n_probe_cols):
            split_mode = 1
        elif pred_splits(p, fj.n_probe_cols):
            split_mode = 2
        var ins = p.pred.copy()
        ins.extend(p.body.copy())
        ins.extend(p.aggs.copy())
        var comp = _compact_registers_split(p.pred_reg, p.pre_reg, p.post_reg, ins)
        var n_regs = comp[0]
        var new_pred = comp[1]
        var new_pre = comp[2]
        var new_post = comp[3]
        var code = List[Int32]()
        var header: List[Int] = [MAGIC, n_regs, 0, len(p.pred) // 5, len(p.body) // 5, len(p.aggs) // 5,
                                 new_pred, len(p.cols), 0, 0, 0, 0, 0, 0, 0, 0]
        for h in header:
            code.append(Int32(h))
        code.extend(ins^)
        var A = p.n_slots
        var G = p.groups
        var agg_base = (len(p.pred) + len(p.body)) // 5
        comptime if APPLE_GPU:
            if not int_word_program_ok(code, (len(code) - GPU_HDR) // 5, agg_base):
                g.declined = "the Apple GPU join kernel runs integer programs only"
                return None
        var consts = List[Float64](length=GPU_MAX_CONSTS, fill=0.0)
        for k in range(len(p.consts)):
            consts[k] = Float64(from_bits=UInt64(p.consts[k]))
        var ident = List[Float64](length=max(A, 1), fill=0.0)
        for a in range(len(p.aggs) // 5):
            var op = Int(p.aggs[a * 5])
            var slot = Int(p.aggs[a * 5 + 1])
            if op == OP_AGG_IMIN:
                ident[slot] = Float64(from_bits=UInt64(Int64.MAX))
            elif op == OP_AGG_IMAX:
                ident[slot] = Float64(from_bits=UInt64(Int64.MIN))

        # Keep all temporary GPU buffers alive until after ctx.synchronize()!
        var u8_bufs = List[DeviceBuffer[DType.uint8]]()
        var i32_bufs = List[DeviceBuffer[DType.int32]]()
        var i64_bufs = List[DeviceBuffer[DType.int64]]()
        var u64_bufs = List[DeviceBuffer[DType.uint64]]()
        try:
            # 1. Resolve/upload only referenced partner columns
            var np = len(fj.partner)
            var partner_data = List[Int](length=np, fill=0)
            var partner_valid = List[Int](length=np, fill=0)
            var partner_dt = List[Int32](length=np, fill=Int32(1))
            var need_pdata = List[Bool](length=np, fill=False)
            var need_pvalid = List[Bool](length=np, fill=False)
            for i in range(len(p.cols)):
                var tc = p.cols[i]
                var dt_i = Int(p.dtypes[i]) & 255
                if dt_i == 7:
                    if tc >= fj.n_probe_cols:
                        need_pvalid[tc - fj.n_probe_cols] = True
                elif tc >= fj.n_probe_cols:
                    need_pdata[tc - fj.n_probe_cols] = True
                elif tc < 0 and tc != -1_000_000 and tc != -5_000_000:
                    var vtc = -1 - tc
                    if vtc >= fj.n_probe_cols:
                        need_pvalid[vtc - fj.n_probe_cols] = True
            for j in range(np):
                if not need_pdata[j] and not need_pvalid[j]:
                    continue
                var ptbl = fj.partner_table[j]
                var bc = fj.partner[j]
                var pdt = _find_device_table(ptbl, opts)
                if pdt and pdt.value().has_device_buffers():
                    partner_data[j] = pdt.value().data_address(bc)
                    partner_valid[j] = pdt.value().validity_address(bc)
                    partner_dt[j] = pdt.value().col_dtype(bc)
                else:
                    var pv = ptbl.col_view(bc)
                    if need_pdata[j] and ptbl.rows() > 0:
                        if pv.dtype == COL_DT_U8:
                            var b = ctx.enqueue_create_buffer[DType.uint8](ptbl.rows())
                            ctx.enqueue_copy(dst_buf=b, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=pv.addr))
                            partner_data[j] = Int(b.unsafe_ptr())
                            partner_dt[j] = COL_DT_U8
                            u8_bufs.append(b^)
                        elif pv.dtype == COL_DT_I32:
                            var b = ctx.enqueue_create_buffer[DType.int32](ptbl.rows())
                            ctx.enqueue_copy(dst_buf=b, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=pv.addr))
                            partner_data[j] = Int(b.unsafe_ptr())
                            partner_dt[j] = COL_DT_I32
                            i32_bufs.append(b^)
                        else:
                            var b = ctx.enqueue_create_buffer[DType.int64](ptbl.rows())
                            ctx.enqueue_copy(dst_buf=b, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=pv.addr))
                            partner_data[j] = Int(b.unsafe_ptr())
                            i64_bufs.append(b^)
                    if need_pvalid[j]:
                        var va = pv.validity
                        if va != 0 and ptbl.rows() > 0:
                            var vb = _bits_to_device(ctx, va, (ptbl.rows() + 7) // 8)
                            partner_valid[j] = Int(vb.unsafe_ptr())
                            u8_bufs.append(vb^)

            # 2. Build cols, dtypes, cstage
            var cols = List[Int64]()
            var cstage = List[Int32]()
            for i in range(len(p.cols)):
                var c = p.cols[i]
                var dt_i = Int(p.dtypes[i]) & 255
                if dt_i == 7:
                    if c >= fj.n_probe_cols:
                        cstage.append(Int32(fj.partner_stage[c - fj.n_probe_cols]))
                    else:
                        cstage.append(Int32(-1))
                    cols.append(0)
                elif c >= fj.n_probe_cols:
                    var p_idx = c - fj.n_probe_cols
                    cstage.append(Int32(fj.partner_stage[p_idx]))
                    cols.append(Int64(partner_data[p_idx]))
                elif c >= 0:
                    cstage.append(Int32(-1))
                    var sc = col_map[c] if len(col_map) > 0 else c
                    cols.append(Int64(g.dt.value().data_address(sc)))
                elif c == -1_000_000 or c == -5_000_000:
                    cstage.append(Int32(-1))
                    cols.append(0)
                else:
                    var tc = -1 - c
                    if tc >= fj.n_probe_cols:
                        var p_idx = tc - fj.n_probe_cols
                        cstage.append(Int32(fj.partner_stage[p_idx]))
                        cols.append(Int64(partner_valid[p_idx]))
                    else:
                        cstage.append(Int32(-1))
                        var sc = col_map[tc] if len(col_map) > 0 else tc
                        cols.append(Int64(g.dt.value().validity_address(sc)))
            if len(cols) == 0:
                cols.append(0)
                cstage.append(Int32(-1))
            var dtypes = p.dtypes.copy()
            for i in range(len(p.cols)):
                var lo_dt = Int(dtypes[i]) & 255
                if lo_dt == DT_I64 or lo_dt == 8:
                    var c = p.cols[i]
                    if c >= fj.n_probe_cols:
                        dtypes[i] = (dtypes[i] & ~Int32(255)) | partner_dt[c - fj.n_probe_cols]
                    elif c >= 0:
                        var sc = col_map[c] if len(col_map) > 0 else c
                        dtypes[i] = (dtypes[i] & ~Int32(255)) | g.dt.value().col_dtype(sc)
            if len(dtypes) == 0:
                dtypes.append(DT_I64)

            # 3. Upload stage JoinMaps and resolve probe key addresses
            var stages_host = List[Int64](length=n_stages * JOIN_STAGE_WORDS, fill=0)
            var is_star = len(fj.stages) > 0
            for s in range(n_stages):
                var m_arc = fj.stream.value()[].stages[s].map if is_stream else (fj.stages[s].map if is_star else fj.map)
                ref m = m_arc[]
                var own_pc_s = -1 if is_stream else (fj.stages[s].keys.own_pcol if is_star else fj.keys.own_pcol)
                var pk_addr_s = 0 if is_stream else (fj.stages[s].keys.pk_addr if is_star else fj.keys.pk_addr)
                var pk_dtype_s: Int32 = COL_DT_I64 if is_stream else (fj.stages[s].keys.pk_dtype if is_star else fj.keys.pk_dtype)
                var po_addr_s = 0 if is_stream else (fj.stages[s].keys.po_addr if is_star else fj.keys.po_addr)
                var p2_c0 = -1 if is_stream else (fj.stages[s].keys.pack2_col0 if is_star else fj.keys.pack2_col0)
                var p2_c1 = -1 if is_stream else (fj.stages[s].keys.pack2_col1 if is_star else fj.keys.pack2_col1)
                var p2_lo0: Int64 = 0 if is_stream else (fj.stages[s].keys.pack2_lo0 if is_star else fj.keys.pack2_lo0)
                var p2_sp0: UInt64 = 0 if is_stream else (fj.stages[s].keys.pack2_span0 if is_star else fj.keys.pack2_span0)
                var p2_lo1: Int64 = 0 if is_stream else (fj.stages[s].keys.pack2_lo1 if is_star else fj.keys.pack2_lo1)
                var p2_sp1: UInt64 = 0 if is_stream else (fj.stages[s].keys.pack2_span1 if is_star else fj.keys.pack2_span1)
                var fmode_s = (0 if fj.stream.value()[].star else fj.stream.value()[].fmode) if is_stream else (0 if is_star else fj.fmode)
                var pk_dev = 0
                var pk2_dev = 0
                var pk_dt = 0
                var pk2_dt = 0
                var po_dev = 0
                var ok_is_bits = 0
                if is_stream:
                    ref kpl = fj.stream.value()[].stages[s].plan
                    ref pcols = fj.stream.value()[].stages[s].pcols
                    if kpl.own:
                        var sc = pcols[0]
                        pk_dev = g.dt.value().data_address(sc)
                        pk_dt = _pk_dt_code(g.dt.value().col_dtype(sc))
                        po_dev = g.dt.value().validity_address(sc)
                        ok_is_bits = 1 if po_dev != 0 else 0
                    else:
                        p2_c0 = pcols[0]
                        p2_c1 = pcols[1]
                        p2_lo0 = kpl.los[0]
                        p2_sp0 = kpl.spans[0]
                        p2_lo1 = kpl.los[1]
                        p2_sp1 = kpl.spans[1]
                        pk_dev = g.dt.value().data_address(p2_c0)
                        pk2_dev = g.dt.value().data_address(p2_c1)
                        pk_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c0))
                        pk2_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c1))
                elif p2_c0 >= 0 and p2_c1 >= 0:
                    pk_dev = g.dt.value().data_address(p2_c0)
                    pk2_dev = g.dt.value().data_address(p2_c1)
                    pk_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c0))
                    pk2_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c1))
                else:
                    var matched_col = -1
                    if own_pc_s >= 0 and own_pc_s < probe.columns():
                        pk_dev = g.dt.value().data_address(own_pc_s)
                        pk_dt = _pk_dt_code(g.dt.value().col_dtype(own_pc_s))
                        matched_col = own_pc_s
                    else:
                        for c in range(probe.columns()):
                            if pk_addr_s == probe.col_view(c).addr:
                                pk_dev = g.dt.value().data_address(c)
                                pk_dt = _pk_dt_code(g.dt.value().col_dtype(c))
                                matched_col = c
                                break
                    if pk_dev == 0 and pk_addr_s != 0 and probe.rows() > 0:
                        if pk_dtype_s == COL_DT_U8:
                            var pkb = ctx.enqueue_create_buffer[DType.uint8](probe.rows())
                            ctx.enqueue_copy(dst_buf=pkb, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=pk_addr_s))
                            pk_dev = Int(pkb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                            pk_dt = 2
                            u8_bufs.append(pkb^)
                        elif pk_dtype_s == COL_DT_I32:
                            var pkb = ctx.enqueue_create_buffer[DType.int32](probe.rows())
                            ctx.enqueue_copy(dst_buf=pkb, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=pk_addr_s))
                            pk_dev = Int(pkb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                            pk_dt = 1
                            i32_bufs.append(pkb^)
                        else:
                            var pkb = ctx.enqueue_create_buffer[DType.int64](probe.rows())
                            ctx.enqueue_copy(dst_buf=pkb, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=pk_addr_s))
                            pk_dev = Int(pkb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                            i64_bufs.append(pkb^)
                    if po_addr_s != 0 and probe.rows() > 0:
                        if matched_col >= 0 and probe._table[].cols[matched_col].validity_address() != 0:
                            po_dev = g.dt.value().validity_address(matched_col)
                            ok_is_bits = 1
                        else:
                            var pob = ctx.enqueue_create_buffer[DType.uint8](probe.rows())
                            ctx.enqueue_copy(dst_buf=pob, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=po_addr_s))
                            po_dev = Int(pob.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                            u8_bufs.append(pob^)
                var bm_dev = 0
                if m.bitmap != 0 and m.span > 0:
                    var bmb = _bits_to_device(ctx, m.bitmap, 8 * ((m.span + 63) // 64))
                    bm_dev = Int(bmb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                    u8_bufs.append(bmb^)
                var bl_dev = 0
                if m.bloom != 0:
                    var nbl = Int(m.bmask) + 1
                    var blb = ctx.enqueue_create_buffer[DType.uint64](nbl)
                    ctx.enqueue_copy(dst_buf=blb, src_ptr=UnsafePointer[UInt64, MutAnyOrigin](unsafe_from_address=m.bloom))
                    bl_dev = Int(blb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                    u64_bufs.append(blb^)
                var dir_dev = 0
                if m.mode == 1 and m.span > 0:
                    var src_dir = m.u if m.unique else m.s
                    if src_dir != 0:
                        var db = ctx.enqueue_create_buffer[DType.int32](m.span)
                        ctx.enqueue_copy(dst_buf=db, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=src_dir))
                        dir_dev = Int(db.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                        i32_bufs.append(db^)
                var eoff_dev = 0
                var ent_dev = 0
                if m.mode == 2 and m.eoff != 0 and m.ent != 0:
                    var npart = 1 << m.pbits
                    var eb = ctx.enqueue_create_buffer[DType.int64](npart + 1)
                    ctx.enqueue_copy(dst_buf=eb, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=m.eoff))
                    eoff_dev = Int(eb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                    var tot_ent = Int(LP(unsafe_from_address=m.eoff)[npart])
                    if tot_ent > 0:
                        var entb = ctx.enqueue_create_buffer[DType.uint8](16 * tot_ent)
                        ctx.enqueue_copy(dst_buf=entb, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=m.ent))
                        ent_dev = Int(entb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                        u8_bufs.append(entb^)
                    i64_bufs.append(eb^)
                var csr_dev = 0
                if not m.unique and m.r != 0 and m.nvalid > 0:
                    var rb = ctx.enqueue_create_buffer[DType.int32](m.nvalid)
                    ctx.enqueue_copy(dst_buf=rb, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=m.r))
                    csr_dev = Int(rb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                    i32_bufs.append(rb^)

                var base_s = s * JOIN_STAGE_WORDS
                stages_host[base_s + 0] = Int64(m.mode)
                stages_host[base_s + 1] = Int64(fmode_s)
                stages_host[base_s + 2] = Int64(1 if m.unique else 0)
                stages_host[base_s + 3] = Int64(pk_dev)
                stages_host[base_s + 4] = Int64(po_dev)
                stages_host[base_s + 5] = Int64(ok_is_bits | (pk_dt << 8) | (pk2_dt << 16))
                stages_host[base_s + 6] = m.lo
                stages_host[base_s + 7] = Int64(UInt64(m.hi) - UInt64(m.lo))
                stages_host[base_s + 8] = Int64(bm_dev)
                stages_host[base_s + 9] = Int64(bl_dev)
                stages_host[base_s + 10] = Int64(m.bmask)
                stages_host[base_s + 11] = Int64(dir_dev)
                stages_host[base_s + 12] = Int64(eoff_dev)
                stages_host[base_s + 13] = Int64(ent_dev)
                stages_host[base_s + 14] = Int64(m.pbits)
                stages_host[base_s + 15] = Int64(csr_dev)
                stages_host[base_s + 16] = Int64(pk2_dev)
                stages_host[base_s + 17] = p2_lo0
                stages_host[base_s + 18] = Int64(p2_sp0)
                stages_host[base_s + 19] = p2_lo1
                stages_host[base_s + 20] = Int64(p2_sp1)
                stages_host[base_s + 21] = Int64(p2_sp0)

            # Wave 7C.1: Direct PTX 7.0 (sm_80) JIT for fused joins (zero interpreter loop,
            # specialized per-stage probes, static SSA accumulators or shared-mem dense G<=2048).
            if not p.has_float and not p.repro and cuda_jit_available():
                var col_addrs_j = List[UInt64](capacity=len(cols))
                for i in range(len(cols)):
                    col_addrs_j.append(UInt64(cols[i]))
                var np_i = len(p.pred) // 5
                var nb_i = len(p.body) // 5
                var na_i = len(p.aggs) // 5
                var c_pred = List[Int32](capacity=np_i * 5)
                for i in range(np_i * 5):
                    c_pred.append(code[GPU_HDR + i])
                var c_body = List[Int32](capacity=nb_i * 5)
                for i in range(nb_i * 5):
                    c_body.append(code[GPU_HDR + np_i * 5 + i])
                var c_aggs = List[Int32](capacity=na_i * 5)
                for i in range(na_i * 5):
                    c_aggs.append(code[GPU_HDR + (np_i + nb_i) * 5 + i])
                if cuda_jit_join_supported(c_pred, c_body, c_aggs, dtypes, col_addrs_j, n_stages, stages_host, G, A, p.keyed, len(sp.set_meta)):
                    var n_rows_j = g.dt.value().rows()
                    var NS_j = (A + 1) * G
                    var tile_j = CUDA_JIT_BLOCK_DIM * CUDA_JIT_RPT
                    var need_b = max((n_rows_j + tile_j - 1) // tile_j, 1)
                    var cap_b = max(ctx.default_device_info.sm_count * 8, 64)
                    if G > 8:
                        var dense_cap = max((8 * 1024 * 1024) // max(NS_j * 8, 1), 64)
                        if cap_b > dense_cap:
                            cap_b = dense_cap
                    var blocks_j = min(need_b, cap_b)
                    var d_consts_j = ctx.enqueue_create_buffer[DType.float64](GPU_MAX_CONSTS)
                    var d_stages_j = ctx.enqueue_create_buffer[DType.int64](len(stages_host))
                    var sb_pad = List[UInt8](length=max(len(sp.set_bytes), 8), fill=0)
                    for si in range(len(sp.set_bytes)):
                        sb_pad[si] = sp.set_bytes[si]
                    var sm_pad = List[Int64](length=max(len(sp.set_meta), 4), fill=0)
                    for si in range(len(sp.set_meta)):
                        sm_pad[si] = sp.set_meta[si]
                    var d_sb_j = ctx.enqueue_create_buffer[DType.uint8](len(sb_pad))
                    var d_sm_j = ctx.enqueue_create_buffer[DType.int64](len(sm_pad))
                    var d_out_j = ctx.enqueue_create_buffer[DType.int64](blocks_j * NS_j)
                    var d_ovf_j = ctx.enqueue_create_buffer[DType.int64](blocks_j)
                    ctx.enqueue_copy(dst_buf=d_consts_j, src_ptr=consts.unsafe_ptr())
                    ctx.enqueue_copy(dst_buf=d_stages_j, src_ptr=stages_host.unsafe_ptr())
                    ctx.enqueue_copy(dst_buf=d_sb_j, src_ptr=sb_pad.unsafe_ptr())
                    ctx.enqueue_copy(dst_buf=d_sm_j, src_ptr=sm_pad.unsafe_ptr())
                    ctx.enqueue_memset(d_ovf_j, 0)
                    ctx.synchronize()
                    _ = len(sb_pad), len(sm_pad)
                    var rc_j = run_cuda_jit_join_agg(
                        c_pred, c_body, c_aggs, new_pred, split_mode, p.pre_n, new_pre, new_post,
                        n_regs, dtypes, col_addrs_j, cstage, n_stages, stages_host, UInt64(Int(d_stages_j.unsafe_ptr())),
                        UInt64(Int(d_consts_j.unsafe_ptr())), UInt64(Int(d_sb_j.unsafe_ptr())), UInt64(Int(d_sm_j.unsafe_ptr())),
                        n_rows_j, G, A, p.keyed, blocks_j,
                        UInt64(Int(d_out_j.unsafe_ptr())), UInt64(Int(d_ovf_j.unsafe_ptr())),
                    )
                    if rc_j == 0:
                        var h_out_j = List[Int64](length=blocks_j * NS_j, fill=0)
                        var h_ovf_j = List[Int64](length=blocks_j, fill=0)
                        ctx.enqueue_copy(dst_ptr=h_out_j.unsafe_ptr(), src_buf=d_out_j)
                        ctx.enqueue_copy(dst_ptr=h_ovf_j.unsafe_ptr(), src_buf=d_ovf_j)
                        ctx.synchronize()
                        _ = u8_bufs^, i32_bufs^, i64_bufs^, u64_bufs^
                        _ = d_consts_j^, d_stages_j^, d_sb_j^, d_sm_j^, d_out_j^, d_ovf_j^
                        _ = code^, consts^, cols^, dtypes^, cstage^, stages_host^, ident^
                        for b in range(blocks_j):
                            if h_ovf_j[b] != 0:
                                raise Error(OVERFLOW_MESSAGE)
                        var slot_k = List[Int](length=max(A, 1), fill=OP_AGG_ISUM)
                        for ai in range(na_i):
                            var op_a = Int(c_aggs[ai * 5])
                            var sl_a = Int(c_aggs[ai * 5 + 1])
                            if sl_a >= 0 and sl_a < A:
                                slot_k[sl_a] = op_a
                        var out_vals_j = List[Float64](length=A * G, fill=0.0)
                        var out_cnt_j = List[Int64](length=G, fill=0)
                        for g_i in range(G):
                            var c_acc: Int64 = 0
                            for b in range(blocks_j):
                                c_acc += h_out_j[b * NS_j + A * G + g_i]
                            out_cnt_j[g_i] = c_acc
                        for a_i in range(A):
                            var k_a = slot_k[a_i]
                            for g_i in range(G):
                                var acc_v = Int64(0)
                                if k_a == OP_AGG_IMIN:
                                    acc_v = Int64.MAX
                                elif k_a == OP_AGG_IMAX:
                                    acc_v = Int64.MIN
                                for b in range(blocks_j):
                                    var v = h_out_j[b * NS_j + a_i * G + g_i]
                                    if k_a == OP_AGG_ISUM:
                                        var sm = acc_v + v
                                        if ((acc_v ^ sm) & (v ^ sm)) < 0:
                                            raise Error(OVERFLOW_MESSAGE)
                                        acc_v = sm
                                    elif k_a == OP_AGG_IMIN:
                                        if v < acc_v:
                                            acc_v = v
                                    else:
                                        if v > acc_v:
                                            acc_v = v
                                out_vals_j[a_i * G + g_i] = Float64(from_bits=UInt64(acc_v))
                        g.ran = True
                        return _make_result(p, out_vals_j, out_cnt_j)
                    _ = d_consts_j^, d_stages_j^, d_sb_j^, d_sm_j^, d_out_j^, d_ovf_j^
                    if rc_j == -4 or rc_j == -5:
                        raise Error("the CUDA JIT join kernel failed with code " + String(rc_j))

            var n_blocks = max(ctx.default_device_info.sm_count, 1)
            var sw = join_scratch_words(G, A, n_regs, len(code), n_blocks)
            var d_code = ctx.enqueue_create_buffer[DType.int32](len(code))
            var d_consts = ctx.enqueue_create_buffer[DType.float64](GPU_MAX_CONSTS)
            var d_cols = ctx.enqueue_create_buffer[DType.int64](len(cols))
            var d_dt = ctx.enqueue_create_buffer[DType.int32](len(dtypes))
            var d_cstage = ctx.enqueue_create_buffer[DType.int32](len(cstage))
            var d_stages = ctx.enqueue_create_buffer[DType.int64](len(stages_host))
            var d_ident = ctx.enqueue_create_buffer[DType.float64](max(A, 1))
            var d_sb = ctx.enqueue_create_buffer[DType.uint8](max(len(sp.set_bytes), 8))
            var d_sm = ctx.enqueue_create_buffer[DType.int64](max(len(sp.set_meta), 4))
            var d_vals = ctx.enqueue_create_buffer[DType.float64](max(A * G, 1))
            var d_cnt = ctx.enqueue_create_buffer[DType.int64](G)
            var d_scratch = ctx.enqueue_create_buffer[DType.float64](sw)
            var d_ovf = ctx.enqueue_create_buffer[DType.int64](1)

            ctx.enqueue_copy(dst_buf=d_code, src_ptr=code.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_consts, src_ptr=consts.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_cols, src_ptr=cols.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_dt, src_ptr=dtypes.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_cstage, src_ptr=cstage.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_stages, src_ptr=stages_host.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_ident, src_ptr=ident.unsafe_ptr())
            if len(sp.set_bytes) > 0:
                ctx.enqueue_copy(dst_buf=d_sb, src_ptr=sp.set_bytes.unsafe_ptr())
            else:
                ctx.enqueue_memset(d_sb, 0)
            if len(sp.set_meta) > 0:
                ctx.enqueue_copy(dst_buf=d_sm, src_ptr=sp.set_meta.unsafe_ptr())
            else:
                ctx.enqueue_memset(d_sm, 0)
            ctx.enqueue_memset(d_ovf, 0)

            var rc = run_pipeline_join_gpu(
                ctx, Int(d_code.unsafe_ptr()), Int(d_consts.unsafe_ptr()), Int(d_sb.unsafe_ptr()), Int(d_sm.unsafe_ptr()),
                Int(d_cols.unsafe_ptr()), Int(d_dt.unsafe_ptr()), Int(d_cstage.unsafe_ptr()),
                n_stages, Int(d_stages.unsafe_ptr()),
                split_mode, p.pre_n, new_pre, new_post,
                -1 if p.keyed else 0, G, A, 0, g.dt.value().rows(),
                Int(d_vals.unsafe_ptr()), Int(d_cnt.unsafe_ptr()), Int(d_ident.unsafe_ptr()),
                Int(d_scratch.unsafe_ptr()), n_regs, len(code), agg_base, n_blocks, Int(d_ovf.unsafe_ptr()))
            if rc != 0:
                g.declined = "the GPU join kernel declined the program (code " + String(rc) + ")"
                return None
            var out_vals = List[Float64](length=A * G, fill=0.0)
            var out_cnt = List[Int64](length=G, fill=0)
            var ovf = List[Int64](length=1, fill=0)
            if A * G > 0:
                ctx.enqueue_copy(dst_ptr=out_vals.unsafe_ptr(), src_buf=d_vals)
            ctx.enqueue_copy(dst_ptr=out_cnt.unsafe_ptr(), src_buf=d_cnt)
            ctx.enqueue_copy(dst_ptr=ovf.unsafe_ptr(), src_buf=d_ovf)
            ctx.synchronize()
            _ = u8_bufs^, i32_bufs^, i64_bufs^, u64_bufs^
            _ = d_code^, d_consts^, d_cols^, d_dt^, d_cstage^, d_stages^, d_ident^, d_sb^, d_sm^, d_vals^, d_cnt^, d_scratch^, d_ovf^
            _ = code^, consts^, cols^, dtypes^, cstage^, stages_host^, ident^
            if ovf[0] != 0:
                raise Error(OVERFLOW_MESSAGE)
            g.ran = True
            return _make_result(p, out_vals, out_cnt)
        except e:
            if String(e) == OVERFLOW_MESSAGE:
                raise e^
            g.declined = "GPU join fallback: " + String(e)
            return None
    return None


def _too_many_pairs(est_groups: Int, groups: Int, passed: Int) -> Bool:
    """F-206: whether the first phase of a COUNT(DISTINCT) would make too many (keys, value) groups for a group table: `est_groups` is the whole run's guess from what has been
    read, `groups` the groups made so far from `passed` rows."""
    return est_groups > TWO_PHASE_MAX_GROUPS or (est_groups > TWO_PHASE_MIN_GROUPS and groups * TWO_PHASE_SHARE > passed)



def _next_pow2(x: Int) -> Int:
    var p = 1
    while p < x:
        p <<= 1
    return p


def _run_hashed_gpu(chunk: SharedTable, sp: SqlProgram, nkw: Int, est_groups: Int,
                    fj: Optional[ArcPointer[FusedJoin]], opts: PlannerOptions, mut g: _Gpu,
                    col_map: List[Int] = List[Int]()) raises -> Optional[Partial]:
    """Wave 2C / W6.2 / W7C: Lock-free GPU hashed group-by for plain scan or fused single/star join on NVIDIA or Apple Silicon."""
    comptime if HAS_GPU and APPLE_GPU:
        if metal_jit_available() and (g.metal_zero_copy or (g.dt and g.dt.value().metal_pin() != 0)):
            return _run_metal_hashed(chunk, sp, nkw, est_groups, fj, opts, g, col_map)
        return None
    comptime if HAS_GPU and not APPLE_GPU:
        if not g.dt or not g.dt.value().has_device_buffers():
            return None
        if nkw < 1 or nkw > MAX_HASH_KEYS:
            return None
        ref p = sp.p
        var has_fj = Bool(fj)
        var is_stream = has_fj and Bool(fj.value()[].stream)
        var n_stages = 0
        var is_star = False
        if has_fj:
            n_stages = len(fj.value()[].stream.value()[].stages) if is_stream else (len(fj.value()[].stages) if len(fj.value()[].stages) > 0 else 1)
            is_star = len(fj.value()[].stages) > 0
            if n_stages < 1 or n_stages > MAX_JOIN_STAGES:
                return None
        var ctx = g.dt.value().context()
        var split_mode = 0
        if has_fj:
            if fj.value()[].pred_first and p.pred_reg >= 0 and pred_reads_probe_only(p, fj.value()[].n_probe_cols):
                split_mode = 1
            elif pred_splits(p, fj.value()[].n_probe_cols):
                split_mode = 2
        var ins = p.pred.copy()
        ins.extend(p.body.copy())
        ins.extend(p.aggs.copy())
        var comp = _compact_registers_split(p.pred_reg, p.pre_reg, p.post_reg, ins, nkw)
        var n_regs = comp[0]
        var new_pred = comp[1]
        var new_pre = comp[2]
        var new_post = comp[3]
        var code = List[Int32]()
        var header: List[Int] = [MAGIC, n_regs, 0, len(p.pred) // 5, len(p.body) // 5, len(p.aggs) // 5,
                                 new_pred, len(p.cols), 0, 0, 0, 0, 0, 0, 0, 0]
        for h in header:
            code.append(Int32(h))
        code.extend(ins^)
        var A = p.n_slots
        var consts = List[Float64](length=GPU_MAX_CONSTS, fill=0.0)
        for k in range(len(p.consts)):
            consts[k] = Float64(from_bits=UInt64(p.consts[k]))
        var ident = List[Float64](length=max(A, 1), fill=0.0)
        var need_init_vals = 0
        for a in range(len(p.aggs) // 5):
            var op = Int(p.aggs[a * 5])
            var slot = Int(p.aggs[a * 5 + 1])
            if op == OP_AGG_IMIN:
                ident[slot] = Float64(from_bits=UInt64(Int64.MAX))
                need_init_vals = 1
            elif op == OP_AGG_IMAX:
                ident[slot] = Float64(from_bits=UInt64(Int64.MIN))
                need_init_vals = 1
            elif op == OP_AGG_MIN:
                ident[slot] = Float64.MAX
                need_init_vals = 1
            elif op == OP_AGG_MAX:
                ident[slot] = -Float64.MAX
                need_init_vals = 1

        var u8_bufs = List[DeviceBuffer[DType.uint8]]()
        var i32_bufs = List[DeviceBuffer[DType.int32]]()
        var i64_bufs = List[DeviceBuffer[DType.int64]]()
        var u64_bufs = List[DeviceBuffer[DType.uint64]]()
        try:
            var cols = List[Int64]()
            var cstage = List[Int32]()
            var stages_host = List[Int64](length=max(n_stages, 1) * JOIN_STAGE_WORDS, fill=0)
            var partner_dt_h = List[Int32]()
            if has_fj:
                ref fjv = fj.value()[]
                var np = len(fjv.partner)
                var partner_data = List[Int](length=np, fill=0)
                var partner_valid = List[Int](length=np, fill=0)
                partner_dt_h = List[Int32](length=np, fill=COL_DT_I64)
                var need_pdata = List[Bool](length=np, fill=False)
                var need_pvalid = List[Bool](length=np, fill=False)
                for i in range(len(p.cols)):
                    var tc = p.cols[i]
                    var dt_i = Int(p.dtypes[i]) & 255
                    if dt_i == 7:
                        if tc >= fjv.n_probe_cols:
                            need_pvalid[tc - fjv.n_probe_cols] = True
                    elif tc >= fjv.n_probe_cols:
                        need_pdata[tc - fjv.n_probe_cols] = True
                    elif tc < 0 and tc != -1_000_000 and tc != -5_000_000:
                        var vtc = -1 - tc
                        if vtc >= fjv.n_probe_cols:
                            need_pvalid[vtc - fjv.n_probe_cols] = True
                for j in range(np):
                    if not need_pdata[j] and not need_pvalid[j]:
                        continue
                    var btbl = fjv.partner_table[j]
                    var bc = fjv.partner[j]
                    var bn = btbl.rows()
                    var bdt = _find_device_table(btbl, opts)
                    if bdt and bdt.value().has_device_buffers():
                        partner_data[j] = bdt.value().data_address(bc)
                        partner_valid[j] = bdt.value().validity_address(bc)
                        partner_dt_h[j] = bdt.value().col_dtype(bc)
                    else:
                        var bv = btbl.col_view(bc)
                        if need_pdata[j] and bn > 0:
                            if bv.dtype == COL_DT_U8:
                                var b = ctx.enqueue_create_buffer[DType.uint8](bn)
                                ctx.enqueue_copy(dst_buf=b, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=bv.addr))
                                partner_data[j] = Int(b.unsafe_ptr())
                                partner_dt_h[j] = COL_DT_U8
                                u8_bufs.append(b^)
                            elif bv.dtype == COL_DT_I32:
                                var b = ctx.enqueue_create_buffer[DType.int32](bn)
                                ctx.enqueue_copy(dst_buf=b, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=bv.addr))
                                partner_data[j] = Int(b.unsafe_ptr())
                                partner_dt_h[j] = COL_DT_I32
                                i32_bufs.append(b^)
                            else:
                                var b = ctx.enqueue_create_buffer[DType.int64](bn)
                                ctx.enqueue_copy(dst_buf=b, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=bv.addr))
                                partner_data[j] = Int(b.unsafe_ptr())
                                i64_bufs.append(b^)
                        if need_pvalid[j] and bn > 0:
                            var va = bv.validity
                            if va != 0:
                                var nb = (bn + 7) // 8
                                var vb = ctx.enqueue_create_buffer[DType.uint8](nb)
                                ctx.enqueue_copy(dst_buf=vb, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=va))
                                partner_valid[j] = Int(vb.unsafe_ptr())
                                u8_bufs.append(vb^)
                for i in range(len(p.cols)):
                    var c = p.cols[i]
                    var dt_i = Int(p.dtypes[i]) & 255
                    if dt_i == 7:
                        if c >= fjv.n_probe_cols:
                            var p_idx = c - fjv.n_probe_cols
                            cstage.append(Int32(fjv.partner_stage[p_idx]))
                            cols.append(Int64(partner_valid[p_idx]))
                        else:
                            cstage.append(Int32(-1))
                            var sc = col_map[c] if len(col_map) > 0 else c
                            cols.append(Int64(g.dt.value().validity_address(sc)))
                    elif c >= fjv.n_probe_cols:
                        var p_idx = c - fjv.n_probe_cols
                        cstage.append(Int32(fjv.partner_stage[p_idx]))
                        cols.append(Int64(partner_data[p_idx]))
                    elif c >= 0:
                        cstage.append(Int32(-1))
                        var sc = col_map[c] if len(col_map) > 0 else c
                        cols.append(Int64(g.dt.value().data_address(sc)))
                    elif c == -1_000_000 or c == -5_000_000:
                        cstage.append(Int32(-1))
                        cols.append(0)
                    else:
                        var tc = -1 - c
                        if tc >= fjv.n_probe_cols:
                            var p_idx = tc - fjv.n_probe_cols
                            cstage.append(Int32(fjv.partner_stage[p_idx]))
                            cols.append(Int64(partner_valid[p_idx]))
                        else:
                            cstage.append(Int32(-1))
                            var sc = col_map[tc] if len(col_map) > 0 else tc
                            cols.append(Int64(g.dt.value().validity_address(sc)))
                for s in range(n_stages):
                    var m_arc = fjv.stream.value()[].stages[s].map if is_stream else (fjv.stages[s].map if is_star else fjv.map)
                    ref m = m_arc[]
                    var own_pc_s = -1 if is_stream else (fjv.stages[s].keys.own_pcol if is_star else fjv.keys.own_pcol)
                    var pk_addr_s = 0 if is_stream else (fjv.stages[s].keys.pk_addr if is_star else fjv.keys.pk_addr)
                    var pk_dtype_s: Int32 = COL_DT_I64 if is_stream else (fjv.stages[s].keys.pk_dtype if is_star else fjv.keys.pk_dtype)
                    var po_addr_s = 0 if is_stream else (fjv.stages[s].keys.po_addr if is_star else fjv.keys.po_addr)
                    var p2_c0 = -1 if is_stream else (fjv.stages[s].keys.pack2_col0 if is_star else fjv.keys.pack2_col0)
                    var p2_c1 = -1 if is_stream else (fjv.stages[s].keys.pack2_col1 if is_star else fjv.keys.pack2_col1)
                    var p2_lo0: Int64 = 0 if is_stream else (fjv.stages[s].keys.pack2_lo0 if is_star else fjv.keys.pack2_lo0)
                    var p2_sp0: UInt64 = 0 if is_stream else (fjv.stages[s].keys.pack2_span0 if is_star else fjv.keys.pack2_span0)
                    var p2_lo1: Int64 = 0 if is_stream else (fjv.stages[s].keys.pack2_lo1 if is_star else fjv.keys.pack2_lo1)
                    var p2_sp1: UInt64 = 0 if is_stream else (fjv.stages[s].keys.pack2_span1 if is_star else fjv.keys.pack2_span1)
                    var fmode_s = (0 if fjv.stream.value()[].star else fjv.stream.value()[].fmode) if is_stream else (0 if is_star else fjv.fmode)
                    var pk_dev = 0
                    var pk2_dev = 0
                    var pk_dt = 0
                    var pk2_dt = 0
                    var po_dev = 0
                    var ok_is_bits = 0
                    if is_stream:
                        ref kpl = fjv.stream.value()[].stages[s].plan
                        ref pcols = fjv.stream.value()[].stages[s].pcols
                        if kpl.own:
                            var sc = pcols[0]
                            pk_dev = g.dt.value().data_address(sc)
                            pk_dt = _pk_dt_code(g.dt.value().col_dtype(sc))
                            po_dev = g.dt.value().validity_address(sc)
                            ok_is_bits = 1 if po_dev != 0 else 0
                        else:
                            p2_c0 = pcols[0]
                            p2_c1 = pcols[1]
                            p2_lo0 = kpl.los[0]
                            p2_sp0 = kpl.spans[0]
                            p2_lo1 = kpl.los[1]
                            p2_sp1 = kpl.spans[1]
                            pk_dev = g.dt.value().data_address(p2_c0)
                            pk2_dev = g.dt.value().data_address(p2_c1)
                            pk_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c0))
                            pk2_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c1))
                    elif p2_c0 >= 0 and p2_c1 >= 0:
                        pk_dev = g.dt.value().data_address(p2_c0)
                        pk2_dev = g.dt.value().data_address(p2_c1)
                        pk_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c0))
                        pk2_dt = _pk_dt_code(g.dt.value().col_dtype(p2_c1))
                    else:
                        var matched_col = -1
                        if own_pc_s >= 0 and own_pc_s < chunk.columns():
                            pk_dev = g.dt.value().data_address(own_pc_s)
                            pk_dt = _pk_dt_code(g.dt.value().col_dtype(own_pc_s))
                            matched_col = own_pc_s
                        else:
                            for c in range(chunk.columns()):
                                if pk_addr_s == chunk.col_view(c).addr:
                                    pk_dev = g.dt.value().data_address(c)
                                    pk_dt = _pk_dt_code(g.dt.value().col_dtype(c))
                                    matched_col = c
                                    break
                        if pk_dev == 0 and pk_addr_s != 0 and chunk.rows() > 0:
                            if pk_dtype_s == COL_DT_U8:
                                var pkb = ctx.enqueue_create_buffer[DType.uint8](chunk.rows())
                                ctx.enqueue_copy(dst_buf=pkb, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=pk_addr_s))
                                pk_dev = Int(pkb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                                pk_dt = 2
                                u8_bufs.append(pkb^)
                            elif pk_dtype_s == COL_DT_I32:
                                var pkb = ctx.enqueue_create_buffer[DType.int32](chunk.rows())
                                ctx.enqueue_copy(dst_buf=pkb, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=pk_addr_s))
                                pk_dev = Int(pkb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                                pk_dt = 1
                                i32_bufs.append(pkb^)
                            else:
                                var pkb = ctx.enqueue_create_buffer[DType.int64](chunk.rows())
                                ctx.enqueue_copy(dst_buf=pkb, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=pk_addr_s))
                                pk_dev = Int(pkb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                                i64_bufs.append(pkb^)
                        if po_addr_s != 0 and chunk.rows() > 0:
                            if matched_col >= 0 and chunk._table[].cols[matched_col].validity_address() != 0:
                                po_dev = g.dt.value().validity_address(matched_col)
                                ok_is_bits = 1
                            else:
                                var pob = ctx.enqueue_create_buffer[DType.uint8](chunk.rows())
                                ctx.enqueue_copy(dst_buf=pob, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=po_addr_s))
                                po_dev = Int(pob.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                                u8_bufs.append(pob^)
                    var bm_dev = 0
                    if m.bitmap != 0 and m.span > 0:
                        var bmb = _bits_to_device(ctx, m.bitmap, 8 * ((m.span + 63) // 64))
                        bm_dev = Int(bmb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                        u8_bufs.append(bmb^)
                    var bl_dev = 0
                    if m.bloom != 0 and m.bmask >= 0:
                        var nbl = Int(m.bmask) + 1
                        var blb = ctx.enqueue_create_buffer[DType.uint64](nbl)
                        ctx.enqueue_copy(dst_buf=blb, src_ptr=UnsafePointer[UInt64, MutAnyOrigin](unsafe_from_address=m.bloom))
                        bl_dev = Int(blb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                        u64_bufs.append(blb^)
                    var dir_dev = 0
                    if m.mode == 1 and m.span > 0:
                        var src_dir = m.u if m.unique else m.s
                        if src_dir != 0:
                            var db = ctx.enqueue_create_buffer[DType.int32](m.span)
                            ctx.enqueue_copy(dst_buf=db, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=src_dir))
                            dir_dev = Int(db.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                            i32_bufs.append(db^)
                    var eoff_dev = 0
                    var ent_dev = 0
                    if m.mode == 2 and m.eoff != 0 and m.ent != 0:
                        var npart = 1 << m.pbits
                        var eb = ctx.enqueue_create_buffer[DType.int64](npart + 1)
                        ctx.enqueue_copy(dst_buf=eb, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=m.eoff))
                        eoff_dev = Int(eb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                        var tot_ent = Int(LP(unsafe_from_address=m.eoff)[npart])
                        if tot_ent > 0:
                            var entb = ctx.enqueue_create_buffer[DType.uint8](16 * tot_ent)
                            ctx.enqueue_copy(dst_buf=entb, src_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=m.ent))
                            ent_dev = Int(entb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                            u8_bufs.append(entb^)
                        i64_bufs.append(eb^)
                    var csr_dev = 0
                    if not m.unique and m.r != 0 and m.nvalid > 0:
                        var rb = ctx.enqueue_create_buffer[DType.int32](m.nvalid)
                        ctx.enqueue_copy(dst_buf=rb, src_ptr=UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=m.r))
                        csr_dev = Int(rb.unsafe_ptr())  # lifetime: ok (moved into *_bufs, kept alive past ctx.synchronize)
                        i32_bufs.append(rb^)
                    var base_s = s * JOIN_STAGE_WORDS
                    stages_host[base_s + 0] = Int64(m.mode)
                    stages_host[base_s + 1] = Int64(fmode_s)
                    stages_host[base_s + 2] = Int64(1 if m.unique else 0)
                    stages_host[base_s + 3] = Int64(pk_dev)
                    stages_host[base_s + 4] = Int64(po_dev)
                    stages_host[base_s + 5] = Int64(ok_is_bits | (pk_dt << 8) | (pk2_dt << 16))
                    stages_host[base_s + 6] = m.lo
                    stages_host[base_s + 7] = Int64(UInt64(m.hi) - UInt64(m.lo))
                    stages_host[base_s + 8] = Int64(bm_dev)
                    stages_host[base_s + 9] = Int64(bl_dev)
                    stages_host[base_s + 10] = Int64(m.bmask)
                    stages_host[base_s + 11] = Int64(dir_dev)
                    stages_host[base_s + 12] = Int64(eoff_dev)
                    stages_host[base_s + 13] = Int64(ent_dev)
                    stages_host[base_s + 14] = Int64(m.pbits)
                    stages_host[base_s + 15] = Int64(csr_dev)
                    stages_host[base_s + 16] = Int64(pk2_dev)
                    stages_host[base_s + 17] = p2_lo0
                    stages_host[base_s + 18] = Int64(p2_sp0)
                    stages_host[base_s + 19] = p2_lo1
                    stages_host[base_s + 20] = Int64(p2_sp1)
                    stages_host[base_s + 21] = Int64(p2_sp0)
            else:
                for i in range(len(p.cols)):
                    var c = p.cols[i]
                    cstage.append(Int32(-1))
                    if c >= 0:
                        var sc = col_map[c] if len(col_map) > 0 else c
                        cols.append(Int64(g.dt.value().data_address(sc)))
                    elif c == -1_000_000 or c == -5_000_000:
                        cols.append(0)
                    else:
                        var tc = -1 - c
                        var sc = col_map[tc] if len(col_map) > 0 else tc
                        cols.append(Int64(g.dt.value().validity_address(sc)))
            if len(cols) == 0:
                cols.append(0)
                cstage.append(Int32(-1))
            var dtypes = p.dtypes.copy()
            if has_fj:
                ref fjv2 = fj.value()[]
                var np2 = len(fjv2.partner)
                for i in range(len(p.cols)):
                    var lo_dt = Int(dtypes[i]) & 255
                    if lo_dt == DT_I64 or lo_dt == 8:
                        var c = p.cols[i]
                        if c >= fjv2.n_probe_cols:
                            var p_idx = c - fjv2.n_probe_cols
                            if p_idx < np2:
                                dtypes[i] = (dtypes[i] & ~Int32(255)) | partner_dt_h[p_idx]
                        elif c >= 0:
                            var sc = col_map[c] if len(col_map) > 0 else c
                            dtypes[i] = (dtypes[i] & ~Int32(255)) | g.dt.value().col_dtype(sc)
            else:
                for i in range(len(p.cols)):
                    var lo_dt = Int(dtypes[i]) & 255
                    var c = p.cols[i]
                    if c >= 0 and (lo_dt == DT_I64 or lo_dt == 8):
                        var sc = col_map[c] if len(col_map) > 0 else c
                        dtypes[i] = (dtypes[i] & ~Int32(255)) | g.dt.value().col_dtype(sc)
            if len(dtypes) == 0:
                dtypes.append(DT_I64)

            var slot_bytes = 16 + 8 * (nkw + A)
            var max_ht_cap = 4_194_304
            try:
                var free_b = gpu_free_bytes(ctx)
                var cap_by_mem = (free_b // 4) // max(slot_bytes, 1)
                var p2 = 4_194_304
                while p2 * 2 <= 33_554_432 and p2 * 2 <= cap_by_mem:
                    p2 *= 2
                max_ht_cap = p2
            except:
                pass
            if not has_fj and est_groups > (max_ht_cap * 3) // 4:
                g.declined = "estimated " + String(est_groups) + " groups exceeds GPU hash cap (" + String(max_ht_cap) + ")"
                return None
            var ht_cap = _next_pow2(max(min(max(est_groups, 16_384) * 2, max_ht_cap), 65_536))
            var n_blocks = max(ctx.default_device_info.sm_count, 1)
            var d_code = ctx.enqueue_create_buffer[DType.int32](len(code))
            var d_consts = ctx.enqueue_create_buffer[DType.float64](GPU_MAX_CONSTS)
            var d_cols = ctx.enqueue_create_buffer[DType.int64](len(cols))
            var d_dt = ctx.enqueue_create_buffer[DType.int32](len(dtypes))
            var d_cstage = ctx.enqueue_create_buffer[DType.int32](len(cstage))
            var d_stages = ctx.enqueue_create_buffer[DType.int64](len(stages_host))
            var d_ident = ctx.enqueue_create_buffer[DType.float64](max(A, 1))
            var d_sb = ctx.enqueue_create_buffer[DType.uint8](max(len(sp.set_bytes), 8))
            var d_sm = ctx.enqueue_create_buffer[DType.int64](max(len(sp.set_meta), 4))
            var d_ht_full = ctx.enqueue_create_buffer[DType.int64](1)
            var d_ngroups = ctx.enqueue_create_buffer[DType.int64](1)
            var d_ovf = ctx.enqueue_create_buffer[DType.int64](1)

            ctx.enqueue_copy(dst_buf=d_code, src_ptr=code.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_consts, src_ptr=consts.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_cols, src_ptr=cols.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_dt, src_ptr=dtypes.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_cstage, src_ptr=cstage.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_stages, src_ptr=stages_host.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_ident, src_ptr=ident.unsafe_ptr())
            if len(sp.set_bytes) > 0:
                ctx.enqueue_copy(dst_buf=d_sb, src_ptr=sp.set_bytes.unsafe_ptr())
            else:
                ctx.enqueue_memset(d_sb, 0)
            if len(sp.set_meta) > 0:
                ctx.enqueue_copy(dst_buf=d_sm, src_ptr=sp.set_meta.unsafe_ptr())
            else:
                ctx.enqueue_memset(d_sm, 0)

            var out = Partial()
            var succeeded = False
            var np_h = len(p.pred) // 5
            var nb_h = len(p.body) // 5
            var na_h = len(p.aggs) // 5
            var c_pred_h = List[Int32](capacity=np_h * 5)
            for i in range(np_h * 5):
                c_pred_h.append(code[GPU_HDR + i])
            var c_body_h = List[Int32](capacity=nb_h * 5)
            for i in range(nb_h * 5):
                c_body_h.append(code[GPU_HDR + np_h * 5 + i])
            var c_aggs_h = List[Int32](capacity=na_h * 5)
            for i in range(na_h * 5):
                c_aggs_h.append(code[GPU_HDR + (np_h + nb_h) * 5 + i])
            var col_addrs_h = List[UInt64](capacity=len(cols))
            for i in range(len(cols)):
                col_addrs_h.append(UInt64(cols[i]))
            var use_jit_h = (not p.has_float and not p.repro and cuda_jit_available() and
                             cuda_jit_hashed_supported(c_pred_h, c_body_h, c_aggs_h, dtypes, col_addrs_h, n_stages, stages_host, nkw, A, len(sp.set_meta)))
            while True:
                var d_ht_state = ctx.enqueue_create_buffer[DType.int32](ht_cap)
                var d_ht_keys = ctx.enqueue_create_buffer[DType.int64](ht_cap * nkw)
                var d_ht_vals = ctx.enqueue_create_buffer[DType.float64](max(ht_cap * A, 1))
                var d_ht_cnt = ctx.enqueue_create_buffer[DType.int64](ht_cap)
                var d_occ = ctx.enqueue_create_buffer[DType.int32](ht_cap)
                ctx.enqueue_memset(d_ht_state, 0)
                ctx.enqueue_memset(d_ht_cnt, 0)
                if need_init_vals == 0:
                    ctx.enqueue_memset(d_ht_vals, 0)
                ctx.enqueue_memset(d_ht_full, 0)
                ctx.enqueue_memset(d_ngroups, 0)
                ctx.enqueue_memset(d_ovf, 0)

                var jit_ran = False
                if use_jit_h:
                    if need_init_vals != 0 and A > 0:
                        run_init_hashed_vals_gpu(ctx, Int(d_ht_vals.unsafe_ptr()), Int(d_ident.unsafe_ptr()), ht_cap, A)
                    ctx.synchronize()
                    var n_rows_h = g.dt.value().rows()
                    var tile_h = CUDA_JIT_BLOCK_DIM * CUDA_JIT_RPT
                    var blocks_h = min(max((n_rows_h + tile_h - 1) // tile_h, 1), max(ctx.default_device_info.sm_count * 8, 64))
                    var rc_h = run_cuda_jit_hashed(
                        c_pred_h, c_body_h, c_aggs_h, new_pred, split_mode, p.pre_n, new_pre, new_post,
                        n_regs, dtypes, col_addrs_h, cstage, n_stages, stages_host, UInt64(Int(d_stages.unsafe_ptr())),
                        UInt64(Int(d_consts.unsafe_ptr())), UInt64(Int(d_sb.unsafe_ptr())), UInt64(Int(d_sm.unsafe_ptr())),
                        n_rows_h, nkw, A, blocks_h,
                        UInt64(Int(d_ht_state.unsafe_ptr())), UInt64(Int(d_ht_keys.unsafe_ptr())),
                        UInt64(Int(d_ht_vals.unsafe_ptr())), UInt64(Int(d_ht_cnt.unsafe_ptr())),
                        ht_cap, UInt64(Int(d_ht_full.unsafe_ptr())), UInt64(Int(d_ovf.unsafe_ptr())),
                    )
                    if rc_h == 0:
                        run_collect_hashed_slots_gpu(ctx, Int(d_ht_state.unsafe_ptr()), ht_cap, Int(d_occ.unsafe_ptr()), Int(d_ngroups.unsafe_ptr()))
                        jit_ran = True
                    elif rc_h == -4 or rc_h == -5:
                        raise Error("the CUDA JIT hashed kernel failed with code " + String(rc_h))
                if not jit_ran:
                    var rc = run_pipeline_hashed_gpu(
                        ctx, Int(d_code.unsafe_ptr()), Int(d_consts.unsafe_ptr()), Int(d_sb.unsafe_ptr()), Int(d_sm.unsafe_ptr()),
                        Int(d_cols.unsafe_ptr()), Int(d_dt.unsafe_ptr()), Int(d_cstage.unsafe_ptr()),
                        n_stages, Int(d_stages.unsafe_ptr()),
                        split_mode, p.pre_n, new_pre, new_post,
                        nkw, A, 0, g.dt.value().rows(),
                        Int(d_ht_state.unsafe_ptr()), Int(d_ht_keys.unsafe_ptr()), Int(d_ht_vals.unsafe_ptr()), Int(d_ht_cnt.unsafe_ptr()),
                        Int(d_ident.unsafe_ptr()), need_init_vals, ht_cap, Int(d_ht_full.unsafe_ptr()),
                        Int(d_occ.unsafe_ptr()), Int(d_ngroups.unsafe_ptr()),
                        n_regs, len(code), n_blocks, Int(d_ovf.unsafe_ptr()))
                    if rc != 0:
                        g.declined = "the GPU hashed kernel declined the program (code " + String(rc) + ")"
                        return None
                var h_full = List[Int64](length=1, fill=0)
                var h_ng = List[Int64](length=1, fill=0)
                var h_ovf = List[Int64](length=1, fill=0)
                ctx.enqueue_copy(dst_ptr=h_full.unsafe_ptr(), src_buf=d_ht_full)
                ctx.enqueue_copy(dst_ptr=h_ng.unsafe_ptr(), src_buf=d_ngroups)
                ctx.enqueue_copy(dst_ptr=h_ovf.unsafe_ptr(), src_buf=d_ovf)
                ctx.synchronize()
                if h_ovf[0] != 0:
                    raise Error(OVERFLOW_MESSAGE)
                if h_full[0] != 0:
                    _ = d_ht_state^, d_ht_keys^, d_ht_vals^, d_ht_cnt^, d_occ^
                    if ht_cap < max_ht_cap:
                        ht_cap = min(ht_cap * 4, max_ht_cap)
                        continue
                    g.declined = "the GPU hash table filled past " + String(ht_cap) + " slots"
                    return None
                var ng = Int(h_ng[0])
                out = Partial()
                for _ in range(A):
                    out.slots.append(List[Int](unsafe_uninit_length=ng))
                out.counts = List[Int](unsafe_uninit_length=ng)
                for _ in range(nkw):
                    out.kw.append(List[Int64](unsafe_uninit_length=ng))
                if ng > 0:
                    var d_okw = ctx.enqueue_create_buffer[DType.int64](nkw * ng)
                    var d_ovals = ctx.enqueue_create_buffer[DType.int64](max(A * ng, 1))
                    var d_ocnt = ctx.enqueue_create_buffer[DType.int64](ng)
                    run_gather_hashed_gpu(
                        ctx, Int(d_occ.unsafe_ptr()), ng, nkw, A,
                        Int(d_ht_keys.unsafe_ptr()), Int(d_ht_vals.unsafe_ptr()), Int(d_ht_cnt.unsafe_ptr()),
                        Int(d_okw.unsafe_ptr()), Int(d_ovals.unsafe_ptr()), Int(d_ocnt.unsafe_ptr()))
                    var flat_kw = List[Int64](unsafe_uninit_length=nkw * ng)
                    var flat_vals = List[Int64](unsafe_uninit_length=max(A * ng, 1))
                    ctx.enqueue_copy(dst_ptr=flat_kw.unsafe_ptr(), src_buf=d_okw)
                    if A > 0:
                        ctx.enqueue_copy(dst_ptr=flat_vals.unsafe_ptr(), src_buf=d_ovals)
                    ctx.enqueue_copy(dst_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=Int(out.counts.unsafe_ptr())), src_buf=d_ocnt)
                    ctx.synchronize()
                    _ = d_okw^, d_ovals^, d_ocnt^
                    for k in range(nkw):
                        _ = external_call["memcpy", Int](Int(out.kw[k].unsafe_ptr()), Int(flat_kw.unsafe_ptr()) + k * ng * 8, ng * 8)
                    for a in range(A):
                        _ = external_call["memcpy", Int](Int(out.slots[a].unsafe_ptr()), Int(flat_vals.unsafe_ptr()) + a * ng * 8, ng * 8)
                    _ = flat_kw^, flat_vals^
                _ = d_ht_state^, d_ht_keys^, d_ht_vals^, d_ht_cnt^, d_occ^
                succeeded = True
                break
            _ = u8_bufs^, i32_bufs^, i64_bufs^, u64_bufs^
            _ = d_code^, d_consts^, d_cols^, d_dt^, d_cstage^, d_stages^, d_ident^, d_sb^, d_sm^
            _ = d_ht_full^, d_ngroups^, d_ovf^
            _ = code^, consts^, cols^, dtypes^, cstage^, stages_host^, ident^
            if succeeded:
                g.ran = True
                return out^
        except e:
            if String(e) == OVERFLOW_MESSAGE:
                raise e^
            g.declined = "GPU hashed group-by fallback: " + String(e)
            return None
    return None


def _fold(sp: SqlProgram, plan: PhysicalPlan, chunk: SharedTable, mask_addr: Int, mut hs: HolStates, ops: List[Int], threads: Int,
          mut pacc: PartAcc, mut dense_acc: QueryResult, fj: Optional[ArcPointer[FusedJoin]], mut gpu: _Gpu, opts: PlannerOptions, job: JobCtl = JobCtl(), trial: Bool = False,
          having_a: Int = 0, n_having: Int = 0) raises:
    """Runs the program over one chunk and folds its partial result into the accumulator. `job` (F-175) moves by the chunk's rows."""
    var n = chunk.rows()
    var exact = job.active() and not sp.p.repro
    for o in ops:
        exact = exact and o < A_FSUM
    var step = JOB_RANGE_ROWS // MORSEL_ROWS * MORSEL_ROWS
    exact = exact and n > 2 * step
    if plan.group == G_HASHED:
        var runs = plan.runs and not fj                              # F-222 (a join's front stage may expand a row into several: not with runs)
        if (gpu.dt or gpu.metal_zero_copy) and mask_addr == 0 and not sp.p.mat and not runs and not trial:
            job.check()
            var est_g = min(max(n // 16, 65_536), 524_288)
            if fj:
                ref fjv = fj.value()[]
                if len(fjv.stages) > 0:
                    est_g = max(fjv.stages[0].map[].nvalid, 65_536)
                elif fjv.map[].mode == MODE_BITS:
                    var mk = _map_keys(fjv.map[])
                    var base_est = min(opts.join_est_rows, min(n, 4_194_304)) if opts.join_est_rows > 0 else min(max(n // 16, 65_536), 524_288)
                    est_g = min(max(mk, base_est), max(n, 16_384))
                else:
                    est_g = max(fjv.map[].nvalid, 16_384)
            var hgot = _run_hashed_gpu(chunk, sp, plan.key_words(), est_g, fj, opts, gpu)
            if hgot:
                pacc.add(hgot.take(), ops, threads)
                job.advance(n)
                return
        if exact:                                                    # F-175: row ranges whose groups are merged, as a scan's row groups are
            _ensure_fj_probe_keys(fj, chunk, threads)
            var at = 0
            while at < n:
                job.check()
                var end = min(n, at + step)
                pacc.add(_run_hashed(chunk, sp, mask_addr, plan.key_words(), threads, fj, at, end - at, runs), ops, threads)
                job.advance(end - at)
                at = end
            return
        if trial and n >= TWO_PHASE_MIN_ROWS:                # F-206: the first 1/32 of the rows say how many groups the whole will make (a clustered key's groups grow with the rows); when
            _ensure_fj_probe_keys(fj, chunk, threads)
            var cut = max(MORSEL_ROWS, n // 32) // 8 * 8                  # that passes the limit the pair set of the holistic path is cheaper; else the partial is kept and the rest is a second range
            var first = _run_hashed(chunk, sp, mask_addr, plan.key_words(), threads, fj, 0, cut, runs)
            var passed = 0
            for c in first.counts:
                passed += c
            if _too_many_pairs(first.groups() * (n // cut), first.groups(), passed):
                raise Error(TWO_PHASE_DECLINED)
            pacc.add(first^, ops, threads)
            pacc.add(_run_hashed(chunk, sp, mask_addr, plan.key_words(), threads, fj, cut, n - cut, runs), ops, threads)
            job.advance(n)
            return
        _ensure_fj_probe_keys(fj, chunk, threads)
        pacc.add(_run_hashed(chunk, sp, mask_addr, plan.key_words(), threads, fj, 0, -1, runs, having_a if runs else 0, n_having if runs else 0), ops, threads)
        job.advance(n)
        return
    var r: QueryResult
    if fj:
        var gpu_got = Optional[QueryResult](None)
        if (gpu.dt or gpu.metal_zero_copy) and mask_addr == 0 and not sp.p.mat:
            job.check()
            gpu_got = _run_dense_fused_gpu(chunk, sp, fj.value()[], opts, gpu)
        if gpu_got:
            r = gpu_got.take()
            job.advance(n)
        elif exact and not sp.p.mat:
            _ensure_fj_probe_keys(fj, chunk, threads)
            var at = 0
            r = _identity_partial(sp.p.n_slots, sp.p.groups, ops)
            while at < n:
                job.check()
                var end = min(n, at + step)
                _merge_partial(r, _run_dense_fused(chunk, sp, mask_addr, threads, fj.value(), at, end), ops)
                job.advance(end - at)
                at = end
        else:
            _ensure_fj_probe_keys(fj, chunk, threads)
            r = _run_dense_fused(chunk, sp, mask_addr, threads, fj.value())
            job.advance(n)
    elif sp.p.mat:
        r = _run_mat(chunk, sp.p, mask_addr, hs, 0, 0, job)
    else:
        var on_gpu = _gpu_chunk(chunk, sp, gpu, job) if ((gpu.dt or gpu.metal_zero_copy) and mask_addr == 0) else Optional[QueryResult](None)    # F-191; the GPU kernel takes no overlay mask: a masked chunk stays on the CPU
        if on_gpu:
            r = on_gpu.take()
            job.advance(n)
        else:
            r = _run_cpu_job(chunk, sp.p, mask_addr, threads, job)          # (row ranges for a big table: a cancel is seen between them)
    _merge_partial(dense_acc, r, ops, threads)


# ── hashed groups with holistic aggregates: a second pass maps each row to its group ─────────────────

def _hmat_hook(chunk: Int, row0: Int, sel: IP, nsel: Int, use_sel: Bool, dst: IP, regs: FP) -> Bool:
    """The group id of each selected row, found by its key words in the table of the groups pass 1 found (register 0 holds
    the address of the control block, registers 1 .. nkw the key words), then the pairs of every holistic source, as
    query.mojo's `_mat_hook` writes them."""
    var ctl = LP(unsafe_from_address=Int(LP(unsafe_from_address=Int(regs))[0]))
    var nsrc = Int(ctl[0])
    var tail = 6 + SRC_WORDS * nsrc
    var nkw = Int(ctl[tail])
    var table = IP(unsafe_from_address=Int(ctl[tail + 1]))
    var mask = UInt64(ctl[tail + 2])
    var kwp = LP(unsafe_from_address=Int(ctl[tail + 3]))
    for j in range(nsel):
        var h = UInt64(0x9E3779B97F4A7C15)
        for k in range(nkw):
            h = _mix(h ^ UInt64(LP(unsafe_from_address=Int(regs + (1 + k) * VEC))[j]))
        var pos = Int(h & mask)
        var gid = -1
        while True:
            var g = Int(table[pos])
            if g < 0:
                break
            var same = True
            for k in range(nkw):
                if LP(unsafe_from_address=Int(kwp[k]))[g] != LP(unsafe_from_address=Int(regs + (1 + k) * VEC))[j]:
                    same = False
                    break
            if same:
                gid = g
                break
            pos = (pos + 1) & Int(mask)
        dst[j] = Int32(gid)
    var groups = ctl[2]
    var base = row0 - Int(ctl[1])
    for s in range(nsrc):
        var c = ctl + (6 + SRC_WORDS * s)
        var vals = LP(unsafe_from_address=Int(regs + Int(c[0]) * VEC))
        var gp = IP(unsafe_from_address=Int(c[2])) + base
        var vp = LP(unsafe_from_address=Int(c[3])) + base
        var o = 0
        if c[1] < 0:
            for j in range(nsel):
                var g = Int64(dst[j])
                gp[o] = Int32(g)
                vp[o] = vals[j]
                o += Int((g >= 0) & (g < groups))
        else:
            var valid = LP(unsafe_from_address=Int(regs + Int(c[1]) * VEC))
            for j in range(nsel):
                var g = Int64(dst[j])
                gp[o] = Int32(g)
                vp[o] = vals[j]
                o += Int((g >= 0) & (g < groups) & (valid[j] != 0))
        if c[10] != 0:
            for q in range(o):
                vp[q] = float_key(vp[q])
        IP(unsafe_from_address=Int(c[4]))[base // VEC] = Int32(o)
    return True


struct _GroupLookup(Movable):
    """The hash table from key words to group number, over the groups of pass 1."""
    var table: List[Int32]
    var kwp: List[Int]
    var mask: Int
    var nkw: Int
    var groups: Int

    def __init__(out self, acc: Partial):
        self.groups = acc.groups()
        self.nkw = len(acc.kw)
        var cap = 16
        while cap < 2 * max(self.groups, 1):
            cap *= 2
        self.table = List[Int32](length=cap, fill=-1)
        self.mask = cap - 1
        self.kwp = List[Int]()
        for k in range(self.nkw):
            self.kwp.append(Int(acc.kw[k].unsafe_ptr()))
        for g in range(self.groups):
            var pos = Int(_hash_group(acc.kw, g) & UInt64(self.mask))
            while self.table[pos] >= 0:
                pos = (pos + 1) & self.mask
            self.table[pos] = Int32(g)


def _absorb_window(run: KernelRun, mut hs: HolStates, s: Int, g_r: Int, v_r: Int, c_r: Int, nblk: Int) raises:
    """The window's pairs of source s into the states (the run is a parameter: the regions stay alive while the states read them)."""
    hs.absorb(s, window_blocks(Int(run.i32(g_r)), Int(run.i64(v_r)), Int(run.i32(c_r)), nblk, VEC))


def _run_hol_hashed(t: SharedTable, sp: SqlProgram, look: _GroupLookup, mask_addr: Int, mut hs: HolStates, threads: Int) raises:
    """Pass 2 over one chunk: the kernel runs the predicate and the key words, `_hmat_hook` finds each row's group and
    writes the holistic sources' (group, value) pairs, which the states take in windows (as query.mojo's `_run_mat`)."""
    ref p = sp.p
    var n = t.rows()
    var rows = max(MORSEL_ROWS, (WINDOW_BYTES // (12 * max(p.n_src, 1))) // MORSEL_ROWS * MORSEL_ROWS)
    var done = 0
    var first = True
    var G = max(look.groups, 1)
    while first or done < n:
        var end = min(n, done + rows)
        var nblk = (end - done + VEC - 1) // VEC
        var run = KernelRun(p, sp.set_bytes, sp.set_meta, t, mask_addr, G)
        var ctl = run.region(6 + SRC_WORDS * p.n_src + 4)
        var cw = run.i64(ctl)
        cw[0] = Int64(p.n_src)
        cw[1] = Int64(done)
        cw[2] = Int64(look.groups)
        var g_r = List[Int]()
        var v_r = List[Int]()
        var c_r = List[Int]()
        for s in range(p.n_src):
            g_r.append(run.bytes_region(4 * max(end - done, 1), False))
            v_r.append(run.region(max(end - done, 1), False))
            c_r.append(run.bytes_region(4 * max(nblk, 1)))
            var w = cw + (6 + SRC_WORDS * s)
            w[0] = Int64(p.src_vreg[s])
            w[1] = Int64(p.src_valid[s])
            w[2] = Int64(Int(run.i32(g_r[s])))
            w[3] = Int64(Int(run.i64(v_r[s])))
            w[4] = Int64(Int(run.i32(c_r[s])))
            w[10] = Int64(1 if p.src_float[s] else 0)
        var tail = cw + (6 + SRC_WORDS * p.n_src)
        tail[0] = Int64(look.nkw)
        tail[1] = Int64(Int(look.table.unsafe_ptr()))
        tail[2] = Int64(look.mask)
        tail[3] = Int64(Int(look.kwp.unsafe_ptr()))
        run.control(ctl)
        var rc = run.keyed(_hmat_hook, G, done, end, threads)
        if rc == E_OVERFLOW:
            raise Error(overflow_message(p.conv_text()))
        if rc != 0:
            raise Error("the CPU kernel failed with code " + String(rc))
        for s in range(p.n_src):
            _absorb_window(run, hs, s, g_r[s], v_r[s], c_r[s], nblk)
        first = False
        done = end


def _lower(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, dicts: DictAccess, inp: _Inputs, phase: Int, wide: Bool = False) raises -> SqlProgram:
    try:
        return lower_sql(q, plan, inp.nullable.copy(), inp.pos.copy(), inp.chunk_cols, dicts.share(),
                         _alias_lists(src), inp.masked, phase, wide)
    except e:
        var msg = String(e)
        if msg.startswith("the query needs more than"):
            raise sql_error(q.line, q.col, msg + " (the select list's aggregates and expressions are too many or too long for one program: about 20 aggregates over different expressions, fewer when an expression is long); split it into two queries")
        if msg.startswith("the query has more than"):
            raise sql_error(q.line, q.col, msg + " (a program holds 64 different numbers); split the query in two")
        raise e^


def _kernel_notes(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, dicts: DictAccess, inp: _Inputs, sp: SqlProgram, mut notes: List[String]):
    var names = String()
    var k = 0
    var read = collect_columns(q)
    for c in read:
        names += (", " if k > 0 else "") + src.table.name(c)
        k += 1
    notes.append("columns read: " + (names if k > 0 else "none") + " (" + String(len(read)) + " of " + String(src.table.columns()) + ")")
    notes.append("kernel: " + String(sp.instr) + " instructions a row" + (", " + String(len(sp.set_meta) // 3) + " sets" if len(sp.set_meta) > 0 else "") +
                 " (" + String(sp.p.n_slots) + (" slot" if sp.p.n_slots == 1 else " slots") + ")")
    if sp.p.day_tabs > 0:
        notes.append("dates: " + String(sp.p.day_tabs) + " per-day " + ("table" if sp.p.day_tabs == 1 else "tables") + " over " + String(sp.p.day_days) +
                     " days (each date function of a column ran once per day of its range, never per row)")
    if sp.p.text_tabs > 0:
        notes.append("text: " + String(sp.p.text_tabs) + " per-word " + ("table" if sp.p.text_tabs == 1 else "tables") + " over " + String(sp.p.text_words) +
                     " dictionary words in " + _ms(Float64(sp.p.text_ns) / 1e6) + " ms (each text function ran once per word, never per row)")
    if plan.group == G_HASHED and plan.holistic:
        notes.append("holistic: a second pass maps each row to its group for count(DISTINCT), median, quantile_disc and min / max of TEXT")


def _execute(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, opts: PlannerOptions, dicts: DictAccess,
             mut notes: List[String], inp: _Inputs, var sp: SqlProgram, mut gpu: _Gpu, trust: Bool = True, fj: Optional[ArcPointer[FusedJoin]] = None) raises -> Table:
    var used = inp.used.copy()
    var scan_mode = inp.scan_mode
    var two_pass = plan.group == G_HASHED and plan.holistic
    var ops = sp.slot_ops.copy()
    var threads = opts.threads
    var rows_total = -1 if src.kind != SRC_TABLE else src.rows()
    var hs = _holistic_states(q, sp.p.groups, sp, dicts, rows_total) if (sp.p.mat and not two_pass) else \
             HolStates(1, List[HolSpec](), List[List[Int64]]())
    var domain = sp.p.groups                                      # (a dense plan with a footer-stated range has one extra, for rows outside it)
    var acc = Partial()
    var pacc = PartAcc()
    var dense_acc = _identity_partial(sp.p.n_slots, domain, ops)
    var ps: Optional[ArcPointer[ProbeStream]] = None                  # F-158: a probe side that arrives in chunks (a scan's row groups, a frame's rows)
    if fj:
        ps = fj.value()[].stream
    var lsrc = ps.value()[].src.copy() if ps else src.copy()           # the source the chunks come from
    var ch: _Chunks
    if ps:
        ch = _open_chunks(lsrc, ps.value()[].used)
        scan_mode = lsrc.kind == SRC_SCAN
    else:
        ch = _open_chunks(src, used)
        if fj:
            ch.override = fj.value()[].probe
    var delta_rows = len(lsrc.overlay.delta)
    var trial = False                                                 # F-206: the first phase of a COUNT(DISTINCT) is checked for too many (keys, value) groups as it goes
    if q.fold_keys >= 0:
        trial = chunk_rows_total(lsrc, ch) >= TWO_PHASE_MIN_ROWS      # (fewer rows make at most that many groups: no trial)
    if gpu.use:                                                       # F-191
        _gpu_open(src, opts, gpu, fj)
    if fj and fj.value()[].pred_first and sp.p.pred_reg >= 0 and pred_reads_probe_only(sp.p, fj.value()[].n_probe_cols):
        notes.append("probe filter first: the filter reads only the probe table's columns, so each block of 1,024 rows is filtered before the probe and only the rows that pass are probed")
    elif fj and pred_splits(sp.p, fj.value()[].n_probe_cols):
        notes.append("probe filter first: the probe table's own filter runs on each block of 1,024 rows before the probe, so only the rows that pass are probed; " +
                     "the conditions over the joined columns run on the rows the probe keeps")
    var t_run = perf_counter_ns()
    var ns_load = 0
    opts.job.stage(STAGE_AGGREGATE)
    opts.job.add_total(chunk_rows_total(lsrc, ch))
    var resident_scan_done = False
    if lsrc.kind == SRC_SCAN and gpu.dt and gpu.dt.value().is_resident() and not sp.p.mat and not two_pass and len(lsrc.overlay.mask) == 0 and len(lsrc.overlay.delta) == 0:
        var dt_s = gpu.dt.value()
        var cmap = ps.value()[].used.copy() if ps else used.copy()
        if plan.group == G_HASHED:
            if not plan.runs:
                var est_g = min(max(dt_s.rows() // 16, 65_536), 524_288)
                if ps:
                    ref psv = ps.value()[]
                    if len(psv.stages) > 1:
                        est_g = max(psv.stages[0].map[].nvalid, 65_536)
                    elif psv.stages[0].map[].mode == MODE_BITS:
                        var mk = _map_keys(psv.stages[0].map[])
                        var base_est = min(opts.join_est_rows, min(dt_s.rows(), 4_194_304)) if opts.join_est_rows > 0 else min(max(dt_s.rows() // 16, 65_536), 524_288)
                        est_g = min(max(mk, base_est), max(dt_s.rows(), 16_384))
                    else:
                        est_g = max(psv.stages[0].map[].nvalid, 16_384)
                var hgot = _run_hashed_gpu(lsrc.table, sp, plan.key_words(), est_g, fj, opts, gpu, cmap)
                if hgot:
                    pacc.add(hgot.take(), ops, threads)
                    opts.job.advance(dt_s.rows())
                    resident_scan_done = True
        elif fj:
            var gpu_got = _run_dense_fused_gpu(lsrc.table, sp, fj.value()[], opts, gpu, cmap)
            if gpu_got:
                _merge_partial(dense_acc, gpu_got.take(), ops, threads)
                opts.job.advance(dt_s.rows())
                resident_scan_done = True
        else:
            var on_gpu = _gpu_chunk(lsrc.table, sp, gpu, opts.job, cmap)
            if on_gpu:
                _merge_partial(dense_acc, on_gpu.take(), ops, threads)
                opts.job.advance(dt_s.rows())
                resident_scan_done = True
        if not resident_scan_done:
            gpu.dt = None
            if gpu.declined.byte_length() > 0:
                notes.append("gpu fallback: " + gpu.declined + " (fell back to full Parquet CPU streaming decode)")
    elif lsrc.kind == SRC_SCAN and gpu.dt:
        gpu.dt = None
    var batch = List[SharedTable]()                                   # a scan's row groups decoded ahead, a worker each
    var batch_at = 0
    var max_workers = threads if threads > 0 else core_count()
    var rg_rows = 1
    if scan_mode and not resident_scan_done:
        for g in ch.groups:
            var gr = lsrc.scan.value().group_rows(g)
            if gr > rg_rows:
                rg_rows = gr
    var rg_bytes = max(rg_rows * max(len(ch.used), 1) * 8, 1)
    var cap_by_mem = max(1, (384 * 1024 * 1024) // rg_bytes)
    var batch_size = max(1, min(max_workers, min(cap_by_mem, 24)))
    var read_ahead = scan_mode and not ch.masked and (not fj or ps) and ch.n() > 1 and batch_size > 1
    var can_batch_cpu = (read_ahead and not fj and not ps and not sp.p.mat and plan.group != G_HASHED
                         and not gpu.dt and not ch.masked and not sp.p.repro and not opts.job.active())
    var i = ch.n() if resident_scan_done else 0
    while i < ch.n():
        opts.job.check()                                              # F-175: between chunks (a scan's row groups)
        var t_load = perf_counter_ns()
        if can_batch_cpu and i < ch.shared():
            var b_cnt = min(batch_size, ch.shared() - i)
            batch = List[SharedTable]()
            batch = _read_ahead(lsrc, ch, i, b_cnt, threads)
            if trust:
                for k in range(b_cnt):
                    _check_footer(lsrc, ch, i + k, batch[k])
            ns_load += perf_counter_ns() - t_load
            var br = _run_cpu_chunks(batch, sp.p, threads)
            _merge_partial(dense_acc, br, ops, threads)
            var b_rows = 0
            for k in range(b_cnt):
                b_rows += batch[k].rows()
            opts.job.advance(b_rows)
            batch = List[SharedTable]()
            i += b_cnt
            continue
        var chunk: SharedTable
        if read_ahead and i < ch.shared():
            if i >= batch_at + len(batch):
                batch_at = i
                batch = List[SharedTable]()
                batch = _read_ahead(lsrc, ch, i, min(batch_size, ch.shared() - i), threads)
            chunk = batch[i - batch_at]
            ch.mask_addr = 0
        else:
            chunk = _load_chunk(lsrc, ch, i)
        if trust:
            _check_footer(lsrc, ch, i, chunk)
        ns_load += perf_counter_ns() - t_load
        var fji = fj
        if ps:                                                         # this chunk's own join: its keys, the build sides' maps shared
            fji = ArcPointer(chunk_join(ps.value()[], chunk))
        var hbuf = List[Int64]()
        var nh = 0
        if ch.n() == 1 and plan.group == G_HASHED and plan.runs and not fji and q.having >= 0 and q.fold_keys < 0 and not two_pass:
            var hconds = List[_Cond]()
            if _conds(q, sp, q.having, hconds):
                nh = len(hconds)
                for hc in hconds:
                    hbuf.append(Int64(hc.slot))
                    hbuf.append(Int64(hc.nul))
                    hbuf.append(Int64(hc.hi))
                    hbuf.append(Int64(hc.code))
                    hbuf.append(hc.lit)
        _fold(sp, plan, chunk, ch.mask_addr, hs, ops, threads, pacc, dense_acc, fji, gpu, opts, opts.job, trial and ch.n() == 1,
              Int(hbuf.unsafe_ptr()) if nh > 0 else 0, nh)
        _ = hbuf^
        if trial and plan.group == G_HASHED and ch.n() > 1 and i + 1 < ch.n() and _too_many_pairs(pacc.group_count() * ch.n() // (i + 1), pacc.group_count(), pacc.passed_count()):
            raise Error(TWO_PHASE_DECLINED)                           # (a scan's row groups: the groups so far, by the share of the chunks read)
        i += 1
    if sp.guard_slot >= 0 and dense_acc.counts[sp.guard_slot] > 0:
        raise Error(LIE + String(dense_acc.counts[sp.guard_slot]) + (" row lies" if dense_acc.counts[sp.guard_slot] == 1 else " rows lie") +
                    " outside the range of a group key that the footer gave")
    var ms_run = Float64(perf_counter_ns() - t_run) / 1e6
    var ms_load = Float64(ns_load) / 1e6
    if resident_scan_done:
        notes.append("ran: resident GPU scan " + lsrc.name + ": " + commas(gpu.dt.value().rows()) + " rows (0 row groups decoded on CPU)" +
                     (" (fused GPU join)" if ps else ""))
    elif lsrc.kind == SRC_FRAME:
        notes.append("ran: frame " + lsrc.name + ": " + commas(lsrc.table.rows()) + " shared rows (the changed ones masked out) + " +
                     commas(delta_rows) + " changed or appended rows" + (" (streamed through the join)" if ps else ""))
    elif scan_mode:
        notes.append("ran: scan " + lsrc.name + ": " + String(len(ch.groups)) + " of " + String(lsrc.scan.value().row_groups()) +
                     " row groups read (" + String(len(used)) + (" column" if len(used) == 1 else " columns") + "), one chunk each" +
                     ((", + " + commas(delta_rows) + " changed or appended rows") if delta_rows > 0 else "") + (" (streamed through the join)" if ps else ""))
    else:
        notes.append("ran: table " + src.name + ": 1 chunk of " + commas(src.table.rows()) + " rows")
    if plan.group == G_HASHED:
        if plan.runs and pacc.unordered:
            notes.append("group: the rows are not in key order after all: hashed groups answered (F-222)")
        acc = pacc.finish()
    else:
        acc.slots = dense_acc.slots.copy()
        acc.counts = dense_acc.counts.copy()
    var hres = HolResult()
    var hol_of = List[Int](length=len(q.aggs), fill=-1)
    var t_hol = perf_counter_ns()
    if two_pass:
        # pass 2: the groups are known, find each row's group again and feed the holistic states
        var sp2 = _lower(src, q, plan, dicts, inp, PHASE_HOL)
        var look = _GroupLookup(acc)
        var hs2 = _holistic_states(q, max(acc.groups(), 1), sp2, dicts, rows_total)
        var ch2 = _open_chunks(src, used)
        opts.job.add_total(chunk_rows_total(src, ch2))
        for i in range(ch2.n()):
            opts.job.check()
            var chunk = _load_chunk(src, ch2, i)
            _run_hol_hashed(chunk, sp2, look, ch2.mask_addr, hs2, threads)
            opts.job.advance(chunk.rows())
        notes.append("ran: holistic second pass over the " + String(ch2.n()) + (" chunk" if ch2.n() == 1 else " chunks") + " mapped each row to one of " +
                     commas(acc.groups()) + " groups")
        hres = hs2.finish()
        for h in range(len(hs2.specs)):
            hol_of[hs2.specs[h].agg] = h
    elif sp.p.mat:
        hres = hs.finish()
        for h in range(len(hs.specs)):
            hol_of[hs.specs[h].agg] = h
    var t_fin = perf_counter_ns()
    opts.job.check()
    opts.job.stage(STAGE_FINISH)
    var table = _finish(q, plan, sp, acc, hres, hol_of, dicts, opts, notes)
    notes.append("time: " + ("decode " + _ms(ms_load) + " ms, " if scan_mode else "") + "kernel " + _ms(ms_run - ms_load) + " ms, holistic states " + _ms(Float64(t_fin - t_hol) / 1e6) + " ms, finish " + _ms(Float64(perf_counter_ns() - t_fin) / 1e6) + " ms")
    return table^


def _ms(x: Float64) -> String:
    return String(Float64(Int(x * 100.0)) / 100.0)


def _fuse_inputs(mut inp: _Inputs, fj: FusedJoin):
    """The program of a fused join reads the probe table's own columns where the joined column is one, and placeholder columns after them
    (the front stage points those at the gathered build-side values)."""
    var np = fj.n_probe_cols
    for v in range(fj.virtual_columns()):
        inp.pos[v] = fj.vreal[v] if fj.vprobe[v] else np + fj.vpartner[v]
    inp.chunk_cols = np + len(fj.partner)


struct _KeyRange(Copyable, Movable):
    """F-219: on an inner/semi join on integer-like key(s) every passing row's probe key is in the build side's range (`lo .. hi`), so the probe key column's
    range is bounded without scanning a huge probe table."""
    var cols: List[Int]
    var los: List[Int64]
    var his: List[Int64]

    def __init__(out self):
        self.cols = List[Int]()
        self.los = List[Int64]()
        self.his = List[Int64]()

    def __init__(out self, col: Int, lo: Int64, hi: Int64):
        self.cols = List[Int]()
        self.los = List[Int64]()
        self.his = List[Int64]()
        if col >= 0:
            self.cols.append(col)
            self.los.append(lo)
            self.his.append(hi)

    def add(mut self, col: Int, lo: Int64, hi: Int64):
        if col >= 0:
            self.cols.append(col)
            self.los.append(lo)
            self.his.append(hi)

    def find(self, col: Int) -> Int:
        for i in range(len(self.cols)):
            if self.cols[i] == col:
                return i
        return -1

    def narrow_at(self, r: Tuple[Bool, Int64, Int64], idx: Int) -> Tuple[Bool, Int64, Int64]:
        if idx < 0:
            return r
        if not r[0]:
            return (True, self.los[idx], self.his[idx])
        return (True, max(r[1], self.los[idx]), min(r[2], self.his[idx]))


def _key_range(kind: Int, pt: SharedTable, pcols: List[Int], bt: SharedTable, bcols: List[Int], m: JoinMap) -> _KeyRange:
    """F-219: the probe key's bound on an inner/semi join on one key of one integer-like kind and scale (the map holds the column's own values); none otherwise."""
    if (kind != 0 and kind != 2) or len(pcols) != 1 or len(bcols) != 1 or m.nvalid == 0:
        return _KeyRange()
    var k = pt.kind(pcols[0])
    if k != bt.kind(bcols[0]) or pt.scale(pcols[0]) != bt.scale(bcols[0]) or not (k == INT or k == DECIMAL or k == DATE or k == TIMESTAMP):
        return _KeyRange()
    return _KeyRange(pcols[0], m.lo, m.hi)


def _key_range_keys(kind: Int, pt: SharedTable, pcols: List[Int], bt: SharedTable, bcols: List[Int], m: JoinMap, keys: JoinKeys) -> _KeyRange:
    """Extends `_key_range` to 2-key plain-packed inner/semi joins using the build side's exact per-column [lo, lo + span - 1] bounds."""
    var kr = _key_range(kind, pt, pcols, bt, bcols, m)
    if len(kr.cols) > 0:
        return kr^
    if (kind == 0 or kind == 2) and m.nvalid > 0 and keys.pack2_col0 >= 0 and keys.pack2_col1 >= 0:
        kr.add(keys.pack2_col0, keys.pack2_lo0, keys.pack2_lo0 + Int64(keys.pack2_span0) - 1)
        kr.add(keys.pack2_col1, keys.pack2_lo1, keys.pack2_lo1 + Int64(keys.pack2_span1) - 1)
    return kr^


def _table_range_cached(mut catalog: Catalog, t: SharedTable, c: Int) -> Tuple[Bool, Int64, Int64]:
    """Uses the catalog source's cached column range (same cache as `prepare_ranges`) when `t` is an unmodified base table; computes and caches on miss."""
    var tid = Int(t._table.unsafe_ptr())
    var matched = -1
    for i in range(len(catalog.sources)):
        ref s = catalog.sources[i]
        if s.kind == SRC_TABLE and Int(s.table._table.unsafe_ptr()) == tid and len(s.overlay.delta) == 0 and len(s.overlay.mask) == 0:
            matched = i
            for k in range(len(s.range_cols)):
                if s.range_cols[k] == c:
                    return (s.range_has[k], s.range_lo[k], s.range_hi[k])
            break
    var r = _column_range(t, c)
    if matched >= 0:
        catalog.sources[matched].range_cols.append(c)
        catalog.sources[matched].range_lo.append(r[1])
        catalog.sources[matched].range_hi.append(r[2])
        catalog.sources[matched].range_has.append(r[0])
    return r


def _prefill_ranges(mut catalog: Catalog, mut src: SqlSource, jq: BoundQuery, pt: SharedTable, bt: SharedTable, vprobe: List[Bool], vreal: List[Int], kr: _KeyRange):
    """The value range of each integer-like joined column a group key reads, from the real tables (the schema holds no rows to scan)."""
    var cols = List[Int]()
    for k in jq.keys:
        _key_columns(jq, k.expr, cols)
    for c in cols:
        var ki = kr.find(vreal[c]) if vprobe[c] else -1
        var r: Tuple[Bool, Int64, Int64]
        if ki >= 0 and pt.rows() >= 262_144:
            r = (True, kr.los[ki], kr.his[ki])
        else:
            r = kr.narrow_at(_table_range_cached(catalog, pt if vprobe[c] else bt, vreal[c]), ki)
        src.range_cols.append(c)
        src.range_lo.append(r[1])
        src.range_hi.append(r[2])
        src.range_has.append(r[0])


def _side_names(q: BoundQuery, t: Int) -> String:
    return q.tab_alias[t] if q.tab_alias[t].byte_length() > 0 else q.tab_names[t]


def _expand_note(expands: Bool, maxrep: Int) -> String:
    if not expands:
        return String("")
    return " (the build side's keys repeat, up to " + commas(maxrep) + " rows of a key: each probe row is expanded to its partners in rounds inside the front stage, no pairs are written)"


@no_inline
def _kind_name(k: Int) -> String:
    var names: List[String] = ["inner", "left", "semi", "anti", "anti (null-aware)"]
    return names[k] if 0 <= k < len(names) else String("inner")


def _join_side[P: Planner](mut catalog: Catalog, q: BoundQuery, t: Int, needed: List[Int], planner: P, opts: PlannerOptions, trust: Bool, build: Bool = False) raises -> JoinSide:
    """Side `t` of the join: the source table itself when nothing filters it and it is a plain table, else the result of a row query."""
    opts.job.check()                                              # F-175: between the steps of a join
    ref src = catalog.sources[q.sources[t]]
    var start = q.tab_start[t]
    var conj = q.conj_l.copy() if t == 0 else q.conj_r.copy()
    var keycols = q.jk_l.copy() if t == 0 else q.jk_r.copy()
    if len(conj) == 0 and src.kind == SRC_TABLE and len(src.overlay.mask) == 0 and len(src.overlay.delta) == 0:
        var cols = List[Int]()
        for g in needed:
            cols.append(g - start)
        var kc = List[Int]()
        for g in keycols:
            kc.append(g - start)
        return JoinSide(src.table, cols^, kc^, True)
    var sq = side_query(catalog, q, t, needed)
    sq.is_side = build                                              # F-158: only the side the hash table is built from counts against the join budget
    var r = _run_sql_once(catalog, sq, planner, _side_opts(opts), trust, String())
    var cols = List[Int]()
    for i in range(len(needed)):
        cols.append(i)
    var kc = List[Int]()
    for g in keycols:
        for i in range(len(needed)):
            if needed[i] == g:
                kc.append(i)
    return JoinSide(r.take_table().share(), cols^, kc^, False)


comptime FLAG_SHARE_DEN = 4          # F-205: a build side whose filter keeps at least 1 row in this many is not copied: the map is built from the whole table, the filter's flags as the keys' `ok` bytes


def _flaggable(src: SqlSource) -> Bool:
    """F-205: a table, or a Frame whose only edits are removed rows (its mask hides them: their flag stays 0), of enough rows. Any changed or appended row, formula or merged
    word would make the table's rows not the source's rows."""
    if src.table.rows() < DEFER_MIN_ROWS or len(src.overlay.delta) > 0:
        return False
    if src.kind == SRC_TABLE:
        return True
    if src.kind != SRC_FRAME or len(src.overlay.formulas) > 0 or len(src.overlay.aliases) > 0:
        return False
    for w in src.overlay.words:
        if len(w) > 0:
            return False
    return True


def _flag_side[P: Planner](mut catalog: Catalog, q: BoundQuery, t: Int, needed: List[Int], planner: P, opts: PlannerOptions, trust: Bool) raises -> Optional[JoinSide]:
    """F-205: side `t` as its whole table plus one flag byte a row (the filter's answer), no filtered copy. None when the side has no filter, is not a table (or a Frame
    with no changed rows) or has few rows: `_join_side` reads it."""
    opts.job.check()
    var conj = q.conj_l.copy() if t == 0 else q.conj_r.copy()
    if len(conj) == 0 or not _flaggable(catalog.sources[q.sources[t]]):
        return None
    var start = q.tab_start[t]
    var keycols = q.jk_l.copy() if t == 0 else q.jk_r.copy()
    var table = catalog.sources[q.sources[t]].table
    var n = table.rows()
    var flags = List[UInt8](length=n, fill=0)
    var o2 = _side_opts(opts)
    o2.keep_at = Int(flags.unsafe_ptr())
    var sq = side_query(catalog, q, t, List[Int]())
    sq.keep_flags = True
    _ = _run_sql_once(catalog, sq, planner, o2, trust, String())
    var cols = List[Int]()
    for g in needed:
        cols.append(g - start)
    var kc = List[Int]()
    for g in keycols:
        kc.append(g - start)
    var kept = count_flags(Int(flags.unsafe_ptr()), n, opts.threads)
    return JoinSide(table, cols^, kc^, True, flags^, kept)


def _empty_side(catalog: Catalog, q: BoundQuery, t: Int, needed: List[Int]) -> JoinSide:
    """F-206: side `t` when an exact count found that its filter keeps no row: its whole table with every flag 0 (no second pass to read what is known to be nothing)."""
    var start = q.tab_start[t]
    var keycols = q.jk_l.copy() if t == 0 else q.jk_r.copy()
    var table = catalog.sources[q.sources[t]].table
    var cols = List[Int]()
    for g in needed:
        cols.append(g - start)
    var kc = List[Int]()
    for g in keycols:
        kc.append(g - start)
    return JoinSide(table, cols^, kc^, True, List[UInt8](length=table.rows(), fill=0), 0)


def _read_side[P: Planner](mut catalog: Catalog, q: BoundQuery, t: Int, needed: List[Int], planner: P, opts: PlannerOptions, trust: Bool, build: Bool = False) raises -> JoinSide:
    """Side `t` of a two-table join: flags over its table when it has a big filter (`_settle_side` copies it later if it does not build), else `_join_side`."""
    var f = _flag_side[P](catalog, q, t, needed, planner, opts, trust)
    if f:
        return f.take()^
    return _join_side[P](catalog, q, t, needed, planner, opts, trust, build)


def _settle_side(var side: JoinSide, builds: Bool, kind: Int, threads: Int) raises -> JoinSide:
    """A flagged side stays flagged only as the build side of an inner or left join that keeps a good share of its rows; else its passing rows are gathered (by the flags, the filter does not run again)."""
    if len(side.keep) == 0:
        return side^
    if builds and kind <= 1 and side.kept * FLAG_SHARE_DEN >= side.table.rows():
        return side^
    return compact_side(side, threads)


comptime DEFER_PASS_DEN = 2          # ... and when at least 1 row in this many passes its filter (else the few rows that pass are written: cheaper than probing them all)
comptime STAR_RATIO = 3              # F-202: a star from the largest table when it has at least this many times the rows of any other table
comptime STAR_MIN_ROWS = 100000
comptime DEFER_MIN_ROWS = 65536      # a filtered table of at least this many rows is counted first and read unfiltered when it is the probe side of a fused join


def _can_defer(catalog: Catalog, q: BoundQuery, t: Int, allow: Bool) -> Bool:
    """Side `t` has a filter, is a plain table (no edits) of enough rows: its filtered rows need not be written when its join is fused (the pipeline filters)."""
    if not allow:
        return False
    var conj = (q.conj_l.copy() if t == 0 else q.conj_r.copy()) if len(q.sources) == 2 else q.leaf_conj[t].copy()
    if len(conj) == 0:
        return False
    ref src = catalog.sources[q.sources[t]]
    return src.kind == SRC_TABLE and len(src.overlay.mask) == 0 and len(src.overlay.delta) == 0 and src.table.rows() >= DEFER_MIN_ROWS


comptime COUNT_SAMPLE_MIN_ROWS = 4000000     # F-202: a table of at least this many rows has its filter counted over a sample of its blocks
comptime COUNT_SAMPLE_EVERY = 127            # one block of 1,024 rows in this many
comptime COUNT_SAMPLE_BLOCK = 1024
comptime COUNT_SAMPLE_MIN_HITS = 256         # fewer rows than this pass in the sample: the share is too coarse, count every row


def _sample_table(t: SharedTable, need: List[Bool]) -> Optional[SharedTable]:
    """F-202: every COUNT_SAMPLE_EVERY-th block of `t`'s rows as a table of its own (the same columns and dictionaries), to count a filter over a hundredth of the rows.
    The kernel evaluates every row of a table even when a mask hides it, so the sample has to be a table. None when a column holds 128-bit values."""
    var n = t.rows()
    for c in range(t.columns()):
        if len(t._table[].cols[c].high) > 0:
            return None
    var starts = List[Int]()
    var b = 0
    while b * COUNT_SAMPLE_BLOCK < n:
        starts.append(b * COUNT_SAMPLE_BLOCK)
        b += COUNT_SAMPLE_EVERY
    var m = 0
    for st in starts:
        m += min(COUNT_SAMPLE_BLOCK, n - st)
    var out = Table.empty()
    try:
        for c in range(t.columns()):
            var kind = t.kind(c)
            var oc = out.add_column(t.name(c), kind, scale=t.scale(c))
            if kind == TEXT:
                out.share_dictionary(oc, t, c)
            if len(need) > 0 and not need[c]:
                continue
            var vals = List[Int64](unsafe_uninit_length=m)
            var at = 0
            ref src = t._table[].cols[c]
            var sv = src.view()
            for st in starts:
                var k = min(COUNT_SAMPLE_BLOCK, n - st)
                sv.copy_range_to_i64(st, k, Int(vals.unsafe_ptr()) + at * 8)
                at += k
            out.cols[oc].values = vals^
            if len(src.validity) > 0:
                var bits = List[UInt8](length=(m + 7) // 8, fill=0xFF)
                var nulls = 0
                at = 0
                for st in starts:
                    var k = min(COUNT_SAMPLE_BLOCK, n - st)
                    for r in range(k):
                        if (src.validity[(st + r) >> 3] >> UInt8((st + r) & 7)) & 1 == 0:
                            bits[(at + r) >> 3] &= ~(UInt8(1) << UInt8((at + r) & 7))
                            nulls += 1
                    at += k
                if nulls > 0:
                    out.cols[oc].validity = bits^
                    out.cols[oc].nulls = nulls
    except:
        return None
    return out^.share()


def _count_side[P: Planner](mut catalog: Catalog, q: BoundQuery, t: Int, planner: P, opts: PlannerOptions, trust: Bool, mut res: SqlResult) raises -> Int:
    """The rows side `t` keeps after its filter. A table of millions of rows is counted over a sample of its blocks first (a filter's share is what the plan needs, and the
    full count is a pass over the table that the read repeats); the exact count when the sample holds too few passing rows to give the share."""
    var src = q.sources[t]
    var n = catalog.sources[src].table.rows()
    if catalog.sources[src].kind == SRC_TABLE and n >= COUNT_SAMPLE_MIN_ROWS and len(catalog.sources[src].overlay.mask) == 0 and len(catalog.sources[src].overlay.delta) == 0:
        var cq = count_query(catalog, q, t)
        var full_t = catalog.sources[src].table
        var need = List[Bool](length=full_t.columns(), fill=False)
        if full_t.columns() > 0:
            need[0] = True
        for e in cq.rexprs:
            if e.op == B_COL:
                var ci = Int(e.value)
                if ci >= 0 and ci < len(need):
                    need[ci] = True
        var smp = _sample_table(full_t, need)
        if not smp:
            res.notes.append("filter count of " + _label(q, t) + ": every row (a 128-bit column: no sample table)")
        if smp:
            var full = catalog.sources[src].table
            var r_cols = catalog.sources[src].range_cols.copy()        # (the ranges the run caches are the sample's: they go away with it)
            var r_lo = catalog.sources[src].range_lo.copy()
            var r_hi = catalog.sources[src].range_hi.copy()
            var r_has = catalog.sources[src].range_has.copy()
            catalog.sources[src].table = smp.value()
            var r: SqlResult
            try:
                r = _run_sql_once(catalog, cq^, planner, _side_opts(opts), trust, String())
            except e:
                catalog.sources[src].table = full
                catalog.sources[src].range_cols = r_cols^
                catalog.sources[src].range_lo = r_lo^
                catalog.sources[src].range_hi = r_hi^
                catalog.sources[src].range_has = r_has^
                raise e^
            catalog.sources[src].table = full
            catalog.sources[src].range_cols = r_cols^
            catalog.sources[src].range_lo = r_lo^
            catalog.sources[src].range_hi = r_hi^
            catalog.sources[src].range_has = r_has^
            var hits = Int(r.table.get(0, 0))
            if hits >= COUNT_SAMPLE_MIN_HITS:
                res.notes.append("filter count of " + _label(q, t) + ": sampled (" + commas(hits) + " of " + commas(smp.value().rows()) + " sample rows pass), scaled to " + commas(n) + " rows")
                return min(n, Int(Float64(hits) * Float64(n) / Float64(smp.value().rows()) + 0.5))
            res.notes.append("filter count of " + _label(q, t) + ": every row (only " + commas(hits) + " sample rows pass, too few for a share)")
    var r2 = _run_sql_once(catalog, count_query(catalog, q, t), planner, _side_opts(opts), trust, String())
    return Int(r2.table.get(0, 0))


def _any_hol(q: BoundQuery) -> Bool:
    for a in q.aggs:
        if a.hol:
            return True
    return False


def _plain_side(catalog: Catalog, q: BoundQuery, t: Int, needed: List[Int]) -> JoinSide:
    """Side `t` as its source table itself (nothing filtered: the filter, if any, runs in the pipeline)."""
    ref src = catalog.sources[q.sources[t]]
    var start = q.tab_start[t]
    var keycols = q.jk_l.copy() if t == 0 else q.jk_r.copy()
    var cols = List[Int]()
    for g in needed:
        cols.append(g - start)
    var kc = List[Int]()
    for g in keycols:
        kc.append(g - start)
    return JoinSide(src.table, cols^, kc^, True)


def _prefill_ranges_n(mut catalog: Catalog, mut src: SqlSource, jq: BoundQuery, tabs: List[SharedTable], vtab: List[Int], vreal: List[Int], skip: List[Int] = List[Int]()):
    """`_prefill_ranges` for a star: virtual column c is column `vreal[c]` of table `tabs[vtab[c]]` (`skip[c]` != 0: its range is unknown, a streamed probe's)."""
    var cols = List[Int]()
    for k in jq.keys:
        _key_columns(jq, k.expr, cols)
    for c in cols:
        if len(skip) > 0 and skip[c] != 0:
            continue
        var r = _table_range_cached(catalog, tabs[vtab[c]], vreal[c])
        src.range_cols.append(c)
        src.range_lo.append(r[1])
        src.range_hi.append(r[2])
        src.range_has.append(r[0])


def _find(parent: List[Int], i: Int) -> Int:
    var r = i
    while parent[r] != r:
        r = parent[r]
    return r


def _tail_components(q: BoundQuery, js: JoinStats, tail: List[Int], before: Int) -> List[List[Int]]:
    """The dimensions of a star's tail grouped by the equalities between them: a dimension reached only through another (nation through supplier) is joined to
    it first, and the group probes the fact table as one. F-202: an equality between two groups that each reach the probe table on their own (TPC-H Q5's
    customer.nationkey = supplier.nationkey) does not join them: it is checked on the joined values (`_cross_edges`). Equalities with a key of one side come first."""
    var n = len(tail)
    var parent = List[Int]()
    var direct = List[Bool]()                                      # the group holds a table with an equality to the probe side
    for i in range(n):
        parent.append(i)
        var d = False
        for k in range(len(q.edge_a)):
            var ta = table_of_column(q, q.edge_a[k])
            var tb = table_of_column(q, q.edge_b[k])
            if (ta == tail[i] and (before >> tb) & 1 != 0) or (tb == tail[i] and (before >> ta) & 1 != 0):
                d = True
        direct.append(d)
    for pass_no in range(2):
        for k in range(len(q.edge_a)):
            var keyed = js.uniq_a[k] or js.uniq_b[k]
            if keyed != (pass_no == 0):
                continue
            var ta = table_of_column(q, q.edge_a[k])
            var tb = table_of_column(q, q.edge_b[k])
            var ia = _position(tail, ta)
            var ib = _position(tail, tb)
            if ia < 0 or ib < 0:
                continue
            var ra = _find(parent, ia)
            var rb = _find(parent, ib)
            if ra == rb or (direct[ra] and direct[rb]):
                continue
            parent[rb] = ra
            direct[ra] = direct[ra] or direct[rb]
    var out = List[List[Int]]()
    var roots = List[Int]()
    for i in range(n):
        var r = _find(parent, i)
        var at = _position(roots, r)
        if at < 0:
            roots.append(r)
            out.append(List[Int]())
            at = len(out) - 1
        out[at].append(tail[i])
    return out^


def _star_valid(q: BoundQuery, js: JoinStats, jp: JoinPlan, s0: Int) -> Bool:
    """Steps `s0` to the last can run as one star: the tables they join form dimension groups (each held together by equalities between its tables), every
    group reaches the tables joined before step `s0` by an equality (its keys are columns of the probe table), and a group of one table is a table the planner
    builds the hash table on. A group of several is joined first (small) and then probes as one."""
    var before = 1 << jp.start
    for j in range(s0):
        before |= 1 << jp.steps[j].leaf
    var tail = List[Int]()
    for j in range(s0, len(jp.steps)):
        tail.append(jp.steps[j].leaf)
    var comps = _tail_components(q, js, tail, before)
    if len(comps) < 2 and not (len(comps) == 1 and len(comps[0]) >= 2):
        return False
    for c in comps:
        var bits = 0
        for lf in c:
            bits |= 1 << lf
        var reaches = False
        for k in range(len(q.edge_a)):
            var ta = table_of_column(q, q.edge_a[k])
            var tb = table_of_column(q, q.edge_b[k])
            if ((bits >> ta) & 1 != 0 and (before >> tb) & 1 != 0) or ((bits >> tb) & 1 != 0 and (before >> ta) & 1 != 0):
                reaches = True
        if not reaches:
            return False
        for lf in c:                                                  # every table of a dimension group is one the planner builds the hash table on (a hub like the fact table is not)
            for j in range(s0, len(jp.steps)):
                if jp.steps[j].leaf == lf and not jp.steps[j].build_new:
                    return False
    return True


def _star_plan(q: BoundQuery, js: JoinStats, jp: JoinPlan) raises -> Optional[JoinPlan]:
    """F-202: the join plan of a star from the largest table. When one table is at least STAR_RATIO times the rows of every other (after its filter) and every
    other table is reached from it through keys that are unique on the table reached (a foreign key to a primary key, over and over: the dimensions,
    the dimensions' dimensions), the fact table probes them all in one fused pass; no joined row is written, and the fact table's filter runs in the same pass.
    None when the query is not that shape (the planner's order stands)."""
    var n = len(js.names)
    var fact = 0
    for t in range(1, n):
        if js.base_rows[t] > js.base_rows[fact]:
            fact = t
    var biggest_other = 0
    for t in range(n):
        if t != fact:
            biggest_other = max(biggest_other, js.rows[t])
    if js.base_rows[fact] < STAR_MIN_ROWS or js.base_rows[fact] < STAR_RATIO * max(biggest_other, 1):
        return None
    ref last = jp.steps[len(jp.steps) - 1]
    if last.leaf == fact and not last.build_new:
        return None                                               # the planner already ends with the fact table as the last join's probe side: that join is fused, nothing before it is large
    for i in range(len(jp.steps)):                                # a fact table with no filter of its own that meets a small build side early leaves few rows (TPC-H Q2's part): the planner's plan reads it once and writes few
        if jp.steps[i].leaf == fact and not (len(js.deferred) > 0 and js.deferred[fact]) and jp.steps[i].est_rows * 8 < js.base_rows[fact]:
            return None
    var visited = List[Bool](length=n, fill=False)
    visited[fact] = True
    var order = List[Int]()
    var grew = True
    while grew:
        grew = False
        for k in range(len(js.edge_a)):
            var a = js.edge_a[k]
            var b = js.edge_b[k]
            if visited[a] and not visited[b] and js.uniq_b[k]:
                visited[b] = True
                order.append(b)
                grew = True
            elif visited[b] and not visited[a] and js.uniq_a[k]:
                visited[a] = True
                order.append(a)
                grew = True
    if len(order) != n - 1:
        return None
    var star = JoinPlan()
    star.start = fact
    for lf in order:
        star.steps.append(JoinStep(lf, True, js.rows[fact], 0))
    if not _star_valid(q, js, star, 0):
        return None
    var names = js.names[fact]
    for lf in order:
        names += " > " + js.names[lf]
    star.notes.append("join order: " + names + " (a star from " + js.names[fact] + ", " + commas(js.base_rows[fact]) + " rows: every other table is reached through a unique key; the planner's order was " +
                      js.names[jp.start] + " first)")
    star.notes.append("join start: " + js.names[fact] + " (" + commas(js.rows[fact]) + " of " + commas(js.base_rows[fact]) + " rows after its filter)")
    var acc = js.names[fact]
    for i in range(len(order)):
        star.notes.append("join " + String(i + 1) + ": " + acc + " (" + commas(js.rows[fact]) + " rows) with " + js.names[order[i]] + " (" + commas(js.rows[order[i]]) + " of " + commas(js.base_rows[order[i]]) +
                          " rows): hash table on " + js.names[order[i]] + " (a dimension of the star, unique keys); estimated " + commas(js.rows[fact]) + " rows at most")
        acc += " + " + js.names[order[i]]
    return star^


def _can_stream(catalog: Catalog, q: BoundQuery, t: Int, allow: Bool) -> Bool:
    """Side `t` is a Parquet scan or a Frame (edits, appends, removes, merges): it can probe a fused join chunk by chunk (a row group, the shared rows, the changed
    rows) without a copy of its rows being made, for an aggregate or a row query."""
    if not allow:
        return False
    ref src = catalog.sources[q.sources[t]]
    return src.kind == SRC_SCAN or src.kind == SRC_FRAME


def _probe_null_count(src: SqlSource, c: Int) -> Int:
    """Nulls a streamed probe column may hold: what the table or the file's statistics say, the changed rows' nulls too (unknown counts as one)."""
    var n = 0
    if src.kind == SRC_SCAN:
        var k = src.scan.value().null_count(c)
        n = 1 if k < 0 else k
    else:
        n = src.table.null_count(c)
    if n == 0 and _delta_nulls(src, c):
        n = 1
    return n


def _prefill_ranges_stream(mut src: SqlSource, jq: BoundQuery, bt: SharedTable, vstage: List[Int], vreal: List[Int], kr: _KeyRange):
    """The value range of each group-key column that comes from the build side (a probe column's range is unknown: the keys are hashed), and of the probe's
    join key on an inner join (F-219: the build's keys bound it)."""
    var cols = List[Int]()
    for k in jq.keys:
        _key_columns(jq, k.expr, cols)
    for c in cols:
        var r: Tuple[Bool, Int64, Int64]
        if vstage[c] < 0:
            var ki = kr.find(vreal[c])
            if ki < 0:
                continue
            r = kr.narrow_at((False, Int64(0), Int64(0)), ki)
        else:
            r = _column_range(bt, vreal[c])
        src.range_cols.append(c)
        src.range_lo.append(r[1])
        src.range_hi.append(r[2])
        src.range_has.append(r[0])


def _probe_words(src: SqlSource, cols: List[Int], mut words: List[List[String]], mut aliases: List[List[Int]]) raises:
    """For `make_key_plan`: each key column's words by code (the file's or table's, then a Frame's session words) and its merged codes."""
    var dact = DictAccess(src.table, src.scan, src.overlay.words)
    var all_alias = _alias_lists(src)
    for c in cols:
        var ws = List[String]()
        if src.table.kind(c) == TEXT:
            for code in range(dact.count(c)):
                ws.append(dact.word(c, code))
        words.append(ws^)
        aliases.append(all_alias[c].copy())


def _stream_schema_fix(mut vt: Table, src: SqlSource, vstage: List[Int], vreal: List[Int]) raises:
    """The virtual schema of a streamed join: its probe columns hold the source's dictionaries (shared) and may hold NULLs."""
    for v in range(len(vstage)):
        if vstage[v] < 0:
            var c = vreal[v]
            if src.table.kind(c) == TEXT:
                if src.scan:
                    src.scan.value().dictionary_into(vt, v, c)
                else:
                    vt.share_dictionary(v, src.table, c)
            vt.cols[v].nulls = _probe_null_count(src, c)


def _stream_overlay_fix(mut v0: SqlSource, src: SqlSource, vstage: List[Int], vreal: List[Int]):
    """... and a Frame's session words and merged codes ride on the virtual columns that are its columns."""
    for v in range(len(vstage)):
        if vstage[v] >= 0:
            continue
        var c = vreal[v]
        if c < len(src.overlay.words) and len(src.overlay.words[c]) > 0:
            while len(v0.overlay.words) <= v:
                v0.overlay.words.append(List[String]())
            v0.overlay.words[v] = src.overlay.words[c].copy()
        for item in src.overlay.aliases.items():
            if Int(item.key >> 32) == c:
                v0.overlay.aliases[(v << 32) | Int(item.key & 0xFFFFFFFF)] = item.value


def _stream_layout(src: SqlSource, vstage: List[Int], vreal: List[Int], key_cols: List[List[Int]], mut used: List[Int], mut pos: List[Int]):
    """The columns a chunk of the streamed source holds, in order (a scan: the ones the query and the keys read; a table or Frame: all), and where each is."""
    var ncs = src.table.columns()
    pos = List[Int](length=ncs, fill=-1)
    if src.kind == SRC_SCAN:
        var want = List[Bool](length=ncs, fill=False)
        for v in range(len(vstage)):
            if vstage[v] < 0:
                want[vreal[v]] = True
        for kc in key_cols:
            for c in kc:
                want[c] = True
        for c in range(ncs):
            if want[c]:
                pos[c] = len(used)
                used.append(c)
    else:
        for c in range(ncs):
            pos[c] = c
            used.append(c)


def _run_join_query[P: Planner](mut catalog: Catalog, q: BoundQuery, lp: LogicalPlan, planner: P, opts: PlannerOptions, trust: Bool, lie: String,
                                t0: Int) raises -> SqlResult:
    """A query over two tables: each side is reduced to the rows and columns the query needs (a row query over its source, with the filter
    that reads only it), the smaller side is the build side of the hash join (`kernels/hashjoin_cpu.mojo`), the matching pairs are gathered
    into one table, and the rest of the query (the filter that reads both sides, aggregates, ORDER BY, LIMIT) runs over that table."""
    opts.job.check()                                              # F-175: between the steps of a join
    var res = SqlResult()
    if q.explain != EXPLAIN_NONE:
        res.notes.append("join: " + _kind_name(q.join_kind) + ", on " + ", ".join(q.jk_l_names) + " = " + ", ".join(q.jk_r_names) +
                         (" (the build side is the side with fewer rows after its filter: decided when the query runs)" if q.join_kind == 0 else " (the build side is the right table)"))
        res.explain = _explain_text(lp, res.notes)
        var t = Table.empty()
        var c = t.add_column("plan", TEXT)
        for line in res.explain.split("\n"):
            if line.byte_length() > 0:
                t.append_text(c, String(line))
        res.table = t^
        res.ms = Float64(perf_counter_ns() - t0) / 1e6
        return res^
    var kind = q.join_kind
    var semi_anti = kind >= 2
    var lneed = needed_columns(q, 0)
    var rneed = needed_columns(q, 1)                                 # a semi / anti join: the key columns only (the right table has no columns after it)
    var t_sides = perf_counter_ns()
    var any_holistic = False
    for a in q.aggs:
        if a.hol:
            any_holistic = True
    # a big plain table with a filter, on the side that will probe, is counted first: when the join is fused its filter runs in the pipeline and no filtered
    # copy of it is written. A left, semi or anti join probes with its left table; an inner join with the larger side.
    var may0 = _can_defer(catalog, q, 0, opts.fuse and not any_holistic)
    var may1 = kind == 0 and _can_defer(catalog, q, 1, opts.fuse and not any_holistic)
    # a scan or a Frame on the side that probes is not read into a table at all: its chunks go through the fused join one at a time (F-158)
    var str0 = _can_stream(catalog, q, 0, opts.fuse and not any_holistic)
    var str1 = kind == 0 and _can_stream(catalog, q, 1, opts.fuse and not any_holistic)
    var left = _plain_side(catalog, q, 0, lneed)
    var right = _plain_side(catalog, q, 1, rneed)
    var lrows = 0
    var rrows = 0
    var pf0 = False                                                  # F-161: side t's selective filter is left to the pipeline, which runs it before the probe
    var pf1 = False
    if str0:
        lrows = catalog.sources[q.sources[0]].rows()                 # (its rows before the filter: the side is not read to count them)
    elif may0 and kind >= 1 and (q.rows or len(q.keys) == 0):
        # LEFT/SEMI/ANTI always probes side 0; skip the pre-count scan and run side 0's filter before the probe
        lrows = catalog.sources[q.sources[0]].rows()
        if len(q.conj_x) == 0:
            pf0 = True
    elif may0:
        lrows = _count_side[P](catalog, q, 0, planner, opts, trust, res)
        if lrows == 0 and kind == 0:                                 # F-206: an inner join with a side that keeps no row has no rows: nothing is read again
            may0 = False
            left = _empty_side(catalog, q, 0, lneed)
        elif lrows * DEFER_PASS_DEN < catalog.sources[q.sources[0]].table.rows():      # a selective filter: writing the few rows that pass beats probing them all ...
            if len(q.conj_x) == 0:
                pf0 = True                                       # ... unless the pipeline runs the filter first and probes only those rows (F-161): nothing is written
            # else: keep may0=True so with_probe_filter sets where_split=True and PM_SPLIT runs the selective probe filter before probing
    else:
        left = _read_side[P](catalog, q, 0, lneed, planner, opts, trust)
        lrows = left.rows()
    if str1:
        rrows = catalog.sources[q.sources[1]].rows()
    elif may1:
        rrows = _count_side[P](catalog, q, 1, planner, opts, trust, res)
        if rrows == 0 and kind == 0:
            may1 = False
            right = _empty_side(catalog, q, 1, rneed)
        elif rrows * DEFER_PASS_DEN < catalog.sources[q.sources[1]].table.rows():
            if len(q.conj_x) == 0:
                pf1 = True
            # else: keep may1=True so PM_SPLIT runs the selective probe filter before probing
    else:
        right = _read_side[P](catalog, q, 1, rneed, planner, opts, trust)
        rrows = right.rows()
    var left_builds = kind == 0 and lrows < rrows                    # left, semi and anti joins build on the right table
    if kind == 0 and opts.build_side == 0 and opts.device == GPU:
        # On GPU, building on a small unfiltered table (<= 3M rows) and probing a selective GPU-resident table with pf=True avoids materializing the filtered big table
        if may0 and pf0 and left_builds and rrows <= 3_000_000 and len(q.conj_r) == 0 and lrows * 10 < catalog.sources[q.sources[0]].table.rows() and _attached(catalog.sources[q.sources[0]], opts):
            left_builds = False
        elif may1 and pf1 and not left_builds and lrows <= 3_000_000 and len(q.conj_l) == 0 and rrows * 10 < catalog.sources[q.sources[1]].table.rows() and _attached(catalog.sources[q.sources[1]], opts):
            left_builds = True
    if kind == 0 and opts.build_side == BUILD_LEFT:
        left_builds = True
    elif kind == 0 and opts.build_side == BUILD_RIGHT:
        left_builds = False
    var defer_probe = -1                                             # the side whose filter is left to the pipeline, or -1
    var streaming = False                                            # ... and it is a scan or a Frame whose chunks probe one at a time
    if (str0 or may0) and left_builds:
        if may0 and lrows * FLAG_SHARE_DEN < catalog.sources[q.sources[0]].table.rows() and _attached(catalog.sources[q.sources[0]], opts):
            left = _join_side[P](catalog, q, 0, lneed, planner, opts, trust, True)
        else:
            left = _read_side[P](catalog, q, 0, lneed, planner, opts, trust, True)       # the build side is read
        lrows = left.rows()
    elif str0:
        defer_probe = 0
        streaming = True
    elif may0:
        defer_probe = 0
    if (str1 or may1) and not left_builds:
        if may1 and rrows * FLAG_SHARE_DEN < catalog.sources[q.sources[1]].table.rows() and _attached(catalog.sources[q.sources[1]], opts):
            right = _join_side[P](catalog, q, 1, rneed, planner, opts, trust, True)
        else:
            right = _read_side[P](catalog, q, 1, rneed, planner, opts, trust, True)
        rrows = right.rows()
    elif str1:
        defer_probe = 1
        streaming = True
    elif may1:
        defer_probe = 1
    var qe = copy_query(q)
    if defer_probe >= 0:
        qe = with_probe_filter(q, defer_probe)
        if defer_probe == 0:
            lneed = needed_columns(qe, 0)
            left = _plain_side(catalog, qe, 0, lneed)
        else:
            rneed = needed_columns(qe, 1)
            right = _plain_side(catalog, qe, 1, rneed)
    left = _settle_side(left^, left_builds, kind, opts.threads)      # F-205: a flagged side that does not build is gathered by its flags
    right = _settle_side(right^, not left_builds, kind, opts.threads)
    ref built = left if left_builds else right                       # a build side read as a row query (not the source table itself) counts against the budget
    if not built.zero_copy and built.table.rows() * max(len(built.cols), 1) * 8 > (opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES):
        raise build_budget_error(catalog.sources[q.sources[0 if left_builds else 1]].name, built.table.rows(), len(built.cols), opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES)
    var ms_sides = Float64(perf_counter_ns() - t_sides) / 1e6
    var t_keys = perf_counter_ns()
    var keys = JoinKeys()
    var m = JoinMap()
    var fmode = 0                                                    # the front stage's mode: 0 inner, 1 left, else a presence filter
    var na_note = String()
    var t_build = perf_counter_ns()
    var t_probe = perf_counter_ns()
    var fusable = False
    var expands = False
    var pass_no = 0
    var kplan = KeyPlan()
    var probe_src = SqlSource("", Table.empty().share())             # a streamed probe's source (a copy of the catalog's)
    var probe_keys_src = List[Int]()                                 # ... and its key columns by source number
    if streaming:
        probe_src = catalog.sources[q.sources[defer_probe]].copy()
        for g in (q.jk_l if defer_probe == 0 else q.jk_r):
            probe_keys_src.append(g - q.tab_start[defer_probe])
    while True:
        pass_no += 1
        keys = JoinKeys()
        if streaming:
            # the probe's chunks are keyed one at a time by a plan made once from the build side
            ref bs = left if left_builds else right
            var pw = List[List[String]]()
            var pal = List[List[Int]]()
            _probe_words(probe_src, probe_keys_src, pw, pal)
            kplan = make_key_plan(bs.table, probe_src.table, bs.key_cols, probe_keys_src, pw, pal, keys)
        elif left_builds:
            var defer_p2 = opts.fuse and not q.rows and not any_holistic and _is_gpu_resident(right.table, opts)
            normalize_keys(left.table, right.table, left.key_cols, right.key_cols, keys, opts.threads, defer_p2)
        else:
            var defer_p2 = opts.fuse and not q.rows and not any_holistic and _is_gpu_resident(left.table, opts)
            normalize_keys(right.table, left.table, right.key_cols, left.key_cols, keys, opts.threads, defer_p2)
        apply_build_keep(keys, left.keep if left_builds else right.keep, opts.threads)       # F-205
        var nb0 = left.table.rows() if left_builds else right.table.rows()
        fmode = 0
        na_note = String()
        if kind == 1:
            fmode = 1
        elif semi_anti:
            fmode = PM_SEMI if kind == 2 else PM_ANTI
            if kind == 4:                                            # NOT IN: an empty list keeps every row; a NULL in the list keeps none; else a NULL key is dropped
                if rrows == 0:
                    na_note = " (the list is empty: every row is kept, a NULL key too)"
                elif right.table.null_count(right.key_cols[0]) > 0:
                    fmode = PM_NONE
                    na_note = " (the list holds a NULL: no row passes)"
                else:
                    fmode = PM_ANTI_NA
                    na_note = " (a NULL key is dropped)"
        t_build = perf_counter_ns()
        if kind == 0:
            qe = _key_from_probe(catalog, qe, 0 if left_builds else 1)
        var bits = kind == 0 and len(live_columns(qe, 0 if left_builds else 1)) == 0          # F-207: no build-side column is read: unique keys are one bit each
        if not (semi_anti):
            check_row_id_limit(nb0, "join")                 # (a presence map holds no row numbers)
        m = hj_build(keys.bk_addr, keys.bo_addr, nb0, opts.threads, semi_anti, bits, keys.bk_dtype)
        if fmode == PM_ANTI_NA and not streaming:
            unmatchable_not_null(keys, m.lo, m.hi, left.table, left.key_cols[0], left.table.rows())
        t_probe = perf_counter_ns()
        expands = kind <= 1 and not q.rows and not m.unique and m.maxrep <= EXPAND_MAX_REP        # F-161: an aggregate over repeated build keys expands in the front stage
        fusable = opts.fuse and not keys.verify and not any_holistic and (m.unique or semi_anti or expands)
        if streaming and (kplan.hashed or fmode == PM_ANTI_NA):
            fusable = False                                          # (hashed tuples are verified per pair; NOT IN's unmatchable words are settled over the whole probe side)
        if m.mode == MODE_BITS and not fusable:                      # a bitmap names no build row: the pairs of an unfused join need the usual map
            if not (semi_anti):
                check_row_id_limit(nb0, "join")                 # (a presence map holds no row numbers)
            m = hj_build(keys.bk_addr, keys.bo_addr, nb0, opts.threads, semi_anti, False, keys.bk_dtype)
        if defer_probe >= 0 and not fusable and pass_no == 1:
            # the join cannot be fused after all (repeated build keys, hashed keys): read the probe side filtered, as before
            if defer_probe == 0:
                lneed = needed_columns(q, 0)
                left = _join_side[P](catalog, q, 0, lneed, planner, opts, trust)
            else:
                rneed = needed_columns(q, 1)
                right = _join_side[P](catalog, q, 1, rneed, planner, opts, trust)
            qe = copy_query(q)
            defer_probe = -1
            streaming = False
            continue
        break
    var nb = left.rows() if left_builds else right.rows()
    var np = right.table.rows() if left_builds else left.table.rows()
    if streaming:
        np = probe_src.rows()
    if semi_anti:
        right.cols = List[Int]()                                     # nothing of the right table is carried
        rneed = List[Int]()
    var ncols = len(lneed) + len(rneed)
    var budget = (opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES) // (8 * max(ncols, 1))
    res.notes.append("join: " + _kind_name(kind) + " on " + ", ".join(q.jk_l_names) + " = " + ", ".join(q.jk_r_names) + ": " + commas(lrows) + " rows of " + _side_names(q, 0) +
                     " and " + commas(rrows) + " rows of " + _side_names(q, 1) + " after their filters" +
                     (" (" + _side_names(q, 0) + " read in place)" if left.zero_copy else "") + (" (" + _side_names(q, 1) + " read in place)" if right.zero_copy else "") + na_note)
    if streaming:
        res.notes.append("join probe stream: " + _side_names(q, defer_probe) + " (" + ("a Parquet scan of " + String(probe_src.scan.value().row_groups()) + " row groups" if probe_src.kind == SRC_SCAN else "a Frame: its shared rows, then its " + commas(len(probe_src.overlay.delta)) + " changed or appended rows") +
                         ") is never read into a table: each chunk's keys are planned from the build side and probe the shared map" +
                         (", its filter runs in the pipeline" if len(q.conj_l if defer_probe == 0 else q.conj_r) > 0 else ""))
    elif defer_probe >= 0:
        res.notes.append("join probe filter: the filter of " + _side_names(q, defer_probe) + " runs in the pipeline (" + commas(left.table.rows() if defer_probe == 0 else right.table.rows()) +
                         " rows read, " + commas(lrows if defer_probe == 0 else rrows) + " pass): no filtered copy of it is written")
    if len(built.keep) > 0:
        res.notes.append("join build filter: " + _side_names(q, 0 if left_builds else 1) + " keeps " + commas(built.kept) + " of " + commas(built.table.rows()) +
                         " rows: the filter's flags are the keys' ok bytes, no filtered copy is written")
    res.notes.append("join build side: " + (_side_names(q, 0) if left_builds else _side_names(q, 1)) + " (" + commas(nb) + " rows, " +
                     ("the smaller side" if (kind == 0 and opts.build_side == BUILD_AUTO) else "forced by the options" if kind == 0 else "the right side: a " + _kind_name(kind) + " join builds on it") + "): " + m.kind())
    res.notes.append("join keys: " + keys.layout)
    res.notes.append("join time: sides " + _ms(ms_sides) + " ms, keys " + _ms(Float64(t_build - t_keys) / 1e6) + " ms, build " + _ms(Float64(t_probe - t_build) / 1e6) + " ms")
    var jq = joined_query(qe, lneed, rneed)
    var cat2 = Catalog()
    var inner: SqlResult
    if fusable and streaming:
        var bside = left.table if left_builds else right.table
        var vstage = List[Int]()
        var vreal_s = List[Int]()
        for c in left.cols:
            vstage.append(-1 if defer_probe == 0 else 0)
            vreal_s.append(c)
        for c in right.cols:
            vstage.append(-1 if defer_probe == 1 else 0)
            vreal_s.append(c)
        var used = List[Int]()
        var pos = List[Int]()
        var kcs = List[List[Int]]()
        kcs.append(probe_keys_src.copy())
        _stream_layout(probe_src, vstage, vreal_s, kcs, used, pos)
        # the virtual schema: the probe's columns (kinds, dictionaries, nullability from the source) then the build side's
        var vt = virtual_schema(left, right, kind == 1)
        _stream_schema_fix(vt, probe_src, vstage, vreal_s)
        cat2.add_table("join", vt^.share())
        cat2.sources[0].fixed_rows = np
        cat2.sources[0].est_rows = _join_rows_out(opts, defer_probe, lrows, rrows, kind, m.unique, np, _map_keys(m), m.lo, m.hi)
        _stream_overlay_fix(cat2.sources[0], probe_src, vstage, vreal_s)
        _prefill_ranges_stream(cat2.sources[0], jq, bside, vstage, vreal_s,
                               _key_range(kind, probe_src.table, probe_keys_src, bside, left.key_cols.copy() if left_builds else right.key_cols.copy(), m))
        var maxrep = m.maxrep
        var stages = List[StreamStage]()
        stages.append(StreamStage(bside, ArcPointer(m^), kplan^, probe_keys_src.copy()))
        var ps = ArcPointer(ProbeStream(probe_src.copy(), used^, pos^, stages^, fmode, False, vstage^, vreal_s^))
        var template = ArcPointer(stream_template(ps))
        res.notes.append("join path: fused: " + commas(np) + " probe rows (before the filter) of " + String(len(ps[].used)) + " columns arrive chunk by chunk, " +
                         ("each looks its partner up in blocks of 1,024" if not semi_anti else "each is kept or dropped by whether its key is present in the build side, in blocks of 1,024") +
                         " (no joined row is written, no copy of the probe side)" + (" (a row without a partner stays: its build-side columns are NULL)" if kind == 1 else "") + _expand_note(expands, maxrep))
        inner = _run_sql_once(cat2, jq, planner, opts, trust, lie, template)
    elif fusable:
        # fused: no joined row is written; the pipeline probes block by block (keeps or drops the rows by the join's rule) and gathers the build side's columns into scratch
        var vprobe = List[Bool]()
        var vreal = List[Int]()
        for c in left.cols:
            vprobe.append(not left_builds)
            vreal.append(c)
        for c in right.cols:
            vprobe.append(left_builds)
            vreal.append(c)
        var vt = virtual_schema(left, right, kind == 1)
        cat2.add_table("join", vt^.share())
        cat2.sources[0].fixed_rows = np
        cat2.sources[0].est_rows = _join_rows_out(opts, defer_probe, lrows, rrows, kind, m.unique, np, _map_keys(m), m.lo, m.hi)
        var pt = right.table if left_builds else left.table
        var bt = left.table if left_builds else right.table
        var pkc = right.key_cols.copy() if left_builds else left.key_cols.copy()
        var bkc = left.key_cols.copy() if left_builds else right.key_cols.copy()
        _prefill_ranges(catalog, cat2.sources[0], jq, pt, bt, vprobe, vreal, _key_range_keys(kind, pt, pkc, bt, bkc, m, keys))
        var fjv = FusedJoin(pt, bt, vprobe^, vreal^, ArcPointer(m^), keys^, fmode)
        fjv.pred_first = defer_probe >= 0 and (pf0 if defer_probe == 0 else pf1)          # F-161: the selective probe filter runs before the probe
        var fj = ArcPointer(fjv^)
        if semi_anti:
            res.notes.append("join path: fused: " + commas(np) + " probe rows are " +
                             ("kept when their key is present in the build side" if kind == 2 else "dropped when their key is present in the build side" if kind == 3 else "kept when their key is absent from the list") +
                             ", in blocks of 1,024 (" + _kind_name(kind) + " join: no build-side column is gathered, no joined row is written)")
        else:
            res.notes.append("join path: fused: " + commas(np) + " probe rows look their partner up in blocks of 1,024 and " + String(len(fj[].partner)) +
                             " build-side " + ("column is" if len(fj[].partner) == 1 else "columns are") + " gathered into per-worker scratch (no joined row is written)" +
                             (" (a row without a partner stays: its build-side columns are NULL)" if kind == 1 else "") + _expand_note(expands, fj[].map[].maxrep))
        inner = _run_sql_once(cat2, jq, planner, opts, trust, lie, fj)
    else:
        var t_gather = perf_counter_ns()
        materialize_probe_pack2(keys, right.table if left_builds else left.table, opts.threads)
        var jt: Table
        var n_out: Int
        if semi_anti:
            var pick = select_rows(m, keys, np, fmode, opts.threads)
            n_out = pick.n
            jt = gather_join(left, right, pick, False, opts.threads)
        else:
            var pairs = join_pairs(m, keys, np, budget, opts.threads, kind == 1)
            n_out = pairs.n
            jt = gather_join(left, right, pairs, left_builds, opts.threads, kind == 1)
        var ms_gather = Float64(perf_counter_ns() - t_gather) / 1e6
        var why = String()
        if not opts.fuse:
            why = " (fusing is off in the options)"
        elif any_holistic:
            why = " (a holistic aggregate needs every joined row)"
        elif keys.verify:
            why = " (the keys are hashed tuples, verified per pair)"
        elif not m.unique and not semi_anti and not q.rows and kind <= 1 and m.maxrep > EXPAND_MAX_REP:
            why = " (the build side's keys repeat, one up to " + commas(m.maxrep) + " times: past " + String(EXPAND_MAX_REP) + " the front stage would need a round for each)"
        elif not m.unique and not semi_anti:
            why = " (the build side's keys repeat)"
        if semi_anti:
            res.notes.append("join path: materialized: " + commas(n_out) + " of " + commas(np) + " rows pass the " + _kind_name(kind) + " join and are gathered into one table of " + String(ncols) + " columns" + why)
        else:
            res.notes.append("join path: materialized: " + commas(n_out) + (" pairs (unmatched rows included)" if kind == 1 else " matching pairs") + " gathered into one table of " + String(ncols) + " columns" + why)
        res.notes.append("join time: gather " + _ms(ms_gather) + " ms")
        cat2.add_table("join", jt^.share())
        inner = _run_sql_once(cat2, jq, planner, opts, trust, lie)
    for n in inner.notes:
        res.notes.append(n)
    res.actuals.append("join (" + _kind_name(kind) + "): " + commas(lrows) + " rows of " + _side_names(q, 0) + " and " + commas(rrows) + " rows of " + _side_names(q, 1) +
                       " after their filters: sides " + _ms(ms_sides) + " ms, keys " + _ms(Float64(t_build - t_keys) / 1e6) + " ms, build on " + commas(nb) + " rows " +
                       _ms(Float64(t_probe - t_build) / 1e6) + " ms")
    for a in inner.actuals:
        res.actuals.append(a)
    res.table = inner.take_table()
    res.explain = _explain_text(lp, res.notes)
    res.ms = Float64(perf_counter_ns() - t0) / 1e6
    return res^


struct _Leaf(Movable):
    """One table of a multi-way join after its own filters: the table (the source itself when nothing filters it, else a row query's result), the column of it
    that each needed global column is, and the global number of each of its columns."""
    var table: SharedTable
    var cols: List[Int]              # the table's column of each needed global column (ascending)
    var gcols: List[Int]             # ... those global columns
    var gtable: List[Int]            # the global column of each of the table's columns (-1: not one of the query's)
    var rows: Int
    var base_rows: Int
    var deferred: Bool               # a big plain table whose filter has only been counted: `table` is the unfiltered source (read filtered when it is the last join's probe side)
    var streamed: Bool               # a scan or a Frame, not read: `table` is its schema; it is read filtered unless it is a probe side, which streams

    def __init__(out self, table: SharedTable, var cols: List[Int], var gcols: List[Int], var gtable: List[Int], rows: Int, base_rows: Int, deferred: Bool = False, streamed: Bool = False):
        self.deferred = deferred
        self.streamed = streamed
        self.table = table
        self.cols = cols^
        self.gcols = gcols^
        self.gtable = gtable^
        self.rows = rows
        self.base_rows = base_rows


def _position(g: List[Int], col: Int) -> Int:
    for i in range(len(g)):
        if g[i] == col:
            return i
    return -1


def _label(q: BoundQuery, t: Int) -> String:
    return q.tab_alias[t] if q.tab_alias[t].byte_length() > 0 else q.tab_names[t]


def _read_filtered[P: Planner](mut catalog: Catalog, q: BoundQuery, t: Int, mut leaves: List[_Leaf], planner: P, opts: PlannerOptions, trust: Bool, mut res: SqlResult) raises:
    """A leaf that was only counted: its filtered rows, as a table of the columns later steps read."""
    opts.job.check()                                              # F-175: between the steps of a join
    var t_m = perf_counter_ns()
    var sq = side_query(catalog, q, t, leaves[t].gcols)
    var r = _run_sql_once(catalog, sq, planner, opts, trust, String())
    var tab = r.take_table().share()
    var cols2 = List[Int]()
    for i in range(len(leaves[t].gcols)):
        cols2.append(i)
    var gt = leaves[t].gcols.copy()
    var gc = leaves[t].gcols.copy()
    leaves[t] = _Leaf(tab, cols2^, gc^, gt^, tab.rows(), leaves[t].base_rows, False, False)
    res.actuals.append("read " + _label(q, t) + " filtered: " + commas(tab.rows()) + " rows, " + _ms(Float64(perf_counter_ns() - t_m) / 1e6) + " ms")


def _ndv_after_filter(l: _Leaf, ndv: Int) -> Int:
    """F-202: the distinct values of a column of a leaf that is only counted (its table is unfiltered): `ndv` values spread over `base_rows` rows, `rows` of them kept
    at random, leave ndv x (1 - (1 - rows / base_rows) ^ (base_rows / ndv)) of them."""
    if not l.deferred or l.rows >= l.base_rows or ndv <= 1 or l.base_rows <= 0:
        return ndv
    if l.rows <= 0:
        return 0
    var per = Float64(l.base_rows) / Float64(ndv)
    var keep = Float64(ndv) * (1.0 - exp(per * log(1.0 - Float64(l.rows) / Float64(l.base_rows))))
    return max(1, min(ndv, Int(keep + 0.5)))


def _read_filtered_reduced[P: Planner](mut catalog: Catalog, q: BoundQuery, t: Int, mut leaves: List[_Leaf], cur_table: SharedTable, lkey: List[Int], rkey: List[Int],
                                       planner: P, opts: PlannerOptions, trust: Bool, mut res: SqlResult) raises:
    """F-202: a counted leaf read filtered when the rows joined so far (`cur_table`, joined to it on `lkey` / `rkey`) are known: the leaf's rows with a partner
    among them are marked first (a presence probe over its key column, the join's own hash table), and the filter runs over the marked rows only. A leaf
    whose partners are most of it is read plainly."""
    var t_m = perf_counter_ns()
    var keys = JoinKeys()
    normalize_keys(cur_table, leaves[t].table, lkey, rkey, keys, opts.threads)
    var n = leaves[t].table.rows()
    if not keys.verify and cur_table.rows() > 0:
        var m = hj_build(keys.bk_addr, keys.bo_addr, cur_table.rows(), opts.threads, True, False, keys.bk_dtype)
        if n >= 65_536 and m.mode == MODE_BITS and m.span > 0 and m.distinct * 4 >= m.span * 3 and m.bitmap != 0:
            var pkv = ColumnView(keys.pk_addr, keys.pk_dtype, n, 0)
            var pop = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=keys.po_addr)
            var bmp = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=m.bitmap)
            var sp_u = UInt64(m.hi) - UInt64(m.lo)
            var hits = 0
            var step_s = n // 128
            for si in range(128):
                var r = si * step_s
                if keys.po_addr != 0 and pop[r] == 0:
                    continue
                var du = UInt64(pkv.get(r)) - UInt64(m.lo)
                if du <= sp_u and ((Int(bmp[Int(du) >> 3]) >> (Int(du) & 7)) & 1) != 0:
                    hits += 1
            if hits >= 96:
                _read_filtered[P](catalog, q, t, leaves, planner, opts, trust, res)
                return
        var pick = select_rows(m, keys, n, PM_SEMI, opts.threads)
        if pick.n * 2 < n:
            var mask = List[UInt8](length=(n + 7) // 8 + 8, fill=0)
            var rows_a = pick.probe_a
            var pn = pick.n
            var mask_a = Int(mask.unsafe_ptr())
            var nt = max(1, min(opts.threads if opts.threads > 0 else core_count(), pn // 32768))
            if nt <= 1:
                var rows = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=rows_a)
                for i in range(pn):
                    var r = Int(rows[i])
                    mask[r >> 3] |= UInt8(1) << UInt8(r & 7)
            else:
                def set_mask(w: Int) {imm}:
                    var rows = Pointer[Int32, MutUntrackedOrigin](unsafe_from_address=rows_a)
                    var mp = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=mask_a)
                    var lo_i = pn * w // nt
                    var hi_i = pn * (w + 1) // nt
                    if w > 0 and lo_i < pn:
                        var prev_b = Int(rows[lo_i - 1]) >> 3
                        while lo_i < pn and (Int(rows[lo_i]) >> 3) == prev_b:
                            lo_i += 1
                    if w + 1 < nt and hi_i < pn:
                        var prev_b = Int(rows[hi_i - 1]) >> 3
                        while hi_i < pn and (Int(rows[hi_i]) >> 3) == prev_b:
                            hi_i += 1
                    for i in range(lo_i, hi_i):
                        var r = Int(rows[i])
                        mp[r >> 3] |= UInt8(1) << UInt8(r & 7)
                par_n(set_mask, nt, nt)
            var src = q.sources[t]
            var frame_mask = catalog.sources[src].overlay.mask.copy()    # a Frame's own mask (the shared rows it still holds unchanged) stays: the presence mark narrows it
            for i in range(min(len(mask), len(frame_mask))):
                mask[i] &= frame_mask[i]
            catalog.sources[src].overlay.mask = mask^
            var before = pick.n
            try:
                _read_filtered[P](catalog, q, t, leaves, planner, opts, trust, res)
            except e:
                catalog.sources[src].overlay.mask = frame_mask^
                raise e^
            catalog.sources[src].overlay.mask = frame_mask^
            res.notes.append("runtime join filter: " + _label(q, t) + " is read only where its key has a partner among the " + commas(cur_table.rows()) + " rows joined so far (" + commas(before) + " of " + commas(n) + " rows), " +
                             _ms(Float64(perf_counter_ns() - t_m) / 1e6) + " ms")
            return
    _read_filtered[P](catalog, q, t, leaves, planner, opts, trust, res)


def _read_leaf_lazily[P: Planner](mut catalog: Catalog, q: BoundQuery, lf: Int, mut leaves: List[_Leaf], cur_table: SharedTable, cur_g: List[Int], cur_pos: List[Int], joined: Int,
                                  planner: P, opts: PlannerOptions, trust: Bool, mut res: SqlResult) raises:
    """F-202: leaf `lf`, when it is joined next to the rows joined so far (`joined`: their leaves), is read where its key has a partner among them (a leaf that was only counted)."""
    if not leaves[lf].deferred:
        return
    var rk = List[Int]()
    var lk = List[Int]()
    for k in range(len(q.edge_a)):
        var ga = q.edge_a[k]
        var gb = q.edge_b[k]
        var ta = table_of_column(q, ga)
        var tb = table_of_column(q, gb)
        if ta == lf and (joined >> tb) & 1 != 0:
            lk.append(cur_pos[_position(cur_g, gb)])
            rk.append(leaves[lf].cols[_position(leaves[lf].gcols, ga)])
        elif tb == lf and (joined >> ta) & 1 != 0:
            lk.append(cur_pos[_position(cur_g, ga)])
            rk.append(leaves[lf].cols[_position(leaves[lf].gcols, gb)])
    _read_filtered_reduced[P](catalog, q, lf, leaves, cur_table, lk, rk, planner, opts, trust, res)


def _copy_leaf(l: _Leaf) -> _Leaf:
    return _Leaf(l.table, l.cols.copy(), l.gcols.copy(), l.gtable.copy(), l.rows, l.base_rows, l.deferred, l.streamed)


def _build_cluster[P: Planner](mut catalog: Catalog, q: BoundQuery, mut leaves: List[_Leaf], js: JoinStats, cluster: List[Int], keep: List[Int], planner: P, opts: PlannerOptions, trust: Bool,
                               threads: Int, budget_bytes: Int, mut res: SqlResult) raises -> _Leaf:
    """The tables of a dimension group joined with each other (the planner orders them), keeping the global columns `keep`: one table to build a star's hash table on."""
    opts.job.check()                                              # F-175: between the steps of a join
    var sub = JoinStats()
    for lf in cluster:
        sub.names.append(js.names[lf])
        sub.base_rows.append(js.base_rows[lf])
        sub.rows.append(js.rows[lf])
        if len(js.deferred) > 0:
            sub.deferred.append(js.deferred[lf])
    for k in range(len(js.edge_a)):
        var ia = _position(cluster, js.edge_a[k])
        var ib = _position(cluster, js.edge_b[k])
        if ia >= 0 and ib >= 0:
            sub.edge_a.append(ia)
            sub.edge_b.append(ib)
            sub.ndv_a.append(js.ndv_a[k])
            sub.ndv_b.append(js.ndv_b[k])
    var o = opts.copy()
    o.join_order = List[Int]()
    o.written_order = False
    var sp = planner.join_order(sub, o)
    var first = cluster[sp.start]
    if leaves[first].deferred:                                    # F-202: a counted table that starts the group is read filtered whole; the others where their key has a partner
        _read_filtered[P](catalog, q, first, leaves, planner, opts, trust, res)
    var cur_table = leaves[first].table
    var cur_g = leaves[first].gcols.copy()
    var cur_pos = leaves[first].cols.copy()
    var joined = 1 << first
    for i in range(len(sp.steps)):
        var lf = cluster[sp.steps[i].leaf]
        _read_leaf_lazily[P](catalog, q, lf, leaves, cur_table, cur_g, cur_pos, joined, planner, opts, trust, res)
        var t_step = perf_counter_ns()                            # F-255: after the leaf's read, which has its own line
        var lkey = List[Int]()
        var rkey = List[Int]()
        for k in range(len(q.edge_a)):
            var ga = q.edge_a[k]
            var gb = q.edge_b[k]
            var ta = table_of_column(q, ga)
            var tb = table_of_column(q, gb)
            if ta == lf and (joined >> tb) & 1 != 0:
                lkey.append(cur_pos[_position(cur_g, gb)])
                rkey.append(leaves[lf].cols[_position(leaves[lf].gcols, ga)])
            elif tb == lf and (joined >> ta) & 1 != 0:
                lkey.append(cur_pos[_position(cur_g, ga)])
                rkey.append(leaves[lf].cols[_position(leaves[lf].gcols, gb)])
        var stepped = _join_step(q, cur_table, cur_g, cur_pos, leaves[lf], keep, lkey^, rkey^, sp.steps[i].build_new, sp.steps[i].est_rows, _label(q, lf),
                                 "star dimension group, join " + String(i + 1), threads, budget_bytes, res, t_step)
        cur_g = stepped[1].copy()
        cur_table = stepped[0]
        cur_pos = List[Int]()
        for c in range(len(cur_g)):
            cur_pos.append(c)
        joined |= 1 << lf
    var ident = List[Int]()
    for c in range(len(cur_g)):
        ident.append(c)
    return _Leaf(cur_table, ident^, cur_g.copy(), cur_g.copy(), cur_table.rows(), 0, False)


def _run_star[P: Planner](mut catalog: Catalog, q: BoundQuery, mut leaves: List[_Leaf], js: JoinStats, jp: JoinPlan, s0: Int, before: Int, probe: SharedTable, probe_gt: List[Int], conj0: List[Int],
                          psrc: SqlSource, streamed: Bool, done: List[Bool], planner: P, opts: PlannerOptions, trust: Bool, lie: String, mut res: SqlResult, mut out: SqlResult) raises -> Bool:
    """Steps `s0` to the last as one star: the probe table (the rows joined so far, or a table read unfiltered whose filter `conj0` runs in the pipeline) meets each
    dimension (a table, or a group of tables joined with each other first) through a map built on the dimension's unique keys, all in one pass over the probe rows
    (no joined row is written, no intermediate table). False (nothing changed but notes) when a dimension's keys are not unique or are hashed: the steps run one by one."""
    var threads = opts.threads
    var budget_bytes = opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES
    var t_star = perf_counter_ns()
    var conj = conj0.copy()
    for k in range(len(q.resid)):
        if not done[k]:
            conj.append(q.resid[k])
    var tail = List[Int]()
    for j in range(s0, len(jp.steps)):
        tail.append(jp.steps[j].leaf)
    var comps = _tail_components(q, js, tail, before)
    # F-202: the pass probes the dimensions in turn and drops the rows that miss, so the small ones go first (they fit the cache and the filtered ones drop the most)
    var weight = List[Int]()
    for ci in range(len(comps)):
        var w = 0
        for lf in comps[ci]:
            w = max(w, js.rows[lf])
        weight.append(w)
    for i in range(1, len(comps)):
        var j = i
        while j > 0 and weight[j - 1] > weight[j]:
            var tw = weight[j]
            weight[j] = weight[j - 1]
            weight[j - 1] = tw
            var tc = comps[j].copy()
            comps[j] = comps[j - 1].copy()
            comps[j - 1] = tc^
            j -= 1
    # F-202: an equality between two dimension groups is one more condition on the joined values
    var qx = copy_query(q)
    var comp_of = List[Int](length=len(q.sources), fill=-1)
    for ci in range(len(comps)):
        for lf in comps[ci]:
            comp_of[lf] = ci
    for k in range(len(q.edge_a)):
        var ta = table_of_column(q, q.edge_a[k])
        var tb = table_of_column(q, q.edge_b[k])
        if comp_of[ta] >= 0 and comp_of[tb] >= 0 and comp_of[ta] != comp_of[tb]:
            var ca = leaves[ta].cols[_position(leaves[ta].gcols, q.edge_a[k])]
            var cb = leaves[tb].cols[_position(leaves[tb].gcols, q.edge_b[k])]
            var ka = leaves[ta].table.kind(ca)
            var kb = leaves[tb].table.kind(cb)
            if ka != kb or (ka != INT and ka != DATE and ka != TIMESTAMP) or leaves[ta].table.scale(ca) != leaves[tb].table.scale(cb):
                res.notes.append("star: an equality between two dimension groups is not on INT, DATE or TIMESTAMP columns of one kind: the joins run one by one")
                return False
            qx.rexprs.append(BExpr(B_COL, ka.value, leaves[ta].table.scale(ca), -1, -1, Int64(q.edge_a[k]), q.src_name(q.edge_a[k]), 0, 0))
            qx.rexprs.append(BExpr(B_COL, kb.value, leaves[tb].table.scale(cb), -1, -1, Int64(q.edge_b[k]), q.src_name(q.edge_b[k]), 0, 0))
            qx.rexprs.append(BExpr(B_CMP, BOOL.value, 0, len(qx.rexprs) - 2, len(qx.rexprs) - 1, Int64(C_EQ), "", 0, 0))
            conj.append(len(qx.rexprs) - 1)
    var need = final_needed(qx, conj)
    var stages = List[StageData]()
    var sstages = List[StreamStage]()
    var dim_tabs = List[SharedTable]()
    var dim_gt = List[List[Int]]()
    var dim_name = List[String]()
    var star_leaves = List[_Leaf]()
    for li in range(len(leaves)):
        star_leaves.append(_copy_leaf(leaves[li]))
    var js_star = JoinStats()
    js_star.names = js.names.copy()
    js_star.base_rows = js.base_rows.copy()
    js_star.rows = js.rows.copy()
    js_star.deferred = js.deferred.copy()
    js_star.edge_a = js.edge_a.copy()
    js_star.edge_b = js.edge_b.copy()
    js_star.ndv_a = js.ndv_a.copy()
    js_star.ndv_b = js.ndv_b.copy()
    for ci in range(len(comps)):
        ref cl = comps[ci]
        var t_dim = perf_counter_ns()                               # F-223: a dimension's time (its group's joins, its keys, its map)
        var bits = 0
        var label = String()
        for lf in cl:
            bits |= 1 << lf
            label += ("+" if label.byte_length() > 0 else "") + _label(q, lf)
        # Wave 3A: cross-cluster semijoin pushdown from already-built smaller clusters into non-deferred leaves of this cluster
        if ci > 0:
            for k in range(len(q.edge_a)):
                var ga = q.edge_a[k]
                var gb = q.edge_b[k]
                var ta = table_of_column(q, ga)
                var tb = table_of_column(q, gb)
                var lf = -1
                var prev_ci = -1
                var g_lf = -1
                var g_prev = -1
                if comp_of[ta] == ci and comp_of[tb] >= 0 and comp_of[tb] < ci:
                    lf = ta; prev_ci = comp_of[tb]; g_lf = ga; g_prev = gb
                elif comp_of[tb] == ci and comp_of[ta] >= 0 and comp_of[ta] < ci:
                    lf = tb; prev_ci = comp_of[ta]; g_lf = gb; g_prev = ga
                if lf >= 0 and not star_leaves[lf].deferred and not star_leaves[lf].streamed and star_leaves[lf].table.rows() >= 65_536:
                    var prev_c = _position(dim_gt[prev_ci], g_prev)
                    var lf_p = _position(star_leaves[lf].gcols, g_lf)
                    if prev_c >= 0 and lf_p >= 0:
                        var lf_c = star_leaves[lf].cols[lf_p]
                        var pk_k = dim_tabs[prev_ci].kind(prev_c)
                        var lk_k = star_leaves[lf].table.kind(lf_c)
                        var s_ok = (pk_k == lk_k and pk_k != VECTOR) or (pk_k == INT and lk_k == DECIMAL) or (pk_k == DECIMAL and lk_k == INT)
                        if s_ok:
                            for sc in star_leaves[lf].cols:
                                if star_leaves[lf].table.kind(sc) == VECTOR:
                                    s_ok = False
                                    break
                        if not s_ok:
                            continue
                        var skeys = JoinKeys()
                        var bkl = List[Int](); bkl.append(prev_c)
                        var pkl = List[Int](); pkl.append(lf_c)
                        normalize_keys(dim_tabs[prev_ci], star_leaves[lf].table, bkl, pkl, skeys, threads)
                        if not skeys.verify:
                            var sm = hj_build(skeys.bk_addr, skeys.bo_addr, dim_tabs[prev_ci].rows(), threads, True, False, skeys.bk_dtype)
                            var spick = select_rows(sm, skeys, star_leaves[lf].table.rows(), PM_SEMI, threads)
                            if spick.n * 2 < star_leaves[lf].table.rows():
                                var compact = gather_rows_table(star_leaves[lf].table, star_leaves[lf].cols, spick, threads)
                                var ncols_c = len(star_leaves[lf].cols)
                                var new_cols = List[Int]()
                                var new_gt = List[Int]()
                                for cj in range(ncols_c):
                                    new_cols.append(cj)
                                    new_gt.append(star_leaves[lf].gcols[cj])
                                star_leaves[lf] = _Leaf(compact^.share(), new_cols^, star_leaves[lf].gcols.copy(), new_gt^, spick.n, star_leaves[lf].base_rows, False, False)
                                js_star.rows[lf] = spick.n
        var stage_leaf: _Leaf
        if len(cl) == 1:
            stage_leaf = _copy_leaf(star_leaves[cl[0]])
        else:
            # the columns the group keeps: what the query reads, the keys to the probe table, and the keys that join its own tables
            var keep = List[Int]()
            for g in range(len(need)):
                if need[g] and (bits >> table_of_column(q, g)) & 1 != 0:
                    keep.append(g)
            for k in range(len(q.edge_a)):
                var ta = table_of_column(q, q.edge_a[k])
                var tb = table_of_column(q, q.edge_b[k])
                if (bits >> ta) & 1 != 0 and _position(keep, q.edge_a[k]) < 0:
                    keep.append(q.edge_a[k])
                if (bits >> tb) & 1 != 0 and _position(keep, q.edge_b[k]) < 0:
                    keep.append(q.edge_b[k])
            stage_leaf = _build_cluster[P](catalog, q, star_leaves, js_star, cl, keep, planner, opts, trust, threads, budget_bytes, res)
        var lkey = List[Int]()
        var rkey = List[Int]()
        for k in range(len(q.edge_a)):
            var ga = q.edge_a[k]
            var gb = q.edge_b[k]
            var ta = table_of_column(q, ga)
            var tb = table_of_column(q, gb)
            if (bits >> ta) & 1 != 0 and (before >> tb) & 1 != 0:
                lkey.append(_position(probe_gt, gb))
                rkey.append(_position(stage_leaf.gtable, ga))
            elif (bits >> tb) & 1 != 0 and (before >> ta) & 1 != 0:
                lkey.append(_position(probe_gt, ga))
                rkey.append(_position(stage_leaf.gtable, gb))
        var keys = JoinKeys()
        var kplan = KeyPlan()
        var t_keys = perf_counter_ns()                              # F-256: the dimension's time in its parts (group, keys, map)
        if streamed:
            # the probe arrives in chunks: its keys are planned once from the dimension, applied to each chunk
            var pw = List[List[String]]()
            var pal = List[List[Int]]()
            _probe_words(psrc, lkey, pw, pal)
            kplan = make_key_plan(stage_leaf.table, psrc.table, rkey, lkey, pw, pal, keys)
        else:
            normalize_keys(stage_leaf.table, probe, rkey, lkey, keys, threads, (not qx.rows) and _is_gpu_resident(probe, opts))
        var no_cols = True                                          # F-207: no column of this dimension is read (a filter-only or key-only dimension): its keys are one bit each
        for c in range(stage_leaf.table.columns()):
            var g = stage_leaf.gtable[c]
            if g >= 0 and need[g]:
                no_cols = False
        var t_map = perf_counter_ns()
        check_row_id_limit(stage_leaf.table.rows(), "join")
        var m = hj_build(keys.bk_addr, keys.bo_addr, stage_leaf.table.rows(), threads, False, no_cols, keys.bk_dtype)
        var t_end = perf_counter_ns()
        if keys.verify or kplan.hashed or not m.unique:
            res.notes.append("star: " + label + " has " + ("hashed keys" if (keys.verify or kplan.hashed) else "repeated keys") + ": the joins run one by one")
            return False
        res.notes.append("star dimension " + label + ": " + commas(stage_leaf.table.rows()) + " rows, " + m.kind() + ", " + (kplan.layout if streamed else keys.layout) +
                         ", built in " + _ms(Float64(t_end - t_dim) / 1e6) + " ms (group " + _ms(Float64(t_keys - t_dim) / 1e6) + (", key plan " if streamed else ", keys of both sides ") +
                         _ms(Float64(t_map - t_keys) / 1e6) + ", map " + _ms(Float64(t_end - t_map) / 1e6) + ")")
        if streamed:
            sstages.append(StreamStage(stage_leaf.table, ArcPointer(m^), kplan^, lkey.copy()))
        else:
            stages.append(StageData(ArcPointer(m^), keys^))
        dim_tabs.append(stage_leaf.table)
        dim_gt.append(stage_leaf.gtable.copy())
        dim_name.append(label)
    var tabs = List[SharedTable]()
    var colsets = List[List[Int]]()
    var vglobal = List[Int]()
    var vstage = List[Int]()
    var vreal = List[Int]()
    var vtab = List[Int]()
    tabs.append(probe)
    var pc = List[Int]()
    for c in range(probe.columns()):
        if probe_gt[c] >= 0 and need[probe_gt[c]]:
            pc.append(c)
            vglobal.append(probe_gt[c])
            vstage.append(-1)
            vreal.append(c)
            vtab.append(0)
    colsets.append(pc^)
    var n_dim_cols = 0
    for si in range(len(dim_tabs)):
        tabs.append(dim_tabs[si])
        var dc = List[Int]()
        for c in range(dim_tabs[si].columns()):
            var g = dim_gt[si][c]
            if g >= 0 and need[g]:
                dc.append(c)
                vglobal.append(g)
                vstage.append(si)
                vreal.append(c)
                vtab.append(si + 1)
                n_dim_cols += 1
        colsets.append(dc^)
    var vt = virtual_schema_multi(tabs, colsets)
    var cat2 = Catalog()
    var psrc_rows = probe.rows()
    if streamed:
        _stream_schema_fix(vt, psrc, vstage, vreal)
        psrc_rows = psrc.rows()
    cat2.add_table("join", vt^.share())
    cat2.sources[0].fixed_rows = psrc_rows
    if streamed:
        _stream_overlay_fix(cat2.sources[0], psrc, vstage, vreal)
    var jq = star_query(qx, vglobal, conj, len(conj0))
    if streamed:
        var skip = List[Int]()
        for c in range(len(vtab)):
            skip.append(1 if vtab[c] == 0 else 0)                    # (the streamed probe is table 0: its range is not known, F-287)
        _prefill_ranges_n(catalog, cat2.sources[0], jq, tabs, vtab, vreal, skip)
    else:
        _prefill_ranges_n(catalog, cat2.sources[0], jq, tabs, vtab, vreal)
    var names = String()
    for si in range(len(dim_name)):
        names += (", " if si > 0 else "") + dim_name[si]
    res.notes.append("join path: fused: a star: " + commas(psrc_rows) + " probe rows" + (" (a scan or Frame streamed chunk by chunk, never read into a table)" if streamed else "") + " meet " + String(len(dim_name)) + " dimensions (" + names + ") with unique keys in one pass of blocks of 1,024; " +
                     String(n_dim_cols) + " dimension columns are gathered into per-worker scratch (no joined row and no intermediate table is written)" +
                     (" (the probe table's filter runs in the pipeline)" if len(conj0) > 0 else ""))
    if streamed:
        var used = List[Int]()
        var pos = List[Int]()
        var kcs = List[List[Int]]()
        for i in range(len(sstages)):                               # (an index loop: `for st in sstages` over this List crashes the compiler, docs/lessons.md)
            kcs.append(sstages[i].pcols.copy())
        _stream_layout(psrc, vstage, vreal, kcs, used, pos)
        var ps = ArcPointer(ProbeStream(psrc.copy(), used^, pos^, sstages^, 0, True, vstage^, vreal^))
        var template = ArcPointer(stream_template(ps))
        out = _run_sql_once(cat2, jq, planner, opts, trust, lie, template)
    else:
        var fj = ArcPointer(FusedJoin(probe, dim_tabs^, vstage^, vreal^, stages^))
        out = _run_sql_once(cat2, jq, planner, opts, trust, lie, fj)
    res.actuals.append("star (" + names + "): " + commas(psrc_rows) + " probe rows, " + _ms(Float64(perf_counter_ns() - t_star) / 1e6) + " ms including the aggregate")
    return True


def _join_step(q: BoundQuery, cur_table: SharedTable, cur_g: List[Int], cur_pos: List[Int], leaf: _Leaf, keep: List[Int], var lkey: List[Int], var rkey: List[Int],
               build_new: Bool, est: Int, label: String, title: String, threads: Int, budget_bytes: Int, mut res: SqlResult, t_step: Int) raises -> Tuple[SharedTable, List[Int]]:
    """One join of the rows joined so far (`cur_table`, global column of each table column in `cur_g`, the table column of each in `cur_pos`) with a leaf on the key
    columns `lkey` / `rkey` (table columns), keeping the global columns `keep`; the pairs are gathered into a new table. Returns it and the global column of each of its
    columns."""
    var lkeep = List[Int]()                                          # the table columns each side carries on
    var lkeep_g = List[Int]()
    for i in range(len(cur_g)):
        if _position(keep, cur_g[i]) >= 0:
            lkeep.append(cur_pos[i])
            lkeep_g.append(cur_g[i])
    var rkeep = List[Int]()
    var rkeep_g = List[Int]()
    for i in range(len(leaf.gcols)):
        if _position(keep, leaf.gcols[i]) >= 0:
            rkeep.append(leaf.cols[i])
            rkeep_g.append(leaf.gcols[i])
    var left = JoinSide(cur_table, lkeep^, lkey^, False)
    var right = JoinSide(leaf.table, rkeep^, rkey^, False)
    var left_builds = not build_new
    var keys = JoinKeys()
    if left_builds:
        normalize_keys(left.table, right.table, left.key_cols, right.key_cols, keys, threads)
    else:
        normalize_keys(right.table, left.table, right.key_cols, left.key_cols, keys, threads)
    var nb = left.table.rows() if left_builds else right.table.rows()
    var np = right.table.rows() if left_builds else left.table.rows()
    check_row_id_limit(nb, "join")
    var m = hj_build(keys.bk_addr, keys.bo_addr, nb, threads, False, False, keys.bk_dtype)
    var build_kind = m.kind()
    var pairs = join_pairs(m, keys, np, budget_bytes // (8 * max(len(lkeep_g) + len(rkeep_g), 1)), threads)
    var jt = gather_join(left, right, pairs, left_builds, threads, probe_identity=(m.unique and not keys.verify and pairs.n == np))
    var out_rows = jt.rows()
    res.notes.append(title + ": " + commas(left.table.rows()) + " rows with " + commas(right.table.rows()) + " rows of " + label + " on " + String(len(left.key_cols)) +
                     (" key (" if len(left.key_cols) == 1 else " keys (") + keys.layout + "), hash table on " + commas(nb) + " rows: " + build_kind + ", " + commas(out_rows) + " rows out (estimated " + commas(est) + "), " +
                     _ms(Float64(perf_counter_ns() - t_step) / 1e6) + " ms")       # (F-223: the step's time, as EXPLAIN ANALYZE gives it)
    res.actuals.append(title + " (" + label + "): " + commas(left.table.rows()) + " x " + commas(right.table.rows()) + " -> " + commas(out_rows) + " rows (estimated " +
                       commas(est) + "), build " + commas(nb) + " rows, " + _ms(Float64(perf_counter_ns() - t_step) / 1e6) + " ms")
    var new_g = lkeep_g^
    for g in rkeep_g:
        new_g.append(g)
    return (jt^.share(), new_g^)


def _run_multiway[P: Planner](mut catalog: Catalog, q: BoundQuery, lp: LogicalPlan, planner: P, opts: PlannerOptions, trust: Bool, lie: String,
                              t0: Int) raises -> SqlResult:
    """Three or more tables joined by equalities (inner joins). Each table runs its own filter first (a row query over its source), so the planner works
    from exact row counts; the planner (`Planner.join_order`) picks the order and the build side of each join; every join but the last materializes its pairs
    (each keeps only the columns later steps read, and the conditions across tables are checked as soon as the tables they read are joined); the last is the
    two-table join of `_run_join_query` with the rest of the query (aggregates, ORDER BY, LIMIT), fused when the build side's keys are unique."""
    opts.job.check()                                              # F-175: between the steps of a join
    var res = SqlResult()
    var n = len(q.sources)
    var threads = opts.threads
    var budget_bytes = opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES
    var needed = all_needed(q)
    var leaves = List[_Leaf]()
    var js = JoinStats()
    var biggest_source = 0
    for t in range(n):
        biggest_source = max(biggest_source, catalog.sources[q.sources[t]].rows())
    for t in range(n):
        var t_leaf = perf_counter_ns()
        var start = q.tab_start[t]
        var gcols = List[Int]()
        for g in needed:
            if table_of_column(q, g) == t:
                gcols.append(g)
        var src_table = catalog.sources[q.sources[t]].table
        var plain = catalog.sources[q.sources[t]].kind == SRC_TABLE and len(catalog.sources[q.sources[t]].overlay.mask) == 0 and len(catalog.sources[q.sources[t]].overlay.delta) == 0
        var base_rows = src_table.rows()
        var table = src_table
        var cols = List[Int]()
        var gtable = List[Int]()
        var is_deferred = False
        var is_streamed = False
        var counted = -1
        if len(q.leaf_conj[t]) == 0 and plain:
            table = src_table
            for g in gcols:
                cols.append(g - start)
            for c in range(src_table.columns()):
                gtable.append(start + c)
        elif _can_defer(catalog, q, t, opts.fuse and not _any_hol(q)):
            counted = _count_side[P](catalog, q, t, planner, opts, trust, res)          # its rows are only counted for now
            is_deferred = True                                         # F-202: always: read filtered only if the order does not make it the last join's probe side
            table = src_table
            for g in gcols:
                cols.append(g - start)
            for c in range(src_table.columns()):
                gtable.append(start + c)
        elif _can_stream(catalog, q, t, opts.fuse and not _any_hol(q)) and catalog.sources[q.sources[t]].rows() * STAR_RATIO > biggest_source:
            # a scan or a Frame: not read now; it streams if it ends up a probe side, else it is read filtered once the order is known
            # (F-202: one with under a third of the rows of the biggest table cannot be a star's fact table: it is read, and its distinct counts say whether it is a dimension)
            is_deferred = True
            is_streamed = True
            counted = catalog.sources[q.sources[t]].rows()
            base_rows = counted
            table = src_table
            for g in gcols:
                cols.append(g - start)
            for c in range(src_table.columns()):
                gtable.append(start + c)
        if not (len(q.leaf_conj[t]) == 0 and plain) and not is_deferred:
            cols = List[Int]()
            gtable = List[Int]()
            var sq = side_query(catalog, q, t, gcols)
            var r = _run_sql_once(catalog, sq, planner, opts, trust, String())
            table = r.take_table().share()
            for i in range(len(gcols)):
                cols.append(i)
                gtable.append(gcols[i])
        var rows = counted if is_deferred else table.rows()
        js.names.append(_label(q, t))
        js.base_rows.append(base_rows)
        js.rows.append(rows)
        js.deferred.append(is_deferred and not is_streamed)
        res.actuals.append("scan " + _label(q, t) + ": " + commas(base_rows) + " rows, " + commas(rows) + " after " + ("its filter" if len(q.leaf_conj[t]) > 0 else "no filter") +
                           " (" + String(len(gcols)) + " columns kept" + (", counted: its filter may run in the last join's pipeline" if is_deferred else "") + "), " + _ms(Float64(perf_counter_ns() - t_leaf) / 1e6) + " ms")
        leaves.append(_Leaf(table, cols^, gcols^, gtable^, rows, base_rows, is_deferred, is_streamed))
    var t_ndv = perf_counter_ns()
    var ne = len(q.edge_a)
    var todo_t = List[Int]()
    var todo_c = List[Int]()
    for k in range(ne):
        var ta = table_of_column(q, q.edge_a[k])
        var tb = table_of_column(q, q.edge_b[k])
        js.edge_a.append(ta)
        js.edge_b.append(tb)
        if not leaves[ta].streamed:
            var ca = leaves[ta].cols[_position(leaves[ta].gcols, q.edge_a[k])]
            if leaves[ta].table.cached_ndv(ca) < 0:
                var dup = False
                for j in range(len(todo_t)):
                    if todo_t[j] == ta and todo_c[j] == ca:
                        dup = True
                        break
                if not dup:
                    todo_t.append(ta)
                    todo_c.append(ca)
        if not leaves[tb].streamed:
            var cb = leaves[tb].cols[_position(leaves[tb].gcols, q.edge_b[k])]
            if leaves[tb].table.cached_ndv(cb) < 0:
                var dup = False
                for j in range(len(todo_t)):
                    if todo_t[j] == tb and todo_c[j] == cb:
                        dup = True
                        break
                if not dup:
                    todo_t.append(tb)
                    todo_c.append(cb)
    if len(todo_t) >= 2 and threads != 1:
        var n_todo = len(todo_t)
        var leaves_addr = Int(leaves.unsafe_ptr())
        var tt_addr = Int(todo_t.unsafe_ptr())
        var tc_addr = Int(todo_c.unsafe_ptr())
        var nworkers = min(threads if threads > 0 else core_count(), n_todo)

        def ndv_worker(idx: Int) {imm}:
            var ta = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=tt_addr)[idx]
            var ca = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=tc_addr)[idx]
            ref tbl = UnsafePointer[_Leaf, MutAnyOrigin](unsafe_from_address=leaves_addr)[ta].table
            _ = column_ndv(tbl, ca, 1)

        par_n(ndv_worker, n_todo, nworkers)
        _ = todo_t^
        _ = todo_c^
    for k in range(ne):
        var ta = js.edge_a[k]
        var tb = js.edge_b[k]
        var ca = -1 if leaves[ta].streamed else leaves[ta].cols[_position(leaves[ta].gcols, q.edge_a[k])]
        var cb = -1 if leaves[tb].streamed else leaves[tb].cols[_position(leaves[tb].gcols, q.edge_b[k])]
        var raw_a = -1 if leaves[ta].streamed else column_ndv(leaves[ta].table, ca, threads)
        var raw_b = -1 if leaves[tb].streamed else column_ndv(leaves[tb].table, cb, threads)
        js.uniq_a.append(raw_a >= 0 and raw_a == leaves[ta].table.rows() and not leaves[ta].table.null_count(ca) > 0)
        js.uniq_b.append(raw_b >= 0 and raw_b == leaves[tb].table.rows() and not leaves[tb].table.null_count(cb) > 0)
        js.ndv_a.append(-1 if leaves[ta].streamed else _ndv_after_filter(leaves[ta], raw_a))
        js.ndv_b.append(-1 if leaves[tb].streamed else _ndv_after_filter(leaves[tb], raw_b))
    for k in range(len(q.edge_a)):
        res.notes.append("statistics: " + _label(q, js.edge_a[k]) + "." + q.src_name(q.edge_a[k]) + " has " + (commas(js.ndv_a[k]) if js.ndv_a[k] >= 0 else String("an unknown number of")) + " distinct values in " + commas(js.rows[js.edge_a[k]]) +
                         " rows, " + _label(q, js.edge_b[k]) + "." + q.src_name(q.edge_b[k]) + " " + (commas(js.ndv_b[k]) if js.ndv_b[k] >= 0 else String("an unknown number")) + " in " + commas(js.rows[js.edge_b[k]]))
    res.actuals.append("distinct counts of the join columns: " + _ms(Float64(perf_counter_ns() - t_ndv) / 1e6) + " ms")
    var jp = planner.join_order(js, opts)
    if opts.fuse and not _any_hol(q) and len(opts.join_order) == 0 and not opts.written_order and opts.build_side == BUILD_AUTO:
        var sp = _star_plan(q, js, jp)
        if sp:
            jp = sp.take()^
    for nt in jp.notes:
        res.notes.append(nt)
    if q.explain != EXPLAIN_NONE and q.explain != EXPLAIN_ANALYZE:
        res.explain = _explain_text(lp, res.notes)
        var tb = Table.empty()
        var c = tb.add_column("plan", TEXT)
        for line in res.explain.split("\n"):
            if line.byte_length() > 0:
                tb.append_text(c, String(line))
        res.table = tb^
        res.ms = Float64(perf_counter_ns() - t0) / 1e6
        return res^
    # a tail of joins on dimensions with unique keys runs as one star (one pass over the probe rows probing every dimension), when it is at least two joins
    var star_s0 = -1
    if opts.fuse and not _any_hol(q):
        for s0 in range(len(jp.steps) - 1):
            if _star_valid(q, js, jp, s0):
                star_s0 = s0
                break
    # a leaf that was only counted is read filtered now, unless it is the last join's probe side (its filter then runs in that join's pipeline)
    var last_leaf = jp.steps[len(jp.steps) - 1].leaf
    var lazy = List[Bool](length=n, fill=False)                  # F-202: read when its step comes, from the rows joined by then (`_read_filtered_reduced`)
    for j in range(len(jp.steps) - 1):
        if j < (star_s0 if star_s0 >= 0 else len(jp.steps) - 1) and jp.steps[j].leaf != jp.start and (not leaves[jp.steps[j].leaf].streamed or catalog.sources[q.sources[jp.steps[j].leaf]].kind == SRC_FRAME):
            lazy[jp.steps[j].leaf] = True
    var star_lazy = List[Bool](length=n, fill=False)             # F-202: the tables of a star's dimension groups of several tables: the group reads them (`_build_cluster`)
    if star_s0 >= 0:
        var before0 = 1 << jp.start
        for j in range(star_s0):
            before0 |= 1 << jp.steps[j].leaf
        var tail0 = List[Int]()
        for j in range(star_s0, len(jp.steps)):
            tail0.append(jp.steps[j].leaf)
        for cl in _tail_components(q, js, tail0, before0):
            if len(cl) >= 2:
                for lf in cl:
                    star_lazy[lf] = True
    for t in range(n):
        if leaves[t].deferred and not lazy[t] and not star_lazy[t] and not (t == last_leaf and not jp.steps[len(jp.steps) - 1].build_new) and not (t == jp.start and star_s0 == 0):
            _read_filtered[P](catalog, q, t, leaves, planner, opts, trust, res)
    # the steps
    var done = List[Bool](length=len(q.resid), fill=False)
    var joined = 1 << jp.start
    var cur_table = leaves[jp.start].table
    var cur_g = leaves[jp.start].gcols.copy()
    var cur_pos = leaves[jp.start].cols.copy()
    var si = -1
    while si + 1 < len(jp.steps) - 1:
        si += 1
        if si == star_s0:
            # the probe table: the rows joined so far, or (the star starts at the start table) that table itself
            var sp_table = cur_table
            var sp_gt = cur_g.copy()
            var sp_conj = List[Int]()
            var sp_conj_text = List[String]()
            var sp_src = SqlSource("", Table.empty().share())
            var sp_streamed = False
            if si == 0:
                sp_table = leaves[jp.start].table
                sp_gt = leaves[jp.start].gtable.copy()
                if leaves[jp.start].deferred:
                    sp_conj = q.leaf_conj[jp.start].copy()
                    sp_conj_text = q.leaf_conj_text[jp.start].copy()
                if leaves[jp.start].streamed:
                    sp_src = catalog.sources[q.sources[jp.start]].copy()
                    sp_streamed = True
            var star_out = SqlResult()
            if _run_star[P](catalog, q, leaves, js, jp, si, joined, sp_table, sp_gt, sp_conj, sp_src, sp_streamed, done, planner, opts, trust, lie, res, star_out):
                for nt in star_out.notes:
                    res.notes.append(nt)
                for a in star_out.actuals:
                    res.actuals.append(a)
                res.table = star_out.take_table()
                res.explain = _explain_text(lp, res.notes)
                res.ms = Float64(perf_counter_ns() - t0) / 1e6
                return res^
            star_s0 = -1
            if si == 0 and leaves[jp.start].deferred:
                _read_filtered[P](catalog, q, jp.start, leaves, planner, opts, trust, res)
                cur_table = leaves[jp.start].table
                cur_g = leaves[jp.start].gcols.copy()
                cur_pos = leaves[jp.start].cols.copy()
        ref step = jp.steps[si]
        var lf = step.leaf
        _read_leaf_lazily[P](catalog, q, lf, leaves, cur_table, cur_g, cur_pos, joined, planner, opts, trust, res)
        var t_step = perf_counter_ns()                            # F-255: after the leaf's read, which has its own line ("read ... filtered", "runtime join filter")
        var after = joined | (1 << lf)
        var keep = needed_after(q, after, done)
        var lkey = List[Int]()
        var rkey = List[Int]()
        for k in range(len(q.edge_a)):
            var ga = q.edge_a[k]
            var gb = q.edge_b[k]
            var ta = table_of_column(q, ga)
            var tb = table_of_column(q, gb)
            if ta == lf and (joined >> tb) & 1 != 0:
                lkey.append(cur_pos[_position(cur_g, gb)])
                rkey.append(leaves[lf].cols[_position(leaves[lf].gcols, ga)])
            elif tb == lf and (joined >> ta) & 1 != 0:
                lkey.append(cur_pos[_position(cur_g, ga)])
                rkey.append(leaves[lf].cols[_position(leaves[lf].gcols, gb)])
        var stepped = _join_step(q, cur_table, cur_g, cur_pos, leaves[lf], keep, lkey^, rkey^, step.build_new, step.est_rows, _label(q, lf), "join step " + String(si + 1),
                                 threads, budget_bytes, res, t_step)
        cur_g = stepped[1].copy()
        cur_table = stepped[0]
        cur_pos = List[Int]()
        for i in range(len(cur_g)):
            cur_pos.append(i)
        joined = after
        # the conditions across tables whose tables are all joined now
        var conj = List[Int]()
        var ctext = List[String]()
        for k in range(len(q.resid)):
            if not done[k] and (q.resid_mask[k] & ~joined) == 0:
                conj.append(q.resid[k])
                ctext.append(q.resid_text[k])
                done[k] = True
        if len(conj) > 0:
            var t_f = perf_counter_ns()
            var fq = filter_query(q, conj, cur_g, cur_table)
            var tmp = Catalog()
            tmp.add_table("rows", cur_table)
            var fr = _run_sql_once(tmp, fq, planner, opts, trust, String())
            var before = cur_table.rows()
            cur_table = fr.take_table().share()
            res.notes.append("conditions across tables checked after join step " + String(si + 1) + ": " + " AND ".join(ctext) + ": " + commas(before) + " rows to " + commas(cur_table.rows()))
            res.actuals.append("filter across tables (" + " AND ".join(ctext) + "): " + commas(before) + " -> " + commas(cur_table.rows()) + " rows, " + _ms(Float64(perf_counter_ns() - t_f) / 1e6) + " ms")
    # the last join, with the rest of the query
    ref last = jp.steps[len(jp.steps) - 1]
    var lf = last.leaf
    var key_l = List[Int]()
    var key_r = List[Int]()
    for k in range(len(q.edge_a)):
        var ga = q.edge_a[k]
        var gb = q.edge_b[k]
        var ta = table_of_column(q, ga)
        var tb = table_of_column(q, gb)
        if ta == lf and (joined >> tb) & 1 != 0:
            key_l.append(gb)
            key_r.append(ga)
        elif tb == lf and (joined >> ta) & 1 != 0:
            key_l.append(ga)
            key_r.append(gb)
    if leaves[lf].deferred and last.build_new:
        _read_leaf_lazily[P](catalog, q, lf, leaves, cur_table, cur_g, cur_pos, joined, planner, opts, trust, res)
    var rest = List[Int]()
    for k in range(len(q.resid)):
        if not done[k]:
            rest.append(q.resid[k])
    var rconj = List[Int]()
    var rtext = List[String]()
    if leaves[lf].deferred:
        rconj = q.leaf_conj[lf].copy()
        rtext = q.leaf_conj_text[lf].copy()
    var fq = final_query(q, cur_g, leaves[lf].gtable, cur_table, leaves[lf].table, key_l, key_r, rest, rconj, rtext)
    var cat3 = Catalog()
    cat3.add_table("rows joined so far", cur_table)
    if leaves[lf].deferred:
        var rsrc = catalog.sources[q.sources[lf]].copy()                       # the real source: the last join reads (or streams) it itself
        rsrc.name = _label(q, lf)
        cat3.sources.append(rsrc^)
    else:
        cat3.add_table(_label(q, lf), leaves[lf].table)
    var o2 = opts.copy()
    o2.build_side = BUILD_RIGHT if last.build_new else BUILD_LEFT
    o2.join_est_rows = last.est_rows
    var lp2 = build_plan(fq, "rows joined so far")
    var inner = _run_join_query(cat3, fq, lp2, planner, o2, trust, lie, perf_counter_ns())
    res.notes.append("last join: the rows joined so far (" + commas(cur_table.rows()) + ") with " + _label(q, lf) + " (" + commas(leaves[lf].table.rows()) + " rows), estimated " + commas(last.est_rows) + " rows out")
    for nt in inner.notes:
        res.notes.append(nt)
    for a in inner.actuals:
        res.actuals.append(a)
    res.table = inner.take_table()
    res.explain = _explain_text(lp, res.notes)
    res.ms = Float64(perf_counter_ns() - t0) / 1e6
    return res^


def _sums_integers(q: BoundQuery) -> Bool:
    """Whether the query has a SUM or AVG of INT or DECIMAL values: the aggregates that can hold 128 bits (F-192)."""
    for a in q.aggs:
        if (a.func == F_SUM or a.func == F_AVG) and not a.hol and a.arg >= 0:
            var k = q.rexprs[a.arg].kind
            if k == INT.value or k == DECIMAL.value:
                return True
    return False


def _run_sql_once[P: Planner](mut catalog: Catalog, q0: BoundQuery, planner: P, opts: PlannerOptions, trust: Bool, lie: String,
                              fj: Optional[ArcPointer[FusedJoin]] = None) raises -> SqlResult:
    var t0 = perf_counter_ns()
    var lp = build_plan(q0, catalog.sources[q0.source].name)         # the plan; the executor lowers its query from the nodes
    if q0.joined and len(q0.sources) > 2:
        return _run_multiway(catalog, q0, lp, planner, opts, trust, lie, t0)
    var q = executable(lp, q0)
    if q.joined:
        return _run_join_query(catalog, q, lp, planner, opts, trust, lie, t0)
    prepare_ranges(catalog, q)
    ref src = catalog.sources[q.source]
    var scan = src.scan.copy()
    if scan:
        for e in q.rexprs:
            if e.op == B_COL and e.kind == TEXT.value:
                scan.value().ensure_words(Int(e.value))
    var extra = src.overlay.words.copy()
    var dicts = DictAccess(src.table, scan, extra)
    if trust or src.kind != SRC_SCAN:                        # (a footer's range that was found wrong is not used the second time)
        dicts.set_ranges(src.range_cols, src.range_lo, src.range_hi, src.range_has, src.rows() + (len(src.overlay.delta) if src.kind != SRC_SCAN else 0), src.kind != SRC_SCAN)
    var st = make_stats(src, q, dicts, trust)
    var plan = planner.plan(q, st, opts)
    plan_sinks(lp, q, st, opts, plan)
    var res = SqlResult()
    res.notes = plan.notes.copy()
    if lie.byte_length() > 0:
        res.notes.append("statistics: the footer of `" + src.name + "` cannot be believed (" + lie + "); ran again without them: hashed groups, every column nullable")
    var inp = _inputs(src, q, trust)
    var partner = List[Bool]()
    if fj:                                                           # the fused join: the program's table columns are the probe table's, then placeholders
        for v in fj.value()[].vprobe:
            partner.append(not v)
        _fuse_inputs(inp, fj.value()[])
        if fj.value()[].stream:
            inp.masked = len(fj.value()[].stream.value()[].src.overlay.mask) > 0
    var sp = SqlProgram(Program(0))
    var stage = RowStage(SqlProgram(Program(0)), List[_Item]())
    var start_wide = False
    if q.rows:
        stage = prepare_rows(src, q, plan, dicts, inp, res.notes, True, partner)
    else:
        start_wide = (not Bool(fj)) and _needs_wide_sums(src, q, plan)
        if start_wide:
            try:
                sp = _lower(src, q, plan, dicts, inp, PHASE_PLAIN if (plan.group == G_HASHED and plan.holistic) else PHASE_ALL, True)
                res.notes.append("sums: predicted total past int64; running directly with 128-bit totals")
            except:
                start_wide = False
        if not start_wide:
            sp = _lower(src, q, plan, dicts, inp, PHASE_PLAIN if (plan.group == G_HASHED and plan.holistic) else PHASE_ALL)
        _kernel_notes(src, q, plan, dicts, inp, sp, res.notes)
    var gpu = _pick_device(src, q, plan, sp, opts, plan.group == G_HASHED and plan.holistic, fj)        # F-191
    if q.explain != EXPLAIN_NONE:
        gpu.ran = gpu.use
        res.notes.append(gpu.note())
        res.explain = _explain_text(lp, res.notes)
        var t = Table.empty()
        var c = t.add_column("plan", TEXT)
        for line in res.explain.split("\n"):
            if line.byte_length() > 0:
                t.append_text(c, String(line))
        res.table = t^
        res.ms = Float64(perf_counter_ns() - t0) / 1e6
        return res^
    var notes = res.notes.copy()
    if q.rows:
        res.table = execute_rows(src, q, plan, opts, dicts, notes, inp, stage^, trust, fj, True)
    else:
        try:
            res.table = _execute(src, q, plan, opts, dicts, notes, inp, sp^, gpu, trust, fj)
        except e:
            if start_wide or String(e) != OVERFLOW_MESSAGE or not _sums_integers(q):
                raise e^
            # F-192: a total passed int64 (or an expression did: then this raises the same message again). DuckDB sums into 128 bits: run again with
            # every integer SUM / AVG split into the sums of its upper and lower halves, which cannot overflow, and join the halves in 128 bits.
            notes = res.notes.copy()
            notes.append("sums: a total passed int64 (about 9.2e18); ran again with 128-bit totals (each value's upper and lower 32 bits summed apart)")
            var sp_wide: SqlProgram
            try:
                sp_wide = _lower(src, q, plan, dicts, inp, PHASE_PLAIN if (plan.group == G_HASHED and plan.holistic) else PHASE_ALL, True)
            except lowering:                                                  # (the split sums need more registers than the query has: the error is the total's)
                raise Error(OVERFLOW_MESSAGE)
            gpu.ran = False
            gpu.declined = String()
            res.table = _execute(src, q, plan, opts, dicts, notes, inp, sp_wide^, gpu, trust, fj)
    notes.append(gpu.note())
    res.device = GPU if gpu.ran else CPU
    res.fallback_reason = gpu.reason()
    res.notes = notes^
    res.explain = _explain_text(lp, res.notes)
    res.ms = Float64(perf_counter_ns() - t0) / 1e6
    return res^


def _unresolved_bins(q: BoundQuery) -> List[Int]:
    """The quantile_bin nodes whose edges are not known yet (`b` is -1 and there are no edge literals)."""
    var out = List[Int]()
    for i in range(len(q.rexprs)):
        if q.rexprs[i].op == B_QBIN and q.rexprs[i].b == -1 and len(q.rexprs[i].items) == 0:
            out.append(i)
    return out^


def _reaches(q: BoundQuery, root: Int, target: Int) -> Bool:
    """Whether row-level expression `target` is `root` or inside it."""
    if root < 0:
        return False
    if root == target:
        return True
    ref x = q.rexprs[root]
    if _reaches(q, x.a, target) or _reaches(q, x.b, target):
        return True
    for it in x.items:
        if _reaches(q, it, target):
            return True
    return False


def _resolve_bins[P: Planner](mut catalog: Catalog, q: BoundQuery, planner: P, opts: PlannerOptions) raises -> BoundQuery:
    """quantile_bin(x, n) needs the n - 1 edges of equal-count bins of x: edge k is the value at sorted place ceil(k * N / n) among the N non-NULL values
    of x that the query's WHERE lets through. They are found by a query of their own (n - 1 exact order statistics of x, one pass over the source, the
    holistic machinery) before the real one is planned, and written into the node as literals of x's own type."""
    if q.joined or q.rows:
        raise Error("quantile_bin() is supported in an aggregate query over one table (GROUP BY quantile_bin(x, n)), not in a join or a row query yet")
    var todo = _unresolved_bins(q)
    for i in todo:                                       # only as (part of) a GROUP BY key: not in WHERE, an aggregate's argument, or another quantile_bin
        var forbidden = List[Int]()
        forbidden.append(q.where)
        for a in q.aggs:
            forbidden.append(a.arg)
        for j in todo:
            forbidden.append(q.rexprs[j].a)
        var keyed = False
        for k in q.keys:
            keyed = keyed or _reaches(q, k.expr, i)
        var bad = not keyed
        for r in forbidden:
            bad = bad or _reaches(q, r, i)
        if bad:
            raise Error("quantile_bin() is supported only in GROUP BY (a key of an aggregate query over one table), not in WHERE, inside an aggregate or another quantile_bin")
    var out = copy_query(q)
    for i in todo:
        var node = q.rexprs[i].copy()
        var n = Int(node.value)
        var x = q.rexprs[node.a].copy()
        var aux = copy_query(q)
        for j in todo:
            aux.rexprs[j].b = -2                                      # (the query's bins are being resolved: the aux query neither resolves nor checks them again)
        aux.keys = List[KeySpec]()
        aux.aggs = List[AggSpec]()
        aux.pexprs = List[BExpr]()
        aux.outputs = List[Int]()
        aux.out_names = List[String]()
        aux.out_text = List[String]()
        aux.order = List[SortKey]()
        aux.order_text = List[String]()
        aux.having = -1
        aux.limit = -1
        aux.offset = 0
        aux.explain = EXPLAIN_NONE
        for k in range(1, n):
            var name = "edge" + String(k)
            aux.aggs.append(AggSpec(F_QEDGE, node.a, Float64(k), x.kind, x.scale, name, "qedge:" + String(k), True, n))
            aux.pexprs.append(BExpr(B_AGG, x.kind, x.scale, -1, -1, Int64(k - 1), name, node.line, node.col))
            aux.outputs.append(k - 1)
            aux.out_names.append(name)
            aux.out_text.append(name)
        var r = run_sql(catalog, aux, planner, opts)
        for k in range(n - 1):                                        # (no value at all: every x is NULL or filtered out, so no row reaches the bin)
            var edge = Int64(0) if r.table.is_null(k, 0) else r.table.get(k, 0)
            out.rexprs.append(BExpr(B_LIT, x.kind, x.scale, -1, -1, edge, "", node.line, node.col))
            out.rexprs[i].items.append(len(out.rexprs) - 1)
    return out^


def run_sql[P: Planner](mut catalog: Catalog, q: BoundQuery, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """Runs the query (after finding the edges of any quantile_bin in it)."""
    if len(_unresolved_bins(q)) > 0:
        var resolved = _resolve_bins(catalog, q, planner, opts)
        return _run_sql_resolved(catalog, resolved, planner, opts)
    return _run_sql_resolved(catalog, q, planner, opts)


def _run_sql_resolved[P: Planner](mut catalog: Catalog, q: BoundQuery, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """Runs the query. A Parquet footer's min / max and null counts are a hint that lets the planner use dense groups and skip NULL
    checks; they are verified as the row groups are read (a null count that is wrong, a row outside a stated range), and when one
    is wrong the query runs again without the statistics, which the notes say."""
    opts.job.stage(STAGE_PLAN)
    var d = _two_phase_agg(q)                                          # F-206: COUNT(DISTINCT e) GROUP BY g runs as GROUP BY (g, e), then a count per g
    if d >= 0 and opts.group == GROUP_AUTO:                            # (a forced dense or hashed layout is the holistic path's: the options say how the aggregate runs)
        try:
            var o2 = opts.copy()
            o2.dense_limit = min(o2.dense_limit, TWO_PHASE_DENSE_MAX)
            return _run_sql_phases(catalog, _two_phase_query(q, d), planner, o2)
        except e:
            if String(e) != TWO_PHASE_DECLINED:
                raise e^
    return _run_sql_phases(catalog, q, planner, opts)             # (declined: the pairs are too many for a group table, the holistic path's pair set takes them)


def _run_sql_phases[P: Planner](mut catalog: Catalog, q: BoundQuery, planner: P, opts: PlannerOptions) raises -> SqlResult:
    if q.explain == EXPLAIN_ANALYZE:
        return _explain_analyze(catalog, q, planner, opts)
    var r: SqlResult
    try:
        r = _run_sql_once(catalog, q, planner, opts, True, String())
    except e:
        var msg = String(e)
        if not msg.startswith(LIE):
            raise e^
        r = _run_sql_once(catalog, q, planner, opts, False, String(msg[byte=LIE.byte_length():]))
    _device_note(r, opts)
    return r^


def _device_note(mut r: SqlResult, opts: PlannerOptions):
    """F-191: a statement the single-table path did not run (a join, a multi-way join) still says which device ran it."""
    for n in r.notes:
        if n.startswith("device: "):                      # (a join's aggregate stage reports its own: the device it ran on is the result's)
            if n.startswith("device: GPU"):
                r.device = GPU
            return
    if opts.device == CPU:
        r.notes.append("device: CPU (device CPU was asked for)")
        return
    var why = String("joins run on the CPU (the GPU runs single-table aggregates)")
    r.notes.append("device: CPU (" + ("GPU asked for; " if opts.device == GPU else "AUTO: ") + why + ")")
    r.fallback_reason = why^


def _explain_analyze[P: Planner](mut catalog: Catalog, q0: BoundQuery, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """EXPLAIN ANALYZE: the query runs, and the plan comes back with what each operator really did (rows, milliseconds) after the planner's decisions."""
    var q = copy_query(q0)
    q.explain = EXPLAIN_NONE
    var r: SqlResult
    try:
        r = _run_sql_once(catalog, q, planner, opts, True, String())
    except e:
        var msg = String(e)
        if not msg.startswith(LIE):
            raise e^
        r = _run_sql_once(catalog, q, planner, opts, False, String(msg[byte=LIE.byte_length():]))
    var text = r.explain.rstrip("\n") + "\nActual\n"
    for a in r.actuals:
        text += "  " + a + "\n"
    for nt in r.notes:
        if nt.startswith("time:") or nt.startswith("join time:") or nt.startswith("ran:"):
            text += "  " + nt + "\n"
    text += "  result: " + commas(r.table.rows()) + " rows in " + _ms(r.ms) + " ms\n"
    var out = SqlResult()
    out.notes = r.notes.copy()
    out.actuals = r.actuals.copy()
    out.explain = text
    out.ms = r.ms
    var t = Table.empty()
    var c = t.add_column("plan", TEXT)
    for line in text.split("\n"):
        if line.byte_length() > 0:
            t.append_text(c, String(line))
    out.table = t^
    return out^


def run_plain[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String, planner: P, options: PlannerOptions) raises -> SqlResult:
    """Runs one statement that reads only named sources (F-159's sqlquery.mojo takes the rest apart first): window functions, or bind and run."""
    if st.is_asof:                                       # F-249: ASOF JOIN via parallel binary search (asof_sql.mojo)
        return run_asof_sql(catalog, st^, text, planner, options)
    if calls_dot(st):                                    # F-225 / F-245: nearest-k over a VECTOR column (vecsql.mojo)
        return run_nearest(catalog, st^, text, planner, options)
    if calls_vector_agg(catalog, st):                    # F-245: element-wise VECTOR aggregates (avg, min, max, sum, unit_mean, group_vector)
        return run_vector_agg(catalog, st^, text, planner, options)
    var work_cat = catalog.copy()
    if lower_vector_scalars(work_cat, st, text):         # F-245: v[i], length(v), list_avg/min/max/sum on VECTOR columns
        if len(st.wins) > 0:
            return _run_windows(work_cat, st^, text, planner, options)
        var qv = bind_statement(work_cat, st^, text)
        return run_sql(work_cat, qv, planner, options)
    if len(st.wins) > 0:
        return _run_windows(catalog, st^, text, planner, options)
    var q = bind_statement(catalog, st^, text)
    return run_sql(catalog, q, planner, options)


def _run_windows[P: Planner](mut catalog: Catalog, var st: SqlStatement, text: String, planner: P, opts: PlannerOptions) raises -> SqlResult:
    """A query with window functions (F-168, winsql.mojo): the query without them runs as usual, the window columns are added to its rows, and the
    select list, DISTINCT, ORDER BY and LIMIT run over that result. Window functions run on the CPU, whatever the device asked for."""
    var t0 = perf_counter_ns()
    var explain = st.explain
    if explain == EXPLAIN_ANALYZE:
        raise sql_error(st.items[0].line, st.items[0].col, "EXPLAIN ANALYZE of a query with window functions is not supported yet (EXPLAIN is)")
    var wp = plan_windows(st^, catalog)
    var inner = SqlStatement(String())
    swap(inner, wp.inner)
    var iq = bind_statement(catalog, inner^, text)
    iq.explain = explain
    var r = run_sql(catalog, iq, planner, opts)
    if explain != EXPLAIN_NONE:                                          # the window step first, then the inner query's plan
        var lines = List[String]()
        lines.append("Window functions (after the query below, on the CPU)")
        for g in wp.groups:
            var sorts = String("  sort by ")
            for p in g.part:
                sorts += "partition column " + String(p) + ", "
            sorts += String(len(g.order)) + " order key" + ("" if len(g.order) == 1 else "s")
            lines.append(sorts)
        for dsc in wp.descriptions:
            lines.append("  " + dsc)
        lines.append("Query")
        var shown = Table.empty()
        var c = shown.add_column("plan", TEXT)
        for l in lines:
            shown.append_text(c, l)
        for k in range(r.table.rows()):
            shown.append_text(c, "  " + r.table.text_of(0, Int(r.table.get(0, k))))
        r.table = shown^
        r.explain = ""
        for k in range(r.table.rows()):
            r.explain += r.table.text_of(0, Int(r.table.get(0, k))) + "\n"
        return r^
    var rows = Table.empty()
    swap(rows, r.table)
    var notes = r.notes.copy()
    var t_w = perf_counter_ns()
    finish_windows(wp, rows, opts.threads, opts.job, notes)
    notes.append("window: " + _ms(Float64(perf_counter_ns() - t_w) / 1e6) + " ms")
    var outer = SqlStatement(String())
    swap(outer, wp.outer)
    var wide_cols = point_wide_columns(rows, outer)                  # F-192: totals past int64 pass through the outer query as ranks
    if len(wide_cols.out) > 0:
        notes.append("totals past int64 in " + String(len(wide_cols.out)) + " output column(s) go through the outer query as ranks")
    var cat2 = Catalog()
    cat2.add_table(WIN_TABLE, rows^.share())
    var oq = bind_statement(cat2, outer^, text)
    var out = run_sql(cat2, oq, planner, opts)
    fix_wide_columns(out.table, wide_cols)
    for nt in out.notes:
        notes.append(nt)
    out.notes = notes^
    out.fallback_reason = "window functions run on the CPU"
    out.ms = Float64(perf_counter_ns() - t0) / 1e6
    return out^
