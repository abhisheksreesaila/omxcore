"""Row queries (F-152): the materialize sink and the top-k sink of the executor.

A query with no aggregate returns rows: `SELECT a, b + 1 FROM t WHERE c > 3 ORDER BY a LIMIT 10`. The executor reads the source
in chunks (`exec.mojo`) and for each chunk runs one kernel program (`sqlprog.lower_rows`) that evaluates the WHERE and computes
the select list's expressions and the sort keys into registers. The kernel's block hook (`_rows_hook`, the pattern of
query.mojo's `_mat_hook`) then writes, for each block of 1,024 rows, the numbers of the rows that passed and the values of
the computed registers at the block's own place in output arrays, so no two workers write the same entry; a prefix sum over
the blocks' counts compacts them. A plain column of the select list is not carried through registers: it is gathered from the
chunk by the selected rows' numbers (so a wide `SELECT *` costs no registers). TEXT keeps the source's codes and the result's
dictionary is built from the words actually present (`_to_table`).

After the last chunk the rows are ordered (a stable radix sort per key, from the last key to the first, `_order_rows`, with the
decided text order and NULLS FIRST / LAST), cut by OFFSET and LIMIT, and made into a Table. With a LIMIT and no ORDER BY the
chunks stop being read once enough rows are in hand (`early_stop`). With ORDER BY and a small LIMIT the top-k sink keeps the
best rows in per-worker heaps inside the hook and never materializes the rest.
"""
from .addr import ptr_at
from std.time import perf_counter_ns
from std.memory import ArcPointer, bitcast, pack_bits
from std.bit import pop_count
from std.atomic import Atomic
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from .table import Table, SharedTable, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, TIMESTAMP, COL_DT_I32, COL_DT_I64, COL_DT_U8
from .frame import text_ranks, _radix_order
from .job import JobCtl, STAGE_AGGREGATE, STAGE_FINISH, STAGE_SORT, STAGE_WRITE      # F-175
from .sortspill import SpillSort, run_row_cap, sort_budget_bytes      # F-167
from .parquet import ParquetWriter, WRITE_BUDGET
from .query import Program, CPU, MAGIC, SRC_WORDS, CTL_REG, overflow_message, _compact_registers, DT_I64, DT_F64, OP_LOAD_CONST, OP_LOADI, OP_IADD, OP_ISUB, OP_IMUL, OP_AND, OP_OR, OP_NOT, OP_SELECT, OP_ISNULL, OP_IDIV, OP_IMOD, OP_IMIN, OP_IMAX, OP_ICMP, OP_F2I
from .gpu import DeviceTable, HAS_GPU, gpu_available
from .kernels.pipeline_gpu import run_filter_mask_gpu, int_word_program_ok, APPLE_GPU, HDR as GPU_HDR, MAX_CONSTS as GPU_MAX_CONSTS
from .kernels._fpenv import core_count
from .fan import ParTask, run_tasks
from .kernels.pipeline_cpu import IP, LP, FP, BP, VEC, E_OVERFLOW, pipeline_keyed
from .sql import sql_error
from .bind import SqlSource, BoundQuery, SortKey, B_COL, B_LIT, SRC_FRAME, SRC_SCAN, pow10_checked
from .joincore import JOIN_BUDGET_BYTES, build_budget_error, check_row_id_limit, extract_bitmask_ids, unpack_bitmask_to_flags, and_bitmask_bytes
from .planner import PhysicalPlan, PlannerOptions, commas
from .sqlprog import SqlProgram, DictAccess, lower_rows, bkey, collect_columns
from .sqleval import ValCol
from .kargs import KernelRun
from .jfront import FusedJoin, ProbeStream, chunk_join, front_spec, jf_front
from .holistic import float_key, float_unkey
from .exec import (_put_column_owned, _put_rows_owned, _read_ahead, _table_addresses, _alias_lists, _Chunks, _open_chunks, _load_chunk, chunk_rows_total, _check_footer, _Inputs, _inputs, _gather,
                   _order_rows, _to_table)


# ── the hook ─────────────────────────────────────────────────────────────────────────────────────────

comptime JOB_SLICE_ROWS = 1 << 20      # F-175: rows a background job's row query runs between two cancel checks


comptime ROW_SLAB_BYTES = 1 << 20      # 1 MiB per-worker slab for surviving rows (no n_rows-sized upfront allocation)


def _rows_worker(ctl: LP, who: Int) -> Int:
    var table = ptr_at[LP](Int(ctl[5]))
    var counter = ptr_at[LP](Int(ctl[4]))
    var mine = Int64(who)
    var lim = min(Int(counter[0]), Int(ctl[6]))
    for i in range(lim):
        if table[i] == mine:
            return i
    var i = Int(Atomic[Scalar[DType.int64]].fetch_add(counter, 1))
    if i >= Int(ctl[6]):
        return -1
    table[i] = mine
    return i


def _rows_hook(chunk: Int, row0: Int, sel: IP, nsel: Int, use_sel: Bool, dst: IP, regs: FP) -> Bool:
    """Writes a block's selected rows into the calling worker's compact slab, storing the block's pointer in blk_ptr[b]
    and count in cnt[b] (no upfront n_rows-sized allocation). Control block: [0] ncomp, [1] start, [2] blk_ptr (Int64[nblk]),
    [3] cnt (Int32[nblk]), [4] wcounter, [5] wtable, [6] maxw, [7] whead, [8] wcur, [9] wend, [10] n_nul,
    then per computed col 2 words: [value register, flag register or -1]."""
    for j in range(nsel):
        dst[j] = 0                                              # one group
    if nsel <= 0:
        return True
    var ctl = ptr_at[LP](Int(ptr_at[LP](Int(regs + CTL_REG * VEC))[0]))
    var me = _rows_worker(ctl, Int(sel))
    if me < 0:
        return False
    var ncomp = Int(ctl[0])
    var n_nul = Int(ctl[10])
    var ids_bytes = (4 * nsel + 7) & ~7
    var need = (ids_bytes + 8 * ncomp * nsel + n_nul * nsel + 7) & ~7
    var whead = ptr_at[LP](Int(ctl[7]))
    var wcur = ptr_at[LP](Int(ctl[8]))
    var wend = ptr_at[LP](Int(ctl[9]))
    var cur = Int(wcur[me])
    if cur + need > Int(wend[me]):
        var sz = max(ROW_SLAB_BYTES, need + 16)
        var slab = Int(unsafe_alloc[UInt8](sz))
        ptr_at[LP](slab)[0] = whead[me]
        whead[me] = Int64(slab)
        cur = slab + 8
        wend[me] = Int64(slab + sz)
    wcur[me] = Int64(cur + need)
    var ids = ptr_at[IP](cur)
    if use_sel:
        for j in range(nsel):
            ids[j] = Int32(row0) + sel[j]
    else:
        for j in range(nsel):
            ids[j] = Int32(row0 + j)
    var vp_cur = cur + ids_bytes
    var np_cur = vp_cur + 8 * ncomp * nsel
    for c in range(ncomp):
        var vreg = Int(ctl[11 + 2 * c])
        var nreg = Int(ctl[11 + 2 * c + 1])
        var src = ptr_at[LP](Int(regs + vreg * VEC))
        var vp = ptr_at[LP](vp_cur)
        for j in range(nsel):
            vp[j] = src[j]
        vp_cur += 8 * nsel
        if nreg >= 0:
            var nsrc = ptr_at[LP](Int(regs + nreg * VEC))
            var np = ptr_at[BP](np_cur)
            for j in range(nsel):
                np[j] = UInt8(nsrc[j])
            np_cur += nsel
    var b = (row0 - Int(ctl[1])) // VEC
    ptr_at[LP](Int(ctl[2]))[b] = Int64(cur)
    ptr_at[IP](Int(ctl[3]))[b] = Int32(nsel)
    return True


def _flags_hook(chunk: Int, row0: Int, sel: IP, nsel: Int, use_sel: Bool, dst: IP, regs: FP) -> Bool:
    """F-205: marks a block's selected rows in the caller's flag bytes (control word [2]: their address, one byte a row of the chunk)."""
    for j in range(nsel):
        dst[j] = 0                                              # one group
    var ctl = ptr_at[LP](Int(ptr_at[LP](Int(regs + CTL_REG * VEC))[0]))
    var flags = ptr_at[BP](Int(ctl[2]))
    if use_sel:
        for j in range(nsel):
            flags[row0 + Int(sel[j])] = 1
    else:
        for j in range(nsel):
            flags[row0 + j] = 1
    return True


def _bits_hook(chunk: Int, row0: Int, sel: IP, nsel: Int, use_sel: Bool, dst: IP, regs: FP) -> Bool:
    """F-273: `_flags_hook` into a zeroed bitmap. A block starts at a multiple of VEC rows, so no two threads share a word."""
    for j in range(nsel):
        dst[j] = 0
    var ctl = ptr_at[LP](Int(ptr_at[LP](Int(regs + CTL_REG * VEC))[0]))
    var bits = ptr_at[Pointer[UInt32, MutUntrackedOrigin]](Int(ctl[2]))
    if use_sel:
        for j in range(nsel):
            var r = row0 + Int(sel[j])
            bits[r >> 5] |= UInt32(1) << UInt32(r & 31)
    else:
        for j in range(nsel >> 5):
            bits[(row0 >> 5) + j] = 0xFFFFFFFF
        for r in range(row0 + (nsel & ~31), row0 + nsel):
            bits[r >> 5] |= UInt32(1) << UInt32(r & 31)
    return True



comptime FILTER_ON_GPU = "ran on the GPU, over the attached DeviceTable's columns"      # a `keep_flags` query's note


def _gpu_filter_op_ok(op: Int) -> Bool:
    return (op == OP_LOAD_CONST or op == OP_LOADI or op == OP_IADD or op == OP_ISUB or op == OP_IMUL or op == OP_AND or op == OP_OR or op == OP_NOT or
            op == OP_SELECT or op == OP_ISNULL or op == OP_IDIV or op == OP_IMOD or op == OP_IMIN or op == OP_IMAX or op == OP_ICMP or
            (op >= 20 and op <= 25) or op == OP_F2I or op == 11 or op == 37 or op == 47 or op == 48 or op == 49 or op == 56 or op == 19)


def _find_dt_rows(t: SharedTable, opts: PlannerOptions) -> Optional[DeviceTable]:
    if Bool(opts.device_table) and opts.device_table.value().is_live() and opts.device_table.value().mirrors(t):
        return opts.device_table.value()
    for i in range(len(opts.device_tables)):
        if opts.device_tables[i].is_live() and opts.device_tables[i].mirrors(t):
            return opts.device_tables[i]
    return None


comptime GPU_FILTER_MIN_ROWS = 262_144


def gpu_filter_table(t: SharedTable, opts: PlannerOptions) -> Optional[DeviceTable]:
    """The attached copy of `t` on the device that a GPU filter would read; None when there is none, or `t` is too small for one."""
    if t.rows() < GPU_FILTER_MIN_ROWS:
        return None
    var dt = _find_dt_rows(t, opts)
    return dt if dt and dt.value().has_device_buffers() else None


def try_gpu_filter_bitmask(chunk: SharedTable, sp: SqlProgram, opts: PlannerOptions, mask_addr: Int = 0) raises -> Optional[List[UInt32]]:
    """Wave 2C: Evaluates `sp.p.pred` on a GPU-resident table in 1 pass, returning a packed UInt32 bitmask
    (1 bit per row, exact input row order), or None to fall back to CPU."""
    comptime if HAS_GPU:
        var n = chunk.rows()
        if opts.device == CPU or n < GPU_FILTER_MIN_ROWS:
            return None
        ref p = sp.p
        if p.has_float or p.repro or p.pred_reg < 0 or len(p.pred) == 0:
            return None
        for d in p.dtypes:
            if Int(d) == DT_F64:
                return None
        for i in range(len(p.pred) // 5):
            if not _gpu_filter_op_ok(Int(p.pred[i * 5])):
                return None
        var dt_opt = gpu_filter_table(chunk, opts)
        if not dt_opt:
            return None
        if not gpu_available():
            return None
        var dt = dt_opt.value()
        var ctx = dt.context()
        var ins = p.pred.copy()
        var comp = _compact_registers(p.pred_reg, ins)
        var n_regs = comp[0]
        var code = List[Int32]()
        var header: List[Int] = [MAGIC, n_regs, 0, len(p.pred) // 5, 0, 0, comp[1], len(p.cols), 0, 0, 0, 0, 0, 0, 0, 0]
        for h in header:
            code.append(Int32(h))
        code.extend(ins^)
        comptime if APPLE_GPU:
            if not int_word_program_ok(code, (len(code) - GPU_HDR) // 5, len(p.pred) // 5):
                return None
        var consts = List[Float64](length=GPU_MAX_CONSTS, fill=0.0)
        for k in range(len(p.consts)):
            consts[k] = Float64(from_bits=UInt64(p.consts[k]))
        var dtypes = p.dtypes.copy()
        for i in range(len(p.cols)):
            var c = p.cols[i]
            var lo_dt = Int(dtypes[i]) & 255
            if c >= 0 and (lo_dt == DT_I64 or lo_dt == 8):
                dtypes[i] = (dtypes[i] & ~Int32(255)) | dt.col_dtype(c)
        if len(dtypes) == 0:
            dtypes.append(DT_I64)
        var n_words = (n + 31) // 32
        var n_blocks = max(ctx.default_device_info.sm_count, 1)
        try:
            var need_omask = False
            for c in p.cols:
                if c == -4_000_000:
                    need_omask = True
                    break
            var omask_bytes = (n + 7) // 8 if (need_omask and mask_addr != 0) else 8
            var d_omask = ctx.enqueue_create_buffer[DType.uint8](omask_bytes)
            var omask_dev = 0
            if need_omask and mask_addr != 0:
                ctx.enqueue_copy(dst_buf=d_omask, src_ptr=ptr_at[Pointer[UInt8, MutAnyOrigin]](mask_addr))
                omask_dev = Int(d_omask.unsafe_ptr())  # lifetime: ok (`d_omask` kept alive past ctx.synchronize)
            var cols = List[Int64]()
            for c in p.cols:
                if c >= 0:
                    cols.append(Int64(dt.data_address(c)))
                elif c == -1_000_000 or c == -5_000_000:
                    cols.append(0)
                elif c == -4_000_000:
                    cols.append(Int64(omask_dev))
                else:
                    cols.append(Int64(dt.validity_address(-1 - c)))
            if len(cols) == 0:
                cols.append(0)
            var d_code = ctx.enqueue_create_buffer[DType.int32](len(code))
            var d_consts = ctx.enqueue_create_buffer[DType.float64](GPU_MAX_CONSTS)
            var d_cols = ctx.enqueue_create_buffer[DType.int64](len(cols))
            var d_dt = ctx.enqueue_create_buffer[DType.int32](len(dtypes))
            var d_sb = ctx.enqueue_create_buffer[DType.uint8](max(len(sp.set_bytes), 8))
            var d_sm = ctx.enqueue_create_buffer[DType.int64](max(len(sp.set_meta), 4))
            var d_mask = ctx.enqueue_create_buffer[DType.uint32](n_words)
            var d_ovf = ctx.enqueue_create_buffer[DType.int64](1)
            ctx.enqueue_copy(dst_buf=d_code, src_ptr=code.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_consts, src_ptr=consts.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_cols, src_ptr=cols.unsafe_ptr())
            ctx.enqueue_copy(dst_buf=d_dt, src_ptr=dtypes.unsafe_ptr())
            if len(sp.set_bytes) > 0:
                ctx.enqueue_copy(dst_buf=d_sb, src_ptr=sp.set_bytes.unsafe_ptr())
            else:
                ctx.enqueue_memset(d_sb, 0)
            if len(sp.set_meta) > 0:
                ctx.enqueue_copy(dst_buf=d_sm, src_ptr=sp.set_meta.unsafe_ptr())
            else:
                ctx.enqueue_memset(d_sm, 0)
            ctx.enqueue_memset(d_ovf, 0)
            var rc = run_filter_mask_gpu(
                ctx, Int(d_code.unsafe_ptr()), Int(d_consts.unsafe_ptr()), Int(d_sb.unsafe_ptr()), Int(d_sm.unsafe_ptr()),
                Int(d_cols.unsafe_ptr()), Int(d_dt.unsafe_ptr()), n,
                Int(d_mask.unsafe_ptr()), n_regs, len(code), n_blocks, Int(d_ovf.unsafe_ptr()))
            if rc != 0:
                return None
            var mask = List[UInt32](unsafe_uninit_length=n_words)
            var ovf = List[Int64](length=1, fill=0)
            ctx.enqueue_copy(dst_ptr=mask.unsafe_ptr(), src_buf=d_mask)
            ctx.enqueue_copy(dst_ptr=ovf.unsafe_ptr(), src_buf=d_ovf)
            ctx.synchronize()
            _ = d_omask^, d_code^, d_consts^, d_cols^, d_dt^, d_sb^, d_sm^, d_mask^, d_ovf^
            _ = code^, consts^, cols^, dtypes^
            if ovf[0] != 0:
                return None                      # the CPU runs it again and has the last word: its rows, or its error (F-273)
            return mask^
        except:
            return None
    return None


def run_flags(src: SqlSource, inp: _Inputs, sp: SqlProgram, opts: PlannerOptions) raises -> Bool:
    """F-205: the row query's filter over a plain table (or a Frame's shared rows, unchanged rows only), one flag byte a row at `opts.keep_at`
    (1: the row passes, a row the Frame's mask hides stays 0), or one bit with `opts.keep_bits`. No row is collected, no column is copied.
    True when the GPU ran it."""
    if src.kind == SRC_SCAN or len(src.overlay.delta) > 0 or opts.keep_at == 0:
        raise Error("internal: flags are written for a table, or a Frame with no changed rows")
    var ch = _open_chunks(src, inp.used)
    var chunk = _load_chunk(src, ch, 0)
    var n = chunk.rows()
    if n == 0:
        return False
    opts.job.check()
    var gm = try_gpu_filter_bitmask(chunk, sp, opts, ch.mask_addr)
    if gm:
        var mask = gm.take()
        if ch.mask_addr != 0:
            and_bitmask_bytes(Int(mask.unsafe_ptr()), ch.mask_addr, n, opts.threads)
        if opts.keep_bits:
            _ = external_call["memcpy", Int](opts.keep_at, Int(mask.unsafe_ptr()), 4 * len(mask))
        else:
            unpack_bitmask_to_flags(Int(mask.unsafe_ptr()), opts.keep_at, n, opts.threads)
        _ = mask^
        return True
    ref p = sp.p
    var run = KernelRun(p, sp.set_bytes, sp.set_meta, chunk, ch.mask_addr)
    var ctl = run.region(4)
    var cw = run.i64(ctl)
    cw[0] = 0
    cw[1] = 0
    cw[2] = Int64(opts.keep_at)
    cw[3] = 0
    run.control(ctl)
    opts.job.check()
    var rc = run.keyed(_bits_hook, 1, 0, n, opts.threads) if opts.keep_bits else run.keyed(_flags_hook, 1, 0, n, opts.threads)
    if rc == E_OVERFLOW:
        raise Error(overflow_message(p.conv_text()))
    if rc != 0:
        raise Error("the CPU kernel failed with code " + String(rc))
    return False


struct RowChunk(Movable):
    """The rows one kernel run selected, compacted: their numbers in the chunk and the computed expressions' values."""
    var ids: List[Int32]
    var vals: List[List[Int64]]
    var nuls: List[List[UInt8]]      # empty list for an expression that cannot be NULL
    var n: Int

    def __init__(out self):
        self.ids = List[Int32]()
        self.vals = List[List[Int64]]()
        self.nuls = List[List[UInt8]]()
        self.n = 0


comptime COPY_PART_ROWS = 1 << 16       # F-255: the rows one task of a copy takes (a part of the output, written by nobody else)
comptime COPY_PART_BLOCKS = COPY_PART_ROWS // VEC


struct _CompactTask(ParTask):
    """F-255: blocks [i * COPY_PART_BLOCKS, ...) of a row run copied from per-worker slabs into the output (`at`: each block's first output row)."""
    var at: Int             # Int32 per block + 1: the output row of each block's first entry
    var cnt: Int            # Int32 per block: its entries
    var blk_ptr: Int        # Int64 per block: pointer into worker slab
    var ids_out: Int
    var vals_out: Int       # Int64 per column: the address of its output list
    var nuls_out: Int       # Int64 per column: 0 when it has no NULL flags
    var ncomp: Int
    var nblk: Int

    def __init__(out self, at: Int, cnt: Int, blk_ptr: Int, ids_out: Int, vals_out: Int, nuls_out: Int, ncomp: Int, nblk: Int):
        self.at = at; self.cnt = cnt; self.blk_ptr = blk_ptr; self.ids_out = ids_out
        self.vals_out = vals_out; self.nuls_out = nuls_out; self.ncomp = ncomp; self.nblk = nblk

    def run(self, i: Int):
        var atp = ptr_at[IP](self.at)
        var cp = ptr_at[IP](self.cnt)
        var bp = ptr_at[LP](self.blk_ptr)
        var ido = ptr_at[IP](self.ids_out)
        var vo = ptr_at[LP](self.vals_out)
        var no = ptr_at[LP](self.nuls_out)
        for b in range(i * COPY_PART_BLOCKS, min(self.nblk, (i + 1) * COPY_PART_BLOCKS)):
            var m = Int(cp[b])
            if m == 0:
                continue
            var cur = Int(bp[b])
            var at = Int(atp[b])
            _ = external_call["memcpy", Int](Int(ido + at), cur, 4 * m)
            if self.ncomp > 0:
                var ids_bytes = (4 * m + 7) & ~7
                var vp_cur = cur + ids_bytes
                var np_cur = vp_cur + 8 * self.ncomp * m
                for c in range(self.ncomp):
                    _ = external_call["memcpy", Int](Int(vo[c]) + 8 * at, vp_cur, 8 * m)
                    vp_cur += 8 * m
                    if no[c] != 0:
                        _ = external_call["memcpy", Int](Int(no[c]) + at, np_cur, m)
                        np_cur += m


def _free_row_slabs(run: KernelRun, whead_r: Int, maxw: Int):
    var whead = run.i64(whead_r)
    for w in range(maxw):
        var p = Int(whead[w])
        while p != 0:
            var nxt = Int(ptr_at[LP](p)[0])
            ptr_at[BP](p).unsafe_free()
            p = nxt


def _compact_rows(run: KernelRun, blk_r: Int, cnt_r: Int, has_nul: List[Bool], nblk: Int, threads: Int, mut out: RowChunk):
    """Compact per-block slab records into flat output lists in row order, in parallel."""
    var ncomp = len(has_nul)
    var cp = run.i32(cnt_r)
    var at = List[Int32](unsafe_uninit_length=nblk + 1)
    var n_sel = 0
    for b in range(nblk):
        at[b] = Int32(n_sel)
        n_sel += Int(cp[b])
    at[nblk] = Int32(n_sel)
    out.ids = List[Int32](unsafe_uninit_length=n_sel)
    var vo = List[Int64](length=max(ncomp, 1), fill=0)
    var no = List[Int64](length=max(ncomp, 1), fill=0)
    for c in range(ncomp):
        out.vals[c] = List[Int64](unsafe_uninit_length=n_sel)
        vo[c] = Int64(Int(out.vals[c].unsafe_ptr()))
        if has_nul[c]:
            out.nuls[c] = List[UInt8](unsafe_uninit_length=n_sel)
            no[c] = Int64(Int(out.nuls[c].unsafe_ptr()))
    if n_sel > 0:
        var task = _CompactTask(Int(at.unsafe_ptr()), Int(cp), Int(run.i64(blk_r)), Int(out.ids.unsafe_ptr()), Int(vo.unsafe_ptr()),
                                Int(no.unsafe_ptr()), ncomp, nblk)
        run_tasks(task, (nblk + COPY_PART_BLOCKS - 1) // COPY_PART_BLOCKS, threads if n_sel >= COPY_PART_ROWS else 1)
    _ = at^
    _ = vo^
    _ = no^
    out.n = n_sel


def _read_heaps(run: KernelRun, counter_r: Int, sizes_r: Int, vals_r: Int, nuls_r: Int, ids_r: Int, maxw: Int, K: Int, ns: Int, mut out: RowChunk):
    """The workers' heaps as plain lists (the run is a parameter, alive for the whole function)."""
    var counter = run.i64(counter_r)
    var sizes = run.i64(sizes_r)
    var vals = run.i64(vals_r)
    var nuls = run.u8(nuls_r)
    var ids = run.i32(ids_r)
    for w in range(min(Int(counter[0]), maxw)):
        for e in range(Int(sizes[w])):
            var at = w * (K + 1) + e
            out.ids.append(ids[at])
            for s in range(ns):
                out.vals[s].append(vals[at * ns + s])
                out.nuls[s].append(nuls[at * ns + s])
    out.n = len(out.ids)


def _run_rows(t: SharedTable, sp: SqlProgram, mask_addr: Int, start: Int, stop: Int, threads: Int, fj: Optional[ArcPointer[FusedJoin]]) raises -> RowChunk:
    """The kernel over rows [start, stop) of one chunk; the selected rows and the computed values, in row order."""
    check_row_id_limit(stop, "row query")
    ref p = sp.p
    var total = stop - start
    var out = RowChunk()
    var ncomp = len(sp.row_vregs)
    for _ in range(ncomp):
        out.vals.append(List[Int64]())
        out.nuls.append(List[UInt8]())
    if total <= 0:
        return out^
    var nblk = (total + VEC - 1) // VEC
    var maxw = max(threads if threads > 0 else core_count(), core_count()) + 8
    var run = KernelRun(p, sp.set_bytes, sp.set_meta, t, mask_addr)
    var blk_r = run.region(nblk)
    var cnt_r = run.bytes_region(4 * nblk)
    var wcounter_r = run.region(1)
    var wtable_r = run.region(maxw)
    var whead_r = run.region(maxw)
    var wcur_r = run.region(maxw)
    var wend_r = run.region(maxw)
    var has_nul = List[Bool]()
    var n_nul = 0
    for c in range(ncomp):
        var hn = sp.row_nregs[c] >= 0
        has_nul.append(hn)
        if hn:
            n_nul += 1
    var ctl = run.region(11 + 2 * ncomp)
    var cw = run.i64(ctl)
    cw[0] = Int64(ncomp)
    cw[1] = Int64(start)
    cw[2] = Int64(Int(run.i64(blk_r)))
    cw[3] = Int64(Int(run.i32(cnt_r)))
    cw[4] = Int64(Int(run.i64(wcounter_r)))
    cw[5] = Int64(Int(run.i64(wtable_r)))
    cw[6] = Int64(maxw)
    cw[7] = Int64(Int(run.i64(whead_r)))
    cw[8] = Int64(Int(run.i64(wcur_r)))
    cw[9] = Int64(Int(run.i64(wend_r)))
    cw[10] = Int64(n_nul)
    for c in range(ncomp):
        cw[11 + 2 * c] = Int64(sp.row_vregs[c])
        cw[11 + 2 * c + 1] = Int64(sp.row_nregs[c])
    run.control(ctl)
    var rc: Int
    if fj:
        var fs = front_spec(run, fj.value()[], p)

        def front(k: Int, i0: Int, n: Int, sel: IP, ws: BP) {imm} -> Int:
            return jf_front(fs, i0, n, sel, ws)

        rc = run.fused(_rows_hook, front, fs.ws_bytes, True, 1, start, stop, threads)
    else:
        rc = run.keyed(_rows_hook, 1, start, stop, threads)
    if rc == E_OVERFLOW:
        _free_row_slabs(run, whead_r, maxw)
        raise Error(overflow_message(p.conv_text()))
    if rc != 0:
        _free_row_slabs(run, whead_r, maxw)
        raise Error("the CPU kernel failed with code " + String(rc))
    _compact_rows(run, blk_r, cnt_r, has_nul, nblk, threads, out)
    _free_row_slabs(run, whead_r, maxw)
    return out^


# ── collecting the rows ──────────────────────────────────────────────────────────────────────────────

struct _CopyTask(ParTask):
    """F-255: part i (COPY_PART_ROWS rows) of a column copied out: `ids` 0 copies values [i0, i1) of `src` in order (a computed column; `canon`: a FLOAT,
    every NaN made the one NaN), else gathers `src` at the rows `ids` (a plain column; `valid`: its validity bitmap, a cleared bit a NULL flag of 1)."""
    var src: Int
    var src_dt: Int32       # W6.1: physical dtype of `src` when gathering (COL_DT_U8 / COL_DT_I32 / COL_DT_I64)
    var nul: Int            # the NULL flags of a computed column, 0 when none
    var ids: Int
    var valid: Int
    var dst: Int
    var dnul: Int           # 0 when the column keeps no NULL flags
    var m: Int
    var canon: Bool

    def __init__(out self, src: Int, nul: Int, ids: Int, valid: Int, dst: Int, dnul: Int, m: Int, canon: Bool, src_dt: Int32 = COL_DT_I64):
        self.src = src; self.src_dt = src_dt; self.nul = nul; self.ids = ids; self.valid = valid; self.dst = dst; self.dnul = dnul; self.m = m; self.canon = canon

    def run(self, i: Int):
        var i0 = i * COPY_PART_ROWS
        var i1 = min(self.m, i0 + COPY_PART_ROWS)
        var d = ptr_at[LP](self.dst)
        if self.ids == 0:
            var p = ptr_at[LP](self.src)
            if self.canon:                                        # every NaN is the one NaN (DuckDB's: equal to itself, past every number)
                for j in range(i0, i1):
                    var x = Float64(from_bits=UInt64(p[j]))
                    d[j] = p[j] if x == x else Int64(0x7FF8000000000000)
            else:
                for j in range(i0, i1):
                    d[j] = p[j]
            if self.nul != 0 and self.dnul != 0:
                var ns = ptr_at[BP](self.nul)
                var dn = ptr_at[BP](self.dnul)
                for j in range(i0, i1):
                    dn[j] = ns[j]
            return
        var ids = ptr_at[IP](self.ids)
        var lo = self.src_dt & 255
        if lo == COL_DT_U8:
            var pb = ptr_at[BP](self.src)
            for j in range(i0, i1):
                d[j] = Int64(pb[Int(ids[j])])
        elif lo == COL_DT_I32:
            var pi = ptr_at[IP](self.src)
            for j in range(i0, i1):
                d[j] = Int64(pi[Int(ids[j])])
        else:
            var p = ptr_at[LP](self.src)
            for j in range(i0, i1):
                d[j] = p[Int(ids[j])]
        if self.valid != 0:
            var bits = ptr_at[BP](self.valid)
            var dn = ptr_at[BP](self.dnul)
            for j in range(i0, i1):
                var r = Int(ids[j])
                dn[j] = UInt8(1) - ((bits[r >> 3] >> UInt8(r & 7)) & 1)


def _copy_parts(task: _CopyTask, m: Int, threads: Int):
    run_tasks(task, (m + COPY_PART_ROWS - 1) // COPY_PART_ROWS, threads if m >= COPY_PART_ROWS else 1)


def _append_run(mut dst: ValCol, p: LP, nul: BP, has_nul: Bool, m: Int, threads: Int = 1):
    """Appends m values (and NULL flags, when `nul` is not null) to a column being built (F-255: on every thread)."""
    var at = len(dst.v)
    dst.v.resize(unsafe_uninit_length=at + m)                    # every slot is written by the copy
    var dnul = 0
    if has_nul:
        if len(dst.nul) == 0:
            dst.nul = List[UInt8](length=at, fill=0)
        dst.nul.resize(unsafe_uninit_length=at + m)              # every flag is written by the copy
        dnul = Int(dst.nul.unsafe_ptr() + at)
    elif len(dst.nul) > 0:
        dst.nul.resize(at + m, 0)
    if m > 0:
        _copy_parts(_CopyTask(Int(p), Int(nul) if has_nul else 0, 0, 0, Int(dst.v.unsafe_ptr() + at), dnul, m, dst.kind == FLOAT.value), m, threads)


def _append_gathered(mut dst: ValCol, chunk: SharedTable, pos: Int, ids: IP, m: Int, threads: Int = 1):
    """Appends the values of chunk column `pos` at the rows `ids` (the plain columns of the select list; F-255: on every thread)."""
    var at = len(dst.v)
    dst.v.resize(unsafe_uninit_length=at + m)                    # every slot is written by the copy
    var cv = chunk.col_view(pos)
    var valid = cv.validity
    var dnul = 0
    if valid != 0:
        if len(dst.nul) == 0:
            dst.nul = List[UInt8](length=at, fill=0)
        dst.nul.resize(unsafe_uninit_length=at + m)              # every flag is written by the copy
        dnul = Int(dst.nul.unsafe_ptr() + at)
    elif len(dst.nul) > 0:
        dst.nul.resize(at + m, 0)
    if m > 0:
        _copy_parts(_CopyTask(cv.addr, 0, Int(ids), valid, Int(dst.v.unsafe_ptr() + at), dnul, m, False, cv.dtype), m, threads)


struct _Item(Copyable, Movable):
    """One column of the collected rows: a select item or a sort key. `computed >= 0`: the program computes it (its index among
    the computed expressions); otherwise it is a plain column gathered from the chunk."""
    var expr: Int
    var key: String
    var col: Int                     # the source column of a plain item
    var computed: Int

    def __init__(out self, expr: Int, key: String, col: Int, computed: Int):
        self.expr = expr
        self.key = key
        self.col = col
        self.computed = computed


def _merge_by_row(ords: List[Int64]) -> List[Int]:
    """The positions that put rows in the order of their frame row numbers, or an empty list when they already are. The rows were
    collected as two ascending runs (the shared rows, the changed rows), so this is a merge, not a sort; anything else is sorted."""
    var n = len(ords)
    var d = -1
    var descents = 0
    for i in range(1, n):
        if ords[i] < ords[i - 1]:
            descents += 1
            if d < 0:
                d = i
    if descents == 0:
        return List[Int]()
    var out = List[Int](length=n, fill=0)
    if descents > 1:
        var ident = List[Int](length=n, fill=0)
        for i in range(n):
            ident[i] = i
        return _radix_order(ords, ident, False)
    var a = 0
    var b = d
    var k = 0
    while a < d and b < n:
        if ords[b] < ords[a]:
            out[k] = b
            b += 1
        else:
            out[k] = a
            a += 1
        k += 1
    while a < d:
        out[k] = a
        a += 1
        k += 1
    while b < n:
        out[k] = b
        b += 1
        k += 1
    return out^


def _item_of(items: List[_Item], q: BoundQuery, e: Int) -> Int:
    var k = bkey(q.rexprs, e)
    for i in range(len(items)):
        if items[i].key == k:
            return i
    return -1


def build_items(q: BoundQuery, keys_computed: Bool = False, partner: List[Bool] = List[Bool]()) -> Tuple[List[_Item], List[Int]]:
    """The columns the rows are collected into (the select list's, then the sort keys' that are not in it) and, of those, the
    expressions the program computes (everything that is not a plain column). `keys_computed` (top-k): the sort keys go through
    registers even when they are plain columns, because the heaps compare them in the hook."""
    var items = List[_Item]()
    var computed = List[Int]()
    var exprs = List[Int]()
    if keys_computed:
        for o in q.rorder:
            exprs.append(o.expr)
    for e in q.routs:
        exprs.append(e)
    for o in q.rorder:
        exprs.append(o.expr)
    for e in exprs:
        if _item_of(items, q, e) >= 0:
            continue
        ref x = q.rexprs[e]
        var force = False
        if keys_computed:
            for o in q.rorder:
                if bkey(q.rexprs, o.expr) == bkey(q.rexprs, e):
                    force = True
        if x.op == B_COL and Int(x.value) < len(partner) and partner[Int(x.value)]:      # a joined column the fused front stage gathers, or a merged TEXT column: through a register
            force = True
        if x.op == B_COL and not force:
            items.append(_Item(e, bkey(q.rexprs, e), Int(x.value), -1))
        else:
            computed.append(e)
            items.append(_Item(e, bkey(q.rexprs, e), -1, len(computed) - 1))
    return (items^, computed^)


# ── top-k: per-worker heaps in the hook ──────────────────────────────────────────────────────────────


@always_inline
def _before(ctl: LP, nk: Int, av: LP, an: BP, aid: Int, bv: LP, bn: BP, bid: Int) -> Bool:
    """Row a sorts before row b: by each key (NULLS FIRST / LAST, descending, TEXT through its ranks), ties by row number."""
    for k in range(nk):
        var w = ctl + (10 + 4 * k)
        var slot = Int(w[0])
        var x_null = an[slot] != 0
        var y_null = bn[slot] != 0
        if x_null or y_null:
            if x_null and y_null:
                continue
            return x_null == (w[2] != 0)
        var x = av[slot]
        var y = bv[slot]
        if w[3] == -1:                                           # a FLOAT: its bits in the order of the numbers, every NaN last
            x = float_key(x)
            y = float_key(y)
        elif w[3] != 0:
            var rk = ptr_at[LP](Int(w[3]))
            x = rk[Int(x)]
            y = rk[Int(y)]
        if x != y:
            return (x > y) if w[1] != 0 else (x < y)
    return aid < bid


@always_inline
def _copy_entry(ns: Int, dv: LP, dn: BP, sv: LP, sn: BP):
    for s in range(ns):
        dv[s] = sv[s]
        dn[s] = sn[s]


@always_inline
def _swap_entries(ns: Int, vals: LP, nuls: BP, ids: IP, a: Int, b: Int):
    for t in range(ns):
        var x = vals[a * ns + t]
        vals[a * ns + t] = vals[b * ns + t]
        vals[b * ns + t] = x
        var y = nuls[a * ns + t]
        nuls[a * ns + t] = nuls[b * ns + t]
        nuls[b * ns + t] = y
    var tid = ids[a]
    ids[a] = ids[b]
    ids[b] = tid


def _topk_worker(ctl: LP, who: Int) -> Int:
    """The calling worker's number: the address of its selection array (the one scratch the kernel hands to a front stage and to this hook alike) is its
    identity, entered in the control block's table the first time."""
    var table = ptr_at[LP](Int(ctl[4]))
    var counter = ptr_at[LP](Int(ctl[3]))
    var mine = Int64(who)
    for i in range(min(Int(counter[0]), Int(ctl[5]))):
        if table[i] == mine:
            return i
    var i = Int(Atomic[Scalar[DType.int64]].fetch_add(counter, 1))
    if i >= Int(ctl[5]):
        return -1
    table[i] = mine
    return i


def _topk_hook(chunk: Int, row0: Int, sel: IP, nsel: Int, use_sel: Bool, dst: IP, regs: FP) -> Bool:
    """Offers each selected row to the calling worker's heap of the best K rows so far. Control block (Int64 words): [0] value slots,
    [1] sort keys, [2] K, [3] worker counter, [4] worker table, [5] its size, [6] values (Int64), [7] NULL flags (UInt8), [8] row numbers
    (Int32), [9] heap sizes (Int64) -- the arrays hold K + 1 entries per worker, the last one a scratch for the row on offer -- then
    per key [slot, descending, nulls first, rank table address or 0] from word 10, then per slot [value register, flag register or -1], then [the
    address of `_packed_lanes`, of VEC row numbers per worker]."""
    for j in range(nsel):
        dst[j] = 0
    var ctl = ptr_at[LP](Int(ptr_at[LP](Int(regs + CTL_REG * VEC))[0]))
    var me = _topk_worker(ctl, Int(sel))
    if me < 0:
        return False
    var ns = Int(ctl[0])
    var nk = Int(ctl[1])
    var K = Int(ctl[2])
    if K == 0:
        return True
    var slots = ctl + (10 + 4 * nk)
    var vals = ptr_at[LP](Int(ctl[6])) + me * (K + 1) * ns
    var nuls = ptr_at[BP](Int(ctl[7])) + me * (K + 1) * ns
    var ids = ptr_at[IP](Int(ctl[8])) + me * (K + 1)
    var size_p = ptr_at[LP](Int(ctl[9])) + me
    var sv = vals + K * ns
    var sn = nuls + K * ns
    # the first key decides almost every row once the heap is full: read it straight from its register and drop a row that is
    # strictly worse than the heap's worst before anything is copied
    var k0 = ctl + 10
    var k0_slot = Int(k0[0])
    var k0_v = ptr_at[LP](Int(regs + Int(slots[2 * k0_slot]) * VEC))
    var k0_has_null = slots[2 * k0_slot + 1] >= 0
    var k0_n = ptr_at[LP](Int(regs + Int(slots[2 * k0_slot + 1]) * VEC)) if k0_has_null else k0_v
    var k0_rank = ptr_at[LP](Int(k0[3])) if k0[3] > 0 else k0_v
    var listed = k0[3] <= 0 and not k0_has_null and Int(size_p[0]) == K and nuls[k0_slot] == 0
    var some = slots + 2 * ns
    var cand = ptr_at[IP](Int(some[1])) + me * VEC
    var ncand = nsel
    if listed:                                                   # F-304: the rows that can enter at all, eight at a time
        var thr = vals[k0_slot]
        var desc = k0[1] != 0
        var packed = ptr_at[LP](Int(some[0]))
        if k0[3] == -1:
            ncand = _keep_as[DType.int64, True](Int(k0_v), 0, 0, nsel, thr, desc, False, False, True, packed, cand)
        else:
            ncand = _keep_as[DType.int64, False](Int(k0_v), 0, 0, nsel, thr, desc, False, False, True, packed, cand)
    for at in range(ncand):
        var j = Int(cand[at]) if listed else at
        var row = row0 + (Int(sel[j]) if use_sel else j)
        if Int(size_p[0]) == K and not (k0_has_null and k0_n[j] != 0) and nuls[k0_slot] == 0:
            var x = k0_v[j]
            var y = vals[k0_slot]
            if k0[3] == -1:
                x = float_key(x)
                y = float_key(y)
            elif k0[3] != 0:
                x = k0_rank[Int(x)]
                y = k0_rank[Int(y)]
            if x != y and ((x < y) if k0[1] != 0 else (x > y)):
                continue
        for s in range(ns):
            var w = slots + 2 * s
            sv[s] = ptr_at[LP](Int(regs + Int(w[0]) * VEC))[j]
            sn[s] = UInt8(ptr_at[LP](Int(regs + Int(w[1]) * VEC))[j]) if w[1] >= 0 else UInt8(0)
        var size = Int(size_p[0])
        if size < K:
            _copy_entry(ns, vals + size * ns, nuls + size * ns, sv, sn)
            ids[size] = Int32(row)
            var i = size
            size += 1
            size_p[0] = Int64(size)
            while i > 0:                                         # sift up: the worst of the kept rows stays on top
                var parent = (i - 1) // 2
                if _before(ctl, nk, vals + parent * ns, nuls + parent * ns, Int(ids[parent]), vals + i * ns, nuls + i * ns, Int(ids[i])):
                    _swap_entries(ns, vals, nuls, ids, parent, i)
                    i = parent
                else:
                    break
        elif _before(ctl, nk, sv, sn, row, vals, nuls, Int(ids[0])):
            _copy_entry(ns, vals, nuls, sv, sn)
            ids[0] = Int32(row)
            var i = 0
            while True:
                var l = 2 * i + 1
                var r = l + 1
                var worst = i
                if l < size and _before(ctl, nk, vals + worst * ns, nuls + worst * ns, Int(ids[worst]), vals + l * ns, nuls + l * ns, Int(ids[l])):
                    worst = l
                if r < size and _before(ctl, nk, vals + worst * ns, nuls + worst * ns, Int(ids[worst]), vals + r * ns, nuls + r * ns, Int(ids[r])):
                    worst = r
                if worst == i:
                    break
                _swap_entries(ns, vals, nuls, ids, worst, i)
                i = worst
    return True


@always_inline
def _may_enter(v: SIMD[DType.int64, 8], thr: Int64, is_float: Bool, desc: Bool, strict: Bool) -> SIMD[DType.bool, 8]:
    """Which of eight keys can still enter a full heap whose worst kept first key is `thr` (both not NULL). `strict`: an equal key cannot (it is a later row and
    there is no second key). A float compares as numbers: a NaN is the largest value, and only a NaN is not below a NaN."""
    if is_float:
        var f = bitcast[DType.float64, 8](v)
        var t = Float64(from_bits=UInt64(thr))
        if t != t:
            return (f.ne(f) if not strict else SIMD[DType.bool, 8](fill=False)) if desc else (f.eq(f) if strict else SIMD[DType.bool, 8](fill=True))
        if desc:                                                     # (not below it: a NaN passes)
            return ~(f.le(t) if strict else f.lt(t))
        return f.lt(t) if strict else f.le(t)
    if desc:
        return v.gt(thr) if strict else v.ge(thr)
    return v.lt(thr) if strict else v.le(thr)


def _keep_keys[T: DType, is_float: Bool, desc: Bool, strict: Bool](x: Pointer[Scalar[T], MutUntrackedOrigin], valid_a: Int, i0: Int, n: Int, thr: Int64,
                                                                   nulls: Bool, values: Bool, packed: LP, sel: IP) -> Int:
    """Lists the rows i0 .. i0 + n whose key may enter the heap: a value by `_may_enter` when `values`, a NULL (`valid_a`, the validity bitmap's address, or 0) when `nulls`. `packed`: `_packed_lanes`."""
    var kept = 0
    comptime LANE_BIT = SIMD[DType.uint8, 8](1, 2, 4, 8, 16, 32, 64, 128)
    var j = 0
    while j < n:
        var m = min(8, n - j)
        var ok: SIMD[DType.bool, 8]
        if not values:
            ok = SIMD[DType.bool, 8](fill=False)
        elif m == 8:
            ok = _may_enter(x.unsafe_load[width=8](i0 + j).cast[DType.int64](), thr, is_float, desc, strict)
        else:
            var v = SIMD[DType.int64, 8](0)
            for l in range(m):
                v[l] = Int64(x[i0 + j + l])
            ok = _may_enter(v, thr, is_float, desc, strict)
        if valid_a != 0:
            var bits = ptr_at[BP](valid_a)
            var there: SIMD[DType.bool, 8]
            if (i0 + j) & 7 == 0:
                there = (SIMD[DType.uint8, 8](bits[(i0 + j) >> 3]) & LANE_BIT).ne(0)
            else:
                there = SIMD[DType.bool, 8](fill=False)
                for l in range(m):
                    var r = i0 + j + l
                    there[l] = (bits[r >> 3] >> UInt8(r & 7)) & 1 != 0
            ok = (ok & there) | (~there & SIMD[DType.bool, 8](fill=nulls))
        if m == 8:                                                   # the kept lanes' numbers from a table, no branch: ties make every eight rows a guess
            var mask = Int(pack_bits[DType.uint8](ok))
            var lanes = bitcast[DType.uint8, 8](SIMD[DType.int64, 1](packed[mask]))
            sel.unsafe_store(kept, lanes.cast[DType.int32]() + Int32(j))
            kept += Int(pop_count(UInt8(mask)))
        else:
            for l in range(m):
                sel[kept] = Int32(j + l)
                kept += 1 if ok[l] else 0
        j += 8
    return kept


def _keep_as[T: DType, is_float: Bool](a: Int, valid_a: Int, i0: Int, n: Int, thr: Int64, desc: Bool, strict: Bool, nulls: Bool, values: Bool, packed: LP,
                                       sel: IP) -> Int:
    var x = ptr_at[Pointer[Scalar[T], MutUntrackedOrigin]](a)
    if desc:
        if strict:
            return _keep_keys[T, is_float, True, True](x, valid_a, i0, n, thr, nulls, values, packed, sel)
        return _keep_keys[T, is_float, True, False](x, valid_a, i0, n, thr, nulls, values, packed, sel)
    if strict:
        return _keep_keys[T, is_float, False, True](x, valid_a, i0, n, thr, nulls, values, packed, sel)
    return _keep_keys[T, is_float, False, False](x, valid_a, i0, n, thr, nulls, values, packed, sel)


def _all_rows(sel: IP, n: Int) -> Int:
    for j in range(n):
        sel[j] = Int32(j)
    return n


def _keep(a: Int, qdt: Int32, valid_a: Int, i0: Int, n: Int, thr: Int64, is_float: Bool, desc: Bool, strict: Bool, nulls: Bool, values: Bool, packed: LP, sel: IP) -> Int:
    """`_keep_keys` for the column's type. When most of the block stays (a WHERE on the sort key itself: `WHERE x < 9 ORDER BY x DESC`) the whole block does: the
    program is faster over whole columns than over a long list of rows."""
    var kept: Int
    if qdt == COL_DT_U8:
        kept = _keep_as[DType.uint8, False](a, valid_a, i0, n, thr, desc, strict, nulls, values, packed, sel)
    elif qdt == COL_DT_I32:
        kept = _keep_as[DType.int32, False](a, valid_a, i0, n, thr, desc, strict, nulls, values, packed, sel)
    elif is_float:
        kept = _keep_as[DType.int64, True](a, valid_a, i0, n, thr, desc, strict, nulls, values, packed, sel)
    else:
        kept = _keep_as[DType.int64, False](a, valid_a, i0, n, thr, desc, strict, nulls, values, packed, sel)
    return _all_rows(sel, n) if 2 * kept > n else kept


def _packed_lanes(table: LP):
    """For each of the 256 masks of eight lanes, the numbers of its set lanes first, a byte each in one word."""
    for m in range(256):
        var w = UInt64(0)
        var at = 0
        for l in range(8):
            if (m >> l) & 1 != 0:
                w |= UInt64(l) << UInt64(8 * at)
                at += 1
        table[m] = Int64(w)


comptime SEED_ROWS = 1024              # rows looked at from each end of a table


def _topk_seed(t: SharedTable, c: Int, K: Int, is_float: Bool, desc: Bool) raises -> Tuple[Bool, Int64]:
    """F-304: the K-th best first key among the first and the last rows of a table that no WHERE thins out: at least K rows are as good, so a worse one is not in the
    answer. The latest rows of a table in time order are then found without every row entering a heap. (False, 0) when it would not pay."""
    var n = t.rows()
    if n < 64 * SEED_ROWS or K < 1 or K > SEED_ROWS // 2:
        return (False, Int64(0))
    var cv = t.col_view(c)
    var keys = List[Int64](capacity=2 * SEED_ROWS)
    for i in range(2 * SEED_ROWS):
        var row = i if i < SEED_ROWS else n - 2 * SEED_ROWS + i
        if cv.validity != 0 and cv.is_null(row):
            continue
        var v = ptr_at[LP](cv.addr)[row] if is_float else Int64(cv.get(row))
        keys.append(float_key(v) if is_float else v)
    if len(keys) < K:
        return (False, Int64(0))
    sort(keys)
    var k = keys[len(keys) - K] if desc else keys[K - 1]
    return (True, float_unkey(k) if is_float else k)


def _topn_front(seed: LP, packed: LP, ctl_a: Int, tbl_a: Int, nwords: Int, qcol: Int, qdt: Int32, valid_a: Int, k: Int, i0: Int, n: Int, sel: IP, ws: BP) -> Int:
    """F-207 / W6.3b / F-304: the top-N dynamic filter, a fused front stage over a UInt8, Int32, Int64 or Float64 sort key column, with or without NULLs.
    Once the calling worker's heap is full, a row whose first sort key is strictly worse than the heap's worst cannot enter it: this pass reads that one column and
    lists the rows that can, so the program's predicate and other keys are read for those rows alone. Ties stay (the later keys decide), unless there is one key and
    the heap's worst is an earlier row than this block's. The block's column table is the chunk's own."""
    var cols = ptr_at[LP](tbl_a) + (k * (2 + nwords) + 2)
    var lc = ptr_at[LP](Int(ws))
    for q in range(nwords):
        lc[q] = cols[q]
    var ctl = ptr_at[LP](ctl_a)
    var me = _topk_worker(ctl, Int(sel))
    var K = Int(ctl[2])
    var ns = Int(ctl[0])
    var seeded = me >= 0 and seed[0] != 0
    var desc = ctl[11] != 0
    var is_float = ctl[13] == -1
    var a = Int(cols[qcol])
    if seeded and Int(ptr_at[LP](Int(ctl[9]))[me]) == K:             # a full heap whose worst is at least as good says more
        var at = me * (K + 1) * ns + Int(ctl[10])
        if ptr_at[BP](Int(ctl[7]))[at] != 0:
            seeded = ctl[12] == 0                                    # (NULLs first and the heap full of them: no value enters any more)
        else:
            var w = ptr_at[LP](Int(ctl[6]))[at]
            var s = seed[1]
            if is_float:
                w = float_key(w)
                s = float_key(s)
            seeded = s > w if desc else s < w
    if seeded:
        return _keep(a, qdt, valid_a, i0, n, seed[1], is_float, desc, False, ctl[12] != 0, True, packed, sel)
    if me < 0 or K == 0 or Int(ptr_at[LP](Int(ctl[9]))[me]) < K:
        return _all_rows(sel, n)
    var top = me * (K + 1) * ns + Int(ctl[10])                       # the worst kept row's first key
    var thr = ptr_at[LP](Int(ctl[6]))[top]
    var worst_null = ptr_at[BP](Int(ctl[7]))[top] != 0
    var strict = ctl[1] == 1 and i0 > Int(ptr_at[IP](Int(ctl[8]))[me * (K + 1)])
    var nulls_first = ctl[12] != 0
    # a NULL enters over a value only where NULLs come first, over a NULL by a later key; a value enters over a NULL only where NULLs come last
    var nulls = (not strict) if worst_null else nulls_first
    if worst_null and not nulls_first:                               # every value beats the NULL
        return _all_rows(sel, n)
    return _keep(a, qdt, valid_a, i0, n, thr, is_float, desc, strict, nulls, not worst_null, packed, sel)


def _front_column(q: BoundQuery, sp: SqlProgram, inp: _Inputs, chunk: SharedTable) -> Int:
    """The program column of the first sort key's data when the top-N front applies to this chunk, else -1: the key is a plain INT, DATE, DECIMAL, TIMESTAMP or
    FLOAT column (its register holds the stored value, a float's bits)."""
    if len(q.rorder) == 0:
        return -1
    ref x = q.rexprs[q.rorder[0].expr]
    if x.op != B_COL or (x.kind != INT.value and x.kind != DATE.value and x.kind != DECIMAL.value and x.kind != TIMESTAMP.value and x.kind != FLOAT.value):
        return -1
    var pos = inp.pos[Int(x.value)]
    if pos < 0:
        return -1
    if x.kind == FLOAT.value and chunk.col_view(pos).elem_bytes() != 8:
        return -1
    for c in range(len(sp.p.cols)):
        var dt = Int(sp.p.dtypes[c]) & 255
        if sp.p.cols[c] == pos and dt == (Int(DT_F64) if x.kind == FLOAT.value else Int(DT_I64)):
            return c
    return -1


def _run_topk(t: SharedTable, sp: SqlProgram, mask_addr: Int, K: Int, key_slot: List[Int], key_desc: List[Bool], key_nf: List[Bool],
              key_rank: List[Int], threads: Int, fj: Optional[ArcPointer[FusedJoin]], fq: Int = -1, all_rows: Bool = False) raises -> RowChunk:
    """The kernel over the whole chunk with each worker keeping its best K rows; the union of the heaps (at most workers x K rows,
    unordered), as the row numbers and the values of every slot."""
    check_row_id_limit(t.rows(), "top-k query")
    ref p = sp.p
    var ns = len(sp.row_vregs)
    var nk = len(key_slot)
    var maxw = (threads if threads > 0 else core_count()) + 4
    var run = KernelRun(p, sp.set_bytes, sp.set_meta, t, mask_addr)
    var vals_r = run.region(maxw * (K + 1) * ns + 1)
    var nuls_r = run.bytes_region(maxw * (K + 1) * ns + 1)
    var ids_r = run.bytes_region(4 * (maxw * (K + 1) + 1))
    var sizes_r = run.region(maxw)
    var table_r = run.region(maxw)
    var counter_r = run.region(1)
    var ctl = run.region(10 + 4 * nk + 2 * ns + 2)
    var packed_r = run.region(256)
    var cand_r = run.bytes_region(4 * maxw * VEC, zero=False)
    var cw = run.i64(ctl)
    cw[0] = Int64(ns)
    cw[1] = Int64(nk)
    cw[2] = Int64(K)
    cw[3] = Int64(Int(run.i64(counter_r)))
    cw[4] = Int64(Int(run.i64(table_r)))
    cw[5] = Int64(maxw)
    cw[6] = Int64(Int(run.i64(vals_r)))
    cw[7] = Int64(Int(run.u8(nuls_r)))
    cw[8] = Int64(Int(run.i32(ids_r)))
    cw[9] = Int64(Int(run.i64(sizes_r)))
    for k in range(nk):
        cw[10 + 4 * k] = Int64(key_slot[k])
        cw[11 + 4 * k] = Int64(1 if key_desc[k] else 0)
        cw[12 + 4 * k] = Int64(1 if key_nf[k] else 0)
        cw[13 + 4 * k] = Int64(key_rank[k])
    for s in range(ns):
        cw[10 + 4 * nk + 2 * s] = Int64(sp.row_vregs[s])
        cw[11 + 4 * nk + 2 * s] = Int64(sp.row_nregs[s])
    var packed = run.i64(packed_r)
    _packed_lanes(packed)
    cw[10 + 4 * nk + 2 * ns] = Int64(Int(packed))
    cw[11 + 4 * nk + 2 * ns] = Int64(Int(run.i32(cand_r)))
    run.control(ctl)
    var rc: Int
    if fj:
        var fs = front_spec(run, fj.value()[], p)

        def front(k: Int, i0: Int, n: Int, sel: IP, ws: BP) {imm} -> Int:
            return jf_front(fs, i0, n, sel, ws)

        rc = run.fused(_topk_hook, front, fs.ws_bytes, True, 1, 0, t.rows(), threads)
    elif fq >= 0:
        var ctl_a = Int(cw)
        var tbl_a = run.table_address()
        var nwords = len(p.cols)
        var qdt = run.dtypes[fq] & 255
        var seed_r = run.region(2)                                    # [0] whether a seed was found, [1] it
        var seed_w = run.i64(seed_r)
        if all_rows and mask_addr == 0:
            var sd = _topk_seed(t, p.cols[fq], K, key_rank[0] == -1, key_desc[0])
            seed_w[0] = Int64(1 if sd[0] else 0)
            seed_w[1] = sd[1]
        var valid_a = t.col_view(p.cols[fq]).validity if t.null_count(p.cols[fq]) != 0 else 0

        def topn(k: Int, i0: Int, n: Int, sel: IP, ws: BP) {imm} -> Int:
            return _topn_front(seed_w, packed, ctl_a, tbl_a, nwords, fq, qdt, valid_a, k, i0, n, sel, ws)

        rc = run.fused(_topk_hook, topn, nwords * 8 + 64, True, 1, 0, t.rows(), threads)
    else:
        rc = run.keyed(_topk_hook, 1, 0, t.rows(), threads)
    if rc == E_OVERFLOW:
        raise Error(overflow_message(p.conv_text()))
    if rc != 0:
        raise Error("the CPU kernel failed with code " + String(rc))
    var out = RowChunk()
    for s in range(ns):
        out.vals.append(List[Int64]())
        out.nuls.append(List[UInt8]())
    _read_heaps(run, counter_r, sizes_r, vals_r, nuls_r, ids_r, maxw, K, ns, out)
    return out^


def _spill_run(mut spill: Optional[SpillSort], mut cols: List[ValCol], mut ords: List[Int64], rows_in: Int, q: BoundQuery, items: List[_Item],
               opts: PlannerOptions, dicts: DictAccess) raises:
    """F-167: the rows collected so far become a sorted run on disk (the file is made with the first); the columns are emptied."""
    if len(cols[0].v) == 0:
        return
    if not spill:
        var key_col = List[Int]()
        for o in q.rorder:
            key_col.append(_item_of(items, q, o.expr))
        spill = SpillSort(opts.spill_dir, q.rorder, key_col, cols, opts.job)
    opts.job.stage(STAGE_SORT)
    spill.value().add_run(cols, ords, rows_in - len(cols[0].v), dicts)
    ords = List[Int64]()


def _finish_spilled(mut sp: SpillSort, q: BoundQuery, items: List[_Item], opts: PlannerOptions, dicts: DictAccess, mut notes: List[String],
                    budget: Int, stream: Bool, ms_run: Float64) raises -> Table:
    """F-167: merges the runs. The rows come out in the order of a sort in memory, cut by OFFSET and LIMIT: as the result table, or (a sink
    given and `stream`) as the row groups of a Parquet file, so the result is never held."""
    var t_ord = perf_counter_ns()
    var runs = sp.run_count()
    sp.begin_merge(dicts, budget, q.offset, q.limit)
    notes.append("order: sorted " + commas(sp.total_rows) + " rows by " + String(len(q.rorder)) + (" key" if len(q.rorder) == 1 else " keys") + " in " +
                 String(runs) + (" run" if runs == 1 else " runs") + " spilled to disk and merged (sort budget " + commas(budget) + " bytes, blocks of " +
                 commas(sp.block_rows) + " rows)")
    var pick = List[Int]()
    for e in q.routs:
        pick.append(_item_of(items, q, e))
    if stream and opts.sink:
        var sink = opts.sink.value().copy()
        var empty = List[ValCol]()
        var optional = List[Bool]()
        for it in pick:
            var vc = ValCol(sp.kind[it], sp.scale[it], 0)
            vc.src = sp.src[it]
            empty.append(vc^)
            optional.append(sp.column_has_nulls(it))
        var shape = _to_table(q, empty, dicts)
        var w = ParquetWriter(sink.path, shape, optional, sink.compression)
        w.budget = min(WRITE_BUDGET, max(4 << 20, budget // 4))
        var total = 0
        # a row group is built from a batch of merged rows (the batch, its output columns, the table, the pages): about 6 copies of 9 bytes a value,
        # so the budget caps the rows of a group; the file's row groups are `row_group_rows` rows when the budget allows
        var group = min(sink.row_group_rows, max(1024, (budget // (54 * max(len(pick), 1))) // 8 * 8))
        try:
            opts.job.stage(STAGE_WRITE)
            while True:
                opts.job.check()
                var batch = sp.merge_batch(group, dicts)
                var n = len(batch[0].v)
                if n == 0:
                    break
                var outs = List[ValCol]()
                for it in pick:
                    outs.append(batch[it].copy())
                w.write_group(_to_table(q, outs, dicts))
                total += n
            if total == 0:
                w.write_group(shape)
            opts.job.commit()
            w.finish(sink.metadata)
        except e:
            w.abort()
            raise e^
        ptr_at[Pointer[Int64, MutAnyOrigin]](sink.rows_at)[0] = Int64(total)
        notes.append("output: " + commas(total) + " rows merged straight into " + sink.path + " (the result is not held in memory)")
        return shape^
    var merged = sp.merge_batch(1 << 62, dicts)
    var outs = List[ValCol]()
    for it in pick:
        outs.append(merged[it].copy())
    var table = _to_table(q, outs, dicts)
    notes.append("time: kernel " + _ms(ms_run) + " ms, order and output " + _ms(Float64(perf_counter_ns() - t_ord) / 1e6) + " ms")
    return table^


def run_rows(src0: SqlSource, q: BoundQuery, plan: PhysicalPlan, opts: PlannerOptions, dicts: DictAccess, mut notes: List[String],
             inp: _Inputs, sp: SqlProgram, items: List[_Item], trust: Bool, fj: Optional[ArcPointer[FusedJoin]], stream: Bool = False) raises -> Table:
    """Reads the chunks, collects the selected rows (ordered, cut) and makes the result table. A streamed join's probe (F-158) arrives in the chunks of its own
    source, each with its own join (keys from the chunk, the build sides' maps shared)."""
    var ps: Optional[ArcPointer[ProbeStream]] = None
    if fj:
        ps = fj.value()[].stream
    var src = ps.value()[].src.copy() if ps else src0.copy()
    var used = ps.value()[].used.copy() if ps else inp.used.copy()
    var scan_mode = src.kind == SRC_SCAN if ps else inp.scan_mode
    var ch = _open_chunks(src, used)
    if fj and not ps:
        ch.override = fj.value()[].probe
    var cols = List[ValCol]()
    for it in items:
        ref x = q.rexprs[it.expr]
        var vc = ValCol(x.kind, x.scale, 0)
        vc.src = x.src
        cols.append(vc^)
    var limit = q.limit
    var offset = q.offset
    var need = offset + limit
    var rows_in = 0
    var base_in = 0                                              # rows from the shared chunks (a LIMIT counts those: the changed rows may come later)
    var chunks_read = 0
    var t_run = perf_counter_ns()
    var ns_load = 0
    var stop_early = False
    var has_delta = ch.has_delta
    ch.delta_first = plan.early_stop
    var ords = List[Int64]()                                     # the frame row number of each collected row (an edited frame only)
    # F-167: past the sort budget the rows collected so far are sorted as a run and written to disk (sortspill.mojo)
    var sorting = len(q.rorder) > 0
    var budget = sort_budget_bytes(opts.sort_budget)
    var cap = run_row_cap(budget, len(items), len(q.rorder), opts.sort_run_rows) if sorting else 0
    var spill = Optional[SpillSort]()
    opts.job.stage(STAGE_AGGREGATE)
    opts.job.add_total(chunk_rows_total(src, ch))
    for kc in range(ch.n()):
        opts.job.check()                                         # F-175: between chunks
        var i = ch.pick(kc)
        if plan.early_stop and (base_in if has_delta else rows_in) >= need:
            stop_early = True
            break
        var t_load = perf_counter_ns()
        var chunk = _load_chunk(src, ch, i)
        if trust:
            _check_footer(src, ch, i, chunk)
        ns_load += perf_counter_ns() - t_load
        chunks_read += 1
        var fji = fj
        if ps:
            fji = ArcPointer(chunk_join(ps.value()[], chunk))
        var n_rows = chunk.rows()
        var step = n_rows
        if plan.early_stop:                                     # read the chunk in slices, so a LIMIT stops it early
            step = max(VEC * 16, ((need * 4) // VEC + 1) * VEC)
        elif opts.job.active():                                 # a background job: slices, so a cancel is seen between them
            step = max(VEC * 16, JOB_SLICE_ROWS)
        if sorting:
            step = min(step, max(VEC, (cap // VEC) * VEC))      # a slice never holds more rows than a run may
        var at = 0
        while at < n_rows:
            opts.job.check()
            if plan.early_stop and (base_in if has_delta else rows_in) >= need:
                stop_early = True
                break
            var end = min(n_rows, at + step)
            if sorting and len(cols[0].v) > 0 and len(cols[0].v) + (end - at) > cap:
                _spill_run(spill, cols, ords, rows_in, q, items, opts, dicts)
            var rc: RowChunk
            if not fji and at == 0 and end == n_rows and len(sp.row_vregs) == 0:
                var gm = try_gpu_filter_bitmask(chunk, sp, opts, ch.mask_addr)
                if gm:
                    var mask = gm.take()
                    if ch.mask_addr != 0:
                        and_bitmask_bytes(Int(mask.unsafe_ptr()), ch.mask_addr, n_rows, opts.threads)
                    var gids = extract_bitmask_ids(Int(mask.unsafe_ptr()), n_rows, opts.threads)
                    _ = mask^
                    rc = RowChunk()
                    rc.n = len(gids)
                    rc.ids = gids^
                else:
                    rc = _run_rows(chunk, sp, ch.mask_addr, at, end, opts.threads, fji)
            else:
                rc = _run_rows(chunk, sp, ch.mask_addr, at, end, opts.threads, fji)
            if has_delta:
                var is_d = ch.is_delta(i)
                var rb = 0 if is_d else ch.row_base(i)
                for j in range(rc.n):
                    ords.append(Int64(src.overlay.delta_rows[Int(rc.ids[j])] if is_d else rb + Int(rc.ids[j])))
                if not is_d:
                    base_in += rc.n
            for k in range(len(items)):
                ref it = items[k]
                if it.computed >= 0:
                    var vp = ptr_at[LP](Int(rc.vals[it.computed].unsafe_ptr()))
                    var has_nul = len(rc.nuls[it.computed]) > 0
                    var np = ptr_at[BP](Int(rc.nuls[it.computed].unsafe_ptr()) if has_nul else Int(vp))
                    _append_run(cols[k], vp, np, has_nul, rc.n, opts.threads)
                else:
                    _append_gathered(cols[k], chunk, inp.pos[it.col], ptr_at[IP](Int(rc.ids.unsafe_ptr())), rc.n, opts.threads)
            rows_in += rc.n
            var budget = opts.join_budget if opts.join_budget > 0 else JOIN_BUDGET_BYTES
            if q.is_side and rows_in * max(len(items), 1) * 8 > budget:
                raise build_budget_error(src.name, rows_in, len(items), budget)
            opts.job.advance(end - at)
            at = end
    var ms_run = Float64(perf_counter_ns() - t_run) / 1e6
    if src.kind == SRC_FRAME:
        notes.append("ran: frame " + src.name + ": " + commas(src.table.rows()) + " shared rows (the changed ones masked out) + " +
                     commas(len(src.overlay.delta)) + " changed or appended rows")
    elif scan_mode:
        notes.append("ran: scan " + src.name + ": " + String(chunks_read) + " of " + String(src.scan.value().row_groups()) + " row groups read (" +
                     String(len(used)) + (" column" if len(used) == 1 else " columns") + "), one chunk each" +
                     ((", + " + commas(len(src.overlay.delta)) + " changed or appended rows") if len(src.overlay.delta) > 0 else ""))
    else:
        notes.append("ran: table " + src.name + ": " + String(chunks_read) + " chunk of " + commas(src.table.rows()) + " rows")
    notes.append("rows: " + commas(rows_in) + " rows selected" + (" (stopped early: the LIMIT was met)" if stop_early else ""))
    if sorting and rows_in > 0 and (spill or opts.sort_run_rows > 0):
        _spill_run(spill, cols, ords, rows_in, q, items, opts, dicts)         # the last rows are a run too, then the runs merge
        return _finish_spilled(spill.value(), q, items, opts, dicts, notes, budget, stream, ms_run)
    # a frame's rows are in the frame's order: the changed rows go back to their places among the shared ones
    if has_delta:
        var by_row = _merge_by_row(ords)
        if len(by_row) > 0:
            for k in range(len(cols)):
                cols[k] = _gather(cols[k], by_row)
    # order, offset, limit
    var t_ord = perf_counter_ns()
    var fin = List[Int]()
    if len(q.rorder) > 0:
        var kc = List[ValCol]()
        for o in q.rorder:
            kc.append(cols[_item_of(items, q, o.expr)].copy())
        fin = _order_rows(kc, q.rorder, dicts, rows_in)
        notes.append("order: sorted " + commas(rows_in) + " rows by " + String(len(q.rorder)) + (" key" if len(q.rorder) == 1 else " keys") + " (stable radix passes)")
    elif offset > 0 or limit >= 0:
        fin = List[Int](length=rows_in, fill=0)
        for i in range(rows_in):
            fin[i] = i
    var table: Table
    if len(q.rorder) == 0 and offset == 0 and limit < 0:
        # every row, in the order collected: the collected columns become the result's (the last use of a column moves it; multiple direct TEXT columns compact in parallel)
        var routs_it = List[Int](capacity=len(q.routs))
        for k in range(len(q.routs)):
            routs_it.append(_item_of(items, q, q.routs[k]))
        table = _put_rows_owned(q.out_names, routs_it, cols, dicts)
    else:
        var lo = min(offset, len(fin))
        var hi = len(fin) if limit < 0 else min(len(fin), lo + limit)
        var pick = List[Int]()
        for i in range(lo, hi):
            pick.append(fin[i])
        var outs = List[ValCol]()
        for e in q.routs:
            outs.append(_gather(cols[_item_of(items, q, e)], pick))
        table = _to_table(q, outs, dicts)
    notes.append("time: " + ("decode " + _ms(Float64(ns_load) / 1e6) + " ms, " if scan_mode else "") + "kernel " + _ms(ms_run - Float64(ns_load) / 1e6) +
                 " ms, order and output " + _ms(Float64(perf_counter_ns() - t_ord) / 1e6) + " ms")
    return table^


def _ms(x: Float64) -> String:
    return String(Float64(Int(x * 100.0)) / 100.0)




def _concat(a: ValCol, b: ValCol) -> ValCol:
    var out = ValCol(a.kind, a.scale, 0)
    out.src = a.src
    out.v = a.v.copy()
    out.v.extend(b.v.copy())
    if len(a.nul) > 0 or len(b.nul) > 0:
        out.nul = List[UInt8](length=len(a.v), fill=0)
        for i in range(len(a.nul)):
            out.nul[i] = a.nul[i]
        for i in range(len(b.v)):
            out.nul.append(b.nul[i] if len(b.nul) > 0 else UInt8(0))
    return out^


def run_topk_rows(src0: SqlSource, q: BoundQuery, plan: PhysicalPlan, opts: PlannerOptions, dicts: DictAccess, mut notes: List[String],
                  inp: _Inputs, sp: SqlProgram, items: List[_Item], trust: Bool, fj: Optional[ArcPointer[FusedJoin]]) raises -> Table:
    """ORDER BY with a small LIMIT: each chunk's kernel run keeps the best K = limit + offset rows in per-worker heaps; the candidates
    (at most workers x K) are merged with the best so far and cut to K again, so the rest of the rows are never materialized."""
    var ps: Optional[ArcPointer[ProbeStream]] = None                # F-158: a streamed join's probe, as in run_rows
    if fj:
        ps = fj.value()[].stream
    var src = ps.value()[].src.copy() if ps else src0.copy()
    var used = ps.value()[].used.copy() if ps else inp.used.copy()
    var scan_mode = src.kind == SRC_SCAN if ps else inp.scan_mode
    var ch = _open_chunks(src, used)
    if fj and not ps:
        ch.override = fj.value()[].probe
    var K = plan.top_k
    var nk = len(q.rorder)
    var key_slot = List[Int]()
    var key_desc = List[Bool]()
    var key_nf = List[Bool]()
    var key_rank = List[Int]()
    var ranks = List[List[Int64]]()                                 # alive until the kernel has run
    for o in q.rorder:
        key_slot.append(items[_item_of(items, q, o.expr)].computed)
        key_desc.append(o.desc)
        key_nf.append(o.nulls_first)
        ref x = q.rexprs[o.expr]
        if x.kind == TEXT.value:
            var nwords = dicts.count(x.src)
            var done_sparse = False
            if x.op == B_COL and not scan_mode and not ch.has_delta and not ch.masked and len(src.overlay.aliases) == 0 and nwords > 1024:
                var raw_idx = Int(x.value)
                var col_idx = inp.pos[raw_idx] if (raw_idx >= 0 and raw_idx < len(inp.pos)) else -1
                var has_tbl = False
                var sparse_tbl = src.table
                var sparse_col = col_idx
                if fj and not ps:
                    ref fjv = fj.value()[]
                    if col_idx >= 0 and col_idx < fjv.n_probe_cols and col_idx < fjv.probe.columns():
                        sparse_tbl = fjv.probe
                        sparse_col = col_idx
                        has_tbl = True
                    elif col_idx >= fjv.n_probe_cols:
                        var p_idx = col_idx - fjv.n_probe_cols
                        if p_idx < len(fjv.partner):
                            sparse_tbl = fjv.partner_table[p_idx]
                            sparse_col = fjv.partner[p_idx]
                            has_tbl = True
                elif not fj and col_idx >= 0 and col_idx < src.table.columns():
                    has_tbl = True
                if has_tbl and sparse_tbl.rows() * 2 < nwords:
                    var nr = sparse_tbl.rows()
                    var cv = sparse_tbl.col_view(sparse_col)
                    var has_n = cv.validity != 0
                    var at = List[Int32](length=nwords, fill=-1)
                    var present = List[Int]()
                    var words = List[String]()
                    for r in range(nr):
                        if has_n and cv.is_null(r):
                            continue
                        var code = Int(cv.get(r))
                        if code >= 0 and code < nwords and at[code] < 0:
                            at[code] = Int32(len(present))
                            present.append(code)
                            words.append(dicts.word(x.src, code))
                    var pr = text_ranks(words)
                    var full_r = List[Int64](length=nwords, fill=0)
                    for j in range(len(present)):
                        full_r[present[j]] = pr[j]
                    ranks.append(full_r^)
                    key_rank.append(Int(ranks[len(ranks) - 1].unsafe_ptr()))
                    done_sparse = True
            if not done_sparse:
                var words = List[String]()
                for c in range(nwords):
                    words.append(dicts.word(x.src, c))
                ranks.append(text_ranks(words))
                key_rank.append(Int(ranks[len(ranks) - 1].unsafe_ptr()))
        elif x.kind == FLOAT.value:
            key_rank.append(-1)
        else:
            key_rank.append(0)
    var best = List[ValCol]()
    for it in items:
        ref x = q.rexprs[it.expr]
        var vc = ValCol(x.kind, x.scale, 0)
        vc.src = x.src
        best.append(vc^)
    var scanned = 0
    var chunks_read = 0
    var fronts = 0                                               # F-207: chunks that ran with the top-N front
    var t_run = perf_counter_ns()
    var ns_load = 0
    var has_delta = ch.has_delta
    var best_ord = List[Int64]()                                 # an edited frame: the frame row of each kept row (ties go to the earlier row)
    opts.job.stage(STAGE_AGGREGATE)
    opts.job.add_total(chunk_rows_total(src, ch))
    var tk_batch = List[SharedTable]()
    var tk_at = 0
    var tk_workers = opts.threads if opts.threads > 0 else core_count()
    var tk_rg_rows = 1
    if scan_mode:
        for g in ch.groups:
            var gr = src.scan.value().group_rows(g)
            if gr > tk_rg_rows:
                tk_rg_rows = gr
    var tk_rg_bytes = max(tk_rg_rows * max(len(ch.used), 1) * 8, 1)
    var tk_batch_size = max(1, min(tk_workers, min(max(1, (384 * 1024 * 1024) // tk_rg_bytes), 24)))
    var tk_ra = scan_mode and not ch.masked and (not fj or ps) and ch.n() > 1 and tk_batch_size > 1
    for i in range(ch.n()):
        opts.job.check()                                         # F-175: between chunks
        var t_load = perf_counter_ns()
        var chunk: SharedTable
        if tk_ra and i < ch.shared():
            if i >= tk_at + len(tk_batch):
                tk_at = i
                tk_batch = List[SharedTable]()
                tk_batch = _read_ahead(src, ch, i, min(tk_batch_size, ch.shared() - i), opts.threads)
            chunk = tk_batch[i - tk_at]
            ch.mask_addr = 0
        else:
            chunk = _load_chunk(src, ch, i)
        if trust:
            _check_footer(src, ch, i, chunk)
        ns_load += perf_counter_ns() - t_load
        chunks_read += 1
        scanned += chunk.rows()
        if chunk.rows() == 0:
            continue
        check_row_id_limit(chunk.rows(), "top-k query")
        var fji = fj
        if ps:
            fji = ArcPointer(chunk_join(ps.value()[], chunk))
        var fq = _front_column(q, sp, inp, chunk) if not fji else -1
        if fq >= 0:
            fronts += 1
        var rc = _run_topk(chunk, sp, ch.mask_addr, K, key_slot, key_desc, key_nf, key_rank, opts.threads, fji, fq, q.where < 0)
        opts.job.advance(chunk.rows())
        if rc.n == 0:
            continue
        # the candidates, in the order of their rows in the chunk (ties between equal keys keep the source order)
        var by_row = List[Int64](length=rc.n, fill=0)
        for j in range(rc.n):
            by_row[j] = Int64(rc.ids[j])
        var ident = List[Int](length=rc.n, fill=0)
        for j in range(rc.n):
            ident[j] = j
        var perm = _radix_order(by_row, ident, False)
        var cand_ord = List[Int64]()
        if has_delta:
            var is_d = ch.is_delta(i)
            var rb = 0 if is_d else ch.row_base(i)
            for j in range(rc.n):
                var id = Int(rc.ids[perm[j]])
                cand_ord.append(Int64(src.overlay.delta_rows[id] if is_d else rb + id))
        var comb = List[ValCol]()
        for k in range(len(items)):
            ref it = items[k]
            ref x = q.rexprs[it.expr]
            var cand = ValCol(x.kind, x.scale, 0)
            cand.src = x.src
            if it.computed >= 0:
                var vp = ptr_at[LP](Int(rc.vals[it.computed].unsafe_ptr()))
                var has_nul = sp.row_nregs[it.computed] >= 0
                var np = ptr_at[BP](Int(rc.nuls[it.computed].unsafe_ptr()) if has_nul else Int(vp))
                _append_run(cand, vp, np, has_nul, rc.n)
            else:
                _append_gathered(cand, chunk, inp.pos[it.col], ptr_at[IP](Int(rc.ids.unsafe_ptr())), rc.n)
            comb.append(_concat(best[k], _gather(cand, perm)))
        var n = len(comb[0].v)
        var comb_ord = List[Int64]()
        if has_delta:                                            # best + candidates back in frame order, so equal keys keep it
            comb_ord = best_ord.copy()
            comb_ord.extend(cand_ord^)
            var by_row2 = _merge_by_row(comb_ord)
            if len(by_row2) > 0:
                for k in range(len(items)):
                    comb[k] = _gather(comb[k], by_row2)
                var re_ord = List[Int64](length=n, fill=0)
                for j in range(n):
                    re_ord[j] = comb_ord[by_row2[j]]
                comb_ord = re_ord^
        var kc = List[ValCol]()
        for o in q.rorder:
            kc.append(comb[_item_of(items, q, o.expr)].copy())
        var ord = _order_rows(kc, q.rorder, dicts, n)
        var keep = List[Int]()
        for j in range(min(K, n)):
            keep.append(ord[j])
        for k in range(len(items)):
            best[k] = _gather(comb[k], keep)
        if has_delta:
            best_ord = List[Int64]()
            for j in keep:
                best_ord.append(comb_ord[j])
    var ms_run = Float64(perf_counter_ns() - t_run) / 1e6
    _ = ranks^
    if src.kind == SRC_FRAME:
        notes.append("ran: frame " + src.name + ": " + commas(src.table.rows()) + " shared rows (the changed ones masked out) + " +
                     commas(len(src.overlay.delta)) + " changed or appended rows")
    elif scan_mode:
        notes.append("ran: scan " + src.name + ": " + String(chunks_read) + " of " + String(src.scan.value().row_groups()) + " row groups read (" +
                     String(len(used)) + (" column" if len(used) == 1 else " columns") + "), one chunk each" +
                     ((", + " + commas(len(src.overlay.delta)) + " changed or appended rows") if len(src.overlay.delta) > 0 else ""))
    else:
        notes.append("ran: table " + src.name + ": " + String(chunks_read) + " chunk of " + commas(src.table.rows()) + " rows")
    var kept = len(best[0].v) if len(best) > 0 else 0
    notes.append("rows: the best " + commas(kept) + " of " + commas(scanned) + " rows kept in per-worker heaps, " + String(nk) + (" key" if nk == 1 else " keys"))
    if fronts > 0:
        notes.append("top-N front: " + String(fronts) + " of " + String(chunks_read) + (" chunk" if chunks_read == 1 else " chunks") + " read the first sort key alone and dropped the rows the heap's worst beats, before the filter's columns and the other keys were read")
    var lo = min(q.offset, kept)
    var hi = kept if q.limit < 0 else min(kept, lo + q.limit)
    var pick = List[Int]()
    for i in range(lo, hi):
        pick.append(i)
    var outs = List[ValCol]()
    for e in q.routs:
        outs.append(_gather(best[_item_of(items, q, e)], pick))
    var t_out = perf_counter_ns()
    var table = _to_table(q, outs, dicts)
    notes.append("time: " + ("decode " + _ms(Float64(ns_load) / 1e6) + " ms, " if scan_mode else "") + "kernel and merge " + _ms(ms_run - Float64(ns_load) / 1e6) +
                 " ms, output " + _ms(Float64(perf_counter_ns() - t_out) / 1e6) + " ms")
    return table^


struct RowStage(Movable):
    """A row query ready to run: its kernel program and the columns it collects."""
    var sp: SqlProgram
    var items: List[_Item]

    def __init__(out self, var sp: SqlProgram, var items: List[_Item]):
        self.sp = sp^
        self.items = items^


def prepare_rows(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, dicts: DictAccess, inp: _Inputs, mut notes: List[String],
                 report: Bool, partner: List[Bool] = List[Bool]()) raises -> RowStage:
    """Lowers a row query (the program computes what is not a plain column; a top-k also computes its sort keys) and, when `report`,
    says in the notes which columns it reads and what the kernel does."""
    # a plain column goes through a register (where the program applies a frame's merges) when it is a gathered partner column or a merged TEXT column
    var through = partner.copy()
    var merged = _alias_lists(src)
    for c in range(len(merged)):
        if len(merged[c]) > 0:
            while len(through) <= c:
                through.append(False)
            through[c] = True
    var built = build_items(q, plan.top_k > 0, through)
    var sp: SqlProgram
    try:
        sp = lower_rows(q, built[1], inp.nullable.copy(), inp.pos.copy(), inp.chunk_cols, dicts.share(),
                        _alias_lists(src), inp.masked)
    except e:
        var msg = String(e)
        if msg.startswith("the query needs more than"):
            raise sql_error(q.line, q.col, msg + " (it computes too many different expressions or too long ones: about 20 in the select list and ORDER BY); split it in two")
        if msg.startswith("the query has more than"):
            raise sql_error(q.line, q.col, msg + " (a program holds 64 different numbers); split the query in two")
        raise e^
    if report:
        var names = String()
        var read = collect_columns(q)
        for k in range(len(read)):
            names += (", " if k > 0 else "") + src.table.name(read[k])
        notes.append("columns read: " + names + " (" + String(len(read)) + " of " + String(src.table.columns()) + ")")
        notes.append("kernel: " + String(sp.instr) + " instructions a row, " + String(len(built[1])) + " computed " + ("value" if len(built[1]) == 1 else "values") +
                     ", " + String(len(built[0]) - len(built[1])) + " plain " + ("column" if len(built[0]) - len(built[1]) == 1 else "columns") + " gathered")
        if sp.p.day_tabs > 0:
            notes.append("dates: " + String(sp.p.day_tabs) + " per-day " + ("table" if sp.p.day_tabs == 1 else "tables") + " over " + String(sp.p.day_days) +
                         " days (each date function of a column ran once per day of its range, never per row)")
        if sp.p.text_tabs > 0:
            notes.append("text: " + String(sp.p.text_tabs) + " per-word " + ("table" if sp.p.text_tabs == 1 else "tables") + " over " + String(sp.p.text_words) +
                         " dictionary words in " + _ms(Float64(sp.p.text_ns) / 1e6) + " ms (each text function ran once per word, never per row)")
    return RowStage(sp^, built[0].copy())


def execute_rows(src: SqlSource, q: BoundQuery, plan: PhysicalPlan, opts: PlannerOptions, dicts: DictAccess, mut notes: List[String],
                 inp: _Inputs, var stage: RowStage, trust: Bool, fj: Optional[ArcPointer[FusedJoin]] = None, stream: Bool = False) raises -> Table:
    if q.keep_flags:
        if run_flags(src, inp, stage.sp, opts):
            notes.append(FILTER_ON_GPU)
        return Table.empty()
    if plan.top_k > 0:
        return run_topk_rows(src, q, plan, opts, dicts, notes, inp, stage.sp, stage.items, trust, fj)
    return run_rows(src, q, plan, opts, dicts, notes, inp, stage.sp, stage.items, trust, fj, stream)
