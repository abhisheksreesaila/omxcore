"""GPU and parallel CPU `ASOF JOIN` and `delta_timestamps` horizon windows (F-249).

Every match is found by parallel binary search (`searchsorted`) over sorted right-side partitions — **zero hash tables**:
  1. Right-side `(by_keys..., time_key)` order is checked in O(1) via `Column.ordered_state` when unpartitioned and unscaled,
     or in parallel O(N_r) across cores. If unsorted, valid right rows are stably ordered via LSD radix sort (`_radix_order`,
     zero hash tables) within `sort_budget`, or refused with an actionable hint when `require_sorted` or over budget.
  2. Contiguous partition segments `(seg_offs, seg_keys)` index the sorted right rows (`P = 1` when `BY` is empty).
  3. Each left query row independently binary-searches `seg_keys` (`O(log P)`) and `r_time[seg_lo .. seg_hi)` (`O(log |R_p|)`)
     on the GPU (`_asof_search_i64_kernel` / `_asof_search_f64_kernel`) or parallel CPU (`par_n`).
  4. `gather_asof` materializes only the requested columns (every `ColumnKind`, including `VECTOR(d)` float32/float64 columns),
     preserving `ordered_rows` on monotonic left columns so chained multi-sensor `ASOF JOIN`s stay metadata-sorted.
  5. `asof_windows` expands observation/action `delta_timestamps` horizons (`[t - 0.2s, t - 0.1s, t]`), clamping targets to
     each episode's `[ep_min, ep_max]` range as LeRobot does and emitting `is_pad` alongside gathered columns.
"""
from std.collections import Dict
from std.math import ceildiv
from std.memory.alloc import unsafe_alloc
from std.sys.info import is_apple_gpu
from max.gpu.host import DeviceContext
from max.gpu import thread_idx, block_idx
from max.gpu.memory import AddressSpace
from .table import (Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, F32_COLUMN,
                    VECTOR, VEC_F64, VEC_I64, VEC_F64_C11, TIMESTAMP, TS_UTC)
from .query import CPU, GPU, AUTO
from .gpu import HAS_GPU, NO_GPU_MESSAGE, gpu_available
from .frame import _radix_order, PERM_BYTES_PER_ROW
from .holistic import float_key
from .joincore import JOIN_BUDGET_BYTES, commas, check_row_id_limit
from .bind import vector_refusal, kind_name
from .kernels._fpenv import core_count, par_n

comptime ASOF_BACKWARD = 0
comptime ASOF_FORWARD = 1
comptime ASOF_NEAREST = 2

comptime ASOF_GPU_MIN_ROWS = 65_536
comptime _BLOCK = 256
comptime _KAS = AddressSpace.GLOBAL if is_apple_gpu() else AddressSpace.GENERIC
comptime _I64P = Pointer[Int64, MutUntrackedOrigin, address_space=_KAS]
comptime _F64P = Pointer[Float64, MutUntrackedOrigin, address_space=_KAS]
comptime _I32P = Pointer[Int32, MutUntrackedOrigin, address_space=_KAS]
comptime _U8P = Pointer[UInt8, MutUntrackedOrigin, address_space=_KAS]


struct AsofSpec(Copyable, Movable):
    """Parameters of one `ASOF` match (`asof_match` / `asof_join`)."""
    var l_time: Int
    var r_time: Int
    var l_by: List[Int]
    var r_by: List[Int]
    var direction: Int
    var strict: Bool
    var left_outer: Bool
    var has_tol: Bool
    var tol_i64: Int64
    var tol_f64: Float64
    var require_sorted: Bool

    def __init__(out self, l_time: Int, r_time: Int, var l_by: List[Int] = List[Int](), var r_by: List[Int] = List[Int](),
                 direction: Int = ASOF_BACKWARD, strict: Bool = False, left_outer: Bool = False,
                 has_tol: Bool = False, tol_i64: Int64 = 0, tol_f64: Float64 = 0.0, require_sorted: Bool = False):
        self.l_time = l_time
        self.r_time = r_time
        self.l_by = l_by^
        self.r_by = r_by^
        self.direction = direction
        self.strict = strict
        self.left_outer = left_outer
        self.has_tol = has_tol
        self.tol_i64 = tol_i64
        self.tol_f64 = tol_f64
        self.require_sorted = require_sorted


struct AsofMatches(Movable):
    """Right-row index (`0 .. right.rows() - 1`, or `-1` when unmatched) for every left row, plus execution diagnostics."""
    var r_idx: List[Int32]
    var matched: Int
    var used_gpu: Bool
    var gpu_why: String
    var sorted_right: Bool
    var fast_meta: Bool

    def __init__(out self):
        self.r_idx = List[Int32]()
        self.matched = 0
        self.used_gpu = False
        self.gpu_why = String()
        self.sorted_right = True
        self.fast_meta = False


def parse_asof_direction(name: String) raises -> Int:
    var s = String(name.strip()).lower()
    if s == "backward" or s == "asof_backward":
        return ASOF_BACKWARD
    if s == "forward" or s == "asof_forward":
        return ASOF_FORWARD
    if s == "nearest" or s == "asof_nearest":
        return ASOF_NEAREST
    raise Error("unknown ASOF direction `" + name + "` (expected `backward`, `forward`, or `nearest`)")


def asof_direction_name(direction: Int) -> String:
    if direction == ASOF_FORWARD:
        return "FORWARD"
    if direction == ASOF_NEAREST:
        return "NEAREST"
    return "BACKWARD"


@always_inline
def _pow10(exp: Int) -> Int64:
    var m = Int64(1)
    for _ in range(exp):
        m *= 10
    return m


@always_inline
def _scale_ok(v: Int64, mul: Int64) -> Tuple[Bool, Int64]:
    if mul == 1 or v == 0:
        return (True, v)
    if v == Int64.MIN:
        return (False, 0)
    if v > 0 and v > Int64.MAX // mul:
        return (False, 0)
    if v < 0 and (-v) > Int64.MAX // mul:
        return (False, 0)
    return (True, v * mul)


def _bytes_less(a: String, b: String) -> Bool:
    var x = a.as_bytes()
    var y = b.as_bytes()
    var m = min(len(x), len(y))
    for i in range(m):
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def _text_by_ranks(rt: SharedTable, rc: Int, lt: SharedTable, lc: Int) -> Tuple[List[Int32], List[Int32]]:
    """Zero-hash-table exact byte-equality mapping for a TEXT `BY` key:
    sorts `rt`'s dictionary words (`O(W_r log W_r)`), assigns contiguous ranks `0 .. U - 1`, and binary-searches
    `lt`'s dictionary words (`O(W_l log U)` -> matching rank or `-1` when absent)."""
    var nw_r = len(rt._table[].cols[rc].dict[].words)
    var nw_l = len(lt._table[].cols[lc].dict[].words)
    ref rw = rt._table[].cols[rc].dict[].words
    ref lw = lt._table[].cols[lc].dict[].words
    var order = List[Int](length=nw_r, fill=0)
    for i in range(nw_r):
        order[i] = i
    var tmp = List[Int](length=nw_r, fill=0)
    var width = 1
    while width < nw_r:
        var lo = 0
        while lo < nw_r:
            var mid = min(lo + width, nw_r)
            var hi = min(lo + 2 * width, nw_r)
            var i = lo
            var j = mid
            var k = lo
            while i < mid and j < hi:
                if _bytes_less(rw[order[j]], rw[order[i]]):
                    tmp[k] = order[j]
                    j += 1
                else:
                    tmp[k] = order[i]
                    i += 1
                k += 1
            while i < mid:
                tmp[k] = order[i]
                i += 1
                k += 1
            while j < hi:
                tmp[k] = order[j]
                j += 1
                k += 1
            lo += 2 * width
        swap(order, tmp)
        width *= 2
    var r_map = List[Int32](length=nw_r, fill=0)
    var u_words = List[Int]()
    for i in range(nw_r):
        var w_idx = order[i]
        if len(u_words) == 0 or rw[w_idx] != rw[u_words[len(u_words) - 1]]:
            u_words.append(w_idx)
        r_map[w_idx] = Int32(len(u_words) - 1)
    var nu = len(u_words)
    var l_map = List[Int32](length=nw_l, fill=-1)
    for i in range(nw_l):
        ref target = lw[i]
        var lo = 0
        var hi = nu
        while lo < hi:
            var mid = lo + (hi - lo) // 2
            if _bytes_less(rw[u_words[mid]], target):
                lo = mid + 1
            else:
                hi = mid
        if lo < nu and rw[u_words[lo]] == target:
            l_map[i] = Int32(lo)
    return (r_map^, l_map^)


def _check_by_pair(lt: SharedTable, lc: Int, rt: SharedTable, rc: Int) raises:
    if lc < 0 or lc >= lt.columns():
        raise Error("ASOF JOIN BY: left column index " + String(lc) + " is out of range")
    if rc < 0 or rc >= rt.columns():
        raise Error("ASOF JOIN BY: right column index " + String(rc) + " is out of range")
    var lk = lt.kind(lc)
    var rk = rt.kind(rc)
    if lk == VECTOR:
        raise Error(vector_refusal(lt.name(lc)))
    if rk == VECTOR:
        raise Error(vector_refusal(rt.name(rc)))
    if len(lt._table[].cols[lc].high) > 0:
        raise Error("ASOF JOIN BY: wide 128-bit DECIMAL column `" + lt.name(lc) + "` is not supported")
    if len(rt._table[].cols[rc].high) > 0:
        raise Error("ASOF JOIN BY: wide 128-bit DECIMAL column `" + rt.name(rc) + "` is not supported")
    var num_l = lk == INT or lk == DECIMAL
    var num_r = rk == INT or rk == DECIMAL
    var ok = (num_l and num_r) or (lk == rk and (lk == DATE or lk == TIMESTAMP or lk == BOOL or lk == TEXT or lk == FLOAT))
    if not ok:
        raise Error("ASOF JOIN BY: cannot match `" + lt.name(lc) + "` (" + kind_name(lk.value, lt.scale(lc)) + ") with `" +
                    rt.name(rc) + "` (" + kind_name(rk.value, rt.scale(rc)) + ")")


def _check_time_pair(lt: SharedTable, lc: Int, rt: SharedTable, rc: Int) raises -> Tuple[Bool, Int64, Int64]:
    """Validates the ASOF inequality key pair and returns `(is_float, l_mul, r_mul)`."""
    if lc < 0 or lc >= lt.columns():
        raise Error("ASOF JOIN: left time column index " + String(lc) + " is out of range")
    if rc < 0 or rc >= rt.columns():
        raise Error("ASOF JOIN: right time column index " + String(rc) + " is out of range")
    var lk = lt.kind(lc)
    var rk = rt.kind(rc)
    if lk == VECTOR:
        raise Error(vector_refusal(lt.name(lc)))
    if rk == VECTOR:
        raise Error(vector_refusal(rt.name(rc)))
    if len(lt._table[].cols[lc].high) > 0:
        raise Error("ASOF JOIN: wide 128-bit DECIMAL time column `" + lt.name(lc) + "` is not supported")
    if len(rt._table[].cols[rc].high) > 0:
        raise Error("ASOF JOIN: wide 128-bit DECIMAL time column `" + rt.name(rc) + "` is not supported")
    if lk == TEXT or rk == TEXT or lk == BOOL or rk == BOOL:
        raise Error("ASOF JOIN key `" + lt.name(lc) + "` / `" + rt.name(rc) +
                    "` must be ordered (TIMESTAMP, DATE, INT, DECIMAL or FLOAT), found " +
                    kind_name(lk.value, lt.scale(lc)) + " and " + kind_name(rk.value, rt.scale(rc)))
    if lk == FLOAT or rk == FLOAT:
        if lk != FLOAT or rk != FLOAT:
            raise Error("ASOF JOIN: cannot match `" + lt.name(lc) + "` (" + kind_name(lk.value, lt.scale(lc)) + ") with `" +
                        rt.name(rc) + "` (" + kind_name(rk.value, rt.scale(rc)) + ") (a FLOAT time key matches a FLOAT only)")
        return (True, 1, 1)
    var num_l = lk == INT or lk == DECIMAL
    var num_r = rk == INT or rk == DECIMAL
    if num_l and num_r:
        var ls = lt.scale(lc) if lk == DECIMAL else 0
        var rs = rt.scale(rc) if rk == DECIMAL else 0
        var ts = max(ls, rs)
        return (False, _pow10(ts - ls), _pow10(ts - rs))
    if lk != rk:
        raise Error("ASOF JOIN: cannot match `" + lt.name(lc) + "` (" + kind_name(lk.value, lt.scale(lc)) + ") with `" +
                    rt.name(rc) + "` (" + kind_name(rk.value, rt.scale(rc)) + ")")
    return (False, 1, 1)


def _extract_by_col(t: SharedTable, c: Int, mul: Int64, text_map: List[Int32], use_map: Bool,
                    mut out_vals: List[Int64], mut valid_mask: List[UInt8]):
    """Normalizes one `BY` column into `out_vals[0..n)` and clears `valid_mask[i]` on `NULL`, `NaN`, unmapped text, or scale overflow."""
    var n = t.rows()
    out_vals = List[Int64](length=n, fill=0)
    var kind = t.kind(c)
    var src_a = Int(t.values(c).unsafe_ptr())
    var val_a = t._table[].cols[c].validity_address()
    var map_a = Int(text_map.unsafe_ptr()) if len(text_map) > 0 else 0
    var map_n = len(text_map)
    var out_a = Int(out_vals.unsafe_ptr())
    var vm_a = Int(valid_mask.unsafe_ptr())
    var tasks = max(1, min(core_count(), ceildiv(n, 32_768)))

    def work(tid: Int) {imm}:
        var lo = n * tid // tasks
        var hi = n * (tid + 1) // tasks
        var sp = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=src_a)
        var op = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=out_a)
        var vp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=vm_a)
        var mp = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=map_a)
        for i in range(lo, hi):
            if vp[i] == 0:
                continue
            if val_a != 0 and ((UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=val_a)[i >> 3] >> UInt8(i & 7)) & 1) == 0:
                vp[i] = 0
                continue
            var raw = sp[i]
            if kind == FLOAT:
                var fx = Float64(from_bits=UInt64(raw))
                if fx != fx:
                    vp[i] = 0
                    continue
                op[i] = float_key(raw)
            elif kind == TEXT:
                var code = Int(raw)
                if use_map:
                    if code < 0 or code >= map_n:
                        vp[i] = 0
                        continue
                    var tr = Int(mp[code])
                    if tr < 0:
                        vp[i] = 0
                        continue
                    op[i] = Int64(tr)
                else:
                    op[i] = raw
            elif mul != 1:
                var sc = _scale_ok(raw, mul)
                if not sc[0]:
                    vp[i] = 0
                    continue
                op[i] = sc[1]
            else:
                op[i] = raw

    if tasks == 1:
        work(0)
    else:
        par_n(work, tasks, tasks)
    _ = text_map


# ---- Binary search primitives (shared by GPU kernels and parallel CPU) ----------------------------------------------

@always_inline
def _bsearch_segment_k(seg_keys: _I64P, n_segs: Int, n_by: Int, q_keys_base: _I64P) -> Int:
    """Finds segment `p in [0, n_segs)` matching `q_keys_base[0..n_by)`, or `-1`."""
    if n_segs <= 0:
        return -1
    if n_by == 0:
        return 0
    var lo = 0
    var hi = n_segs
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        var base = mid * n_by
        var cmp = 0
        for b in range(n_by):
            var sv = seg_keys[base + b]
            var qv = q_keys_base[b]
            if sv < qv:
                cmp = -1
                break
            if sv > qv:
                cmp = 1
                break
        if cmp < 0:
            lo = mid + 1
        else:
            hi = mid
    if lo >= n_segs:
        return -1
    var base = lo * n_by
    for b in range(n_by):
        if seg_keys[base + b] != q_keys_base[b]:
            return -1
    return lo


@always_inline
def _lower_bound_i64(arr: _I64P, seg_lo: Int, seg_hi: Int, q: Int64) -> Int:
    var lo = seg_lo
    var hi = seg_hi
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if arr[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _upper_bound_i64(arr: _I64P, seg_lo: Int, seg_hi: Int, q: Int64) -> Int:
    var lo = seg_lo
    var hi = seg_hi
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if arr[mid] <= q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _asof_pick_i64(arr: _I64P, seg_lo: Int, seg_hi: Int, q: Int64, direction: Int, strict: Bool,
                   has_tol: Bool, tol_u64: UInt64) -> Int:
    """Returns matched sorted-array index in `[seg_lo, seg_hi)`, or `-1`."""
    if seg_lo >= seg_hi:
        return -1
    var cand: Int
    var dist: UInt64
    if direction == ASOF_BACKWARD:
        cand = (_lower_bound_i64(arr, seg_lo, seg_hi, q) if strict else _upper_bound_i64(arr, seg_lo, seg_hi, q)) - 1
        if cand < seg_lo:
            return -1
        dist = q.cast[DType.uint64]() - arr[cand].cast[DType.uint64]()
    elif direction == ASOF_FORWARD:
        cand = _upper_bound_i64(arr, seg_lo, seg_hi, q) if strict else _lower_bound_i64(arr, seg_lo, seg_hi, q)
        if cand >= seg_hi:
            return -1
        dist = arr[cand].cast[DType.uint64]() - q.cast[DType.uint64]()
    else:
        if strict:
            var lb = _lower_bound_i64(arr, seg_lo, seg_hi, q)
            var ub = _upper_bound_i64(arr, seg_lo, seg_hi, q)
            var has_lo = lb > seg_lo
            var has_hi = ub < seg_hi
            if not has_lo and not has_hi:
                return -1
            var d_lo = q.cast[DType.uint64]() - arr[lb - 1].cast[DType.uint64]() if has_lo else UInt64.MAX
            var d_hi = arr[ub].cast[DType.uint64]() - q.cast[DType.uint64]() if has_hi else UInt64.MAX
            if has_hi and (not has_lo or d_hi <= d_lo):
                cand = _upper_bound_i64(arr, ub, seg_hi, arr[ub]) - 1
                dist = d_hi
            else:
                cand = lb - 1
                dist = d_lo
        else:
            var ub = _upper_bound_i64(arr, seg_lo, seg_hi, q)
            if ub > seg_lo and arr[ub - 1] == q:
                cand = ub - 1
                dist = UInt64(0)
            else:
                var has_lo = ub > seg_lo
                var has_hi = ub < seg_hi
                if not has_lo and not has_hi:
                    return -1
                var d_lo = q.cast[DType.uint64]() - arr[ub - 1].cast[DType.uint64]() if has_lo else UInt64.MAX
                var d_hi = arr[ub].cast[DType.uint64]() - q.cast[DType.uint64]() if has_hi else UInt64.MAX
                if has_hi and (not has_lo or d_hi <= d_lo):
                    cand = _upper_bound_i64(arr, ub, seg_hi, arr[ub]) - 1
                    dist = d_hi
                else:
                    cand = ub - 1
                    dist = d_lo
    if has_tol and dist > tol_u64:
        return -1
    return cand


@always_inline
def _lower_bound_f64(arr: _F64P, seg_lo: Int, seg_hi: Int, q: Float64) -> Int:
    var lo = seg_lo
    var hi = seg_hi
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if arr[mid] < q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _upper_bound_f64(arr: _F64P, seg_lo: Int, seg_hi: Int, q: Float64) -> Int:
    var lo = seg_lo
    var hi = seg_hi
    while lo < hi:
        var mid = lo + (hi - lo) // 2
        if arr[mid] <= q:
            lo = mid + 1
        else:
            hi = mid
    return lo


@always_inline
def _asof_pick_f64(arr: _F64P, seg_lo: Int, seg_hi: Int, q: Float64, direction: Int, strict: Bool,
                   has_tol: Bool, tol_f64: Float64) -> Int:
    if seg_lo >= seg_hi:
        return -1
    var cand: Int
    var dist: Float64
    if direction == ASOF_BACKWARD:
        cand = (_lower_bound_f64(arr, seg_lo, seg_hi, q) if strict else _upper_bound_f64(arr, seg_lo, seg_hi, q)) - 1
        if cand < seg_lo:
            return -1
        dist = 0.0 if arr[cand] == q else q - arr[cand]
    elif direction == ASOF_FORWARD:
        cand = _upper_bound_f64(arr, seg_lo, seg_hi, q) if strict else _lower_bound_f64(arr, seg_lo, seg_hi, q)
        if cand >= seg_hi:
            return -1
        dist = 0.0 if arr[cand] == q else arr[cand] - q
    else:
        if strict:
            var lb = _lower_bound_f64(arr, seg_lo, seg_hi, q)
            var ub = _upper_bound_f64(arr, seg_lo, seg_hi, q)
            var has_lo = lb > seg_lo
            var has_hi = ub < seg_hi
            if not has_lo and not has_hi:
                return -1
            var d_lo = q - arr[lb - 1] if has_lo else Float64.MAX
            var d_hi = arr[ub] - q if has_hi else Float64.MAX
            if has_hi and (not has_lo or d_hi <= d_lo):
                cand = _upper_bound_f64(arr, ub, seg_hi, arr[ub]) - 1
                dist = d_hi
            else:
                cand = lb - 1
                dist = d_lo
        else:
            var ub = _upper_bound_f64(arr, seg_lo, seg_hi, q)
            if ub > seg_lo and arr[ub - 1] == q:
                cand = ub - 1
                dist = Float64(0.0)
            else:
                var has_lo = ub > seg_lo
                var has_hi = ub < seg_hi
                if not has_lo and not has_hi:
                    return -1
                var d_lo = q - arr[ub - 1] if has_lo else Float64.MAX
                var d_hi = arr[ub] - q if has_hi else Float64.MAX
                if has_hi and (not has_lo or d_hi <= d_lo):
                    cand = _upper_bound_f64(arr, ub, seg_hi, arr[ub]) - 1
                    dist = d_hi
                else:
                    cand = ub - 1
                    dist = d_lo
    if has_tol and not (dist <= tol_f64):
        return -1
    return cand


# ---- GPU binary-search kernels --------------------------------------------------------------------------------------

def _asof_search_i64_kernel(l_time_i: Int64, l_valid_i: Int64, l_by_i: Int64, r_time_i: Int64, r_perm_i: Int64,
                            seg_offs_i: Int64, seg_keys_i: Int64, out_idx_i: Int64,
                            nl_i: Int64, n_segs_i: Int64, n_by_i: Int64, flags_i: Int64, tol_i: Int64):
    """One GPU thread per left query row: binary-searches partition segment + Int64 time key."""
    var nl = Int(nl_i)
    var i = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
    if i >= nl:
        return
    var out = _I32P(unsafe_from_address=Int(out_idx_i))
    if Int(l_valid_i) != 0 and _U8P(unsafe_from_address=Int(l_valid_i))[i] == 0:
        out[i] = Int32(-1)
        return
    var n_segs = Int(n_segs_i)
    if n_segs <= 0:
        out[i] = Int32(-1)
        return
    var n_by = Int(n_by_i)
    var seg = 0
    if n_by > 0:
        var q_keys = _I64P(unsafe_from_address=Int(l_by_i) + i * n_by * 8)
        seg = _bsearch_segment_k(_I64P(unsafe_from_address=Int(seg_keys_i)), n_segs, n_by, q_keys)
        if seg < 0:
            out[i] = Int32(-1)
            return
    var offs = _I32P(unsafe_from_address=Int(seg_offs_i))
    var seg_lo = Int(offs[seg])
    var seg_hi = Int(offs[seg + 1])
    var flags = Int(flags_i)
    var direction = flags & 3
    var strict = (flags & 4) != 0
    var has_tol = (flags & 8) != 0
    var q = _I64P(unsafe_from_address=Int(l_time_i))[i]
    var pos = _asof_pick_i64(_I64P(unsafe_from_address=Int(r_time_i)), seg_lo, seg_hi, q, direction, strict,
                             has_tol, tol_i.cast[DType.uint64]())
    if pos < 0:
        out[i] = Int32(-1)
    elif Int(r_perm_i) != 0:
        out[i] = _I32P(unsafe_from_address=Int(r_perm_i))[pos]
    else:
        out[i] = Int32(pos)


def _asof_search_f64_kernel(l_time_i: Int64, l_valid_i: Int64, l_by_i: Int64, r_time_i: Int64, r_perm_i: Int64,
                            seg_offs_i: Int64, seg_keys_i: Int64, out_idx_i: Int64,
                            nl_i: Int64, n_segs_i: Int64, n_by_i: Int64, flags_i: Int64, tol_bits_i: Int64):
    """One GPU thread per left query row: binary-searches partition segment + Float64 time key (CUDA / host GPUs)."""
    comptime if not is_apple_gpu():
        var nl = Int(nl_i)
        var i = Int(block_idx.x) * _BLOCK + Int(thread_idx.x)
        if i >= nl:
            return
        var out = _I32P(unsafe_from_address=Int(out_idx_i))
        if Int(l_valid_i) != 0 and _U8P(unsafe_from_address=Int(l_valid_i))[i] == 0:
            out[i] = Int32(-1)
            return
        var n_segs = Int(n_segs_i)
        if n_segs <= 0:
            out[i] = Int32(-1)
            return
        var n_by = Int(n_by_i)
        var seg = 0
        if n_by > 0:
            var q_keys = _I64P(unsafe_from_address=Int(l_by_i) + i * n_by * 8)
            seg = _bsearch_segment_k(_I64P(unsafe_from_address=Int(seg_keys_i)), n_segs, n_by, q_keys)
            if seg < 0:
                out[i] = Int32(-1)
                return
        var offs = _I32P(unsafe_from_address=Int(seg_offs_i))
        var seg_lo = Int(offs[seg])
        var seg_hi = Int(offs[seg + 1])
        var flags = Int(flags_i)
        var direction = flags & 3
        var strict = (flags & 4) != 0
        var has_tol = (flags & 8) != 0
        var q = _F64P(unsafe_from_address=Int(l_time_i))[i]
        var tol_f = Float64(from_bits=UInt64(tol_bits_i))
        var pos = _asof_pick_f64(_F64P(unsafe_from_address=Int(r_time_i)), seg_lo, seg_hi, q, direction, strict,
                                 has_tol, tol_f)
        if pos < 0:
            out[i] = Int32(-1)
        elif Int(r_perm_i) != 0:
            out[i] = _I32P(unsafe_from_address=Int(r_perm_i))[pos]
        else:
            out[i] = Int32(pos)


# ---- Right-side preparation (sortedness check, radix sort under budget, segment table) ------------------------------

struct _PreparedRight(Movable):
    var n_valid: Int
    var r_time_i64: List[Int64]       # populated when not is_float and (needs_copy or sorted/compacted)
    var r_time_f64: List[Float64]     # populated when is_float
    var r_perm: List[Int32]           # empty when identity (all Nr rows valid and already in order)
    var seg_offs: List[Int32]         # length n_segs + 1
    var seg_keys: List[Int64]         # length n_segs * n_by
    var n_segs: Int
    var was_sorted: Bool
    var fast_meta: Bool
    var text_l_maps: List[List[Int32]]

    def __init__(out self):
        self.n_valid = 0
        self.r_time_i64 = List[Int64]()
        self.r_time_f64 = List[Float64]()
        self.r_perm = List[Int32]()
        self.seg_offs = List[Int32]()
        self.seg_keys = List[Int64]()
        self.n_segs = 0
        self.was_sorted = True
        self.fast_meta = False
        self.text_l_maps = List[List[Int32]]()


def _order_key_list(rt: SharedTable, r_by: List[Int], r_time: Int) -> String:
    var s = String("(")
    for b in range(len(r_by)):
        s += (", " if b > 0 else "") + rt.name(r_by[b])
    if len(r_by) > 0:
        s += ", "
    s += rt.name(r_time) + ")"
    return s


def _prepare_right(lt: SharedTable, rt: SharedTable, l_by: List[Int], r_by: List[Int], r_time: Int,
                   is_float: Bool, r_mul: Int64, require_sorted: Bool, sort_budget: Int,
                   right_label: String) raises -> _PreparedRight:
    var prep = _PreparedRight()
    var nr = rt.rows()
    var n_by = len(r_by)
    if nr == 0:
        for b in range(n_by):
            if rt.kind(r_by[b]) == TEXT:
                prep.text_l_maps.append(List[Int32](length=len(lt._table[].cols[l_by[b]].dict[].words), fill=-1))
            else:
                prep.text_l_maps.append(List[Int32]())
        return prep^
    if nr > Int(Int32.MAX):
        raise Error("ASOF JOIN right side `" + right_label + "` has " + commas(nr) + " rows (exceeds 2,147,483,647 limit)")

    # O(1) metadata fast path: no BY keys, unscaled integer/timestamp/date column with verified ordered_state == 1
    if n_by == 0 and not is_float and r_mul == 1 and rt.ordered_state(r_time) == 1:
        prep.n_valid = nr
        prep.seg_offs.append(Int32(0))
        prep.seg_offs.append(Int32(nr))
        prep.n_segs = 1
        prep.was_sorted = True
        prep.fast_meta = True
        return prep^

    var r_valid = List[UInt8](length=nr, fill=1)
    var r_by_cols = List[List[Int64]]()
    for b in range(n_by):
        var lc = l_by[b]
        var rc = r_by[b]
        var lk = lt.kind(lc)
        var rk = rt.kind(rc)
        var r_map = List[Int32]()
        if rk == TEXT:
            var maps = _text_by_ranks(rt, rc, lt, lc)
            r_map = maps[0].copy()
            prep.text_l_maps.append(maps[1].copy())
        else:
            prep.text_l_maps.append(List[Int32]())
        var mul = Int64(1)
        if (lk == INT or lk == DECIMAL) and (rk == INT or rk == DECIMAL):
            var ls = lt.scale(lc) if lk == DECIMAL else 0
            var rs = rt.scale(rc) if rk == DECIMAL else 0
            mul = _pow10(max(ls, rs) - rs)
        var vals = List[Int64]()
        _extract_by_col(rt, rc, mul, r_map, rk == TEXT, vals, r_valid)
        r_by_cols.append(vals^)

    # Extract right time column and update r_valid for NULL / NaN / scale overflow
    var rt_src_a = Int(rt.values(r_time).unsafe_ptr())
    var rt_val_a = rt._table[].cols[r_time].validity_address()
    var raw_t_i64 = List[Int64]()
    var raw_t_f64 = List[Float64]()
    if is_float:
        raw_t_f64 = List[Float64](length=nr, fill=0.0)
    else:
        raw_t_i64 = List[Int64](length=nr, fill=0)
    var ti_a = Int(raw_t_i64.unsafe_ptr()) if not is_float else 0
    var tf_a = Int(raw_t_f64.unsafe_ptr()) if is_float else 0
    var rv_a = Int(r_valid.unsafe_ptr())
    var tasks = max(1, min(core_count(), ceildiv(nr, 32_768)))
    var r_scale_ovf = List[UInt8](length=tasks, fill=0)
    var r_ovf_a = Int(r_scale_ovf.unsafe_ptr())

    def extract_t(tid: Int) {imm}:
        var lo = nr * tid // tasks
        var hi = nr * (tid + 1) // tasks
        var sp = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=rt_src_a)
        var vp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=rv_a)
        var ip = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=ti_a)
        var fp = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=tf_a)
        for i in range(lo, hi):
            if vp[i] == 0:
                continue
            if rt_val_a != 0 and ((UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=rt_val_a)[i >> 3] >> UInt8(i & 7)) & 1) == 0:
                vp[i] = 0
                continue
            var raw = sp[i]
            if is_float:
                var fx = Float64(from_bits=UInt64(raw))
                if fx != fx:
                    vp[i] = 0
                    continue
                fp[i] = 0.0 if fx == 0.0 else fx
            elif r_mul != 1:
                var sc = _scale_ok(raw, r_mul)
                if not sc[0]:
                    UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=r_ovf_a)[tid] = 1
                    vp[i] = 0
                    continue
                ip[i] = sc[1]
            else:
                ip[i] = raw

    if tasks == 1:
        extract_t(0)
    else:
        par_n(extract_t, tasks, tasks)
    for tid in range(tasks):
        if r_scale_ovf[tid] != 0:
            raise Error("ASOF JOIN: scaling right time column `" + rt.name(r_time) + "` overflows 64-bit DECIMAL")
    _ = r_scale_ovf^

    # Compact valid right row indices (single sequential scan preserves original row order)
    var valid_rows = List[Int]()
    valid_rows.reserve(nr)
    for i in range(nr):
        if r_valid[i] != 0:
            valid_rows.append(i)
    _ = r_valid^
    var nv = len(valid_rows)
    prep.n_valid = nv
    if nv == 0:
        _ = raw_t_i64^
        _ = raw_t_f64^
        return prep^

    # Parallel adjacent-row check on valid_rows[0..nv): non-decreasing by (r_by_cols[0..n_by), r_time)
    var by_ptrs = List[Int]()
    for b in range(n_by):
        by_ptrs.append(Int(r_by_cols[b].unsafe_ptr()))
    var bp_a = Int(by_ptrs.unsafe_ptr()) if n_by > 0 else 0
    var vr_a = Int(valid_rows.unsafe_ptr())
    var otasks = max(1, min(core_count(), ceildiv(max(nv - 1, 1), 32_768)))
    var bad_flags = List[UInt8](length=otasks, fill=0)
    var bf_a = Int(bad_flags.unsafe_ptr())

    def check_ord(tid: Int) {imm}:
        if nv <= 1:
            return
        var lo = 1 + (nv - 1) * tid // otasks
        var hi = 1 + (nv - 1) * (tid + 1) // otasks
        var vr = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=vr_a)
        var bp = UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=bp_a)
        var ip = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=ti_a)
        var fp = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=tf_a)
        for j in range(lo, hi):
            var r0 = vr[j - 1]
            var r1 = vr[j]
            var cmp = 0
            for b in range(n_by):
                var col_p = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=bp[b])
                var a = col_p[r0]
                var c = col_p[r1]
                if a < c:
                    cmp = -1
                    break
                if a > c:
                    cmp = 1
                    break
            if cmp > 0:
                UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=bf_a)[tid] = 1
                return
            if cmp == 0:
                if is_float:
                    if fp[r0] > fp[r1]:
                        UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=bf_a)[tid] = 1
                        return
                else:
                    if ip[r0] > ip[r1]:
                        UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=bf_a)[tid] = 1
                        return

    if otasks == 1:
        check_ord(0)
    else:
        par_n(check_ord, otasks, otasks)
    var is_sorted = True
    for tid in range(otasks):
        if bad_flags[tid] != 0:
            is_sorted = False
            break
    _ = bad_flags^
    _ = by_ptrs^
    prep.was_sorted = is_sorted

    if not is_sorted:
        var key_desc = _order_key_list(rt, r_by, r_time)
        if require_sorted:
            raise Error("ASOF JOIN right side `" + right_label + "` is not sorted by " + key_desc +
                        "; hint: pre-sort `" + right_label + "` with `ORDER BY " + key_desc + "` or pass require_sorted=False")
        var needed = nv * PERM_BYTES_PER_ROW
        var eff_budget = sort_budget if sort_budget > 0 else JOIN_BUDGET_BYTES
        if needed > eff_budget:
            raise Error("ASOF JOIN right side `" + right_label + "` (" + commas(nv) + " valid rows) is not sorted by " + key_desc +
                        " and sorting needs " + commas(needed) + " bytes, past the " + commas(eff_budget) +
                        "-byte sort budget; hint: pre-sort `" + right_label + "` with `ORDER BY " + key_desc + "` or raise join_budget")
        # Stable LSD radix sort from least-significant key (r_time) to most-significant BY key — zero hash tables!
        var aligned = List[Int64](length=nv, fill=0)
        if is_float:
            for j in range(nv):
                aligned[j] = float_key(Int64(raw_t_f64[valid_rows[j]].to_bits()))
        else:
            for j in range(nv):
                aligned[j] = raw_t_i64[valid_rows[j]]
        valid_rows = _radix_order(aligned, valid_rows, False)
        var b = n_by - 1
        while b >= 0:
            ref bcol = r_by_cols[b]
            for j in range(nv):
                aligned[j] = bcol[valid_rows[j]]
            valid_rows = _radix_order(aligned, valid_rows, False)
            b -= 1
        _ = aligned^
    elif n_by == 0 and nv == nr and not is_float and r_mul == 1:
        # Cache verified sortedness on the column so subsequent ASOF joins hit the O(1) fast path!
        rt._table[].cols[r_time].ordered_rows = nr
        prep.seg_offs.append(Int32(0))
        prep.seg_offs.append(Int32(nr))
        prep.n_segs = 1
        _ = valid_rows^
        _ = raw_t_i64^
        _ = raw_t_f64^
        _ = r_by_cols^
        return prep^

    # Materialize contiguous sorted r_time + r_perm (when not identity) and build segment table (seg_offs, seg_keys)
    var identity = is_sorted and nv == nr
    if not identity:
        prep.r_perm = List[Int32](length=nv, fill=0)
        for j in range(nv):
            prep.r_perm[j] = Int32(valid_rows[j])
    if is_float:
        if identity:
            prep.r_time_f64 = raw_t_f64^
        else:
            prep.r_time_f64 = List[Float64](length=nv, fill=0.0)
            for j in range(nv):
                prep.r_time_f64[j] = raw_t_f64[valid_rows[j]]
            _ = raw_t_f64^
    else:
        if identity:
            prep.r_time_i64 = raw_t_i64^
        else:
            prep.r_time_i64 = List[Int64](length=nv, fill=0)
            for j in range(nv):
                prep.r_time_i64[j] = raw_t_i64[valid_rows[j]]
            _ = raw_t_i64^

    if n_by == 0:
        prep.seg_offs.append(Int32(0))
        prep.seg_offs.append(Int32(nv))
        prep.n_segs = 1
    else:
        prep.seg_offs.append(Int32(0))
        var r0 = valid_rows[0]
        for b in range(n_by):
            prep.seg_keys.append(r_by_cols[b][r0])
        for j in range(1, nv):
            var prev_r = valid_rows[j - 1]
            var cur_r = valid_rows[j]
            var same = True
            for b in range(n_by):
                if r_by_cols[b][prev_r] != r_by_cols[b][cur_r]:
                    same = False
                    break
            if not same:
                prep.seg_offs.append(Int32(j))
                for b in range(n_by):
                    prep.seg_keys.append(r_by_cols[b][cur_r])
        prep.seg_offs.append(Int32(nv))
        prep.n_segs = len(prep.seg_offs) - 1
    _ = valid_rows^
    _ = r_by_cols^
    return prep^


# ---- Left-side query preparation & execution (GPU or parallel CPU) --------------------------------------------------

def _run_search(l_time_i64_a: Int, l_time_f64_a: Int, is_float: Bool, l_valid: List[UInt8], has_l_valid: Bool,
                l_by_flat: List[Int64], n_by: Int, nl: Int, r_time_i64_a: Int, r_time_f64_a: Int, nv: Int,
                prep: _PreparedRight, direction: Int, strict: Bool, has_tol: Bool, tol_i64: Int64, tol_f64: Float64,
                device: Int, threads: Int, mut matches: AsofMatches) raises:
    matches.r_idx = List[Int32](length=nl, fill=-1)
    if nl == 0 or nv == 0 or prep.n_segs == 0:
        if device == GPU:
            comptime if HAS_GPU:
                if not gpu_available():
                    raise Error(NO_GPU_MESSAGE)
            else:
                raise Error(NO_GPU_MESSAGE)
        return
    var flags = (direction & 3) | (4 if strict else 0) | (8 if has_tol else 0)
    var try_gpu = False
    if device == GPU:
        comptime if HAS_GPU:
            if not gpu_available():
                raise Error(NO_GPU_MESSAGE)
            if is_float and is_apple_gpu():
                matches.gpu_why = "FLOAT ASOF keys run on the CPU on Apple Metal"
            else:
                try_gpu = True
        else:
            raise Error(NO_GPU_MESSAGE)
    elif device == AUTO:
        comptime if HAS_GPU:
            if gpu_available() and nl >= ASOF_GPU_MIN_ROWS and not (is_float and is_apple_gpu()):
                try_gpu = True
            elif not gpu_available():
                matches.gpu_why = "no GPU found"
            elif is_float and is_apple_gpu():
                matches.gpu_why = "FLOAT ASOF keys run on the CPU on Apple Metal"
            else:
                matches.gpu_why = "left side has " + commas(nl) + " rows, under the " + commas(ASOF_GPU_MIN_ROWS) + " AUTO runs on the GPU"
        else:
            matches.gpu_why = NO_GPU_MESSAGE

    if try_gpu:
        comptime if HAS_GPU:
            var ctx = DeviceContext()
            var lv_buf = ctx.enqueue_create_buffer[DType.uint8](max(len(l_valid), 1))
            if has_l_valid and len(l_valid) > 0:
                ctx.enqueue_copy(dst_buf=lv_buf, src_ptr=l_valid.unsafe_ptr())
            var lby_buf = ctx.enqueue_create_buffer[DType.int64](max(len(l_by_flat), 1))
            if len(l_by_flat) > 0:
                ctx.enqueue_copy(dst_buf=lby_buf, src_ptr=l_by_flat.unsafe_ptr())
            var rperm_buf = ctx.enqueue_create_buffer[DType.int32](max(len(prep.r_perm), 1))
            if len(prep.r_perm) > 0:
                ctx.enqueue_copy(dst_buf=rperm_buf, src_ptr=prep.r_perm.unsafe_ptr())
            var soffs_buf = ctx.enqueue_create_buffer[DType.int32](max(len(prep.seg_offs), 1))
            ctx.enqueue_copy(dst_buf=soffs_buf, src_ptr=prep.seg_offs.unsafe_ptr())
            var skeys_buf = ctx.enqueue_create_buffer[DType.int64](max(len(prep.seg_keys), 1))
            if len(prep.seg_keys) > 0:
                ctx.enqueue_copy(dst_buf=skeys_buf, src_ptr=prep.seg_keys.unsafe_ptr())
            var out_buf = ctx.enqueue_create_buffer[DType.int32](max(nl, 1))
            var lv_dev = Int64(Int(lv_buf.unsafe_ptr())) if has_l_valid else Int64(0)
            var lby_dev = Int64(Int(lby_buf.unsafe_ptr())) if n_by > 0 else Int64(0)
            var rp_dev = Int64(Int(rperm_buf.unsafe_ptr())) if len(prep.r_perm) > 0 else Int64(0)
            var so_dev = Int64(Int(soffs_buf.unsafe_ptr()))
            var sk_dev = Int64(Int(skeys_buf.unsafe_ptr())) if len(prep.seg_keys) > 0 else Int64(0)
            var out_dev = Int64(Int(out_buf.unsafe_ptr()))
            if is_float:
                var lt_buf = ctx.enqueue_create_buffer[DType.float64](max(nl, 1))
                ctx.enqueue_copy(dst_buf=lt_buf, src_ptr=UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=l_time_f64_a))
                var rt_buf = ctx.enqueue_create_buffer[DType.float64](max(nv, 1))
                ctx.enqueue_copy(dst_buf=rt_buf, src_ptr=UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=r_time_f64_a))
                ctx.enqueue_function[_asof_search_f64_kernel](
                    Int64(Int(lt_buf.unsafe_ptr())), lv_dev, lby_dev, Int64(Int(rt_buf.unsafe_ptr())), rp_dev,
                    so_dev, sk_dev, out_dev, Int64(nl), Int64(prep.n_segs), Int64(n_by), Int64(flags),
                    Int64(tol_f64.to_bits()), grid_dim=ceildiv(nl, _BLOCK), block_dim=_BLOCK)
                ctx.enqueue_copy(dst_ptr=matches.r_idx.unsafe_ptr(), src_buf=out_buf)
                ctx.synchronize()
                _ = lt_buf^
                _ = rt_buf^
            else:
                var lt_buf = ctx.enqueue_create_buffer[DType.int64](max(nl, 1))
                ctx.enqueue_copy(dst_buf=lt_buf, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=l_time_i64_a))
                var rt_buf = ctx.enqueue_create_buffer[DType.int64](max(nv, 1))
                ctx.enqueue_copy(dst_buf=rt_buf, src_ptr=UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=r_time_i64_a))
                ctx.enqueue_function[_asof_search_i64_kernel](
                    Int64(Int(lt_buf.unsafe_ptr())), lv_dev, lby_dev, Int64(Int(rt_buf.unsafe_ptr())), rp_dev,
                    so_dev, sk_dev, out_dev, Int64(nl), Int64(prep.n_segs), Int64(n_by), Int64(flags),
                    tol_i64, grid_dim=ceildiv(nl, _BLOCK), block_dim=_BLOCK)
                ctx.enqueue_copy(dst_ptr=matches.r_idx.unsafe_ptr(), src_buf=out_buf)
                ctx.synchronize()
                _ = lt_buf^
                _ = rt_buf^
            _ = lv_buf^
            _ = lby_buf^
            _ = rperm_buf^
            _ = soffs_buf^
            _ = skeys_buf^
            _ = out_buf^
            matches.used_gpu = True

    if not matches.used_gpu:
        var n_workers = threads if threads > 0 else core_count()
        var tasks = max(1, min(n_workers, ceildiv(nl, 8_192)))
        var lv_a = Int(l_valid.unsafe_ptr()) if has_l_valid and len(l_valid) > 0 else 0
        var lby_a = Int(l_by_flat.unsafe_ptr()) if len(l_by_flat) > 0 else 0
        var rp_a = Int(prep.r_perm.unsafe_ptr()) if len(prep.r_perm) > 0 else 0
        var so_a = Int(prep.seg_offs.unsafe_ptr())
        var sk_a = Int(prep.seg_keys.unsafe_ptr()) if len(prep.seg_keys) > 0 else 0
        var out_a = Int(matches.r_idx.unsafe_ptr())
        var n_segs = prep.n_segs
        var tol_u64 = tol_i64.cast[DType.uint64]()

        def cpu_work(tid: Int) {imm}:
            var lo = nl * tid // tasks
            var hi = nl * (tid + 1) // tasks
            var out = _I32P(unsafe_from_address=out_a)
            if n_segs <= 0:
                for i in range(lo, hi):
                    out[i] = Int32(-1)
                return
            var offs = _I32P(unsafe_from_address=so_a)
            for i in range(lo, hi):
                if lv_a != 0 and _U8P(unsafe_from_address=lv_a)[i] == 0:
                    out[i] = Int32(-1)
                    continue
                var seg = 0
                if n_by > 0:
                    seg = _bsearch_segment_k(_I64P(unsafe_from_address=sk_a), n_segs, n_by,
                                             _I64P(unsafe_from_address=lby_a + i * n_by * 8))
                    if seg < 0:
                        out[i] = Int32(-1)
                        continue
                var seg_lo = Int(offs[seg])
                var seg_hi = Int(offs[seg + 1])
                var pos: Int
                if is_float:
                    var qf = _F64P(unsafe_from_address=l_time_f64_a)[i]
                    pos = _asof_pick_f64(_F64P(unsafe_from_address=r_time_f64_a), seg_lo, seg_hi, qf,
                                         direction, strict, has_tol, tol_f64)
                else:
                    var qi = _I64P(unsafe_from_address=l_time_i64_a)[i]
                    pos = _asof_pick_i64(_I64P(unsafe_from_address=r_time_i64_a), seg_lo, seg_hi, qi,
                                         direction, strict, has_tol, tol_u64)
                if pos < 0:
                    out[i] = Int32(-1)
                elif rp_a != 0:
                    out[i] = _I32P(unsafe_from_address=rp_a)[pos]
                else:
                    out[i] = Int32(pos)

        if tasks == 1:
            cpu_work(0)
        else:
            par_n(cpu_work, tasks, tasks)

    var cnt = 0
    for i in range(nl):
        if matches.r_idx[i] >= 0:
            cnt += 1
    matches.matched = cnt
    _ = l_valid
    _ = l_by_flat


def asof_match(left: SharedTable, right: SharedTable, spec: AsofSpec, device: Int = AUTO,
               sort_budget: Int = JOIN_BUDGET_BYTES, threads: Int = 0,
               right_label: String = "right") raises -> AsofMatches:
    """Computes the ASOF match index (`r_idx[i]` in `0 .. right.rows() - 1`, or `-1`) for every row of `left`."""
    if len(spec.l_by) != len(spec.r_by):
        raise Error("ASOF JOIN BY: " + String(len(spec.l_by)) + " left key(s) vs " + String(len(spec.r_by)) + " right key(s)")
    if spec.direction < ASOF_BACKWARD or spec.direction > ASOF_NEAREST:
        raise Error("ASOF JOIN: invalid direction " + String(spec.direction))
    var n_by = len(spec.l_by)
    for b in range(n_by):
        _check_by_pair(left, spec.l_by[b], right, spec.r_by[b])
    var tk = _check_time_pair(left, spec.l_time, right, spec.r_time)
    var is_float = tk[0]
    var l_mul = tk[1]
    var r_mul = tk[2]
    if spec.has_tol:
        if is_float:
            if not (spec.tol_f64 >= 0.0) or (spec.tol_f64 - spec.tol_f64 != 0.0):
                raise Error("ASOF JOIN TOLERANCE must be finite and non-negative")
        elif spec.tol_i64 < 0:
            raise Error("ASOF JOIN TOLERANCE must be non-negative")

    var matches = AsofMatches()
    var nl = left.rows()
    if nl == 0:
        return matches^
    var prep = _prepare_right(left, right, spec.l_by, spec.r_by, spec.r_time, is_float, r_mul,
                              spec.require_sorted, sort_budget, right_label)
    matches.sorted_right = prep.was_sorted
    matches.fast_meta = prep.fast_meta
    if prep.n_valid == 0:
        matches.r_idx = List[Int32](length=nl, fill=-1)
        return matches^

    # Prepare left query keys and validity
    var lt_val_a = left._table[].cols[spec.l_time].validity_address()
    var fast_left_i64 = n_by == 0 and not is_float and l_mul == 1 and lt_val_a == 0
    var l_valid = List[UInt8]()
    var has_l_valid = not fast_left_i64
    var l_by_flat = List[Int64]()
    var l_time_i64 = List[Int64]()
    var l_time_f64 = List[Float64]()

    if not fast_left_i64:
        l_valid = List[UInt8](length=nl, fill=1)
        if n_by > 0:
            var l_by_cols = List[List[Int64]]()
            for b in range(n_by):
                var lc = spec.l_by[b]
                var rc = spec.r_by[b]
                var lk = left.kind(lc)
                var rk = right.kind(rc)
                var mul = Int64(1)
                if (lk == INT or lk == DECIMAL) and (rk == INT or rk == DECIMAL):
                    var ls = left.scale(lc) if lk == DECIMAL else 0
                    var rs = right.scale(rc) if rk == DECIMAL else 0
                    mul = _pow10(max(ls, rs) - ls)
                var vals = List[Int64]()
                _extract_by_col(left, lc, mul, prep.text_l_maps[b], lk == TEXT, vals, l_valid)
                l_by_cols.append(vals^)
            l_by_flat = List[Int64](length=nl * n_by, fill=0)
            for b in range(n_by):
                ref bc = l_by_cols[b]
                for i in range(nl):
                    l_by_flat[i * n_by + b] = bc[i]
            _ = l_by_cols^

        var lt_src_a = Int(left.values(spec.l_time).unsafe_ptr())
        if is_float:
            l_time_f64 = List[Float64](length=nl, fill=0.0)
        elif l_mul != 1:
            l_time_i64 = List[Int64](length=nl, fill=0)
        var lti_a = Int(l_time_i64.unsafe_ptr()) if len(l_time_i64) > 0 else 0
        var ltf_a = Int(l_time_f64.unsafe_ptr()) if len(l_time_f64) > 0 else 0
        var lv_a = Int(l_valid.unsafe_ptr())
        var n_workers = threads if threads > 0 else core_count()
        var tasks = max(1, min(n_workers, ceildiv(nl, 32_768)))
        var l_scale_ovf = List[UInt8](length=tasks, fill=0)
        var l_ovf_a = Int(l_scale_ovf.unsafe_ptr())

        def prep_l(tid: Int) {imm}:
            var lo = nl * tid // tasks
            var hi = nl * (tid + 1) // tasks
            var sp = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=lt_src_a)
            var vp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=lv_a)
            var ip = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=lti_a)
            var fp = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=ltf_a)
            for i in range(lo, hi):
                if vp[i] == 0:
                    continue
                if lt_val_a != 0 and ((UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=lt_val_a)[i >> 3] >> UInt8(i & 7)) & 1) == 0:
                    vp[i] = 0
                    continue
                var raw = sp[i]
                if is_float:
                    var fx = Float64(from_bits=UInt64(raw))
                    if fx != fx:
                        vp[i] = 0
                        continue
                    fp[i] = 0.0 if fx == 0.0 else fx
                elif l_mul != 1:
                    var sc = _scale_ok(raw, l_mul)
                    if not sc[0]:
                        UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=l_ovf_a)[tid] = 1
                        vp[i] = 0
                        continue
                    ip[i] = sc[1]

        if tasks == 1:
            prep_l(0)
        else:
            par_n(prep_l, tasks, tasks)
        for tid in range(tasks):
            if l_scale_ovf[tid] != 0:
                raise Error("ASOF JOIN: scaling left time column `" + left.name(spec.l_time) + "` overflows 64-bit DECIMAL")
        _ = l_scale_ovf^

    var l_i64_addr = Int(l_time_i64.unsafe_ptr()) if len(l_time_i64) > 0 else Int(left.values(spec.l_time).unsafe_ptr())
    var l_f64_addr = Int(l_time_f64.unsafe_ptr()) if len(l_time_f64) > 0 else 0
    var r_i64_addr = Int(prep.r_time_i64.unsafe_ptr()) if len(prep.r_time_i64) > 0 else Int(right.values(spec.r_time).unsafe_ptr())
    var r_f64_addr = Int(prep.r_time_f64.unsafe_ptr()) if len(prep.r_time_f64) > 0 else 0

    _run_search(l_i64_addr, l_f64_addr, is_float, l_valid, has_l_valid, l_by_flat, n_by, nl,
                r_i64_addr, r_f64_addr, prep.n_valid, prep, spec.direction, spec.strict,
                spec.has_tol, spec.tol_i64, spec.tol_f64, device, threads, matches)
    _ = l_time_i64^
    _ = l_time_f64^
    _ = l_valid^
    _ = l_by_flat^
    _ = prep^
    return matches^


# ---- Parallel column gather (every ColumnKind including VECTOR, preserving left sortedness) -------------------------

def _gather_col_indexed(src_t: SharedTable, src_c: Int, name: String, row_idx: List[Int32],
                        preserve_order: Bool, threads: Int) -> Column:
    """Gathers `row_idx[0..m)` (`-1` -> `NULL`) from `src_t.cols[src_c]` into a new `Column`."""
    ref src = src_t._table[].cols[src_c]
    var m = len(row_idx)
    var dst = Column(name, src.kind, src.scale, src.dim)
    if src.kind == TEXT:
        dst.dict = src.dict
    if m == 0:
        return dst^

    dst.values = List[Int64](length=m, fill=0)
    var has_wide = len(src.high) > 0
    if has_wide:
        dst.high = List[Int64](length=m, fill=0)
    var is_vec = src.kind == VECTOR
    var dim = src.dim
    var has_v64 = is_vec and len(src.vecs64) > 0
    if is_vec:
        dst.vecs = List[Float32](length=m * dim, fill=0)
        if has_v64:
            dst.vecs64 = List[Float64](length=m * dim, fill=0.0)

    var src_val_a = src.validity_address()
    var idx_a = Int(row_idx.unsafe_ptr())
    var sv_a = Int(src.values.unsafe_ptr())
    var dv_a = Int(dst.values.unsafe_ptr())
    var sh_a = Int(src.high.unsafe_ptr()) if has_wide else 0
    var dh_a = Int(dst.high.unsafe_ptr()) if has_wide else 0
    var sf_a = Int(src.vecs.unsafe_ptr()) if is_vec else 0
    var df_a = Int(dst.vecs.unsafe_ptr()) if is_vec else 0
    var sd_a = Int(src.vecs64.unsafe_ptr()) if has_v64 else 0
    var dd_a = Int(dst.vecs64.unsafe_ptr()) if has_v64 else 0

    var n_bytes = ceildiv(m, 8)
    var bm = List[UInt8](length=n_bytes, fill=0xFF)
    var bm_a = Int(bm.unsafe_ptr())
    var n_workers = threads if threads > 0 else core_count()
    # Align chunks to 8-row byte boundaries so concurrent workers never touch the same validity byte!
    var n_blocks = n_bytes
    var tasks = max(1, min(n_workers, ceildiv(n_blocks, 2_048)))
    var null_counts = List[Int](length=tasks, fill=0)
    var nc_a = Int(null_counts.unsafe_ptr())

    def gather_work(tid: Int) {imm}:
        var b_lo = n_blocks * tid // tasks
        var b_hi = n_blocks * (tid + 1) // tasks
        var r_lo = b_lo * 8
        var r_hi = min(b_hi * 8, m)
        var ip = UnsafePointer[Int32, MutAnyOrigin](unsafe_from_address=idx_a)
        var sv = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=sv_a)
        var dv = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=dv_a)
        var sh = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=sh_a)
        var dh = UnsafePointer[Int64, MutAnyOrigin](unsafe_from_address=dh_a)
        var sf = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=sf_a)
        var df = UnsafePointer[Float32, MutAnyOrigin](unsafe_from_address=df_a)
        var sd = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=sd_a)
        var dd = UnsafePointer[Float64, MutAnyOrigin](unsafe_from_address=dd_a)
        var bmp = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=bm_a)
        var local_nulls = 0
        for o in range(r_lo, r_hi):
            var r = Int(ip[o])
            var valid = r >= 0
            if valid and src_val_a != 0:
                valid = ((UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=src_val_a)[r >> 3] >> UInt8(r & 7)) & 1) != 0
            if not valid:
                bmp[o >> 3] &= ~(UInt8(1) << UInt8(o & 7))
                local_nulls += 1
                continue
            dv[o] = sv[r]
            if has_wide:
                dh[o] = sh[r]
            if is_vec:
                var s_off = r * dim
                var d_off = o * dim
                for d in range(dim):
                    df[d_off + d] = sf[s_off + d]
                if has_v64:
                    for d in range(dim):
                        dd[d_off + d] = sd[s_off + d]
        UnsafePointer[Int, MutAnyOrigin](unsafe_from_address=nc_a)[tid] = local_nulls

    if tasks == 1:
        gather_work(0)
    else:
        par_n(gather_work, tasks, tasks)

    var total_nulls = 0
    for tid in range(tasks):
        total_nulls += null_counts[tid]
    _ = null_counts^
    _ = row_idx
    if total_nulls > 0:
        # Clear trailing padding bits in the last byte cleanly
        var rem = m & 7
        if rem != 0:
            bm[n_bytes - 1] |= ~((UInt8(1) << UInt8(rem)) - 1)
        dst.validity = bm^
        dst.nulls = total_nulls
        dst.ordered_rows = -1
    else:
        _ = bm^
        if preserve_order and src_t.ordered_state(src_c) == 1:
            dst.ordered_rows = m
    return dst^


def gather_asof(left: SharedTable, right: SharedTable, l_cols: List[Int], r_cols: List[Int],
                out_names: List[String], matches: AsofMatches, left_outer: Bool, threads: Int = 0) raises -> Table:
    """Materializes `l_cols` from `left` and `r_cols` from `right` according to `matches` (`LEFT` or `INNER`)."""
    if len(out_names) != len(l_cols) + len(r_cols):
        raise Error("gather_asof: " + String(len(out_names)) + " output names for " +
                    String(len(l_cols) + len(r_cols)) + " columns")
    var nl = left.rows()
    check_row_id_limit(nl, "asof join")
    var l_idx = List[Int32]()
    var r_idx = List[Int32]()
    if left_outer:
        l_idx = List[Int32](length=nl, fill=0)
        for i in range(nl):
            l_idx[i] = Int32(i)
        r_idx = matches.r_idx.copy()
    else:
        l_idx.reserve(matches.matched)
        r_idx.reserve(matches.matched)
        for i in range(nl):
            var mr = matches.r_idx[i]
            if mr >= 0:
                l_idx.append(Int32(i))
                r_idx.append(mr)
    var out = Table()
    var at = 0
    for c in l_cols:
        var col = _gather_col_indexed(left, c, out_names[at], l_idx, True, threads)
        out.by_name[out_names[at]] = len(out.cols)
        out.cols.append(col^)
        at += 1
    for c in r_cols:
        var col = _gather_col_indexed(right, c, out_names[at], r_idx, False, threads)
        out.by_name[out_names[at]] = len(out.cols)
        out.cols.append(col^)
        at += 1
    _ = l_idx^
    _ = r_idx^
    return out^


def default_asof_names(left: SharedTable, right: SharedTable, l_cols: List[Int], r_cols: List[Int]) -> List[String]:
    var out = List[String]()
    for c in l_cols:
        out.append(left.name(c))
    for c in r_cols:
        var nm = right.name(c)
        var clash = False
        for existing in out:
            if existing == nm:
                clash = True
                break
        if clash:
            var k = 1
            var cand = nm + "_" + String(k)
            while True:
                var taken = False
                for existing in out:
                    if existing == cand:
                        taken = True
                        break
                if not taken:
                    break
                k += 1
                cand = nm + "_" + String(k)
            out.append(cand)
        else:
            out.append(nm)
    return out^


def asof_join(left: SharedTable, right: SharedTable, spec: AsofSpec,
              var l_cols: List[Int] = List[Int](), var r_cols: List[Int] = List[Int](),
              var out_names: List[String] = List[String](), device: Int = AUTO,
              sort_budget: Int = JOIN_BUDGET_BYTES, threads: Int = 0) raises -> Table:
    """End-to-end `ASOF JOIN` returning a `Table` (carries every column of `left` and `right` when `l_cols`/`r_cols` are empty)."""
    if len(l_cols) == 0 and len(r_cols) == 0 and len(out_names) == 0:
        for c in range(left.columns()):
            l_cols.append(c)
        for c in range(right.columns()):
            r_cols.append(c)
    if len(out_names) == 0:
        out_names = default_asof_names(left, right, l_cols, r_cols)
    var matches = asof_match(left, right, spec, device=device, sort_budget=sort_budget, threads=threads)
    return gather_asof(left, right, l_cols, r_cols, out_names, matches, spec.left_outer, threads=threads)


# ---- Unit 3: `delta_timestamps` observation/action horizon gather (`asof_windows`) ----------------------------------

def asof_windows(spine: SharedTable, source: SharedTable, deltas_s: List[Float64],
                 l_time: Int, r_time: Int, var l_by: List[Int] = List[Int](), var r_by: List[Int] = List[Int](),
                 var r_cols: List[Int] = List[Int](), direction: Int = ASOF_BACKWARD,
                 has_tol: Bool = False, tol_s: Float64 = 0.0, require_sorted: Bool = False,
                 allow_missing: Bool = False, device: Int = AUTO,
                 sort_budget: Int = JOIN_BUDGET_BYTES, threads: Int = 0) raises -> Table:
    """Expands `spine` (`N` anchor rows) across `K = len(deltas_s)` horizon offsets (in seconds, e.g. `[-0.2, -0.1, 0.0]`),
    clamping each target `t + delta` into its partition's `[ep_min, ep_max]` timestamp range in `source` (LeRobot's rule)
    and gathering `r_cols` (default: all non-BY/non-time columns of `source`, or all columns if none remain) in `(anchor_row, step)`
    order (`N * K` rows).

    Output schema:
      - `anchor_row` (`INT`: `0 .. N - 1`)
      - each `l_by` column from `spine`
      - `anchor_timestamp` (`spine`'s time column)
      - `step` (`INT`: `0 .. K - 1`)
      - `query_timestamp` (clamped target timestamp, same kind/scale as `source`'s time column)
      - `matched_timestamp` (`source`'s matched timestamp)
      - `is_pad` (`BOOL`: True when unclamped `t + delta` fell outside `[ep_min, ep_max]` or exceeded `tol_s`)
      - gathered `source` columns (`r_cols`, including `VECTOR(D)` columns laid out contiguously as `[N, K, D]`).
    """
    if len(l_by) != len(r_by):
        raise Error("asof_windows: " + String(len(l_by)) + " spine BY key(s) vs " + String(len(r_by)) + " source BY key(s)")
    if direction < ASOF_BACKWARD or direction > ASOF_NEAREST:
        raise Error("asof_windows: invalid direction " + String(direction))
    var k_steps = len(deltas_s)
    if k_steps == 0:
        raise Error("asof_windows: delta_timestamps must have at least 1 offset")
    for k in range(k_steps):
        var d = deltas_s[k]
        if d != d or (d - d != 0.0):
            raise Error("asof_windows: delta_timestamps[" + String(k) + "] must be finite")
    if has_tol and (not (tol_s >= 0.0) or (tol_s - tol_s != 0.0)):
        raise Error("asof_windows: tolerance must be finite and non-negative")

    var n_by = len(l_by)
    for b in range(n_by):
        _check_by_pair(spine, l_by[b], source, r_by[b])
    var tk = _check_time_pair(spine, l_time, source, r_time)
    var is_float = tk[0]
    var l_mul = tk[1]
    var r_mul = tk[2]
    var lk_t = spine.kind(l_time)
    var rk_t = source.kind(r_time)
    var time_kind = DECIMAL if (lk_t == DECIMAL or rk_t == DECIMAL) else rk_t
    var time_scale = max(spine.scale(l_time) if lk_t == DECIMAL else 0,
                         source.scale(r_time) if rk_t == DECIMAL else 0) if time_kind == DECIMAL else source.scale(r_time)

    # Convert deltas_s (seconds) and tol_s into the time column's native units
    var deltas_i64 = List[Int64](length=k_steps, fill=0)
    var tol_i64 = Int64(0)
    if not is_float:
        var unit_per_sec = Float64(1.0)
        if time_kind == TIMESTAMP:
            unit_per_sec = 1e9
        elif time_kind == DATE:
            unit_per_sec = 1.0 / 86400.0
        elif time_kind == DECIMAL:
            unit_per_sec = Float64(_pow10(time_scale))
        for k in range(k_steps):
            var scaled = deltas_s[k] * unit_per_sec
            var mag = scaled if scaled >= 0.0 else -scaled
            if not (mag < 9.223372e18):
                raise Error("asof_windows: delta_timestamps[" + String(k) + "] overflows int64 time units")
            deltas_i64[k] = Int64(scaled + 0.5) if scaled >= 0.0 else Int64(scaled - 0.5)
        if has_tol:
            var scaled_tol = tol_s * unit_per_sec
            if not (scaled_tol >= 0.0 and scaled_tol < 9.223372e18):
                raise Error("asof_windows: tolerance overflows int64 time units")
            tol_i64 = Int64(scaled_tol + 0.5)

    if len(r_cols) == 0:
        for c in range(source.columns()):
            var skip = c == r_time
            for b in range(n_by):
                if r_by[b] == c:
                    skip = True
            if not skip:
                r_cols.append(c)
        if len(r_cols) == 0:
            for c in range(source.columns()):
                r_cols.append(c)
    else:
        for c in r_cols:
            if c < 0 or c >= source.columns():
                raise Error("asof_windows: source column index " + String(c) + " is out of range")

    var nl = spine.rows()
    var nk = nl * k_steps
    var prep = _prepare_right(spine, source, l_by, r_by, r_time, is_float, r_mul, require_sorted, sort_budget, "source")
    if nl > 0 and prep.n_valid == 0 and not allow_missing:
        raise Error("asof_windows: source table has no valid rows to sample horizons from")

    # Resolve spine BY keys and anchor timestamps
    var s_valid = List[UInt8](length=nl, fill=1)
    var l_by_cols = List[List[Int64]]()
    for b in range(n_by):
        var lc = l_by[b]
        var rc = r_by[b]
        var lk = spine.kind(lc)
        var rk = source.kind(rc)
        var mul = Int64(1)
        if (lk == INT or lk == DECIMAL) and (rk == INT or rk == DECIMAL):
            var ls = spine.scale(lc) if lk == DECIMAL else 0
            var rs = source.scale(rc) if rk == DECIMAL else 0
            mul = _pow10(max(ls, rs) - ls)
        var vals = List[Int64]()
        _extract_by_col(spine, lc, mul, prep.text_l_maps[b], lk == TEXT, vals, s_valid)
        l_by_cols.append(vals^)

    var st_val_a = spine._table[].cols[l_time].validity_address()
    var st_src = spine.values(l_time).unsafe_ptr()
    var anchor_i64 = List[Int64](length=nl, fill=0)
    var anchor_f64 = List[Float64](length=nl, fill=0.0)
    for i in range(nl):
        if s_valid[i] == 0:
            continue
        if st_val_a != 0 and ((UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=st_val_a)[i >> 3] >> UInt8(i & 7)) & 1) == 0:
            s_valid[i] = 0
            continue
        var raw = st_src[i]
        if is_float:
            var fx = Float64(from_bits=UInt64(raw))
            if fx != fx:
                s_valid[i] = 0
            else:
                anchor_f64[i] = 0.0 if fx == 0.0 else fx
        elif l_mul != 1:
            var sc = _scale_ok(raw, l_mul)
            if not sc[0]:
                raise Error("asof_windows: spine time value at row " + String(i) + " overflows int64 when scaled to match source DECIMAL precision")
            anchor_i64[i] = sc[1]
        else:
            anchor_i64[i] = raw

    # Locate each spine row's segment in `prep` and build clamped `N * K` query arrays
    var r_i64_addr = Int(prep.r_time_i64.unsafe_ptr()) if len(prep.r_time_i64) > 0 else Int(source.values(r_time).unsafe_ptr())
    var r_f64_addr = Int(prep.r_time_f64.unsafe_ptr()) if len(prep.r_time_f64) > 0 else 0
    var has_f32_time = is_float and (spine.scale(l_time) == F32_COLUMN or source.scale(r_time) == F32_COLUMN)

    var q_valid = List[UInt8](length=nk, fill=1)
    var q_by_flat = List[Int64](length=nk * n_by, fill=0)
    var q_time_i64 = List[Int64](length=nk if not is_float else 0, fill=0)
    var q_time_f64 = List[Float64](length=nk if is_float else 0, fill=0.0)
    var raw_time_i64 = List[Int64](length=nk if not is_float else 0, fill=0)
    var raw_time_f64 = List[Float64](length=nk if is_float else 0, fill=0.0)
    var clamped_pad = List[UInt8](length=nk, fill=0)
    var q_key_tmp = List[Int64](length=max(n_by, 1), fill=0)

    for i in range(nl):
        if s_valid[i] == 0:
            if not allow_missing:
                raise Error("asof_windows: spine row " + String(i) + " has a NULL or unmapped key")
            for k in range(k_steps):
                q_valid[i * k_steps + k] = 0
                clamped_pad[i * k_steps + k] = 1
            continue
        if prep.n_segs <= 0:
            if n_by > 0 and not allow_missing:
                raise Error("asof_windows: spine row " + String(i) + " has no matching partition in source")
            for k in range(k_steps):
                q_valid[i * k_steps + k] = 0
                clamped_pad[i * k_steps + k] = 1
            continue
        var seg = 0
        if n_by > 0:
            for b in range(n_by):
                q_key_tmp[b] = l_by_cols[b][i]
            seg = _bsearch_segment_k(_I64P(unsafe_from_address=Int(prep.seg_keys.unsafe_ptr())), prep.n_segs, n_by,
                                     _I64P(unsafe_from_address=Int(q_key_tmp.unsafe_ptr())))
            if seg < 0:
                if not allow_missing:
                    raise Error("asof_windows: spine row " + String(i) + " has no matching partition in source")
                for k in range(k_steps):
                    q_valid[i * k_steps + k] = 0
                    clamped_pad[i * k_steps + k] = 1
                continue

        var seg_lo = Int(prep.seg_offs[seg])
        var seg_hi = Int(prep.seg_offs[seg + 1])
        for k in range(k_steps):
            var idx = i * k_steps + k
            for b in range(n_by):
                q_by_flat[idx * n_by + b] = l_by_cols[b][i]
            if is_float:
                var r_fp = _F64P(unsafe_from_address=r_f64_addr)
                var ep_min = r_fp[seg_lo]
                var ep_max = r_fp[seg_hi - 1]
                var a_f = anchor_f64[i]
                var d_f = deltas_s[k]
                var raw_q = a_f + d_f
                raw_time_f64[idx] = raw_q
                var f32_eps = 0.0
                if has_f32_time:
                    var a_abs = a_f if a_f >= 0.0 else -a_f
                    var d_abs = d_f if d_f >= 0.0 else -d_f
                    var scale_mag = a_abs + d_abs
                    if scale_mag < 1.0:
                        scale_mag = 1.0
                    f32_eps = 2e-7 * scale_mag
                var cl = raw_q
                if cl < ep_min:
                    cl = ep_min
                    if raw_q < ep_min - f32_eps:
                        clamped_pad[idx] = 1
                elif cl > ep_max:
                    cl = ep_max
                    if raw_q > ep_max + f32_eps:
                        clamped_pad[idx] = 1
                q_time_f64[idx] = cl
            else:
                var r_ip = _I64P(unsafe_from_address=r_i64_addr)
                var ep_min = r_ip[seg_lo]
                var ep_max = r_ip[seg_hi - 1]
                var a_t = anchor_i64[i]
                var d_t = deltas_i64[k]
                var raw_q: Int64
                if d_t > 0 and a_t > Int64.MAX - d_t:
                    raw_q = Int64.MAX
                elif d_t < 0 and a_t < Int64.MIN - d_t:
                    raw_q = Int64.MIN
                else:
                    raw_q = a_t + d_t
                raw_time_i64[idx] = raw_q
                var cl = raw_q
                if cl < ep_min:
                    cl = ep_min
                    clamped_pad[idx] = 1
                elif cl > ep_max:
                    cl = ep_max
                    clamped_pad[idx] = 1
                q_time_i64[idx] = cl
    _ = q_key_tmp^
    _ = l_by_cols^
    _ = s_valid^
    _ = anchor_i64^
    _ = anchor_f64^
    _ = deltas_i64^

    # Search WITHOUT dropping clamped boundary frames (has_tol=False in search; tolerance marks `is_pad` as LeRobot does!)
    var matches = AsofMatches()
    if nk > 0 and prep.n_valid > 0:
        _run_search(Int(q_time_i64.unsafe_ptr()) if not is_float else 0,
                    Int(q_time_f64.unsafe_ptr()) if is_float else 0,
                    is_float, q_valid, True, q_by_flat, n_by, nk,
                    r_i64_addr, r_f64_addr, prep.n_valid, prep,
                    direction, False, False, 0, 0.0, device, threads, matches)
    else:
        matches.r_idx = List[Int32](length=nk, fill=-1)

    # Build output Table of N * K rows
    var spine_rep = List[Int32](length=nk, fill=0)
    for i in range(nl):
        for k in range(k_steps):
            spine_rep[i * k_steps + k] = Int32(i)

    var out = Table()
    var used_names = Dict[String, Bool]()

    def unique_name(base: String, mut seen: Dict[String, Bool]) -> String:
        if base not in seen:
            seen[base] = True
            return base
        var n = 1
        while True:
            var cand = base + "_" + String(n)
            if cand not in seen:
                seen[cand] = True
                return cand
            n += 1

    var c_anchor = out.add_column(unique_name("anchor_row", used_names), INT)
    out.cols[c_anchor].values = List[Int64](length=nk, fill=0)
    for i in range(nl):
        for k in range(k_steps):
            out.cols[c_anchor].values[i * k_steps + k] = Int64(i)
    out.cols[c_anchor].ordered_rows = nk

    for b in range(n_by):
        var nm = unique_name(spine.name(l_by[b]), used_names)
        var col = _gather_col_indexed(spine, l_by[b], nm, spine_rep, True, threads)
        out.by_name[nm] = len(out.cols)
        out.cols.append(col^)

    var nm_at = unique_name("anchor_" + spine.name(l_time), used_names)
    var col_at = _gather_col_indexed(spine, l_time, nm_at, spine_rep, True, threads)
    out.by_name[nm_at] = len(out.cols)
    out.cols.append(col_at^)

    var c_step = out.add_column(unique_name("step", used_names), INT)
    out.cols[c_step].values = List[Int64](length=nk, fill=0)
    for i in range(nl):
        for k in range(k_steps):
            out.cols[c_step].values[i * k_steps + k] = Int64(k)
    out.cols[c_step].ordered_rows = nk if nl <= 1 else -1

    var c_qt = out.add_column(unique_name("query_" + source.name(r_time), used_names), time_kind, scale=time_scale)
    for idx in range(nk):
        if q_valid[idx] == 0:
            out.cols[c_qt].push(0, False)
        elif is_float:
            out.cols[c_qt].push(Int64(q_time_f64[idx].to_bits()), True)
        else:
            out.cols[c_qt].push(q_time_i64[idx], True)

    var nm_mt = unique_name("matched_" + source.name(r_time), used_names)
    var col_mt = _gather_col_indexed(source, r_time, nm_mt, matches.r_idx, False, threads)
    out.by_name[nm_mt] = len(out.cols)
    out.cols.append(col_mt^)

    var c_pad = out.add_column(unique_name("is_pad", used_names), BOOL)
    out.cols[c_pad].values = List[Int64](length=nk, fill=0)
    var src_t_vals = source.values(r_time).unsafe_ptr()
    var tol_u64 = tol_i64.cast[DType.uint64]()
    for idx in range(nk):
        var mr = Int(matches.r_idx[idx])
        var pad = clamped_pad[idx] != 0 or mr < 0
        if not pad and has_tol:
            if is_float:
                var mv = Float64(from_bits=UInt64(src_t_vals[mr]))
                var diff = mv - raw_time_f64[idx]
                if diff < 0.0:
                    diff = -diff
                pad = diff > tol_s
            else:
                var mv = src_t_vals[mr] * r_mul
                var rv = raw_time_i64[idx]
                var dist = (mv.cast[DType.uint64]() - rv.cast[DType.uint64]()) if mv >= rv else (rv.cast[DType.uint64]() - mv.cast[DType.uint64]())
                pad = dist > tol_u64
        out.cols[c_pad].values[idx] = Int64(1 if pad else 0)
    out.cols[c_pad].ordered_rows = -1

    for rc in r_cols:
        var nm = unique_name(source.name(rc), used_names)
        var col = _gather_col_indexed(source, rc, nm, matches.r_idx, False, threads)
        out.by_name[nm] = len(out.cols)
        out.cols.append(col^)

    _ = spine_rep^
    _ = q_valid^
    _ = q_by_flat^
    _ = q_time_i64^
    _ = q_time_f64^
    _ = raw_time_i64^
    _ = raw_time_f64^
    _ = clamped_pad^
    _ = prep^
    return out^
