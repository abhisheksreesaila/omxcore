"""
Wave 7A (F-213 + F-215): Direct `Program` -> Metal Shading Language (MSL) JIT + Zero-Copy Unified Memory backend.

Eliminates all three Apple Silicon GPU bottlenecks in one general framework upgrade:
  1. Zero-copy unified memory (`MTLResourceStorageModeShared` via `newBufferWithBytesNoCopy` for large
     aligned column buffers >= 4 MiB, with safe copy for small buffers): reads `SharedTable` columns in place.
  2. Direct 1-pass `Program` -> MSL compilation into SSA hardware registers (`RPT = 8`, zero shared-memory
     register file, zero bytecode opcode dispatch loop, backward-dataflow conjunctive OP_AND short-circuiting).
  3. Static unrolled per-thread accumulators for small group counts (zero local-memory DRAM spill,
     zero atomics, 2 KB threadgroup reduction buffer) + runtime constants buffer so filter literal changes
     reuse one compiled PSO.

Compiled in-process by macOS's built-in Metal.framework (`libomxmetal.dylib` opened via `@rpath` /
`@executable_path` / `OMXCORE_METAL_LIB`), with an in-memory PSO cache and on-disk `MTLBinaryArchive` cache.
Zero effect on Linux/NVIDIA builds or `-D MXFRAME_NO_GPU` builds.
"""

from std.sys import CompilationTarget, is_defined
from std.os import getenv
from std.ffi import OwnedDLHandle, RTLD, _get_global, external_call
from std.memory.alloc import unsafe_alloc

# Opcodes (mirror kernels_aot/pipeline_gpu.mojo & query.mojo)
comptime _OP_LOAD_CONST = 2
comptime _OP_LOADI = 3
comptime _OP_IADD = 15
comptime _OP_ISUB = 16
comptime _OP_IMUL = 17
comptime _OP_F2I = 18
comptime _OP_LT = 20
comptime _OP_LE = 21
comptime _OP_GT = 22
comptime _OP_GE = 23
comptime _OP_EQ = 24
comptime _OP_NE = 25
comptime _OP_AND = 30
comptime _OP_OR = 31
comptime _OP_NOT = 32
comptime _OP_SELECT = 35
comptime _OP_ISNULL = 41
comptime _OP_IDIV = 42
comptime _OP_IMOD = 43
comptime _OP_IMIN = 44
comptime _OP_IMAX = 45
comptime _OP_ICMP = 46
comptime _OP_TAB = 47
comptime _OP_ISET = 48
comptime _OP_FLAG = 49
comptime _OP_AGG_ISUM = 53
comptime _OP_AGG_IMIN = 54
comptime _OP_AGG_IMAX = 55
comptime _OP_ICMPCOL = 56

comptime METAL_JIT_MAX_COLS = 24
comptime METAL_JIT_MAX_GROUPS = 8
comptime METAL_JIT_MAX_ACC = 80
comptime METAL_JIT_MAX_DENSE_GROUPS = 4096
comptime METAL_JIT_MAX_DENSE_SLOTS = 8192
comptime METAL_JIT_MAX_DENSE_A = 10

comptime _FnAvail = def() thin abi("C") -> Int32
comptime _FnPinTable = def(Int, Int, Int, Int32) thin abi("C") -> Int
comptime _FnUnpinTable = def(Int) thin abi("C") -> None
comptime _FnRunAgg = def(
    UInt64,   # key_hash
    Int,      # msl_src
    Int,      # fn_name
    Int,      # col_addrs
    Int,      # col_bytes
    Int,      # col_aligns
    Int32,    # n_cols
    Int,      # consts_ptr
    UInt64,   # consts_len (bytes)
    Int,      # set_bytes_ptr
    UInt64,   # set_bytes_len
    Int,      # set_meta_ptr
    UInt64,   # set_meta_len
    UInt64,   # n_rows
    Int32,    # n_groups
    Int32,    # n_slots
    Int32,    # dense_mode (0=static SSA, 1=atomic-free dense G>8)
    Int,      # pinned_handle (0 or OmxMetalPinnedTable*)
    Int,      # agg_kinds
    Int,      # ident
    Int,      # out_vals
    Int,      # out_cnt
    Int,      # out_ovf
) thin abi("C") -> Int32

comptime _OPQ = Optional[UnsafePointer[NoneType, MutUntrackedOrigin]]
# State block: [0]=init, [1]=ok, [2]=avail_addr, [3]=run_agg_addr, [4]=mutex_ptr, [5]=pin_addr, [6]=unpin_addr
comptime _StateP = UnsafePointer[Int64, MutUntrackedOrigin]


def _rt_init() -> _OPQ:
    var p = unsafe_alloc[Int64](7)
    for i in range(7):
        p[i] = 0
    var mutex = unsafe_alloc[UInt8](64)
    for i in range(64):
        mutex[i] = 0
    comptime if CompilationTarget.is_macos():
        _ = external_call["pthread_mutex_init", Int32](Int(mutex), 0)
    p[4] = Int64(Int(mutex))
    return _OPQ(p.bitcast[NoneType]())


def _rt_keep(p: _OPQ):
    pass


def _rt_state() -> _StateP:
    return _get_global["omxcore.metal_jit.rt", _rt_init, _rt_keep]().value().bitcast[Int64]()


def _rt_lock(st: _StateP):
    comptime if CompilationTarget.is_macos():
        _ = external_call["pthread_mutex_lock", Int32](Int(st[4]))


def _rt_unlock(st: _StateP):
    comptime if CompilationTarget.is_macos():
        _ = external_call["pthread_mutex_unlock", Int32](Int(st[4]))


def _try_open(path: String, st: _StateP) -> Bool:
    var mem = unsafe_alloc[OwnedDLHandle](1)              # never freed: library stays loaded for process lifetime
    try:
        mem.unsafe_write(OwnedDLHandle(path, RTLD.NOW | RTLD.LOCAL))
    except:
        mem.free()
        return False
    var fa = mem[].get_symbol[_FnAvail]("omx_metal_available")
    var fr = mem[].get_symbol[_FnRunAgg]("omx_metal_run_agg")
    var fp = mem[].get_symbol[_FnPinTable]("omx_metal_pin_table")
    var fu = mem[].get_symbol[_FnUnpinTable]("omx_metal_unpin_table")
    if not fa or not fr or not fp or not fu:
        return False
    var a_addr = Int(fa.value())
    var r_addr = Int(fr.value())
    var fn_a = UnsafePointer(to=a_addr).bitcast[_FnAvail]()[]   # lifetime: ok (read here)
    if fn_a() == 0:
        return False
    st[2] = Int64(a_addr)
    st[3] = Int64(r_addr)
    st[5] = Int64(Int(fp.value()))
    st[6] = Int64(Int(fu.value()))
    st[1] = 1
    return True


def metal_jit_pin_buffers(addrs: List[UInt64], bytes: List[UInt64], aligns: List[Int32]) -> Int:
    """Pins a table's host buffers as persistent zero-copy MTLBuffers on Apple Silicon (returns handle or 0)."""
    if len(addrs) == 0 or not metal_jit_available():
        return 0
    var st = _rt_state()
    var p_addr = Int(st[5])
    if p_addr == 0:
        return 0
    var fn_pin = UnsafePointer(to=p_addr).bitcast[_FnPinTable]()[]   # lifetime: ok (read here)
    var h = fn_pin(Int(addrs.unsafe_ptr()), Int(bytes.unsafe_ptr()), Int(aligns.unsafe_ptr()), Int32(len(addrs)))
    _ = len(addrs)
    _ = len(bytes)
    _ = len(aligns)
    return h


def metal_jit_unpin_buffers(handle: Int):
    """Releases a pinned MTLBuffer table handle created by `metal_jit_pin_buffers`."""
    if handle == 0 or not metal_jit_available():
        return
    var st = _rt_state()
    var u_addr = Int(st[6])
    if u_addr == 0:
        return
    var fn_unpin = UnsafePointer(to=u_addr).bitcast[_FnUnpinTable]()[]   # lifetime: ok (read here)
    fn_unpin(handle)


def metal_jit_available() -> Bool:
    """True on macOS Apple Silicon when libomxmetal.dylib loads and finds a unified-memory Metal GPU."""
    comptime if CompilationTarget.is_macos() and CompilationTarget.is_apple_silicon() and not is_defined["OMXCORE_NO_METAL_JIT"]() and not is_defined["MXFRAME_NO_GPU"]():
        var st = _rt_state()
        _rt_lock(st)
        if st[0] != 0:
            var ok = st[1] != 0
            _rt_unlock(st)
            return ok
        st[0] = 1
        var loaded = False
        var env_p = getenv("OMXCORE_METAL_LIB", "")
        if env_p.byte_length() > 0:
            loaded = _try_open(env_p, st)
        if not loaded:
            loaded = _try_open("@rpath/libomxmetal.dylib", st)
        if not loaded:
            loaded = _try_open("@executable_path/libomxmetal.dylib", st)
        _rt_unlock(st)
        return loaded
    else:
        return False


def _cmp_op_str(cmp: Int) -> String:
    if cmp == _OP_LT:
        return "<"
    if cmp == _OP_LE:
        return "<="
    if cmp == _OP_GT:
        return ">"
    if cmp == _OP_GE:
        return ">="
    if cmp == _OP_EQ:
        return "=="
    return "!="


def _op_supported(op: Int) -> Bool:
    return (
        op == _OP_LOAD_CONST or op == _OP_LOADI or op == _OP_ICMPCOL or
        op == _OP_IADD or op == _OP_ISUB or op == _OP_IMUL or op == _OP_F2I or
        op == _OP_AND or op == _OP_OR or op == _OP_NOT or op == _OP_SELECT or
        op == _OP_ISNULL or op == _OP_IDIV or op == _OP_IMOD or op == _OP_IMIN or
        op == _OP_IMAX or op == _OP_ICMP or op == _OP_TAB or op == _OP_ISET or
        op == _OP_FLAG
    )


def _is_dense_mode(n_groups: Int, n_slots: Int) -> Bool:
    return n_groups > METAL_JIT_MAX_GROUPS or (n_slots + 1) * n_groups > METAL_JIT_MAX_ACC


def metal_jit_supported(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    dtypes: List[Int32], n_cols: Int, n_groups: Int, n_slots: Int, keyed: Bool = True,
) -> Bool:
    """Checks whether this Program can run on the native Metal JIT backend."""
    if n_cols > METAL_JIT_MAX_COLS or n_groups < 1:
        return False
    if n_groups > 1 and not keyed:
        return False
    if _is_dense_mode(n_groups, n_slots):
        if n_groups > METAL_JIT_MAX_DENSE_GROUPS or n_slots > METAL_JIT_MAX_DENSE_A or (n_slots + 1) * n_groups > METAL_JIT_MAX_DENSE_SLOTS:
            return False
    for i in range(len(dtypes)):
        var lo = Int(dtypes[i]) & 255
        if lo != 0 and lo != 1 and lo != 4 and lo != 7 and lo != 8:
            return False
    for i in range(len(pred) // 5):
        if not _op_supported(Int(pred[i * 5])):
            return False
    for i in range(len(body) // 5):
        if not _op_supported(Int(body[i * 5])):
            return False
    for i in range(len(aggs) // 5):
        var op = Int(aggs[i * 5])
        if op != _OP_AGG_ISUM and op != _OP_AGG_IMIN and op != _OP_AGG_IMAX:
            return False
    return True


def _fnv1a_64(s: String) -> UInt64:
    var h: UInt64 = 0xCBF29CE484222325
    var bytes = s.as_bytes()
    for i in range(len(bytes)):
        h ^= UInt64(bytes[i])
        h *= 0x100000001B3
    return h


def _emit_inst(
    mut out: String, op: Int, dst: Int, a: Int, b: Int, c: Int,
    dtypes: List[Int32], col_has_data: List[Bool], indent: String,
):
    var rd = "r" + String(dst)
    if op == _OP_LOADI:
        var dt = Int(dtypes[a]) & 255
        if not col_has_data[a]:
            out += indent + rd + " = 0LL;\n"
        elif dt == 4 or dt == 0:
            out += indent + rd + " = (int64_t)c" + String(a) + "[idx];\n"
        else:
            out += indent + rd + " = c" + String(a) + "[idx];\n"
    elif op == _OP_LOAD_CONST:
        out += indent + rd + " = consts[" + String(a) + "];\n"
    elif op == _OP_ICMPCOL:
        var cmp_s = _cmp_op_str(c)
        var thr = "consts[" + String(b) + "]"
        if not col_has_data[a]:
            out += indent + rd + " = (0LL " + cmp_s + " " + thr + ") ? 1LL : 0LL;\n"
        else:
            out += indent + rd + " = ((int64_t)c" + String(a) + "[idx] " + cmp_s + " " + thr + ") ? 1LL : 0LL;\n"
    elif op == _OP_IADD:
        out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; int64_t _r = (int64_t)((uint64_t)_x + (uint64_t)_y); if (((_x ^ _r) & (_y ^ _r)) < 0) ovf_local = 1; " + rd + " = _r; }\n"
    elif op == _OP_ISUB:
        out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; int64_t _r = (int64_t)((uint64_t)_x - (uint64_t)_y); if (((_x ^ _y) & (_x ^ _r)) < 0) ovf_local = 1; " + rd + " = _r; }\n"
    elif op == _OP_IMUL:
        out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; int64_t _r = (int64_t)((uint64_t)_x * (uint64_t)_y); if (((((uint64_t)_x + 2147483648ULL) | ((uint64_t)_y + 2147483648ULL)) >> 32) != 0ULL) { if (mulhi(_x, _y) != (_r >> 63)) ovf_local = 1; } " + rd + " = _r; }\n"
    elif op == _OP_F2I:
        out += indent + rd + " = r" + String(a) + ";\n"
    elif op == _OP_AND:
        out += indent + rd + " = (r" + String(a) + " != 0 && r" + String(b) + " != 0) ? 1LL : 0LL;\n"
    elif op == _OP_OR:
        out += indent + rd + " = (r" + String(a) + " != 0 || r" + String(b) + " != 0) ? 1LL : 0LL;\n"
    elif op == _OP_NOT:
        out += indent + rd + " = (r" + String(a) + " == 0) ? 1LL : 0LL;\n"
    elif op == _OP_SELECT:
        out += indent + rd + " = (r" + String(a) + " != 0) ? r" + String(b) + " : r" + String(c) + ";\n"
    elif op == _OP_ISNULL:
        var slot = Int(dtypes[a]) >> 8
        if slot >= len(col_has_data) or not col_has_data[slot]:
            out += indent + rd + " = 0LL;\n"
        else:
            out += indent + rd + " = (((((device const uint8_t *)c" + String(slot) + ")[idx >> 3] >> (idx & 7u)) & 1u) == 0u) ? 1LL : 0LL;\n"
    elif op == _OP_IDIV:
        if c > 0 and c < 63:
            out += indent + rd + " = r" + String(a) + " >> " + String(c) + ";\n"
        else:
            out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; if (_y == 0) { " + rd + " = 0LL; } else if (_y == -1 && _x == (-9223372036854775807LL - 1LL)) { ovf_local = 1; " + rd + " = _x; } else { int64_t _q = _x / _y, _rem = _x % _y; if (_rem != 0 && ((_rem ^ _y) < 0)) _q -= 1; " + rd + " = _q; } }\n"
    elif op == _OP_IMOD:
        if c > 0 and c < 63:
            var mask_v = (Int64(1) << Int64(c)) - 1
            out += indent + rd + " = r" + String(a) + " & " + String(mask_v) + "LL;\n"
        else:
            out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; if (_y == 0 || _y == -1) { " + rd + " = 0LL; } else { int64_t _rem = _x % _y; if (_rem != 0 && ((_rem ^ _y) < 0)) _rem += _y; " + rd + " = _rem; } }\n"
    elif op == _OP_IMIN:
        out += indent + rd + " = min(r" + String(a) + ", r" + String(b) + ");\n"
    elif op == _OP_IMAX:
        out += indent + rd + " = max(r" + String(a) + ", r" + String(b) + ");\n"
    elif op == _OP_ICMP:
        out += indent + rd + " = (r" + String(a) + " " + _cmp_op_str(c) + " r" + String(b) + ") ? 1LL : 0LL;\n"
    elif op == _OP_TAB:
        out += indent + "{ int64_t _off = set_meta[" + String(b * 3) + "]; uint64_t _len = (uint64_t)set_meta[" + String(b * 3 + 1) + "]; int64_t _lo = set_meta[" + String(b * 3 + 2) + "]; uint64_t _dk = (uint64_t)r" + String(a) + " - (uint64_t)_lo; device const int64_t *_tab = (device const int64_t *)(set_bytes + _off); " + rd + " = (_dk < _len) ? _tab[_dk] : 0LL; }\n"
    elif op == _OP_ISET:
        out += indent + "{ int64_t _off = set_meta[" + String(b * 3) + "]; uint64_t _cap = (uint64_t)set_meta[" + String(b * 3 + 1) + "]; int64_t _hmin = set_meta[" + String(b * 3 + 2) + "]; device const int64_t *_tab = (device const int64_t *)(set_bytes + _off); int64_t _x = r" + String(a) + "; int64_t _hit = 0; if (_x == (-9223372036854775807LL - 1LL)) { _hit = (_hmin != 0) ? 1LL : 0LL; } else if (_cap <= 1ULL) { _hit = (_cap == 1ULL && _tab[0] == _x) ? 1LL : 0LL; } else { uint _lg = 0; while ((1ULL << _lg) < _cap) _lg++; uint _sh = 64u - _lg; uint64_t _cm = _cap - 1ULL; uint64_t _h = ((uint64_t)_x * 0x9E3779B97F4A7C15ULL) >> _sh; while (true) { int64_t _y = _tab[_h]; if (_y == _x) { _hit = 1LL; break; } if (_y == (-9223372036854775807LL - 1LL)) break; _h = (_h + 1ULL) & _cm; } } " + rd + " = _hit; }\n"
    elif op == _OP_FLAG:
        out += indent + "if (r" + String(a) + " != 0) ovf_local = 1;\n"


def _emit_pred_short_circuit(
    mut out: String, pred: List[Int32], pred_reg: Int, n_regs: Int,
    dtypes: List[Int32], col_has_data: List[Bool], indent: String,
):
    """Emits `pred` instructions with automatic conjunctive OP_AND short-circuiting so failed filters skip later column loads."""
    var n_ins = len(pred) // 5
    if pred_reg < 0 or n_ins == 0:
        return
    # Only short-circuit if pred has no side-effect/overflow-setting ops (preserves exact CPU error semantics).
    var has_side_fx = False
    for i in range(n_ins):
        var op = Int(pred[i * 5])
        if op == _OP_FLAG or op == _OP_IADD or op == _OP_ISUB or op == _OP_IMUL or op == _OP_IDIV:
            has_side_fx = True
            break
    if has_side_fx or pred_reg >= n_regs:
        for i in range(n_ins):
            _emit_inst(out, Int(pred[i * 5]), Int(pred[i * 5 + 1]), Int(pred[i * 5 + 2]), Int(pred[i * 5 + 3]), Int(pred[i * 5 + 4]),
                       dtypes, col_has_data, indent)
        out += indent + "if (r" + String(pred_reg) + " == 0) continue;\n"
        return

    # Backward dataflow analysis (sound for arbitrary register reuse):
    # `must_nz[r]` holds iff `r == 0` at the current program point guarantees final `pred_reg == 0`.
    var must_nz = List[Bool](length=max(n_regs, 1), fill=False)
    must_nz[pred_reg] = True
    var cut_after = List[Bool](length=n_ins, fill=False)
    for k in range(n_ins):
        var i = n_ins - 1 - k
        var op = Int(pred[i * 5])
        var d = Int(pred[i * 5 + 1])
        var a = Int(pred[i * 5 + 2])
        var b = Int(pred[i * 5 + 3])
        var d_req = d >= 0 and d < len(must_nz) and must_nz[d]
        var is_copy = (op == _OP_IMAX or op == _OP_IMIN or op == _OP_OR) and a == b
        if d_req and op != _OP_AND and not is_copy:
            cut_after[i] = True
        if d >= 0 and d < len(must_nz):
            must_nz[d] = False
        if d_req:
            if op == _OP_AND:
                if a >= 0 and a < len(must_nz):
                    must_nz[a] = True
                if b >= 0 and b < len(must_nz):
                    must_nz[b] = True
            elif is_copy:
                if a >= 0 and a < len(must_nz):
                    must_nz[a] = True

    for i in range(n_ins):
        var op = Int(pred[i * 5])
        var d = Int(pred[i * 5 + 1])
        _emit_inst(out, op, d, Int(pred[i * 5 + 2]), Int(pred[i * 5 + 3]), Int(pred[i * 5 + 4]),
                   dtypes, col_has_data, indent)
        if cut_after[i]:
            out += indent + "if (r" + String(d) + " == 0) continue;\n"
    out += indent + "if (r" + String(pred_reg) + " == 0) continue;\n"


def emit_msl_agg(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, n_regs: Int, dtypes: List[Int32],
    col_has_data: List[Bool], n_groups: Int, n_slots: Int, keyed: Bool,
) -> String:
    """Generates a self-contained, zero-spill Metal Shading Language kernel for any supported integer Program.
    Constants are read from `consts` buffer so changing filter literals reuses one compiled PSO."""
    var n_cols = len(dtypes)
    var G = n_groups
    var A = n_slots
    var NS = (A + 1) * G

    var slot_kind = List[Int](length=max(A, 1), fill=_OP_AGG_ISUM)
    var slot_src = List[Int](length=max(A, 1), fill=0)
    var slot_used = List[Bool](length=max(A, 1), fill=False)
    for i in range(len(aggs) // 5):
        var op = Int(aggs[i * 5])
        var sl = Int(aggs[i * 5 + 1])
        var sr = Int(aggs[i * 5 + 2])
        if sl >= 0 and sl < A:
            slot_kind[sl] = op
            slot_src[sl] = sr
            slot_used[sl] = True

    var s = String("#include <metal_stdlib>\nusing namespace metal;\n\n")
    s += "kernel void omx_agg(\n"
    for i in range(n_cols):
        var dt = Int(dtypes[i]) & 255
        var cty = "uint8_t"
        if dt == 0:
            cty = "int32_t"
        elif dt == 1 or dt == 8:
            cty = "int64_t"
        s += "    device const " + cty + " *c" + String(i) + " [[buffer(" + String(i) + ")]],\n"
    s += "    device const int64_t *consts [[buffer(" + String(n_cols) + ")]],\n"
    s += "    device const uint8_t *set_bytes [[buffer(" + String(n_cols + 1) + ")]],\n"
    s += "    device const int64_t *set_meta [[buffer(" + String(n_cols + 2) + ")]],\n"
    s += "    constant uint64_t &n_rows [[buffer(" + String(n_cols + 3) + ")]],\n"
    s += "    device int64_t *out_blocks [[buffer(" + String(n_cols + 4) + ")]],\n"
    s += "    device int64_t *ovf_blocks [[buffer(" + String(n_cols + 5) + ")]],\n"
    s += "    uint tid [[thread_index_in_threadgroup]],\n"
    s += "    uint bid [[threadgroup_position_in_grid]],\n"
    s += "    uint bdim [[threads_per_threadgroup]],\n"
    s += "    uint gdim [[threadgroups_per_grid]]\n"
    s += ") {\n"
    var dense = _is_dense_mode(G, A)
    if dense:
        # Atomic-free dense group-by mode (G up to 4096, A <= 10): threadgroup tile + 32-lane residue reduction.
        s += "    uint64_t boff = (uint64_t)bid * " + String(NS) + "ULL;\n"
        s += "    int32_t ovf_local = 0;\n"
        s += "    for (uint _g = tid; _g < " + String(G) + "u; _g += bdim) {\n"
        s += "        out_blocks[boff + " + String(A * G) + "ULL + (uint64_t)_g] = 0LL;\n"
        for a in range(A):
            var init_s = "0LL"
            if slot_kind[a] == _OP_AGG_IMIN:
                init_s = "9223372036854775807LL"
            elif slot_kind[a] == _OP_AGG_IMAX:
                init_s = "(-9223372036854775807LL - 1LL)"
            s += "        out_blocks[boff + " + String(a * G) + "ULL + (uint64_t)_g] = " + init_s + ";\n"
        s += "    }\n"
        s += "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        s += "    threadgroup int32_t tg_g[256];\n"
        if A > 0:
            s += "    threadgroup int64_t tg_v[" + String(A * 256) + "];\n"
        s += "    uint64_t base = (uint64_t)bid * (uint64_t)bdim;\n"
        s += "    uint64_t stride = (uint64_t)gdim * (uint64_t)bdim;\n"
        s += "    while (base < n_rows) {\n"
        s += "        int32_t _my_g = -1;\n"
        s += "        uint64_t idx = base + (uint64_t)tid;\n"
        s += "        if (idx < n_rows) {\n"
        s += "            do {\n"
        for r in range(max(n_regs, 1)):
            s += "                int64_t r" + String(r) + " = 0LL;\n"
        _emit_pred_short_circuit(s, pred, pred_reg, n_regs, dtypes, col_has_data, "                ")
        for i in range(len(body) // 5):
            _emit_inst(s, Int(body[i * 5]), Int(body[i * 5 + 1]), Int(body[i * 5 + 2]), Int(body[i * 5 + 3]), Int(body[i * 5 + 4]),
                       dtypes, col_has_data, "                ")
        var gexpr_d = "r0" if keyed else "0LL"
        s += "                int64_t _g = " + gexpr_d + ";\n"
        s += "                if (_g >= 0 && _g < " + String(G) + "LL) {\n"
        s += "                    _my_g = (int32_t)_g;\n"
        for a in range(A):
            if slot_used[a]:
                s += "                    tg_v[" + String(a * 256) + "u + tid] = r" + String(slot_src[a]) + ";\n"
        s += "                }\n"
        s += "            } while (false);\n"
        s += "        }\n"
        s += "        tg_g[tid] = _my_g;\n"
        s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "        if (tid < 32u) {\n"
        s += "            for (uint _j = 0; _j < bdim; ++_j) {\n"
        s += "                int32_t _gg = tg_g[_j];\n"
        s += "                if (_gg >= 0 && ((uint)_gg & 31u) == tid) {\n"
        s += "                    uint64_t _gi = (uint64_t)_gg;\n"
        s += "                    out_blocks[boff + " + String(A * G) + "ULL + _gi] += 1LL;\n"
        for a in range(A):
            if not slot_used[a]:
                continue
            var k = slot_kind[a]
            var vref = "tg_v[" + String(a * 256) + "u + _j]"
            var oref = "out_blocks[boff + " + String(a * G) + "ULL + _gi]"
            if k == _OP_AGG_ISUM:
                s += "                    { int64_t _x = " + oref + ", _y = " + vref + "; int64_t _s = (int64_t)((uint64_t)_x + (uint64_t)_y); if (((_x ^ _s) & (_y ^ _s)) < 0) ovf_local = 1; " + oref + " = _s; }\n"
            elif k == _OP_AGG_IMIN:
                s += "                    " + oref + " = min(" + oref + ", " + vref + ");\n"
            else:
                s += "                    " + oref + " = max(" + oref + ", " + vref + ");\n"
        s += "                }\n"
        s += "            }\n"
        s += "        }\n"
        s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "        base += stride;\n"
        s += "    }\n"
        s += "    tg_g[tid] = ovf_local; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) {\n"
        s += "        if (tid < _off) tg_g[tid] |= tg_g[tid + _off];\n"
        s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "    }\n"
        s += "    if (tid == 0) ovf_blocks[bid] = (int64_t)tg_g[0];\n"
        s += "}\n"
        return s^

    s += "    constexpr uint RPT = 8u;\n"
    s += "    uint64_t tile = (uint64_t)bdim * RPT;\n"
    s += "    uint64_t base = (uint64_t)bid * tile + (uint64_t)tid;\n"
    s += "    uint64_t stride = (uint64_t)gdim * tile;\n"
    s += "    int32_t ovf_local = 0;\n"

    # Declare named SSA accumulators (never dynamically indexed -> zero local-memory spill!).
    for g in range(G):
        s += "    int64_t cnt_" + String(g) + " = 0LL;\n"
    for a in range(A):
        var init_s = "0LL"
        if slot_kind[a] == _OP_AGG_IMIN:
            init_s = "9223372036854775807LL"
        elif slot_kind[a] == _OP_AGG_IMAX:
            init_s = "(-9223372036854775807LL - 1LL)"
        for g in range(G):
            s += "    int64_t acc_" + String(a) + "_" + String(g) + " = " + init_s + ";\n"

    s += "    while (base < n_rows) {\n"
    s += "        #pragma unroll\n"
    s += "        for (uint _k = 0; _k < RPT; ++_k) {\n"
    s += "            uint64_t idx = base + (uint64_t)_k * (uint64_t)bdim;\n"
    s += "            if (idx >= n_rows) break;\n"
    for r in range(max(n_regs, 1)):
        s += "            int64_t r" + String(r) + " = 0LL;\n"

    # 1. Predicate (with backward-dataflow conjunctive OP_AND short-circuiting)
    _emit_pred_short_circuit(s, pred, pred_reg, n_regs, dtypes, col_has_data, "            ")

    # 2. Body
    for i in range(len(body) // 5):
        _emit_inst(s, Int(body[i * 5]), Int(body[i * 5 + 1]), Int(body[i * 5 + 2]), Int(body[i * 5 + 3]), Int(body[i * 5 + 4]),
                   dtypes, col_has_data, "            ")

    # 3. Accumulate into static SSA registers
    if G == 1 and not keyed:
        s += "            cnt_0 += 1LL;\n"
        for a in range(A):
            if not slot_used[a]:
                continue
            var k = slot_kind[a]
            var vname = "r" + String(slot_src[a])
            var aname = "acc_" + String(a) + "_0"
            if k == _OP_AGG_ISUM:
                s += "            { int64_t _s = (int64_t)((uint64_t)" + aname + " + (uint64_t)" + vname + "); if (((" + aname + " ^ _s) & (" + vname + " ^ _s)) < 0) ovf_local = 1; " + aname + " = _s; }\n"
            elif k == _OP_AGG_IMIN:
                s += "            " + aname + " = min(" + aname + ", " + vname + ");\n"
            else:
                s += "            " + aname + " = max(" + aname + ", " + vname + ");\n"
    else:
        var gexpr = "r0" if keyed else "0LL"
        s += "            int64_t _g = " + gexpr + ";\n"
        for g in range(G):
            var kw = "if" if g == 0 else "else if"
            s += "            " + kw + " (_g == " + String(g) + "LL) {\n"
            s += "                cnt_" + String(g) + " += 1LL;\n"
            for a in range(A):
                if not slot_used[a]:
                    continue
                var k = slot_kind[a]
                var vname = "r" + String(slot_src[a])
                var aname = "acc_" + String(a) + "_" + String(g)
                if k == _OP_AGG_ISUM:
                    s += "                { int64_t _s = (int64_t)((uint64_t)" + aname + " + (uint64_t)" + vname + "); if (((" + aname + " ^ _s) & (" + vname + " ^ _s)) < 0) ovf_local = 1; " + aname + " = _s; }\n"
                elif k == _OP_AGG_IMIN:
                    s += "                " + aname + " = min(" + aname + ", " + vname + ");\n"
                else:
                    s += "                " + aname + " = max(" + aname + ", " + vname + ");\n"
            s += "            }\n"

    s += "        }\n"
    s += "        base += stride;\n"
    s += "    }\n\n"

    # 4. Block-level reduction in 2 KB threadgroup memory (handles any power-of-2 bdim <= 256)
    s += "    threadgroup int64_t red[256];\n"
    s += "    uint64_t boff = (uint64_t)bid * " + String(NS) + "ULL;\n"
    for a in range(A):
        var k = slot_kind[a]
        for g in range(G):
            var slot_i = a * G + g
            var aname = "acc_" + String(a) + "_" + String(g)
            s += "    red[tid] = " + aname + "; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) {\n"
            if k == _OP_AGG_ISUM:
                s += "        if (tid < _off) { int64_t _x = red[tid], _y = red[tid + _off]; int64_t _s = (int64_t)((uint64_t)_x + (uint64_t)_y); if (((_x ^ _s) & (_y ^ _s)) < 0) ovf_local = 1; red[tid] = _s; }\n"
            elif k == _OP_AGG_IMIN:
                s += "        if (tid < _off) red[tid] = min(red[tid], red[tid + _off]);\n"
            else:
                s += "        if (tid < _off) red[tid] = max(red[tid], red[tid + _off]);\n"
            s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
            s += "    }\n"
            s += "    if (tid == 0) out_blocks[boff + " + String(slot_i) + "ULL] = red[0];\n"
            s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"

    for g in range(G):
        var slot_i = A * G + g
        s += "    red[tid] = cnt_" + String(g) + "; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) {\n"
        s += "        if (tid < _off) red[tid] += red[tid + _off];\n"
        s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "    }\n"
        s += "    if (tid == 0) out_blocks[boff + " + String(slot_i) + "ULL] = red[0];\n"
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"

    # Reduce ovf_local across block
    s += "    red[tid] = (int64_t)ovf_local; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) {\n"
    s += "        if (tid < _off) red[tid] |= red[tid + _off];\n"
    s += "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    s += "    }\n"
    s += "    if (tid == 0) ovf_blocks[bid] = red[0];\n"
    s += "}\n"
    return s^


def run_metal_jit_agg(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, n_regs: Int, consts: List[Int64], dtypes: List[Int32],
    col_addrs: List[UInt64], col_bytes: List[UInt64],
    set_bytes: List[UInt8], set_meta: List[Int64],
    n_rows: Int, n_groups: Int, n_slots: Int, keyed: Bool,
    mut out_vals: List[Int64], mut out_cnt: List[Int64], mut out_ovf: Int64,
    pinned_handle: Int = 0,
) -> Int:
    """Runs the Metal JIT kernel over host unified-memory buffers. Returns 0 on success, non-zero on fallback."""
    if not metal_jit_available():
        return -1
    var n_cols = len(col_addrs)
    if not metal_jit_supported(pred, body, aggs, dtypes, n_cols, n_groups, n_slots, keyed):
        return -2

    var col_has_data = List[Bool](length=n_cols, fill=False)
    var col_aligns = List[Int32](length=max(n_cols, 1), fill=1)
    for i in range(n_cols):
        col_has_data[i] = col_addrs[i] != 0 and col_bytes[i] > 0
        var lo = Int(dtypes[i]) & 255
        col_aligns[i] = Int32(1) if lo == 4 else (Int32(4) if lo == 0 else Int32(8))

    var msl = emit_msl_agg(pred, body, aggs, pred_reg, n_regs, dtypes, col_has_data, n_groups, n_slots, keyed)
    var key_hash = _fnv1a_64(msl)
    var fn_name = String("omx_agg")

    var agg_kinds = List[Int32](length=max(n_slots, 1), fill=Int32(_OP_AGG_ISUM))
    var ident = List[Int64](length=max(n_slots, 1), fill=0)
    for i in range(len(aggs) // 5):
        var op = Int(aggs[i * 5])
        var sl = Int(aggs[i * 5 + 1])
        if sl >= 0 and sl < n_slots:
            agg_kinds[sl] = Int32(op)
            if op == _OP_AGG_IMIN:
                ident[sl] = Int64.MAX
            elif op == _OP_AGG_IMAX:
                ident[sl] = Int64.MIN

    out_vals = List[Int64](length=max(n_slots * n_groups, 1), fill=0)
    out_cnt = List[Int64](length=n_groups, fill=0)
    var ovf_box = List[Int64](length=1, fill=0)

    var msl_c = msl.as_c_string_slice()
    var fn_c = fn_name.as_c_string_slice()

    var dummy_u64 = List[UInt64](length=1, fill=0)
    var dummy_u8 = List[UInt8](length=1, fill=0)
    var dummy_i64 = List[Int64](length=1, fill=0)

    var addrs_a = Int(col_addrs.unsafe_ptr()) if n_cols > 0 else Int(dummy_u64.unsafe_ptr())
    var bytes_a = Int(col_bytes.unsafe_ptr()) if n_cols > 0 else Int(dummy_u64.unsafe_ptr())
    var c_a = Int(consts.unsafe_ptr()) if len(consts) > 0 else Int(dummy_i64.unsafe_ptr())
    var sb_a = Int(set_bytes.unsafe_ptr()) if len(set_bytes) > 0 else Int(dummy_u8.unsafe_ptr())
    var sm_a = Int(set_meta.unsafe_ptr()) if len(set_meta) > 0 else Int(dummy_i64.unsafe_ptr())

    var st = _rt_state()
    var r_addr = Int(st[3])
    var fn_run = UnsafePointer(to=r_addr).bitcast[_FnRunAgg]()[]   # lifetime: ok (read here)
    var rc = Int(fn_run(
        key_hash,
        Int(msl_c.unsafe_ptr()),
        Int(fn_c.unsafe_ptr()),
        addrs_a,
        bytes_a,
        Int(col_aligns.unsafe_ptr()),
        Int32(n_cols),
        c_a,
        UInt64(len(consts) * 8),
        sb_a,
        UInt64(len(set_bytes)),
        sm_a,
        UInt64(len(set_meta) * 8),
        UInt64(n_rows),
        Int32(n_groups),
        Int32(n_slots),
        Int32(1) if _is_dense_mode(n_groups, n_slots) else Int32(0),
        pinned_handle,
        Int(agg_kinds.unsafe_ptr()),
        Int(ident.unsafe_ptr()),
        Int(out_vals.unsafe_ptr()),
        Int(out_cnt.unsafe_ptr()),
        Int(ovf_box.unsafe_ptr()),
    ))
    # Keep all buffers and strings alive across the C FFI call (Mojo ASAP destructor safety)
    _ = msl_c
    _ = fn_c
    _ = msl.byte_length()
    _ = fn_name.byte_length()
    _ = len(col_addrs)
    _ = len(col_bytes)
    _ = len(col_aligns)
    _ = len(consts)
    _ = len(set_bytes)
    _ = len(set_meta)
    _ = len(agg_kinds)
    _ = len(ident)
    _ = len(dummy_u64)
    _ = len(dummy_u8)
    _ = len(dummy_i64)
    out_ovf = ovf_box[0]
    _ = len(ovf_box)
    return rc
