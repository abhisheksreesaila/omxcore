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
from max.gpu.host.info import default_accelerator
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
comptime _OP_I2F = 19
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
comptime _OP_IN_SET = 37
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
comptime METAL_JIT_MAX_JOIN_COLS = 48
comptime METAL_JIT_MAX_GROUPS = 8
comptime METAL_JIT_MAX_ACC = 80
comptime METAL_JIT_MAX_DENSE_GROUPS = 4096
comptime METAL_JIT_MAX_DENSE_SLOTS = 8192
comptime METAL_JIT_MAX_DENSE_A = 10
comptime _MAX_JOIN_STAGES = 4
comptime _JOIN_STAGE_WORDS = 22
comptime _JOIN_STAGE_BUFS = 9
comptime _JMODE_EMPTY = 0
comptime _JMODE_DIRECT = 1
comptime _JMODE_HASH = 2
comptime _JMODE_BITS = 3
comptime _JFM_INNER = 0
comptime _JFM_LEFT = 1
comptime _JPM_SEMI = 2
comptime _JPM_ANTI = 3
comptime _JPM_ANTI_NA = 4
comptime _JPM_NONE = 5

comptime _FnAvail = def() thin abi("C") -> Int32
comptime _FnPinTable = def(Int, Int, Int, Int32) thin abi("C") -> Int
comptime _FnUnpinTable = def(Int) thin abi("C") -> None
comptime _FnFreeBuf = def(Int) thin abi("C") -> None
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
comptime _FnRunJoinAgg = def(
    UInt64,   # key_hash
    Int,      # msl_src
    Int,      # fn_name
    Int,      # col_addrs
    Int,      # col_bytes
    Int,      # col_aligns
    Int32,    # n_cols
    Int32,    # n_stages
    Int,      # stages_host
    Int,      # stage_buf_bytes
    Int,      # consts_ptr
    UInt64,   # consts_len
    Int,      # set_bytes_ptr
    UInt64,   # set_bytes_len
    Int,      # set_meta_ptr
    UInt64,   # set_meta_len
    UInt64,   # n_rows
    Int32,    # n_groups
    Int32,    # n_slots
    Int32,    # dense_mode
    Int,      # pins
    Int32,    # n_pins
    Int,      # agg_kinds
    Int,      # ident
    Int,      # out_vals
    Int,      # out_cnt
    Int,      # out_ovf
) thin abi("C") -> Int32
comptime _FnRunHashed = def(
    UInt64,   # key_hash
    Int,      # msl_src
    Int,      # fn_name
    Int,      # col_addrs
    Int,      # col_bytes
    Int,      # col_aligns
    Int32,    # n_cols
    Int32,    # n_stages
    Int,      # stages_host
    Int,      # stage_buf_bytes
    Int,      # consts_ptr
    UInt64,   # consts_len
    Int,      # set_bytes_ptr
    UInt64,   # set_bytes_len
    Int,      # set_meta_ptr
    UInt64,   # set_meta_len
    UInt64,   # n_rows
    Int32,    # nkw
    Int32,    # n_slots
    Int32,    # ht_cap
    Int,      # pins
    Int32,    # n_pins
    Int,      # agg_kinds
    Int,      # out_ngroups
    Int,      # out_full
    Int,      # out_ovf
    Int,      # out_kw_buf
    Int,      # out_vals_buf
    Int,      # out_cnt_buf
) thin abi("C") -> Int32

comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]
# State block: [0]=init, [1]=ok, [2]=avail_addr, [3]=run_agg_addr, [4]=mutex_ptr, [5]=pin_addr, [6]=unpin_addr,
#              [7]=run_join_agg_addr, [8]=run_hashed_addr, [9]=free_buf_addr
comptime _StateP = Pointer[Int64, MutUntrackedOrigin]


def _rt_init() -> _OPQ:
    var p = unsafe_alloc[Int64](10)
    for i in range(10):
        p[i] = 0
    var mutex = unsafe_alloc[UInt8](64)
    for i in range(64):
        mutex[i] = 0
    comptime if CompilationTarget.is_macos():
        _ = external_call["pthread_mutex_init", Int32](Int(mutex), 0)
    p[4] = Int64(Int(mutex))
    return _OPQ(p.unsafe_bitcast[NoneType]())


def _rt_keep(p: _OPQ):
    pass


def _rt_state() -> _StateP:
    return _get_global["omxcore.metal_jit.rt", _rt_init, _rt_keep]().value().unsafe_bitcast[Int64]()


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
        mem.unsafe_free()
        return False
    var fa = mem[].get_symbol[_FnAvail]("omx_metal_available")
    var fr = mem[].get_symbol[_FnRunAgg]("omx_metal_run_agg")
    var fp = mem[].get_symbol[_FnPinTable]("omx_metal_pin_table")
    var fu = mem[].get_symbol[_FnUnpinTable]("omx_metal_unpin_table")
    var fj = mem[].get_symbol[_FnRunJoinAgg]("omx_metal_run_join_agg")
    var fh = mem[].get_symbol[_FnRunHashed]("omx_metal_run_hashed")
    var ff = mem[].get_symbol[_FnFreeBuf]("omx_metal_free_buf")
    if not fa or not fr or not fp or not fu:
        return False
    var a_addr = Int(fa.value())
    var r_addr = Int(fr.value())
    var fn_a = Pointer(to=a_addr).unsafe_bitcast[_FnAvail]()[]   # lifetime: ok (read here)
    if fn_a() == 0:
        return False
    st[2] = Int64(a_addr)
    st[3] = Int64(r_addr)
    st[5] = Int64(Int(fp.value()))
    st[6] = Int64(Int(fu.value()))
    st[7] = Int64(Int(fj.value())) if fj else Int64(0)
    st[8] = Int64(Int(fh.value())) if fh else Int64(0)
    st[9] = Int64(Int(ff.value())) if ff else Int64(0)
    st[1] = 1
    return True


def metal_jit_free_buf(ptr: Int):
    if ptr == 0 or not metal_jit_available():
        return
    var st = _rt_state()
    var f_addr = Int(st[9])
    if f_addr == 0:
        return
    var fn_f = Pointer(to=f_addr).unsafe_bitcast[_FnFreeBuf]()[]   # lifetime: ok (read here)
    fn_f(ptr)


def metal_jit_pin_buffers(addrs: List[UInt64], bytes: List[UInt64], aligns: List[Int32]) -> Int:
    """Pins a table's host buffers as persistent zero-copy MTLBuffers on Apple Silicon (returns handle or 0)."""
    if len(addrs) == 0 or not metal_jit_available():
        return 0
    var st = _rt_state()
    var p_addr = Int(st[5])
    if p_addr == 0:
        return 0
    var fn_pin = Pointer(to=p_addr).unsafe_bitcast[_FnPinTable]()[]   # lifetime: ok (read here)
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
    var fn_unpin = Pointer(to=u_addr).unsafe_bitcast[_FnUnpinTable]()[]   # lifetime: ok (read here)
    fn_unpin(handle)


def metal_jit_available() -> Bool:
    """True on macOS Apple Silicon when libomxmetal.dylib loads and finds a unified-memory Metal GPU."""
    comptime if CompilationTarget.is_macos() and default_accelerator().is_apple_gpu() and not is_defined["OMXCORE_NO_METAL_JIT"]() and not is_defined["MXFRAME_NO_GPU"]():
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


def _append_cmp_op(mut out: String, cmp: Int):
    # Append directly instead of returning a String literal table: Mojo 1.1.0 macOS arm64
    # --emit shared-lib mislinks duplicate LLVM switch.table length arrays into __DATA_CONST.__const.
    if cmp == _OP_LT:
        out += "<"
    elif cmp == _OP_LE:
        out += "<="
    elif cmp == _OP_GT:
        out += ">"
    elif cmp == _OP_GE:
        out += ">="
    elif cmp == _OP_EQ:
        out += "=="
    else:
        out += "!="


def _op_supported(op: Int, c: Int = 0) -> Bool:
    if op == _OP_I2F or op == _OP_EQ or op == _OP_NE:
        return c == 0
    return (
        op == _OP_LOAD_CONST or op == _OP_LOADI or op == _OP_ICMPCOL or
        op == _OP_IADD or op == _OP_ISUB or op == _OP_IMUL or op == _OP_F2I or
        op == _OP_AND or op == _OP_OR or op == _OP_NOT or op == _OP_SELECT or
        op == _OP_IN_SET or op == _OP_ISNULL or op == _OP_IDIV or op == _OP_IMOD or
        op == _OP_IMIN or op == _OP_IMAX or op == _OP_ICMP or op == _OP_TAB or
        op == _OP_ISET or op == _OP_FLAG
    )


def _ops_supported(pred: List[Int32], body: List[Int32], set_meta_len: Int = -1) -> Bool:
    """Validates all opcodes in pred+body and proves OP_EQ/OP_NE (c==0) only compare boolean {0,1} registers
    (rejecting three-valued-logic comparisons against float-bit LOAD_CONST 0.5 / 1.0)."""
    var max_r = 0
    for idx_arr in range(2):
        var arr = pred.copy() if idx_arr == 0 else body.copy()
        for i in range(len(arr) // 5):
            var d = Int(arr[i * 5 + 1])
            if d > max_r:
                max_r = d
    var is_bool01 = List[Bool](length=max_r + 1, fill=False)
    for idx_arr in range(2):
        var arr = pred.copy() if idx_arr == 0 else body.copy()
        for i in range(len(arr) // 5):
            var op = Int(arr[i * 5])
            var d = Int(arr[i * 5 + 1])
            var a = Int(arr[i * 5 + 2])
            var b = Int(arr[i * 5 + 3])
            var c = Int(arr[i * 5 + 4])
            if not _op_supported(op, c):
                return False
            if op == _OP_EQ or op == _OP_NE:
                if a < 0 or b < 0 or a >= len(is_bool01) or b >= len(is_bool01):
                    return False
                if not is_bool01[a] or not is_bool01[b]:
                    return False
            if (op == _OP_IN_SET or op == _OP_TAB or op == _OP_ISET) and set_meta_len >= 0:
                if b < 0 or b * 3 + 2 >= set_meta_len:
                    return False
            if d >= 0 and d < len(is_bool01):
                if (op == _OP_ICMP or op == _OP_ICMPCOL or op == _OP_ISNULL or
                    op == _OP_IN_SET or op == _OP_ISET or op == _OP_AND or
                    op == _OP_OR or op == _OP_NOT or op == _OP_EQ or op == _OP_NE):
                    is_bool01[d] = True
                elif op == _OP_SELECT:
                    var ok_bc = (b >= 0 and c >= 0 and b < len(is_bool01) and c < len(is_bool01) and is_bool01[b] and is_bool01[c])
                    is_bool01[d] = ok_bc
                else:
                    is_bool01[d] = False
    return True


def _isnull_bit_base_ok(pred: List[Int32], body: List[Int32], dtypes: List[Int32], col_addrs: List[UInt64]) -> Bool:
    for idx_arr in range(2):
        var arr = pred.copy() if idx_arr == 0 else body.copy()
        for i in range(len(arr) // 5):
            if Int(arr[i * 5]) == _OP_ISNULL:
                var a = Int(arr[i * 5 + 2])
                if a < 0 or a >= len(dtypes):
                    return False
                var slot = Int(dtypes[a]) >> 8
                if slot + 1 < len(col_addrs) and col_addrs[slot + 1] != 0:
                    return False
    return True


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
    if not _ops_supported(pred, body):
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


def _msl_col_expr(
    col_i: Int, dtypes: List[Int32], col_has_data: List[Bool],
    cstage: List[Int32], stage_fmode: List[Int], use_ptr_array: Bool,
) -> String:
    if not col_has_data[col_i]:
        return "0LL"
    var dt = Int(dtypes[col_i]) & 255
    var cty = "uint8_t" if dt == 4 else ("int32_t" if dt == 0 else "int64_t")
    var base = "((device const " + cty + " *)col_ptrs[" + String(col_i) + "])" if use_ptr_array else ("c" + String(col_i))
    var st = Int(cstage[col_i]) if col_i < len(cstage) else -1
    if st < 0:
        return "(int64_t)" + base + "[idx]"
    var br = "br" + String(st)
    var fmode = stage_fmode[st] if st < len(stage_fmode) else _JFM_INNER
    if fmode == _JFM_LEFT:
        return "(" + br + " < 0 ? 0LL : (int64_t)" + base + "[(uint64_t)" + br + "])"
    return "(int64_t)" + base + "[(uint64_t)" + br + "]"


def _emit_inst(
    mut out: String, op: Int, dst: Int, a: Int, b: Int, c: Int,
    dtypes: List[Int32], col_has_data: List[Bool], indent: String,
    cstage: List[Int32] = List[Int32](), stage_fmode: List[Int] = List[Int](), use_ptr_array: Bool = False,
):
    var rd = "r" + String(dst)
    if op == _OP_LOADI:
        out += indent + rd + " = " + _msl_col_expr(a, dtypes, col_has_data, cstage, stage_fmode, use_ptr_array) + ";\n"
    elif op == _OP_LOAD_CONST:
        out += indent + rd + " = consts[" + String(a) + "];\n"
    elif op == _OP_ICMPCOL:
        var thr = "consts[" + String(b) + "]"
        var vx = _msl_col_expr(a, dtypes, col_has_data, cstage, stage_fmode, use_ptr_array)
        out += indent + rd + " = (" + vx + " "
        _append_cmp_op(out, c)
        out += " " + thr + ") ? 1LL : 0LL;\n"
    elif op == _OP_IADD:
        out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; int64_t _r = (int64_t)((uint64_t)_x + (uint64_t)_y); if (((_x ^ _r) & (_y ^ _r)) < 0) ovf_local = 1; " + rd + " = _r; }\n"
    elif op == _OP_ISUB:
        out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; int64_t _r = (int64_t)((uint64_t)_x - (uint64_t)_y); if (((_x ^ _y) & (_x ^ _r)) < 0) ovf_local = 1; " + rd + " = _r; }\n"
    elif op == _OP_IMUL:
        out += indent + "{ int64_t _x = r" + String(a) + ", _y = r" + String(b) + "; int64_t _r = (int64_t)((uint64_t)_x * (uint64_t)_y); if (((((uint64_t)_x + 2147483648ULL) | ((uint64_t)_y + 2147483648ULL)) >> 32) != 0ULL) { if (mulhi(_x, _y) != (_r >> 63)) ovf_local = 1; } " + rd + " = _r; }\n"
    elif op == _OP_F2I:
        out += indent + rd + " = r" + String(a) + ";\n"
    elif op == _OP_I2F:
        out += indent + "{ int64_t _v = r" + String(a) + "; if (_v > 9007199254740992LL || _v < -9007199254740992LL) ovf_local = 1; " + rd + " = _v; }\n"
    elif op == _OP_AND:
        out += indent + rd + " = (r" + String(a) + " != 0 && r" + String(b) + " != 0) ? 1LL : 0LL;\n"
    elif op == _OP_OR:
        out += indent + rd + " = (r" + String(a) + " != 0 || r" + String(b) + " != 0) ? 1LL : 0LL;\n"
    elif op == _OP_NOT:
        out += indent + rd + " = (r" + String(a) + " == 0) ? 1LL : 0LL;\n"
    elif op == _OP_SELECT:
        out += indent + rd + " = (r" + String(a) + " != 0) ? r" + String(b) + " : r" + String(c) + ";\n"
    elif op == _OP_IN_SET:
        out += indent + "{ int64_t _off = set_meta[" + String(b * 3) + "]; int64_t _len = set_meta[" + String(b * 3 + 1) + "]; int64_t _lo = set_meta[" + String(b * 3 + 2) + "]; int64_t _x = r" + String(a) + "; " + rd + " = (_len > 0 && _x >= _lo && ((uint64_t)_x - (uint64_t)_lo) < (uint64_t)_len && set_bytes[_off + (int64_t)((uint64_t)_x - (uint64_t)_lo)] != 0) ? 1LL : 0LL; }\n"
    elif op == _OP_ISNULL:
        var st = Int(cstage[a]) if a < len(cstage) else -1
        var slot = Int(dtypes[a]) >> 8
        var ptr_expr = "((device const uint8_t *)col_ptrs[" + String(slot) + "])" if use_ptr_array else ("((device const uint8_t *)c" + String(slot) + ")")
        if st >= 0:
            var br = "br" + String(st)
            var fmode = stage_fmode[st] if st < len(stage_fmode) else _JFM_INNER
            if slot >= len(col_has_data) or not col_has_data[slot]:
                if fmode == _JFM_LEFT:
                    out += indent + rd + " = (" + br + " < 0) ? 1LL : 0LL;\n"
                else:
                    out += indent + rd + " = 0LL;\n"
            else:
                if fmode == _JFM_LEFT:
                    out += indent + rd + " = (" + br + " < 0 || (((" + ptr_expr + "[(uint64_t)" + br + " >> 3] >> ((uint64_t)" + br + " & 7u)) & 1u) == 0u)) ? 1LL : 0LL;\n"
                else:
                    out += indent + rd + " = ((((" + ptr_expr + "[(uint64_t)" + br + " >> 3] >> ((uint64_t)" + br + " & 7u)) & 1u) == 0u)) ? 1LL : 0LL;\n"
        else:
            if slot >= len(col_has_data) or not col_has_data[slot]:
                out += indent + rd + " = 0LL;\n"
            else:
                out += indent + rd + " = ((((" + ptr_expr + "[idx >> 3] >> (idx & 7u)) & 1u) == 0u)) ? 1LL : 0LL;\n"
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
        out += indent + rd + " = (r" + String(a) + " "
        _append_cmp_op(out, c)
        out += " r" + String(b) + ") ? 1LL : 0LL;\n"
    elif op == _OP_EQ:
        out += indent + rd + " = (r" + String(a) + " == r" + String(b) + ") ? 1LL : 0LL;\n"
    elif op == _OP_NE:
        out += indent + rd + " = (r" + String(a) + " != r" + String(b) + ") ? 1LL : 0LL;\n"
    elif op == _OP_TAB:
        out += indent + "{ int64_t _off = set_meta[" + String(b * 3) + "]; uint64_t _len = (uint64_t)set_meta[" + String(b * 3 + 1) + "]; int64_t _lo = set_meta[" + String(b * 3 + 2) + "]; uint64_t _dk = (uint64_t)r" + String(a) + " - (uint64_t)_lo; device const int64_t *_tab = (device const int64_t *)(set_bytes + _off); " + rd + " = (_dk < _len) ? _tab[_dk] : 0LL; }\n"
    elif op == _OP_ISET:
        out += indent + "{ int64_t _off = set_meta[" + String(b * 3) + "]; uint64_t _cap = (uint64_t)set_meta[" + String(b * 3 + 1) + "]; int64_t _hmin = set_meta[" + String(b * 3 + 2) + "]; device const int64_t *_tab = (device const int64_t *)(set_bytes + _off); int64_t _x = r" + String(a) + "; int64_t _hit = 0; if (_x == (-9223372036854775807LL - 1LL)) { _hit = (_hmin != 0) ? 1LL : 0LL; } else if (_cap <= 1ULL) { _hit = (_cap == 1ULL && _tab[0] == _x) ? 1LL : 0LL; } else { uint _lg = 0; while ((1ULL << _lg) < _cap) _lg++; uint _sh = 64u - _lg; uint64_t _cm = _cap - 1ULL; uint64_t _h = ((uint64_t)_x * 0x9E3779B97F4A7C15ULL) >> _sh; while (true) { int64_t _y = _tab[_h]; if (_y == _x) { _hit = 1LL; break; } if (_y == (-9223372036854775807LL - 1LL)) break; _h = (_h + 1ULL) & _cm; } } " + rd + " = _hit; }\n"
    elif op == _OP_FLAG:
        out += indent + "if (r" + String(a) + " != 0) ovf_local = 1;\n"


def _emit_pred_short_circuit(
    mut out: String, pred: List[Int32], pred_reg: Int, n_regs: Int,
    dtypes: List[Int32], col_has_data: List[Bool], indent: String,
    cstage: List[Int32] = List[Int32](), stage_fmode: List[Int] = List[Int](),
    use_ptr_array: Bool = False, fail_stmt: String = "continue;",
):
    """Emits `pred` instructions with automatic conjunctive OP_AND short-circuiting so failed filters skip later column loads."""
    var n_ins = len(pred) // 5
    if pred_reg < 0 or n_ins == 0:
        return
    # Only short-circuit if pred has no side-effect/overflow-setting ops (preserves exact CPU error semantics).
    var has_side_fx = False
    for i in range(n_ins):
        var op = Int(pred[i * 5])
        if op == _OP_FLAG or op == _OP_IADD or op == _OP_ISUB or op == _OP_IMUL or op == _OP_IDIV or op == _OP_I2F:
            has_side_fx = True
            break
    if has_side_fx or pred_reg >= n_regs:
        for i in range(n_ins):
            _emit_inst(out, Int(pred[i * 5]), Int(pred[i * 5 + 1]), Int(pred[i * 5 + 2]), Int(pred[i * 5 + 3]), Int(pred[i * 5 + 4]),
                       dtypes, col_has_data, indent, cstage, stage_fmode, use_ptr_array)
        out += indent + "if (r" + String(pred_reg) + " == 0) " + fail_stmt + "\n"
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
                   dtypes, col_has_data, indent, cstage, stage_fmode, use_ptr_array)
        if cut_after[i]:
            out += indent + "if (r" + String(d) + " == 0) " + fail_stmt + "\n"
    out += indent + "if (r" + String(pred_reg) + " == 0) " + fail_stmt + "\n"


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
    if not _ops_supported(pred, body, len(set_meta)) or not _isnull_bit_base_ok(pred, body, dtypes, col_addrs):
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

    var msl_c = msl.as_c_string_span()
    var fn_c = fn_name.as_c_string_span()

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
    var fn_run = Pointer(to=r_addr).unsafe_bitcast[_FnRunAgg]()[]   # lifetime: ok (read here)
    var rc = Int(fn_run(
        key_hash,
        Int(msl_c.ptr()),
        Int(fn_c.ptr()),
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


# ── Wave 7C.3: Apple Silicon Metal JIT for Fused Joins & Hashed Group-By ──


def _msl_key_load_expr(ptr_expr: String, dt_code: Int) -> String:
    if dt_code == 2:
        return "(int64_t)((device const uint8_t *)" + ptr_expr + ")[idx]"
    if dt_code == 1:
        return "(int64_t)((device const int32_t *)" + ptr_expr + ")[idx]"
    return "((device const int64_t *)" + ptr_expr + ")[idx]"


def _emit_msl_pred_slice(
    mut s: String, pred: List[Int32], start_i: Int, count_i: Int, target_reg: Int, n_regs: Int,
    dtypes: List[Int32], col_has_data: List[Bool], cstage: List[Int32], stage_fmode: List[Int],
    indent: String, fail_stmt: String,
):
    if target_reg < 0 or count_i <= 0:
        return
    var sl = List[Int32](capacity=count_i * 5)
    for i in range(count_i * 5):
        sl.append(pred[start_i * 5 + i])
    _emit_pred_short_circuit(s, sl, target_reg, n_regs, dtypes, col_has_data, indent, cstage, stage_fmode, True, fail_stmt)


def _emit_msl_probe_stage(
    mut s: String, s_idx: Int, stages_host: List[Int64], indent: String, fail_stmt: String,
):
    var base = s_idx * _JOIN_STAGE_WORDS
    var jmode = Int(stages_host[base + 0])
    var fmode = Int(stages_host[base + 1])
    var unique = Int(stages_host[base + 2]) != 0
    var has_po = stages_host[base + 4] != 0
    var s5 = Int(stages_host[base + 5])
    var ok_is_bits = (s5 & 1) != 0
    var pk_dt = (s5 >> 8) & 255
    var pk2_dt = (s5 >> 16) & 255
    var has_bm = stages_host[base + 8] != 0
    var has_bloom = stages_host[base + 9] != 0
    var pbits_nz = stages_host[base + 14] > 0
    var has_pk2 = stages_host[base + 16] != 0
    var sb = String(base)

    if fmode == _JPM_NONE:
        s += indent + fail_stmt + "\n"
        return

    s += indent + "{\n"
    var ind = indent + "    "
    s += ind + "bool _pres = false;\n"
    s += ind + "int32_t _st_s = -1, _st_c = 0;\n"
    s += ind + "bool _usable = true;\n"
    if has_po:
        var po_e = "((device const uint8_t *)stages[" + sb + " + 4])"
        if ok_is_bits:
            s += ind + "_usable = (((" + po_e + "[idx >> 3] >> (idx & 7u)) & 1u) != 0u);\n"
        else:
            s += ind + "_usable = (" + po_e + "[idx] != 0u);\n"
    s += ind + "if (!_usable) {\n"
    if fmode == _JFM_LEFT or fmode == _JPM_ANTI:
        if s_idx == 0:
            s += ind + "    st0_start = -1; st0_cnt = 1;\n"
        else:
            s += ind + "    br" + String(s_idx) + " = -1;\n"
    else:
        s += ind + "    " + fail_stmt + "\n"
    s += ind + "} else {\n"
    var ind2 = ind + "    "
    if jmode != _JMODE_EMPTY:
        s += ind2 + "bool _in_pack = true;\n"
        s += ind2 + "int64_t _k = 0LL;\n"
        if has_pk2:
            s += ind2 + "uint64_t _d0 = (uint64_t)(" + _msl_key_load_expr("stages[" + sb + " + 3]", pk_dt) + " - stages[" + sb + " + 17]);\n"
            s += ind2 + "uint64_t _d1 = (uint64_t)(" + _msl_key_load_expr("stages[" + sb + " + 16]", pk2_dt) + " - stages[" + sb + " + 19]);\n"
            s += ind2 + "uint64_t _sp0 = (uint64_t)stages[" + sb + " + 18], _sp1 = (uint64_t)stages[" + sb + " + 20];\n"
            s += ind2 + "if (_d0 >= _sp0 || _d1 >= _sp1) _in_pack = false;\n"
            s += ind2 + "else _k = (int64_t)(_d0 + _d1 * _sp0);\n"
        else:
            s += ind2 + "_k = " + _msl_key_load_expr("stages[" + sb + " + 3]", pk_dt) + ";\n"
        s += ind2 + "uint64_t _du = (uint64_t)_k - (uint64_t)stages[" + sb + " + 6];\n"
        s += ind2 + "if (_in_pack && _du <= (uint64_t)stages[" + sb + " + 7]) {\n"
        var ind3 = ind2 + "    "
        if jmode == _JMODE_BITS:
            s += ind3 + "bool _ok = true;\n"
            if has_bloom:
                s += ind3 + "uint64_t _h = omx_mix((uint64_t)_k);\n"
                s += ind3 + "_ok = omx_bloom((device const uint64_t *)stages[" + sb + " + 9], (uint64_t)stages[" + sb + " + 10], _h);\n"
            s += ind3 + "if (_ok) {\n"
            s += ind3 + "    device const uint8_t *_bm = (device const uint8_t *)stages[" + sb + " + 8];\n"
            s += ind3 + "    if (((_bm[_du >> 3] >> (_du & 7u)) & 1u) != 0u) { _pres = true; _st_s = 0; _st_c = 1; }\n"
            s += ind3 + "}\n"
        elif jmode == _JMODE_DIRECT:
            s += ind3 + "bool _ok = true;\n"
            if has_bm:
                s += ind3 + "device const uint8_t *_bm = (device const uint8_t *)stages[" + sb + " + 8];\n"
                s += ind3 + "_ok = (((_bm[_du >> 3] >> (_du & 7u)) & 1u) != 0u);\n"
            s += ind3 + "if (_ok) {\n"
            s += ind3 + "    device const int32_t *_da = (device const int32_t *)stages[" + sb + " + 11];\n"
            if unique:
                s += ind3 + "    int32_t _v = _da[_du];\n"
                s += ind3 + "    if (_v >= 0) { _pres = true; _st_s = _v; _st_c = 1; }\n"
            else:
                s += ind3 + "    int32_t _ei = _da[_du];\n"
                s += ind3 + "    int32_t _bi = (_du > 0ULL) ? _da[_du - 1ULL] : 0;\n"
                s += ind3 + "    if (_ei > _bi) { _pres = true; _st_s = _bi; _st_c = _ei - _bi; }\n"
            s += ind3 + "}\n"
        elif jmode == _JMODE_HASH:
            s += ind3 + "bool _ok = true;\n"
            s += ind3 + "uint64_t _h = 0ULL;\n"
            if has_bm:
                s += ind3 + "device const uint8_t *_bm = (device const uint8_t *)stages[" + sb + " + 8];\n"
                s += ind3 + "_ok = (((_bm[_du >> 3] >> (_du & 7u)) & 1u) != 0u);\n"
                s += ind3 + "if (_ok) _h = omx_mix((uint64_t)_k);\n"
            elif has_bloom:
                s += ind3 + "_h = omx_mix((uint64_t)_k);\n"
                s += ind3 + "_ok = omx_bloom((device const uint64_t *)stages[" + sb + " + 9], (uint64_t)stages[" + sb + " + 10], _h);\n"
            else:
                s += ind3 + "_h = omx_mix((uint64_t)_k);\n"
            s += ind3 + "if (_ok) {\n"
            if pbits_nz:
                s += ind3 + "    uint64_t _part = _h >> (64u - (uint)stages[" + sb + " + 14]);\n"
            else:
                s += ind3 + "    uint64_t _part = 0ULL;\n"
            s += ind3 + "    device const int64_t *_eoff = (device const int64_t *)stages[" + sb + " + 12];\n"
            s += ind3 + "    int64_t _e0 = _eoff[_part], _e1 = _eoff[_part + 1ULL];\n"
            s += ind3 + "    if (_e1 > _e0) {\n"
            s += ind3 + "        uint64_t _mask = (uint64_t)(_e1 - _e0 - 1LL);\n"
            s += ind3 + "        uint64_t _tab = (uint64_t)stages[" + sb + " + 13] + 16ULL * (uint64_t)_e0;\n"
            s += ind3 + "        uint64_t _pos = _h & _mask;\n"
            s += ind3 + "        while (true) {\n"
            s += ind3 + "            uint64_t _e = _tab + 16ULL * _pos;\n"
            s += ind3 + "            int32_t _cnt = *((device const int32_t *)(_e + 8ULL));\n"
            s += ind3 + "            if (_cnt == 0) break;\n"
            s += ind3 + "            if (*((device const int64_t *)_e) == _k) { _pres = true; _st_s = *((device const int32_t *)(_e + 12ULL)); _st_c = " + ("1" if unique else "_cnt") + "; break; }\n"
            s += ind3 + "            _pos = (_pos + 1ULL) & _mask;\n"
            s += ind3 + "        }\n"
            s += ind3 + "    }\n"
            s += ind3 + "}\n"
        s += ind2 + "}\n"
    if fmode == _JFM_INNER:
        s += ind2 + "if (!_pres) " + fail_stmt + "\n"
        if s_idx == 0:
            s += ind2 + "st0_start = _st_s; st0_cnt = _st_c;\n"
        else:
            s += ind2 + "br" + String(s_idx) + " = _st_s;\n"
    elif fmode == _JFM_LEFT:
        if s_idx == 0:
            s += ind2 + "st0_start = _pres ? _st_s : -1; st0_cnt = _pres ? _st_c : 1;\n"
        else:
            s += ind2 + "br" + String(s_idx) + " = _pres ? _st_s : -1;\n"
    elif fmode == _JPM_SEMI:
        s += ind2 + "if (!_pres) " + fail_stmt + "\n"
        if s_idx == 0:
            s += ind2 + "st0_start = -1; st0_cnt = 1;\n"
        else:
            s += ind2 + "br" + String(s_idx) + " = -1;\n"
    else:
        s += ind2 + "if (_pres) " + fail_stmt + "\n"
        if s_idx == 0:
            s += ind2 + "st0_start = -1; st0_cnt = 1;\n"
        else:
            s += ind2 + "br" + String(s_idx) + " = -1;\n"
    s += ind + "}\n"
    s += indent + "}\n"


def _msl_join_helpers() -> String:
    return (
        "static inline uint64_t omx_mix(uint64_t z) {\n"
        "    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;\n"
        "    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;\n"
        "    return z ^ (z >> 31);\n"
        "}\n"
        "static inline bool omx_bloom(device const uint64_t *bp, uint64_t bmask, uint64_t h) {\n"
        "    uint64_t bits = (1ULL << (h & 63u)) | (1ULL << ((h >> 6) & 63u)) | (1ULL << ((h >> 12) & 63u));\n"
        "    return (bp[(h >> 18) & bmask] & bits) == bits;\n"
        "}\n\n"
    )


def _metal_join_dense_tg_ok(aggs: List[Int32], G: Int, A: Int) -> Bool:
    if (A * 3 + 2) * G * 4 > 28672:
        return False
    for i in range(len(aggs) // 5):
        if Int(aggs[i * 5]) != _OP_AGG_ISUM:
            return False
    return True


def metal_jit_join_supported(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    dtypes: List[Int32], col_addrs: List[UInt64],
    n_stages: Int, stages_host: List[Int64],
    n_groups: Int, n_slots: Int, keyed: Bool,
) -> Bool:
    if len(col_addrs) > METAL_JIT_MAX_JOIN_COLS or n_stages < 1 or n_stages > _MAX_JOIN_STAGES or n_groups < 1 or len(stages_host) < n_stages * _JOIN_STAGE_WORDS:
        return False
    if n_groups > 1 and not keyed:
        return False
    var dense = _is_dense_mode(n_groups, n_slots)
    if dense:
        if n_groups > METAL_JIT_MAX_DENSE_GROUPS or n_slots > METAL_JIT_MAX_DENSE_A or (n_slots + 1) * n_groups > METAL_JIT_MAX_DENSE_SLOTS:
            return False
        var st0_csr = (Int(stages_host[2]) == 0) and stages_host[15] != 0
        if st0_csr and not _metal_join_dense_tg_ok(aggs, n_groups, n_slots):
            return False
    for i in range(len(dtypes)):
        var lo = Int(dtypes[i]) & 255
        if lo != 0 and lo != 1 and lo != 4 and lo != 7 and lo != 8:
            return False
    if not _ops_supported(pred, body):
        return False
    for i in range(len(aggs) // 5):
        var op = Int(aggs[i * 5])
        if op != _OP_AGG_ISUM and op != _OP_AGG_IMIN and op != _OP_AGG_IMAX:
            return False
    for st in range(n_stages):
        var base = st * _JOIN_STAGE_WORDS
        var jmode = Int(stages_host[base + 0])
        var fmode = Int(stages_host[base + 1])
        var unique = Int(stages_host[base + 2]) != 0
        if jmode < 0 or jmode > 3 or fmode < 0 or fmode > 5:
            return False
        if st > 0 and not unique and fmode < 2:
            return False
    if not _isnull_bit_base_ok(pred, body, dtypes, col_addrs):
        return False
    return True


def emit_msl_join_agg(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, split_mode: Int, pre_n: Int, pre_reg: Int, post_reg: Int,
    n_regs: Int, dtypes: List[Int32], col_has_data: List[Bool], cstage: List[Int32],
    n_stages: Int, stages_host: List[Int64],
    n_groups: Int, n_slots: Int, keyed: Bool,
) -> String:
    """Wave 7C.3: Direct MSL JIT for dense/global fused joins on Apple Silicon unified memory."""
    var G = n_groups
    var A = n_slots
    var NS = (A + 1) * G
    var dense = _is_dense_mode(G, A)
    var dense_tg = dense and _metal_join_dense_tg_ok(aggs, G, A)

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

    var stage_fmode = List[Int](length=n_stages, fill=0)
    for st in range(n_stages):
        stage_fmode[st] = Int(stages_host[st * _JOIN_STAGE_WORDS + 1])

    var st0_unique = Int(stages_host[2]) != 0
    var st0_has_csr = (not st0_unique) and stages_host[15] != 0
    var n_pred = len(pred) // 5
    var n_body = len(body) // 5

    var s = String("#include <metal_stdlib>\nusing namespace metal;\n\n")
    s += _msl_join_helpers()
    s += "kernel void omx_jagg(\n"
    s += "    device const uint64_t *col_ptrs [[buffer(0)]],\n"
    s += "    device const int64_t *consts [[buffer(1)]],\n"
    s += "    device const uint8_t *set_bytes [[buffer(2)]],\n"
    s += "    device const int64_t *set_meta [[buffer(3)]],\n"
    s += "    device const int64_t *stages [[buffer(4)]],\n"
    s += "    constant uint64_t &n_rows [[buffer(5)]],\n"
    s += "    device int64_t *out_blocks [[buffer(6)]],\n"
    s += "    device int64_t *ovf_blocks [[buffer(7)]],\n"
    s += "    uint tid [[thread_index_in_threadgroup]],\n"
    s += "    uint bid [[threadgroup_position_in_grid]],\n"
    s += "    uint bdim [[threads_per_threadgroup]],\n"
    s += "    uint gdim [[threadgroups_per_grid]]\n"
    s += ") {\n"
    s += "    int32_t ovf_local = 0;\n"

    if dense and not dense_tg:
        # Non-CSR high-G / MIN-MAX dense mode: 32-lane residue reduction
        s += "    uint64_t boff = (uint64_t)bid * " + String(NS) + "ULL;\n"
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
        s += "                int32_t st0_start = -1, st0_cnt = 0, br0 = -1, br1 = -1, br2 = -1, br3 = -1;\n"
        if split_mode == 1 and pred_reg >= 0 and n_pred > 0:
            _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, "                ", "break;")
        elif split_mode == 2 and pre_n > 0:
            _emit_msl_pred_slice(s, pred, 0, pre_n, pre_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, "                ", "break;")
        _emit_msl_probe_stage(s, 0, stages_host, "                ", "break;")
        s += "                br0 = st0_start;\n"
        for st in range(1, n_stages):
            _emit_msl_probe_stage(s, st, stages_host, "                ", "break;")
        if split_mode == 2 and n_pred > pre_n:
            _emit_msl_pred_slice(s, pred, pre_n, n_pred - pre_n, post_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, "                ", "break;")
        elif split_mode == 0 and pred_reg >= 0 and n_pred > 0:
            _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, "                ", "break;")
        for i in range(n_body):
            _emit_inst(s, Int(body[i * 5]), Int(body[i * 5 + 1]), Int(body[i * 5 + 2]), Int(body[i * 5 + 3]), Int(body[i * 5 + 4]),
                       dtypes, col_has_data, "                ", cstage, stage_fmode, True)
        s += "                int64_t _g = " + ("r0" if keyed else "0LL") + ";\n"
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
        s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) { if (tid < _off) tg_g[tid] |= tg_g[tid + _off]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
        s += "    if (tid == 0) ovf_blocks[bid] = (int64_t)tg_g[0];\n"
        s += "}\n"
        return s^

    # Static SSA (G <= 8) OR Wait-free 96-bit Threadgroup Atomic Dense (G = 9..4096, works with CSR multi-match!)
    if dense_tg:
        s += "    threadgroup atomic_uint tg_cnt[" + String(G * 2) + "];\n"
        if A > 0:
            s += "    threadgroup atomic_uint tg_sum[" + String(A * G * 3) + "];\n"
        s += "    for (uint _i = tid; _i < " + String(G * 2) + "u; _i += bdim) atomic_store_explicit(&tg_cnt[_i], 0u, memory_order_relaxed);\n"
        if A > 0:
            s += "    for (uint _i = tid; _i < " + String(A * G * 3) + "u; _i += bdim) atomic_store_explicit(&tg_sum[_i], 0u, memory_order_relaxed);\n"
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    else:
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

    s += "    constexpr uint RPT = 8u;\n"
    s += "    uint64_t tile = (uint64_t)bdim * RPT;\n"
    s += "    uint64_t base = (uint64_t)bid * tile + (uint64_t)tid;\n"
    s += "    uint64_t stride = (uint64_t)gdim * tile;\n"
    s += "    while (base < n_rows) {\n"
    s += "        for (uint _k = 0; _k < RPT; ++_k) {\n"
    s += "            uint64_t idx = base + (uint64_t)_k * (uint64_t)bdim;\n"
    s += "            if (idx >= n_rows) break;\n"
    for r in range(max(n_regs, 1)):
        s += "            int64_t r" + String(r) + " = 0LL;\n"
    s += "            int32_t st0_start = -1, st0_cnt = 0, br0 = -1, br1 = -1, br2 = -1, br3 = -1;\n"

    if split_mode == 1 and pred_reg >= 0 and n_pred > 0:
        _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, "            ", "continue;")
    elif split_mode == 2 and pre_n > 0:
        _emit_msl_pred_slice(s, pred, 0, pre_n, pre_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, "            ", "continue;")

    _emit_msl_probe_stage(s, 0, stages_host, "            ", "continue;")
    var bind = String("                ") if st0_has_csr else String("            ")
    if st0_has_csr:
        s += "            device const int32_t *_csr0 = (device const int32_t *)stages[15];\n"
        s += "            for (int32_t _ei = 0; _ei < st0_cnt; ++_ei) {\n"
        s += "                br0 = (st0_start < 0) ? -1 : _csr0[(uint64_t)(st0_start + _ei)];\n"
    else:
        s += "            br0 = st0_start;\n"

    for st in range(1, n_stages):
        _emit_msl_probe_stage(s, st, stages_host, bind, "continue;")

    if split_mode == 2 and n_pred > pre_n:
        _emit_msl_pred_slice(s, pred, pre_n, n_pred - pre_n, post_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, bind, "continue;")
    elif split_mode == 0 and pred_reg >= 0 and n_pred > 0:
        _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, n_regs, dtypes, col_has_data, cstage, stage_fmode, bind, "continue;")

    for i in range(n_body):
        _emit_inst(s, Int(body[i * 5]), Int(body[i * 5 + 1]), Int(body[i * 5 + 2]), Int(body[i * 5 + 3]), Int(body[i * 5 + 4]),
                   dtypes, col_has_data, bind, cstage, stage_fmode, True)

    if dense_tg:
        s += bind + "int64_t _g = " + ("r0" if keyed else "0LL") + ";\n"
        s += bind + "if ((uint64_t)_g < " + String(G) + "ULL) {\n"
        s += bind + "    uint _gi = (uint)_g;\n"
        s += bind + "    uint32_t _co = atomic_fetch_add_explicit(&tg_cnt[_gi * 2u], 1u, memory_order_relaxed);\n"
        s += bind + "    if (_co == 0xFFFFFFFFu) atomic_fetch_add_explicit(&tg_cnt[_gi * 2u + 1u], 1u, memory_order_relaxed);\n"
        for a in range(A):
            if not slot_used[a]:
                continue
            var vr = "r" + String(slot_src[a])
            s += bind + "    { uint64_t _yu = (uint64_t)" + vr + "; uint32_t _y0 = (uint32_t)_yu, _y1 = (uint32_t)(_yu >> 32), _y2 = (" + vr + " < 0LL) ? 0xFFFFFFFFu : 0u; uint _sb = (" + String(a * G) + "u + _gi) * 3u; uint32_t _o0 = atomic_fetch_add_explicit(&tg_sum[_sb], _y0, memory_order_relaxed); uint32_t _c1 = (_o0 + _y0 < _o0) ? 1u : 0u; uint32_t _o1 = atomic_fetch_add_explicit(&tg_sum[_sb + 1u], _y1 + _c1, memory_order_relaxed); uint32_t _c2 = ((_o1 + _y1 + _c1 < _o1) || (_c1 != 0u && _y1 == 0xFFFFFFFFu)) ? 1u : 0u; if (_y2 + _c2 != 0u) atomic_fetch_add_explicit(&tg_sum[_sb + 2u], _y2 + _c2, memory_order_relaxed); }\n"
        s += bind + "}\n"
    elif G == 1 and not keyed:
        s += bind + "cnt_0 += 1LL;\n"
        for a in range(A):
            if not slot_used[a]:
                continue
            var k = slot_kind[a]
            var vr = "r" + String(slot_src[a])
            var ar = "acc_" + String(a) + "_0"
            if k == _OP_AGG_ISUM:
                s += bind + "{ int64_t _s = (int64_t)((uint64_t)" + ar + " + (uint64_t)" + vr + "); if (((" + ar + " ^ _s) & (" + vr + " ^ _s)) < 0) ovf_local = 1; " + ar + " = _s; }\n"
            elif k == _OP_AGG_IMIN:
                s += bind + ar + " = min(" + ar + ", " + vr + ");\n"
            else:
                s += bind + ar + " = max(" + ar + ", " + vr + ");\n"
    else:
        s += bind + "int64_t _g = " + ("r0" if keyed else "0LL") + ";\n"
        for g in range(G):
            var kw = "if" if g == 0 else "else if"
            s += bind + kw + " (_g == " + String(g) + "LL) {\n"
            s += bind + "    cnt_" + String(g) + " += 1LL;\n"
            for a in range(A):
                if not slot_used[a]:
                    continue
                var k = slot_kind[a]
                var vr = "r" + String(slot_src[a])
                var ar = "acc_" + String(a) + "_" + String(g)
                if k == _OP_AGG_ISUM:
                    s += bind + "    { int64_t _s = (int64_t)((uint64_t)" + ar + " + (uint64_t)" + vr + "); if (((" + ar + " ^ _s) & (" + vr + " ^ _s)) < 0) ovf_local = 1; " + ar + " = _s; }\n"
                elif k == _OP_AGG_IMIN:
                    s += bind + "    " + ar + " = min(" + ar + ", " + vr + ");\n"
                else:
                    s += bind + "    " + ar + " = max(" + ar + ", " + vr + ");\n"
            s += bind + "}\n"

    if st0_has_csr:
        s += "            }\n"
    s += "        }\n"
    s += "        base += stride;\n"
    s += "    }\n\n"

    s += "    uint64_t boff = (uint64_t)bid * " + String(NS) + "ULL;\n"
    s += "    threadgroup int64_t red[256];\n"
    if dense_tg:
        s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        s += "    for (uint _g = tid; _g < " + String(G) + "u; _g += bdim) {\n"
        s += "        uint64_t _c64 = (uint64_t)atomic_load_explicit(&tg_cnt[_g * 2u], memory_order_relaxed) | ((uint64_t)atomic_load_explicit(&tg_cnt[_g * 2u + 1u], memory_order_relaxed) << 32);\n"
        s += "        out_blocks[boff + " + String(A * G) + "ULL + (uint64_t)_g] = (int64_t)_c64;\n"
        for a in range(A):
            s += "        { uint _sb = (" + String(a * G) + "u + _g) * 3u; uint32_t _w0 = atomic_load_explicit(&tg_sum[_sb], memory_order_relaxed), _w1 = atomic_load_explicit(&tg_sum[_sb + 1u], memory_order_relaxed), _w2 = atomic_load_explicit(&tg_sum[_sb + 2u], memory_order_relaxed); int64_t _v = (int64_t)((uint64_t)_w0 | ((uint64_t)_w1 << 32)); if (_w2 != ((_v < 0LL) ? 0xFFFFFFFFu : 0u)) ovf_local = 1; out_blocks[boff + " + String(a * G) + "ULL + (uint64_t)_g] = _v; }\n"
        s += "    }\n"
    else:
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
            s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) { if (tid < _off) red[tid] += red[tid + _off]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
            s += "    if (tid == 0) out_blocks[boff + " + String(slot_i) + "ULL] = red[0];\n"
            s += "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"

    s += "    red[tid] = (int64_t)ovf_local; threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    s += "    for (uint _off = bdim >> 1; _off > 0; _off >>= 1) { if (tid < _off) red[tid] |= red[tid + _off]; threadgroup_barrier(mem_flags::mem_threadgroup); }\n"
    s += "    if (tid == 0) ovf_blocks[bid] = red[0];\n"
    s += "}\n"
    return s^


def run_metal_jit_join_agg(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, split_mode: Int, pre_n: Int, pre_reg: Int, post_reg: Int,
    n_regs: Int, dtypes: List[Int32],
    col_addrs: List[UInt64], col_bytes: List[UInt64], cstage: List[Int32],
    n_stages: Int, stages_host: List[Int64], stage_buf_bytes: List[UInt64],
    consts: List[Int64], set_bytes: List[UInt8], set_meta: List[Int64],
    n_rows: Int, n_groups: Int, n_slots: Int, keyed: Bool,
    pins: List[Int],
    mut out_vals: List[Int64], mut out_cnt: List[Int64], mut out_ovf: Int64,
) -> Int:
    if not metal_jit_available():
        return -1
    var st = _rt_state()
    var j_addr = Int(st[7])
    if j_addr == 0:
        return -1
    var n_cols = len(col_addrs)
    if not metal_jit_join_supported(pred, body, aggs, dtypes, col_addrs, n_stages, stages_host, n_groups, n_slots, keyed):
        return -2
    if not _ops_supported(pred, body, len(set_meta)):
        return -2
    var col_has_data = List[Bool](length=n_cols, fill=False)
    var col_aligns = List[Int32](length=max(n_cols, 1), fill=Int32(1))
    for i in range(n_cols):
        col_has_data[i] = col_addrs[i] != 0 and col_bytes[i] > 0
        var lo = Int(dtypes[i]) & 255
        col_aligns[i] = Int32(4) if lo == 0 else (Int32(8) if (lo == 1 or lo == 8) else Int32(1))

    var msl = emit_msl_join_agg(
        pred, body, aggs, pred_reg, split_mode, pre_n, pre_reg, post_reg,
        n_regs, dtypes, col_has_data, cstage, n_stages, stages_host, n_groups, n_slots, keyed,
    )
    var key_hash = _fnv1a_64(msl)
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

    var ovf_box = List[Int64](length=1, fill=0)
    var fn_name = String("omx_jagg")
    var msl_c = msl.as_c_string_span()
    var fn_c = fn_name.as_c_string_span()
    var dummy_u64 = List[UInt64](length=1, fill=0)
    var dummy_u8 = List[UInt8](length=1, fill=0)
    var dummy_i64 = List[Int64](length=1, fill=0)
    var dummy_pin = List[Int](length=1, fill=0)

    var dense_use = _is_dense_mode(n_groups, n_slots) and not _metal_join_dense_tg_ok(aggs, n_groups, n_slots)
    var fn_run = Pointer(to=j_addr).unsafe_bitcast[_FnRunJoinAgg]()[]   # lifetime: ok (read here)
    var rc = Int(fn_run(
        key_hash,
        Int(msl_c.ptr()),
        Int(fn_c.ptr()),
        Int(col_addrs.unsafe_ptr()) if n_cols > 0 else Int(dummy_u64.unsafe_ptr()),
        Int(col_bytes.unsafe_ptr()) if n_cols > 0 else Int(dummy_u64.unsafe_ptr()),
        Int(col_aligns.unsafe_ptr()),
        Int32(n_cols),
        Int32(n_stages),
        Int(stages_host.unsafe_ptr()),
        Int(stage_buf_bytes.unsafe_ptr()),
        Int(consts.unsafe_ptr()) if len(consts) > 0 else Int(dummy_i64.unsafe_ptr()),
        UInt64(len(consts) * 8),
        Int(set_bytes.unsafe_ptr()) if len(set_bytes) > 0 else Int(dummy_u8.unsafe_ptr()),
        UInt64(len(set_bytes)),
        Int(set_meta.unsafe_ptr()) if len(set_meta) > 0 else Int(dummy_i64.unsafe_ptr()),
        UInt64(len(set_meta) * 8),
        UInt64(n_rows),
        Int32(n_groups),
        Int32(n_slots),
        Int32(1) if dense_use else Int32(0),
        Int(pins.unsafe_ptr()) if len(pins) > 0 else Int(dummy_pin.unsafe_ptr()),
        Int32(len(pins)),
        Int(agg_kinds.unsafe_ptr()),
        Int(ident.unsafe_ptr()),
        Int(out_vals.unsafe_ptr()),
        Int(out_cnt.unsafe_ptr()),
        Int(ovf_box.unsafe_ptr()),
    ))
    _ = msl_c, fn_c
    _ = msl.byte_length(), fn_name.byte_length()
    _ = len(col_addrs), len(col_bytes), len(col_aligns), len(stages_host), len(stage_buf_bytes)
    _ = len(consts), len(set_bytes), len(set_meta), len(pins), len(agg_kinds), len(ident)
    _ = len(dummy_u64), len(dummy_u8), len(dummy_i64), len(dummy_pin)
    out_ovf = ovf_box[0]
    _ = len(ovf_box)
    return rc


def metal_jit_hashed_supported(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    dtypes: List[Int32], col_addrs: List[UInt64],
    n_stages: Int, stages_host: List[Int64],
    nkw: Int, n_slots: Int,
) -> Bool:
    if len(col_addrs) > METAL_JIT_MAX_JOIN_COLS or nkw < 1 or nkw > 16 or n_slots < 0 or n_stages < 0 or n_stages > _MAX_JOIN_STAGES:
        return False
    if n_stages > 0 and len(stages_host) < n_stages * _JOIN_STAGE_WORDS:
        return False
    for i in range(len(dtypes)):
        var lo = Int(dtypes[i]) & 255
        if lo != 0 and lo != 1 and lo != 4 and lo != 7 and lo != 8:
            return False
    if not _ops_supported(pred, body):
        return False
    for i in range(len(aggs) // 5):
        var op = Int(aggs[i * 5])
        if op != _OP_AGG_ISUM and op != _OP_AGG_IMIN and op != _OP_AGG_IMAX:
            return False
    for st in range(n_stages):
        var base = st * _JOIN_STAGE_WORDS
        var jmode = Int(stages_host[base + 0])
        var fmode = Int(stages_host[base + 1])
        var unique = Int(stages_host[base + 2]) != 0
        if jmode < 0 or jmode > 3 or fmode < 0 or fmode > 5:
            return False
        if st > 0 and not unique and fmode < 2:
            return False
    if not _isnull_bit_base_ok(pred, body, dtypes, col_addrs):
        return False
    return True


def emit_msl_hashed(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, split_mode: Int, pre_n: Int, pre_reg: Int, post_reg: Int,
    n_regs: Int, dtypes: List[Int32], col_has_data: List[Bool], cstage: List[Int32],
    n_stages: Int, stages_host: List[Int64],
    nkw: Int, n_slots: Int,
) -> String:
    """Wave 7C.3: Direct Metal 3.2 JIT for lock-free GPU hashed group-by (plain or fused join) on Apple Silicon."""
    var A = n_slots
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

    var stage_fmode = List[Int](length=n_stages, fill=0)
    for st in range(n_stages):
        stage_fmode[st] = Int(stages_host[st * _JOIN_STAGE_WORDS + 1])

    var st0_unique = (Int(stages_host[2]) != 0) if n_stages > 0 else True
    var st0_has_csr = (n_stages > 0) and (not st0_unique) and stages_host[15] != 0
    var n_pred = len(pred) // 5
    var n_body = len(body) // 5

    var s = String("#include <metal_stdlib>\nusing namespace metal;\n\n")
    s += _msl_join_helpers()
    s += "kernel void omx_hagg(\n"
    s += "    device const uint64_t *col_ptrs [[buffer(0)]],\n"
    s += "    device const int64_t *consts [[buffer(1)]],\n"
    s += "    device const uint8_t *set_bytes [[buffer(2)]],\n"
    s += "    device const int64_t *set_meta [[buffer(3)]],\n"
    s += "    device const int64_t *stages [[buffer(4)]],\n"
    s += "    constant uint64_t &n_rows [[buffer(5)]],\n"
    s += "    constant uint64_t &ht_mask [[buffer(6)]],\n"
    s += "    device atomic_uint *ht_state [[buffer(7)]],\n"
    s += "    device atomic_uint *ht_keys [[buffer(8)]],\n"
    s += "    device uint32_t *ht_vals [[buffer(9)]],\n"
    s += "    device atomic_uint *ht_cnt [[buffer(10)]],\n"
    s += "    device atomic_uint *ht_meta [[buffer(11)]],\n"
    s += "    uint tid [[thread_index_in_threadgroup]],\n"
    s += "    uint bid [[threadgroup_position_in_grid]],\n"
    s += "    uint bdim [[threads_per_threadgroup]],\n"
    s += "    uint gdim [[threadgroups_per_grid]]\n"
    s += ") {\n"
    s += "    int32_t ovf_local = 0;\n"
    s += "    constexpr uint RPT = 8u;\n"
    s += "    uint64_t tile = (uint64_t)bdim * RPT;\n"
    s += "    uint64_t base = (uint64_t)bid * tile + (uint64_t)tid;\n"
    s += "    uint64_t stride = (uint64_t)gdim * tile;\n"
    s += "    while (base < n_rows) {\n"
    s += "        if (atomic_load_explicit(&ht_meta[0], memory_order_relaxed) != 0u) break;\n"   # F-318: the table is full, this pass is thrown away: without the stop every row left walks 256 slots (16M different keys held the GPU for minutes)
    s += "        for (uint _k = 0; _k < RPT; ++_k) {\n"
    s += "            uint64_t idx = base + (uint64_t)_k * (uint64_t)bdim;\n"
    s += "            if (idx >= n_rows) break;\n"
    for r in range(max(n_regs, nkw)):
        s += "            int64_t r" + String(r) + " = 0LL;\n"
    s += "            int32_t st0_start = -1, st0_cnt = 0, br0 = -1, br1 = -1, br2 = -1, br3 = -1;\n"

    if n_stages == 0:
        if pred_reg >= 0 and n_pred > 0:
            _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, max(n_regs, nkw), dtypes, col_has_data, cstage, stage_fmode, "            ", "continue;")
    elif split_mode == 1 and pred_reg >= 0 and n_pred > 0:
        _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, max(n_regs, nkw), dtypes, col_has_data, cstage, stage_fmode, "            ", "continue;")
    elif split_mode == 2 and pre_n > 0:
        _emit_msl_pred_slice(s, pred, 0, pre_n, pre_reg, max(n_regs, nkw), dtypes, col_has_data, cstage, stage_fmode, "            ", "continue;")

    var bind = String("                ") if st0_has_csr else String("            ")
    if n_stages > 0:
        _emit_msl_probe_stage(s, 0, stages_host, "            ", "continue;")
        if st0_has_csr:
            s += "            device const int32_t *_csr0 = (device const int32_t *)stages[15];\n"
            s += "            for (int32_t _ei = 0; _ei < st0_cnt; ++_ei) {\n"
            s += "                br0 = (st0_start < 0) ? -1 : _csr0[(uint64_t)(st0_start + _ei)];\n"
        else:
            s += "            br0 = st0_start;\n"
        for st in range(1, n_stages):
            _emit_msl_probe_stage(s, st, stages_host, bind, "continue;")
        if split_mode == 2 and n_pred > pre_n:
            _emit_msl_pred_slice(s, pred, pre_n, n_pred - pre_n, post_reg, max(n_regs, nkw), dtypes, col_has_data, cstage, stage_fmode, bind, "continue;")
        elif split_mode == 0 and pred_reg >= 0 and n_pred > 0:
            _emit_msl_pred_slice(s, pred, 0, n_pred, pred_reg, max(n_regs, nkw), dtypes, col_has_data, cstage, stage_fmode, bind, "continue;")

    for i in range(n_body):
        _emit_inst(s, Int(body[i * 5]), Int(body[i * 5 + 1]), Int(body[i * 5 + 2]), Int(body[i * 5 + 3]), Int(body[i * 5 + 4]),
                   dtypes, col_has_data, bind, cstage, stage_fmode, True)

    # Hash keys r0..r{nkw-1}
    s += bind + "uint64_t _hh = 0x9E3779B97F4A7C15ULL;\n"
    for ki in range(nkw):
        s += bind + "_hh ^= omx_mix((uint64_t)r" + String(ki) + ") + 0x9E3779B97F4A7C15ULL + (_hh << 6) + (_hh >> 2);\n"
    s += bind + "uint64_t _slot = _hh & ht_mask;\n"
    s += bind + "int32_t _found = -1;\n"
    s += bind + "for (uint _pr = 0u; _found < 0 && _pr < 256u; ) {\n"
    s += bind + "    uint _st = atomic_load_explicit(&ht_state[_slot], memory_order_relaxed);\n"
    s += bind + "    if (_st == 2u) {\n"
    s += bind + "        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
    s += bind + "        bool _eq = true;\n"
    s += bind + "        uint64_t _kb = _slot * " + String(nkw * 2) + "ULL;\n"
    for ki in range(nkw):
        s += bind + "        { uint64_t _kv = (uint64_t)atomic_load_explicit(&ht_keys[_kb + " + String(ki * 2) + "ULL], memory_order_relaxed) | ((uint64_t)atomic_load_explicit(&ht_keys[_kb + " + String(ki * 2 + 1) + "ULL], memory_order_relaxed) << 32); if ((int64_t)_kv != r" + String(ki) + ") _eq = false; }\n"
    s += bind + "        if (_eq) { _found = (int32_t)_slot; }\n"
    s += bind + "        else { _slot = (_slot + 1ULL) & ht_mask; _pr += 1u; }\n"
    s += bind + "    } else if (_st == 0u) {\n"
    s += bind + "        uint _old = atomic_fetch_max_explicit(&ht_state[_slot], 1u, memory_order_relaxed);\n"
    s += bind + "        if (_old == 0u) {\n"
    s += bind + "            uint64_t _kb = _slot * " + String(nkw * 2) + "ULL;\n"
    for ki in range(nkw):
        s += bind + "            { uint64_t _ku = (uint64_t)r" + String(ki) + "; atomic_store_explicit(&ht_keys[_kb + " + String(ki * 2) + "ULL], (uint32_t)_ku, memory_order_relaxed); atomic_store_explicit(&ht_keys[_kb + " + String(ki * 2 + 1) + "ULL], (uint32_t)(_ku >> 32), memory_order_relaxed); }\n"
    s += bind + "            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);\n"
    s += bind + "            atomic_exchange_explicit(&ht_state[_slot], 2u, memory_order_relaxed);\n"
    s += bind + "            _found = (int32_t)_slot;\n"
    s += bind + "        }\n"
    s += bind + "    }\n"
    s += bind + "}\n"
    s += bind + "if (_found < 0) { atomic_store_explicit(&ht_meta[0], 1u, memory_order_relaxed); }\n"
    s += bind + "else {\n"
    s += bind + "    uint64_t _fs = (uint64_t)_found;\n"
    s += bind + "    uint32_t _co = atomic_fetch_add_explicit(&ht_cnt[_fs * 2ULL], 1u, memory_order_relaxed);\n"
    s += bind + "    if (_co == 0xFFFFFFFFu) atomic_fetch_add_explicit(&ht_cnt[_fs * 2ULL + 1ULL], 1u, memory_order_relaxed);\n"
    for a in range(A):
        if not slot_used[a]:
            continue
        var vr = "r" + String(slot_src[a])
        var k = slot_kind[a]
        if k == _OP_AGG_ISUM:
            s += bind + "    { uint64_t _yu = (uint64_t)" + vr + "; uint32_t _y0 = (uint32_t)_yu, _y1 = (uint32_t)(_yu >> 32), _y2 = (" + vr + " < 0LL) ? 0xFFFFFFFFu : 0u; device atomic_uint *_vp = (device atomic_uint *)(ht_vals + (_fs * " + String(A) + "ULL + " + String(a) + "ULL) * 4ULL); uint32_t _o0 = atomic_fetch_add_explicit(&_vp[0], _y0, memory_order_relaxed); uint32_t _c1 = (_o0 + _y0 < _o0) ? 1u : 0u; uint32_t _o1 = atomic_fetch_add_explicit(&_vp[1], _y1 + _c1, memory_order_relaxed); uint32_t _c2 = ((_o1 + _y1 + _c1 < _o1) || (_c1 != 0u && _y1 == 0xFFFFFFFFu)) ? 1u : 0u; if (_y2 + _c2 != 0u) atomic_fetch_add_explicit(&_vp[2], _y2 + _c2, memory_order_relaxed); }\n"
        elif k == _OP_AGG_IMIN:
            s += bind + "    { device atomic_ulong *_mp = (device atomic_ulong *)(ht_vals + (_fs * " + String(A) + "ULL + " + String(a) + "ULL) * 4ULL); atomic_min_explicit(_mp, (uint64_t)" + vr + " ^ 0x8000000000000000ULL, memory_order_relaxed); }\n"
        else:
            s += bind + "    { device atomic_ulong *_mp = (device atomic_ulong *)(ht_vals + (_fs * " + String(A) + "ULL + " + String(a) + "ULL) * 4ULL); atomic_max_explicit(_mp, (uint64_t)" + vr + " ^ 0x8000000000000000ULL, memory_order_relaxed); }\n"
    s += bind + "}\n"

    if st0_has_csr:
        s += "            }\n"
    s += "        }\n"
    s += "        base += stride;\n"
    s += "    }\n"
    s += "    if (ovf_local != 0) atomic_store_explicit(&ht_meta[1], 1u, memory_order_relaxed);\n"
    s += "}\n"
    return s^


def run_metal_jit_hashed(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, split_mode: Int, pre_n: Int, pre_reg: Int, post_reg: Int,
    n_regs: Int, dtypes: List[Int32],
    col_addrs: List[UInt64], col_bytes: List[UInt64], cstage: List[Int32],
    n_stages: Int, stages_host: List[Int64], stage_buf_bytes: List[UInt64],
    consts: List[Int64], set_bytes: List[UInt8], set_meta: List[Int64],
    n_rows: Int, nkw: Int, n_slots: Int, ht_cap: Int,
    pins: List[Int],
    mut out_ngroups: Int64, mut out_full: Int64, mut out_ovf: Int64,
    mut out_kw_ptr: Int, mut out_vals_ptr: Int, mut out_cnt_ptr: Int,
) -> Int:
    if not metal_jit_available():
        return -1
    var st = _rt_state()
    var h_addr = Int(st[8])
    if h_addr == 0:
        return -1
    var n_cols = len(col_addrs)
    if not metal_jit_hashed_supported(pred, body, aggs, dtypes, col_addrs, n_stages, stages_host, nkw, n_slots):
        return -2
    if not _ops_supported(pred, body, len(set_meta)):
        return -2
    var col_has_data = List[Bool](length=n_cols, fill=False)
    var col_aligns = List[Int32](length=max(n_cols, 1), fill=Int32(1))
    for i in range(n_cols):
        col_has_data[i] = col_addrs[i] != 0 and col_bytes[i] > 0
        var lo = Int(dtypes[i]) & 255
        col_aligns[i] = Int32(4) if lo == 0 else (Int32(8) if (lo == 1 or lo == 8) else Int32(1))

    var msl = emit_msl_hashed(
        pred, body, aggs, pred_reg, split_mode, pre_n, pre_reg, post_reg,
        n_regs, dtypes, col_has_data, cstage, n_stages, stages_host, nkw, n_slots,
    )
    var key_hash = _fnv1a_64(msl)
    var agg_kinds = List[Int32](length=max(n_slots, 1), fill=Int32(_OP_AGG_ISUM))
    for i in range(len(aggs) // 5):
        var op = Int(aggs[i * 5])
        var sl = Int(aggs[i * 5 + 1])
        if sl >= 0 and sl < n_slots:
            agg_kinds[sl] = Int32(op)

    var ng_box = List[Int64](length=1, fill=0)
    var full_box = List[Int64](length=1, fill=0)
    var ovf_box = List[Int64](length=1, fill=0)
    var kw_box = List[Int](length=1, fill=0)
    var vals_box = List[Int](length=1, fill=0)
    var cnt_box = List[Int](length=1, fill=0)

    var fn_name = String("omx_hagg")
    var msl_c = msl.as_c_string_span()
    var fn_c = fn_name.as_c_string_span()
    var dummy_u64 = List[UInt64](length=1, fill=0)
    var dummy_u8 = List[UInt8](length=1, fill=0)
    var dummy_i64 = List[Int64](length=1, fill=0)
    var dummy_pin = List[Int](length=1, fill=0)

    var fn_run = Pointer(to=h_addr).unsafe_bitcast[_FnRunHashed]()[]   # lifetime: ok (read here)
    var rc = Int(fn_run(
        key_hash,
        Int(msl_c.ptr()),
        Int(fn_c.ptr()),
        Int(col_addrs.unsafe_ptr()) if n_cols > 0 else Int(dummy_u64.unsafe_ptr()),
        Int(col_bytes.unsafe_ptr()) if n_cols > 0 else Int(dummy_u64.unsafe_ptr()),
        Int(col_aligns.unsafe_ptr()),
        Int32(n_cols),
        Int32(n_stages),
        Int(stages_host.unsafe_ptr()) if len(stages_host) > 0 else Int(dummy_i64.unsafe_ptr()),
        Int(stage_buf_bytes.unsafe_ptr()) if len(stage_buf_bytes) > 0 else Int(dummy_u64.unsafe_ptr()),
        Int(consts.unsafe_ptr()) if len(consts) > 0 else Int(dummy_i64.unsafe_ptr()),
        UInt64(len(consts) * 8),
        Int(set_bytes.unsafe_ptr()) if len(set_bytes) > 0 else Int(dummy_u8.unsafe_ptr()),
        UInt64(len(set_bytes)),
        Int(set_meta.unsafe_ptr()) if len(set_meta) > 0 else Int(dummy_i64.unsafe_ptr()),
        UInt64(len(set_meta) * 8),
        UInt64(n_rows),
        Int32(nkw),
        Int32(n_slots),
        Int32(ht_cap),
        Int(pins.unsafe_ptr()) if len(pins) > 0 else Int(dummy_pin.unsafe_ptr()),
        Int32(len(pins)),
        Int(agg_kinds.unsafe_ptr()),
        Int(ng_box.unsafe_ptr()),
        Int(full_box.unsafe_ptr()),
        Int(ovf_box.unsafe_ptr()),
        Int(kw_box.unsafe_ptr()),
        Int(vals_box.unsafe_ptr()),
        Int(cnt_box.unsafe_ptr()),
    ))
    _ = msl_c, fn_c
    _ = msl.byte_length(), fn_name.byte_length()
    _ = len(col_addrs), len(col_bytes), len(col_aligns), len(stages_host), len(stage_buf_bytes)
    _ = len(consts), len(set_bytes), len(set_meta), len(pins), len(agg_kinds)
    _ = len(dummy_u64), len(dummy_u8), len(dummy_i64), len(dummy_pin)
    out_ngroups = ng_box[0]
    out_full = full_box[0]
    out_ovf = ovf_box[0]
    out_kw_ptr = kw_box[0]
    out_vals_ptr = vals_box[0]
    out_cnt_ptr = cnt_box[0]
    _ = len(ng_box), len(full_box), len(ovf_box), len(kw_box), len(vals_box), len(cnt_box)
    return rc
