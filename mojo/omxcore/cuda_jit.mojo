"""
Wave 7B: Direct `Program` -> NVIDIA PTX 7.0 (`sm_80`) JIT backend via CUDA Driver API (`libcuda.so.1`).

Eliminates both NVIDIA GPU interpreter bottlenecks in one general framework upgrade:
  1. Direct 1-pass `Program` -> PTX compilation into SSA hardware registers (compact grid-stride loop,
     zero shared-memory register file, zero bytecode opcode dispatch loop, backward-dataflow conjunctive
     OP_AND short-circuiting, runtime constants buffer so filter literal changes reuse one compiled module).
  2. Static unrolled per-thread accumulators for small group counts (`G <= 8`, `(A+1)*G <= 80`, zero
     local-memory DRAM spill, warp-shuffle + 64-byte shared-memory reduction, zero global atomics).
  3. Hardware `mul.lo.s64` + `mul.hi.s64` signed 64-bit overflow detection, exact floor `OP_IDIV`/`OP_IMOD`.

Uses `libcuda.so.1` via `OwnedDLHandle` (already present on every NVIDIA system; zero NVRTC or C shim
dependency) and forward-compatible `sm_80` PTX (runs natively on Ampere RTX 3090/A100, Hopper H100, and
Blackwell G4). Zero effect on macOS or `-D MXFRAME_NO_GPU` builds.
"""

from std.sys import CompilationTarget, is_defined, stderr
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

comptime CUDA_JIT_MAX_COLS = 24
comptime CUDA_JIT_MAX_GROUPS = 8
comptime CUDA_JIT_MAX_ACC = 80
comptime CUDA_JIT_BLOCK_DIM = 256
comptime CUDA_JIT_RPT = 8
comptime _CACHE_CAP = 256

comptime _FnCuCtxCur = def(Int) thin abi("C") -> Int32
comptime _FnCuModLoad = def(Int, Int) thin abi("C") -> Int32
comptime _FnCuModUnload = def(Int) thin abi("C") -> Int32
comptime _FnCuModGetFn = def(Int, Int, Int) thin abi("C") -> Int32
comptime _FnCuLaunch = def(
    Int, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, Int, Int, Int
) thin abi("C") -> Int32
comptime _FnCuCtxSync = def() thin abi("C") -> Int32

comptime _OPQ = Optional[UnsafePointer[NoneType, MutUntrackedOrigin]]

# Cache entry (6 Int64s = 48 bytes):
#   [0]=cu_ctx, [1]=hash, [2]=ptx_len, [3]=ptx_ptr (heap copy for exact match), [4]=cu_mod, [5]=cu_fn
comptime _ENTRY_WORDS = 6

# State header (11 Int64s):
#   [0]=init, [1]=ok, [2]=mutex_ptr, [3]=fn_ctx_cur, [4]=fn_mod_load,
#   [5]=fn_mod_get_fn, [6]=fn_launch, [7]=fn_ctx_sync, [8]=cache_ptr, [9]=cache_len, [10]=fn_mod_unload
comptime _StateP = UnsafePointer[Int64, MutUntrackedOrigin]


def _rt_init() -> _OPQ:
    var st = unsafe_alloc[Int64](11)
    for i in range(11):
        st[i] = 0
    var mutex = unsafe_alloc[UInt8](64)
    for i in range(64):
        mutex[i] = 0
    comptime if CompilationTarget.is_linux():
        _ = external_call["pthread_mutex_init", Int32](Int(mutex), 0)
    var cache = unsafe_alloc[Int64](_CACHE_CAP * _ENTRY_WORDS)
    for i in range(_CACHE_CAP * _ENTRY_WORDS):
        cache[i] = 0
    st[2] = Int64(Int(mutex))
    st[8] = Int64(Int(cache))
    return _OPQ(st.bitcast[NoneType]())


def _rt_keep(p: _OPQ):
    pass


def _rt_state() -> _StateP:
    return _get_global["omxcore.cuda_jit.rt", _rt_init, _rt_keep]().value().bitcast[Int64]()


def _lock(st: _StateP):
    comptime if CompilationTarget.is_linux():
        _ = external_call["pthread_mutex_lock", Int32](Int(st[2]))


def _unlock(st: _StateP):
    comptime if CompilationTarget.is_linux():
        _ = external_call["pthread_mutex_unlock", Int32](Int(st[2]))


def cuda_jit_available() -> Bool:
    """True on Linux GPU builds when libcuda.so.1 driver API loads cleanly."""
    comptime if CompilationTarget.is_linux() and not is_defined["MXFRAME_NO_GPU"]() and not is_defined["OMXCORE_NO_CUDA_JIT"]():
        var st = _rt_state()
        _lock(st)
        if st[0] != 0:
            var ok = st[1] != 0
            _unlock(st)
            return ok
        st[0] = 1
        var mem = unsafe_alloc[OwnedDLHandle](1)
        try:
            mem.unsafe_write(OwnedDLHandle("libcuda.so.1", RTLD.NOW | RTLD.LOCAL))
        except:
            mem.free()
            _unlock(st)
            return False
        var f_ctx = mem[].get_symbol[_FnCuCtxCur]("cuCtxGetCurrent")
        var f_load = mem[].get_symbol[_FnCuModLoad]("cuModuleLoadData")
        var f_unload = mem[].get_symbol[_FnCuModUnload]("cuModuleUnload")
        var f_get = mem[].get_symbol[_FnCuModGetFn]("cuModuleGetFunction")
        var f_launch = mem[].get_symbol[_FnCuLaunch]("cuLaunchKernel")
        var f_sync = mem[].get_symbol[_FnCuCtxSync]("cuCtxSynchronize")
        if not f_ctx or not f_load or not f_unload or not f_get or not f_launch or not f_sync:
            _unlock(st)
            return False
        st[3] = Int64(Int(f_ctx.value()))
        st[4] = Int64(Int(f_load.value()))
        st[5] = Int64(Int(f_get.value()))
        st[6] = Int64(Int(f_launch.value()))
        st[7] = Int64(Int(f_sync.value()))
        st[10] = Int64(Int(f_unload.value()))
        st[1] = 1
        _unlock(st)
        return True
    else:
        return False


def _op_supported(op: Int) -> Bool:
    return (
        op == _OP_LOAD_CONST or op == _OP_LOADI or op == _OP_ICMPCOL or
        op == _OP_IADD or op == _OP_ISUB or op == _OP_IMUL or op == _OP_F2I or
        op == _OP_AND or op == _OP_OR or op == _OP_NOT or op == _OP_SELECT or
        op == _OP_ISNULL or op == _OP_IDIV or op == _OP_IMOD or op == _OP_IMIN or
        op == _OP_IMAX or op == _OP_ICMP or op == _OP_TAB or op == _OP_ISET or
        op == _OP_FLAG
    )


def cuda_jit_supported(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    dtypes: List[Int32], n_cols: Int, n_groups: Int, n_slots: Int, keyed: Bool = True,
) -> Bool:
    """Checks whether this Program can run on the direct PTX JIT backend."""
    if n_cols > CUDA_JIT_MAX_COLS or n_groups < 1 or n_groups > CUDA_JIT_MAX_GROUPS:
        return False
    if n_groups > 1 and not keyed:
        return False
    if (n_slots + 1) * n_groups > CUDA_JIT_MAX_ACC:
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


def _ptx_cmp(cmp: Int) -> String:
    if cmp == _OP_LT:
        return "lt"
    if cmp == _OP_LE:
        return "le"
    if cmp == _OP_GT:
        return "gt"
    if cmp == _OP_GE:
        return "ge"
    if cmp == _OP_EQ:
        return "eq"
    return "ne"


def _ptx_mov_i64(reg: String, v: Int64) -> String:
    if v == Int64.MIN:
        return "    mov.b64 " + reg + ", 0x8000000000000000;\n"
    return "    mov.s64 " + reg + ", " + String(v) + ";\n"


def _emit_ptx_load_col(mut out: String, dst_reg: String, col_i: Int, dtypes: List[Int32], col_has_data: List[Bool]):
    if not col_has_data[col_i]:
        out += "    mov.s64 " + dst_reg + ", 0;\n"
        return
    var dt = Int(dtypes[col_i]) & 255
    if dt == 4:
        out += "    add.u64 %addr, %cb" + String(col_i) + ", %idx;\n"
        out += "    ld.global.nc.u8 %u0, [%addr];\n"
        out += "    cvt.s64.u32 " + dst_reg + ", %u0;\n"
    elif dt == 0:
        out += "    shl.b64 %off, %idx, 2;\n"
        out += "    add.u64 %addr, %cb" + String(col_i) + ", %off;\n"
        out += "    ld.global.nc.s32 %s0, [%addr];\n"
        out += "    cvt.s64.s32 " + dst_reg + ", %s0;\n"
    else:
        out += "    shl.b64 %off, %idx, 3;\n"
        out += "    add.u64 %addr, %cb" + String(col_i) + ", %off;\n"
        out += "    ld.global.nc.s64 " + dst_reg + ", [%addr];\n"


def _emit_ptx_load_const(mut out: String, dst_reg: String, idx: Int):
    out += "    add.u64 %addr, %cp, " + String(idx * 8) + ";\n"
    out += "    ld.global.nc.s64 " + dst_reg + ", [%addr];\n"


def _emit_ptx_inst(
    mut out: String, op: Int, dst: Int, a: Int, b: Int, c: Int,
    dtypes: List[Int32], col_has_data: List[Bool], mut uid: Int,
):
    var rd = "%r" + String(dst)
    if op == _OP_LOADI:
        _emit_ptx_load_col(out, rd, a, dtypes, col_has_data)
    elif op == _OP_LOAD_CONST:
        _emit_ptx_load_const(out, rd, a)
    elif op == _OP_ICMPCOL:
        _emit_ptx_load_col(out, "%t0", a, dtypes, col_has_data)
        _emit_ptx_load_const(out, "%t1", b)
        out += "    setp." + _ptx_cmp(c) + ".s64 %p0, %t0, %t1;\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p0;\n"
    elif op == _OP_IADD:
        out += "    mov.s64 %x, %r" + String(a) + ";\n"
        out += "    mov.s64 %y, %r" + String(b) + ";\n"
        out += "    add.s64 %t0, %x, %y;\n"
        out += "    xor.b64 %t1, %x, %t0;\n"
        out += "    xor.b64 %t2, %y, %t0;\n"
        out += "    and.b64 %t1, %t1, %t2;\n"
        out += "    setp.lt.s64 %p0, %t1, 0;\n"
        out += "    @%p0 mov.u32 %ovf, 1;\n"
        out += "    mov.s64 " + rd + ", %t0;\n"
    elif op == _OP_ISUB:
        out += "    mov.s64 %x, %r" + String(a) + ";\n"
        out += "    mov.s64 %y, %r" + String(b) + ";\n"
        out += "    sub.s64 %t0, %x, %y;\n"
        out += "    xor.b64 %t1, %x, %y;\n"
        out += "    xor.b64 %t2, %x, %t0;\n"
        out += "    and.b64 %t1, %t1, %t2;\n"
        out += "    setp.lt.s64 %p0, %t1, 0;\n"
        out += "    @%p0 mov.u32 %ovf, 1;\n"
        out += "    mov.s64 " + rd + ", %t0;\n"
    elif op == _OP_IMUL:
        out += "    mov.s64 %x, %r" + String(a) + ";\n"
        out += "    mov.s64 %y, %r" + String(b) + ";\n"
        out += "    mul.lo.s64 %t0, %x, %y;\n"
        out += "    mul.hi.s64 %t1, %x, %y;\n"
        out += "    shr.s64 %t2, %t0, 63;\n"
        out += "    setp.ne.s64 %p0, %t1, %t2;\n"
        out += "    @%p0 mov.u32 %ovf, 1;\n"
        out += "    mov.s64 " + rd + ", %t0;\n"
    elif op == _OP_F2I:
        out += "    mov.s64 " + rd + ", %r" + String(a) + ";\n"
    elif op == _OP_AND:
        out += "    setp.ne.s64 %p0, %r" + String(a) + ", 0;\n"
        out += "    setp.ne.s64 %p1, %r" + String(b) + ", 0;\n"
        out += "    and.pred %p0, %p0, %p1;\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p0;\n"
    elif op == _OP_OR:
        out += "    setp.ne.s64 %p0, %r" + String(a) + ", 0;\n"
        out += "    setp.ne.s64 %p1, %r" + String(b) + ", 0;\n"
        out += "    or.pred %p0, %p0, %p1;\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p0;\n"
    elif op == _OP_NOT:
        out += "    setp.eq.s64 %p0, %r" + String(a) + ", 0;\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p0;\n"
    elif op == _OP_SELECT:
        out += "    setp.ne.s64 %p0, %r" + String(a) + ", 0;\n"
        out += "    selp.s64 " + rd + ", %r" + String(b) + ", %r" + String(c) + ", %p0;\n"
    elif op == _OP_ISNULL:
        var slot = Int(dtypes[a]) >> 8
        if slot >= len(col_has_data) or not col_has_data[slot]:
            out += "    mov.s64 " + rd + ", 0;\n"
        else:
            out += "    shr.u64 %off, %idx, 3;\n"
            out += "    add.u64 %addr, %cb" + String(slot) + ", %off;\n"
            out += "    ld.global.nc.u8 %u0, [%addr];\n"
            out += "    cvt.u32.u64 %u1, %idx;\n"
            out += "    and.b32 %u1, %u1, 7;\n"
            out += "    shr.u32 %u0, %u0, %u1;\n"
            out += "    and.b32 %u0, %u0, 1;\n"
            out += "    setp.eq.u32 %p0, %u0, 0;\n"
            out += "    selp.s64 " + rd + ", 1, 0, %p0;\n"
    elif op == _OP_IDIV:
        if c > 0 and c < 63:
            out += "    shr.s64 " + rd + ", %r" + String(a) + ", " + String(c) + ";\n"
        else:
            uid += 1
            var lbl = String(uid)
            out += "    mov.s64 %x, %r" + String(a) + ";\n"
            out += "    mov.s64 %y, %r" + String(b) + ";\n"
            out += "    setp.eq.s64 %p0, %y, 0;\n"
            out += "    @%p0 mov.s64 " + rd + ", 0;\n"
            out += "    @%p0 bra L_DIV_E_" + lbl + ";\n"
            out += "    mov.b64 %t2, 0x8000000000000000;\n"
            out += "    setp.eq.s64 %p0, %y, -1;\n"
            out += "    setp.eq.s64 %p1, %x, %t2;\n"
            out += "    and.pred %p0, %p0, %p1;\n"
            out += "    @%p0 mov.u32 %ovf, 1;\n"
            out += "    @%p0 mov.s64 " + rd + ", %x;\n"
            out += "    @%p0 bra L_DIV_E_" + lbl + ";\n"
            out += "    div.s64 %t0, %x, %y;\n"
            out += "    rem.s64 %t1, %x, %y;\n"
            out += "    setp.ne.s64 %p0, %t1, 0;\n"
            out += "    xor.b64 %t2, %t1, %y;\n"
            out += "    setp.lt.s64 %p1, %t2, 0;\n"
            out += "    and.pred %p0, %p0, %p1;\n"
            out += "    @%p0 sub.s64 %t0, %t0, 1;\n"
            out += "    mov.s64 " + rd + ", %t0;\n"
            out += "L_DIV_E_" + lbl + ":\n"
    elif op == _OP_IMOD:
        if c > 0 and c < 63:
            var mask_v = (Int64(1) << Int64(c)) - 1
            out += "    and.b64 " + rd + ", %r" + String(a) + ", " + String(mask_v) + ";\n"
        else:
            uid += 1
            var lbl = String(uid)
            out += "    mov.s64 %x, %r" + String(a) + ";\n"
            out += "    mov.s64 %y, %r" + String(b) + ";\n"
            out += "    setp.eq.s64 %p0, %y, 0;\n"
            out += "    setp.eq.s64 %p1, %y, -1;\n"
            out += "    or.pred %p0, %p0, %p1;\n"
            out += "    @%p0 mov.s64 " + rd + ", 0;\n"
            out += "    @%p0 bra L_MOD_E_" + lbl + ";\n"
            out += "    rem.s64 %t1, %x, %y;\n"
            out += "    setp.ne.s64 %p0, %t1, 0;\n"
            out += "    xor.b64 %t2, %t1, %y;\n"
            out += "    setp.lt.s64 %p1, %t2, 0;\n"
            out += "    and.pred %p0, %p0, %p1;\n"
            out += "    @%p0 add.s64 %t1, %t1, %y;\n"
            out += "    mov.s64 " + rd + ", %t1;\n"
            out += "L_MOD_E_" + lbl + ":\n"
    elif op == _OP_IMIN:
        out += "    min.s64 " + rd + ", %r" + String(a) + ", %r" + String(b) + ";\n"
    elif op == _OP_IMAX:
        out += "    max.s64 " + rd + ", %r" + String(a) + ", %r" + String(b) + ";\n"
    elif op == _OP_ICMP:
        out += "    setp." + _ptx_cmp(c) + ".s64 %p0, %r" + String(a) + ", %r" + String(b) + ";\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p0;\n"
    elif op == _OP_TAB:
        uid += 1
        var lbl = String(uid)
        var mb = b * 24
        out += "    add.u64 %addr, %sm, " + String(mb) + ";\n"
        out += "    ld.global.nc.u64 %off, [%addr];\n"
        out += "    ld.global.nc.u64 %ut0, [%addr+8];\n"
        out += "    ld.global.nc.u64 %ut2, [%addr+16];\n"
        out += "    mov.b64 %ut1, %r" + String(a) + ";\n"
        out += "    sub.u64 %ut1, %ut1, %ut2;\n"
        out += "    setp.lt.u64 %p0, %ut1, %ut0;\n"
        out += "    mov.s64 " + rd + ", 0;\n"
        out += "    @!%p0 bra L_TAB_E_" + lbl + ";\n"
        out += "    add.u64 %addr, %sb, %off;\n"
        out += "    shl.b64 %ut1, %ut1, 3;\n"
        out += "    add.u64 %addr, %addr, %ut1;\n"
        out += "    ld.global.nc.s64 " + rd + ", [%addr];\n"
        out += "L_TAB_E_" + lbl + ":\n"
    elif op == _OP_ISET:
        uid += 1
        var lbl = String(uid)
        var mb = b * 24
        out += "    add.u64 %addr, %sm, " + String(mb) + ";\n"
        out += "    ld.global.nc.u64 %off, [%addr];\n"
        out += "    ld.global.nc.u64 %ut0, [%addr+8];\n"       # cap (power of 2)
        out += "    ld.global.nc.s64 %t0, [%addr+16];\n"       # has_min
        out += "    mov.s64 %x, %r" + String(a) + ";\n"
        out += "    mov.b64 %t2, 0x8000000000000000;\n"
        out += "    setp.eq.s64 %p0, %x, %t2;\n"
        out += "    @!%p0 bra L_SET_C_" + lbl + ";\n"
        out += "    setp.ne.s64 %p1, %t0, 0;\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p1;\n"
        out += "    bra L_SET_E_" + lbl + ";\n"
        out += "L_SET_C_" + lbl + ":\n"
        out += "    mov.s64 " + rd + ", 0;\n"
        out += "    setp.le.u64 %p0, %ut0, 1;\n"
        out += "    @!%p0 bra L_SET_P_" + lbl + ";\n"
        out += "    setp.eq.u64 %p1, %ut0, 1;\n"
        out += "    @!%p1 bra L_SET_E_" + lbl + ";\n"
        out += "    add.u64 %addr, %sb, %off;\n"
        out += "    ld.global.nc.s64 %t1, [%addr];\n"
        out += "    setp.eq.s64 %p1, %t1, %x;\n"
        out += "    selp.s64 " + rd + ", 1, 0, %p1;\n"
        out += "    bra L_SET_E_" + lbl + ";\n"
        out += "L_SET_P_" + lbl + ":\n"
        out += "    sub.u64 %ut1, %ut0, 1;\n"                  # cm = cap - 1
        out += "    clz.b64 %u0, %ut0;\n"                      # 63 - lg -> sh = u0 + 1
        out += "    add.u32 %u0, %u0, 1;\n"                    # sh = 64 - lg
        out += "    mov.b64 %ut2, %x;\n"
        out += "    mul.lo.u64 %ut2, %ut2, 0x9E3779B97F4A7C15;\n"
        out += "    shr.u64 %ut2, %ut2, %u0;\n"                # h
        out += "    add.u64 %addr, %sb, %off;\n"               # tab base
        out += "L_SET_L_" + lbl + ":\n"
        out += "    shl.b64 %ut0, %ut2, 3;\n"
        out += "    add.u64 %ut0, %addr, %ut0;\n"
        out += "    ld.global.nc.s64 %t1, [%ut0];\n"
        out += "    setp.eq.s64 %p0, %t1, %x;\n"
        out += "    @%p0 mov.s64 " + rd + ", 1;\n"
        out += "    @%p0 bra L_SET_E_" + lbl + ";\n"
        out += "    setp.eq.s64 %p0, %t1, %t2;\n"
        out += "    @%p0 bra L_SET_E_" + lbl + ";\n"
        out += "    add.u64 %ut2, %ut2, 1;\n"
        out += "    and.b64 %ut2, %ut2, %ut1;\n"
        out += "    bra L_SET_L_" + lbl + ";\n"
        out += "L_SET_E_" + lbl + ":\n"
    elif op == _OP_FLAG:
        out += "    setp.ne.s64 %p0, %r" + String(a) + ", 0;\n"
        out += "    @%p0 mov.u32 %ovf, 1;\n"


def _compute_pred_cuts(pred: List[Int32], pred_reg: Int, n_regs: Int) -> List[Bool]:
    """Sound backward-dataflow conjunctive OP_AND short-circuit analysis (handles arbitrary register reuse)."""
    var n_ins = len(pred) // 5
    var cut_after = List[Bool](length=n_ins, fill=False)
    if pred_reg < 0 or n_ins == 0 or pred_reg >= n_regs:
        return cut_after^
    for i in range(n_ins):
        var op = Int(pred[i * 5])
        if op == _OP_FLAG or op == _OP_IADD or op == _OP_ISUB or op == _OP_IMUL or op == _OP_IDIV:
            return cut_after^
    var must_nz = List[Bool](length=max(n_regs, 1), fill=False)
    must_nz[pred_reg] = True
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
    return cut_after^


def _emit_ptx_combine(mut out: String, kind: Int, dst: String, rhs: String, guard_pred: String = ""):
    if kind == _OP_AGG_ISUM:
        out += "    add.s64 %t1, " + dst + ", " + rhs + ";\n"
        out += "    xor.b64 %t2, " + dst + ", %t1;\n"
        out += "    xor.b64 %t3, " + rhs + ", %t1;\n"
        out += "    and.b64 %t2, %t2, %t3;\n"
        out += "    setp.lt.s64 %p0, %t2, 0;\n"
        if guard_pred.byte_length() > 0:
            out += "    and.pred %p0, %p0, " + guard_pred + ";\n"
            out += "    @%p0 mov.u32 %ovf, 1;\n"
            out += "    @" + guard_pred + " mov.s64 " + dst + ", %t1;\n"
        else:
            out += "    @%p0 mov.u32 %ovf, 1;\n"
            out += "    mov.s64 " + dst + ", %t1;\n"
    elif kind == _OP_AGG_IMIN:
        if guard_pred.byte_length() > 0:
            out += "    @" + guard_pred + " min.s64 " + dst + ", " + dst + ", " + rhs + ";\n"
        else:
            out += "    min.s64 " + dst + ", " + dst + ", " + rhs + ";\n"
    else:
        if guard_pred.byte_length() > 0:
            out += "    @" + guard_pred + " max.s64 " + dst + ", " + dst + ", " + rhs + ";\n"
        else:
            out += "    max.s64 " + dst + ", " + dst + ", " + rhs + ";\n"


def _emit_ptx_reduce_slot(mut out: String, acc_reg: String, kind: Int, slot_i: Int, mut uid: Int):
    uid += 1
    var lbl = String(uid)
    out += "    mov.s64 %x, " + acc_reg + ";\n"
    for off in [16, 8, 4, 2, 1]:
        out += "    mov.b64 {%u0, %u1}, %x;\n"
        out += "    shfl.sync.down.b32 %u0, %u0, " + String(off) + ", 31, 0xffffffff;\n"
        out += "    shfl.sync.down.b32 %u1, %u1, " + String(off) + ", 31, 0xffffffff;\n"
        out += "    mov.b64 %t0, {%u0, %u1};\n"
        out += "    setp.lt.u32 %p2, %lane, " + String(32 - off) + ";\n"
        _emit_ptx_combine(out, kind, "%x", "%t0", "%p2")
    out += "    setp.eq.u32 %p0, %lane, 0;\n"
    out += "    @%p0 st.shared.s64 [%wsh], %x;\n"
    out += "    bar.sync 0;\n"
    out += "    setp.lt.u32 %p0, %tidx, 32;\n"
    out += "    @!%p0 bra L_RED_S_" + lbl + ";\n"
    if kind == _OP_AGG_IMIN:
        out += _ptx_mov_i64("%x", Int64.MAX)
    elif kind == _OP_AGG_IMAX:
        out += _ptx_mov_i64("%x", Int64.MIN)
    else:
        out += "    mov.s64 %x, 0;\n"
    out += "    setp.lt.u32 %p1, %tidx, 8;\n"
    out += "    @%p1 ld.shared.s64 %x, [%tsh];\n"
    for off in [4, 2, 1]:
        out += "    mov.b64 {%u0, %u1}, %x;\n"
        out += "    shfl.sync.down.b32 %u0, %u0, " + String(off) + ", 31, 0xffffffff;\n"
        out += "    shfl.sync.down.b32 %u1, %u1, " + String(off) + ", 31, 0xffffffff;\n"
        out += "    mov.b64 %t0, {%u0, %u1};\n"
        out += "    setp.lt.u32 %p2, %tidx, " + String(8 - off) + ";\n"
        _emit_ptx_combine(out, kind, "%x", "%t0", "%p2")
    out += "    setp.eq.u32 %p1, %tidx, 0;\n"
    out += "    @!%p1 bra L_RED_S_" + lbl + ";\n"
    out += "    add.u64 %addr, %boff, " + String(slot_i * 8) + ";\n"
    out += "    st.global.s64 [%addr], %x;\n"
    out += "L_RED_S_" + lbl + ":\n"
    out += "    bar.sync 0;\n"


def emit_ptx_agg(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, n_regs: Int, dtypes: List[Int32],
    col_has_data: List[Bool], n_groups: Int, n_slots: Int, keyed: Bool,
) -> String:
    """Generates a compact, self-contained PTX 7.0 (`sm_80`) kernel for any supported integer Program.
    Uses a rolled grid-stride loop (fast ~20 ms ptxas JIT) and runtime `consts` buffer for cache reuse."""
    var n_cols = len(dtypes)
    var G = n_groups
    var A = n_slots
    var NS = (A + 1) * G
    var uid = 0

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

    var cut_after = _compute_pred_cuts(pred, pred_reg, max(n_regs, 1))
    var n_pred = len(pred) // 5
    var n_body = len(body) // 5

    var s = String(".version 7.0\n.target sm_80\n.address_size 64\n\n")
    s += ".visible .entry omx_agg(\n"
    for i in range(n_cols):
        s += "    .param .u64 p_c" + String(i) + ",\n"
    s += "    .param .u64 p_cp,\n"
    s += "    .param .u64 p_sb,\n"
    s += "    .param .u64 p_sm,\n"
    s += "    .param .u64 p_nrows,\n"
    s += "    .param .u64 p_out,\n"
    s += "    .param .u64 p_ovf\n"
    s += ")\n.maxntid 256, 1, 1\n{\n"
    s += "    .shared .align 8 .b64 sh[8];\n"
    s += "    .reg .u32 %tidx, %bid, %gdim, %lane, %warp, %u0, %u1, %ovf, %ki;\n"
    s += "    .reg .s32 %s0;\n"
    s += "    .reg .u64 %base, %stride, %idx, %nrows, %addr, %off, %out, %ovfp, %cp, %sb, %sm, %boff, %ut0, %ut1, %ut2, %shbase, %wsh, %tsh;\n"
    s += "    .reg .s64 %t0, %t1, %t2, %t3, %x, %y, %g;\n"
    s += "    .reg .pred %p0, %p1, %p2;\n"
    for i in range(n_cols):
        s += "    .reg .u64 %cb" + String(i) + ";\n"
    for r in range(max(n_regs, 1)):
        s += "    .reg .s64 %r" + String(r) + ";\n"
    for g in range(G):
        s += "    .reg .s64 %cnt_" + String(g) + ";\n"
    for a in range(A):
        for g in range(G):
            s += "    .reg .s64 %acc_" + String(a) + "_" + String(g) + ";\n"

    # Load parameters
    for i in range(n_cols):
        s += "    ld.param.u64 %cb" + String(i) + ", [p_c" + String(i) + "];\n"
    s += "    ld.param.u64 %cp, [p_cp];\n"
    s += "    ld.param.u64 %sb, [p_sb];\n"
    s += "    ld.param.u64 %sm, [p_sm];\n"
    s += "    ld.param.u64 %nrows, [p_nrows];\n"
    s += "    ld.param.u64 %out, [p_out];\n"
    s += "    ld.param.u64 %ovfp, [p_ovf];\n"

    s += "    mov.u32 %tidx, %tid.x;\n"
    s += "    mov.u32 %bid, %ctaid.x;\n"
    s += "    mov.u32 %gdim, %nctaid.x;\n"
    s += "    and.b32 %lane, %tidx, 31;\n"
    s += "    shr.u32 %warp, %tidx, 5;\n"
    s += "    mov.u32 %ovf, 0;\n"
    s += "    mul.wide.u32 %base, %bid, " + String(CUDA_JIT_BLOCK_DIM * CUDA_JIT_RPT) + ";\n"
    s += "    cvt.u64.u32 %off, %tidx;\n"
    s += "    add.u64 %base, %base, %off;\n"
    s += "    mul.wide.u32 %stride, %gdim, " + String(CUDA_JIT_BLOCK_DIM * CUDA_JIT_RPT) + ";\n"

    # Init static SSA accumulators
    for g in range(G):
        s += "    mov.s64 %cnt_" + String(g) + ", 0;\n"
    for a in range(A):
        var init_v = Int64(0)
        if slot_kind[a] == _OP_AGG_IMIN:
            init_v = Int64.MAX
        elif slot_kind[a] == _OP_AGG_IMAX:
            init_v = Int64.MIN
        for g in range(G):
            s += _ptx_mov_i64("%acc_" + String(a) + "_" + String(g), init_v)

    s += "L_OUTER:\n"
    s += "    setp.ge.u64 %p0, %base, %nrows;\n"
    s += "    @%p0 bra L_DONE;\n"
    s += "    mov.u32 %ki, 0;\n"
    s += "    mov.u64 %idx, %base;\n"
    s += "L_INNER:\n"
    s += "    setp.ge.u64 %p0, %idx, %nrows;\n"
    s += "    @%p0 bra L_DONE;\n"
    for r in range(max(n_regs, 1)):
        s += "    mov.s64 %r" + String(r) + ", 0;\n"
    # 1. Predicate with backward-dataflow short-circuiting
    if pred_reg >= 0 and n_pred > 0:
        for i in range(n_pred):
            var op = Int(pred[i * 5])
            var d = Int(pred[i * 5 + 1])
            _emit_ptx_inst(s, op, d, Int(pred[i * 5 + 2]), Int(pred[i * 5 + 3]), Int(pred[i * 5 + 4]),
                           dtypes, col_has_data, uid)
            if cut_after[i]:
                s += "    setp.eq.s64 %p0, %r" + String(d) + ", 0;\n"
                s += "    @%p0 bra L_NEXT;\n"
        s += "    setp.eq.s64 %p0, %r" + String(pred_reg) + ", 0;\n"
        s += "    @%p0 bra L_NEXT;\n"
    # 2. Body
    for i in range(n_body):
        _emit_ptx_inst(s, Int(body[i * 5]), Int(body[i * 5 + 1]), Int(body[i * 5 + 2]),
                       Int(body[i * 5 + 3]), Int(body[i * 5 + 4]), dtypes, col_has_data, uid)
    # 3. Accumulate into static SSA registers
    if G == 1 and not keyed:
        s += "    add.s64 %cnt_0, %cnt_0, 1;\n"
        for a in range(A):
            if slot_used[a]:
                _emit_ptx_combine(s, slot_kind[a], "%acc_" + String(a) + "_0", "%r" + String(slot_src[a]))
    else:
        if keyed:
            s += "    mov.s64 %g, %r0;\n"
        else:
            s += "    mov.s64 %g, 0;\n"
        for g in range(G):
            uid += 1
            var glbl = "L_G_" + String(uid)
            s += "    setp.ne.s64 %p0, %g, " + String(g) + ";\n"
            s += "    @%p0 bra " + glbl + ";\n"
            s += "    add.s64 %cnt_" + String(g) + ", %cnt_" + String(g) + ", 1;\n"
            for a in range(A):
                if slot_used[a]:
                    _emit_ptx_combine(s, slot_kind[a], "%acc_" + String(a) + "_" + String(g), "%r" + String(slot_src[a]))
            s += "    bra L_NEXT;\n"
            s += glbl + ":\n"
    s += "L_NEXT:\n"
    s += "    add.u32 %ki, %ki, 1;\n"
    s += "    add.u64 %idx, %idx, " + String(CUDA_JIT_BLOCK_DIM) + ";\n"
    s += "    setp.lt.u32 %p0, %ki, " + String(CUDA_JIT_RPT) + ";\n"
    s += "    @%p0 bra L_INNER;\n"
    s += "    add.u64 %base, %base, %stride;\n"
    s += "    bra L_OUTER;\n"
    s += "L_DONE:\n"

    # Shared memory & block output offsets
    s += "    mov.u64 %shbase, sh;\n"
    s += "    mul.wide.u32 %ut0, %warp, 8;\n"
    s += "    add.u64 %wsh, %shbase, %ut0;\n"
    s += "    mul.wide.u32 %ut0, %tidx, 8;\n"
    s += "    add.u64 %tsh, %shbase, %ut0;\n"
    s += "    mul.wide.u32 %off, %bid, " + String(NS * 8) + ";\n"
    s += "    add.u64 %boff, %out, %off;\n"

    # 4. Warp-shuffle + 64B shared-memory reduction per accumulator slot
    for a in range(A):
        for g in range(G):
            _emit_ptx_reduce_slot(s, "%acc_" + String(a) + "_" + String(g), slot_kind[a], a * G + g, uid)
    for g in range(G):
        _emit_ptx_reduce_slot(s, "%cnt_" + String(g), _OP_AGG_ISUM, A * G + g, uid)

    # 5. Reduce ovf flag across block
    s += "    cvt.s64.u32 %x, %ovf;\n"
    for off in [16, 8, 4, 2, 1]:
        s += "    mov.b64 {%u0, %u1}, %x;\n"
        s += "    shfl.sync.down.b32 %u0, %u0, " + String(off) + ", 31, 0xffffffff;\n"
        s += "    shfl.sync.down.b32 %u1, %u1, " + String(off) + ", 31, 0xffffffff;\n"
        s += "    mov.b64 %t0, {%u0, %u1};\n"
        s += "    or.b64 %x, %x, %t0;\n"
    s += "    setp.eq.u32 %p0, %lane, 0;\n"
    s += "    @%p0 st.shared.s64 [%wsh], %x;\n"
    s += "    bar.sync 0;\n"
    s += "    setp.lt.u32 %p0, %tidx, 32;\n"
    s += "    @!%p0 bra L_OVF_E;\n"
    s += "    mov.s64 %x, 0;\n"
    s += "    setp.lt.u32 %p1, %tidx, 8;\n"
    s += "    @%p1 ld.shared.s64 %x, [%tsh];\n"
    for off in [4, 2, 1]:
        s += "    mov.b64 {%u0, %u1}, %x;\n"
        s += "    shfl.sync.down.b32 %u0, %u0, " + String(off) + ", 31, 0xffffffff;\n"
        s += "    shfl.sync.down.b32 %u1, %u1, " + String(off) + ", 31, 0xffffffff;\n"
        s += "    mov.b64 %t0, {%u0, %u1};\n"
        s += "    or.b64 %x, %x, %t0;\n"
    s += "    setp.eq.u32 %p1, %tidx, 0;\n"
    s += "    @!%p1 bra L_OVF_E;\n"
    s += "    mul.wide.u32 %off, %bid, 8;\n"
    s += "    add.u64 %addr, %ovfp, %off;\n"
    s += "    st.global.s64 [%addr], %x;\n"
    s += "L_OVF_E:\n"
    s += "    ret;\n"
    s += "}\n"
    return s^


def _bytes_equal(a_ptr: Int, b_ptr: Int, n: Int) -> Bool:
    var pa = UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=a_ptr)
    var pb = UnsafePointer[UInt8, ImmutAnyOrigin](unsafe_from_address=b_ptr)
    for i in range(n):
        if pa[i] != pb[i]:
            return False
    return True


def _get_or_compile_ptx(st: _StateP, ptx: String) -> Int:
    """Returns cached or newly loaded CUfunction for `(cu_ctx, ptx)`, or 0 on failure."""
    var fn_ctx_addr = Int(st[3])
    var fn_ctx = UnsafePointer(to=fn_ctx_addr).bitcast[_FnCuCtxCur]()[]   # lifetime: ok (read here)
    var ctx_box = List[Int64](length=1, fill=0)
    var rc_c = fn_ctx(Int(ctx_box.unsafe_ptr()))
    var cu_ctx = ctx_box[0]
    _ = len(ctx_box)
    if rc_c != 0 or cu_ctx == 0:
        return 0

    var h = Int64(_fnv1a_64(ptx))
    var nbytes = ptx.byte_length()
    var ptx_mut = String(ptx)
    var ptx_slice = ptx_mut.as_c_string_slice()
    var ptx_addr = Int(ptx_slice.unsafe_ptr())

    _lock(st)
    var cache = UnsafePointer[Int64, MutUntrackedOrigin](unsafe_from_address=Int(st[8]))
    var clen = Int(st[9])
    for i in range(clen):
        var base = i * _ENTRY_WORDS
        if cache[base] == cu_ctx and cache[base + 1] == h and Int(cache[base + 2]) == nbytes:
            if _bytes_equal(Int(cache[base + 3]), ptx_addr, nbytes):
                var fn_h = Int(cache[base + 5])
                _unlock(st)
                _ = ptx_slice
                _ = ptx_mut.byte_length()
                return fn_h
    if clen >= _CACHE_CAP:
        _unlock(st)
        _ = ptx_slice
        _ = ptx_mut.byte_length()
        return 0
    _unlock(st)

    # Compile PTX outside the lock via CUDA driver JIT
    var fn_load_addr = Int(st[4])
    var fn_get_addr = Int(st[5])
    var fn_unload_addr = Int(st[10])
    var fn_load = UnsafePointer(to=fn_load_addr).bitcast[_FnCuModLoad]()[]         # lifetime: ok (read here)
    var fn_get = UnsafePointer(to=fn_get_addr).bitcast[_FnCuModGetFn]()[]          # lifetime: ok (read here)
    var fn_unload = UnsafePointer(to=fn_unload_addr).bitcast[_FnCuModUnload]()[]   # lifetime: ok (read here)
    var mod_box = List[Int64](length=1, fill=0)
    var rc_m = fn_load(Int(mod_box.unsafe_ptr()), ptx_addr)
    var cu_mod = mod_box[0]
    _ = len(mod_box)
    if rc_m != 0 or cu_mod == 0:
        if getenv("OMXCORE_CUDA_JIT_DEBUG", "").byte_length() > 0:
            print("[omx_cuda_jit] cuModuleLoadData failed rc=" + String(rc_m), file=stderr)
        _ = ptx_slice
        _ = ptx_mut.byte_length()
        return 0

    var fn_name = String("omx_agg")
    var fn_box = List[Int64](length=1, fill=0)
    var rc_f = fn_get(Int(fn_box.unsafe_ptr()), Int(cu_mod), Int(fn_name.as_c_string_slice().unsafe_ptr()))
    var cu_fn = fn_box[0]
    _ = len(fn_box)
    _ = fn_name.byte_length()
    if rc_f != 0 or cu_fn == 0:
        _ = fn_unload(Int(cu_mod))
        _ = ptx_slice
        _ = ptx_mut.byte_length()
        return 0

    _lock(st)
    clen = Int(st[9])
    for i in range(clen):
        var base = i * _ENTRY_WORDS
        if cache[base] == cu_ctx and cache[base + 1] == h and Int(cache[base + 2]) == nbytes:
            if _bytes_equal(Int(cache[base + 3]), ptx_addr, nbytes):
                var existing = Int(cache[base + 5])
                _unlock(st)
                _ = fn_unload(Int(cu_mod))
                _ = ptx_slice
                _ = ptx_mut.byte_length()
                return existing
    if clen < _CACHE_CAP:
        var copy_p = unsafe_alloc[UInt8](max(nbytes, 1))
        var src_b = ptx.as_bytes()
        for i in range(nbytes):
            copy_p[i] = src_b[i]
        var base = clen * _ENTRY_WORDS
        cache[base] = cu_ctx
        cache[base + 1] = h
        cache[base + 2] = Int64(nbytes)
        cache[base + 3] = Int64(Int(copy_p))
        cache[base + 4] = cu_mod
        cache[base + 5] = cu_fn
        st[9] = Int64(clen + 1)
        _unlock(st)
        _ = ptx_slice
        _ = ptx_mut.byte_length()
        return Int(cu_fn)
    _unlock(st)
    _ = fn_unload(Int(cu_mod))
    _ = ptx_slice
    _ = ptx_mut.byte_length()
    return 0   # cache full: cleanly fall back to interpreter instead of leaking CUmodule


def run_cuda_jit_agg(
    pred: List[Int32], body: List[Int32], aggs: List[Int32],
    pred_reg: Int, n_regs: Int, dtypes: List[Int32],
    col_addrs: List[UInt64], consts_addr: UInt64, set_bytes_addr: UInt64, set_meta_addr: UInt64,
    n_rows: Int, n_groups: Int, n_slots: Int, keyed: Bool,
    blocks: Int, out_blocks_dev: UInt64, ovf_blocks_dev: UInt64,
) -> Int:
    """Compiles (or retrieves cached) PTX kernel and launches it on the current CUDA context.
    Returns 0 on success (caller reads out_blocks_dev / ovf_blocks_dev and merges), non-zero on fallback."""
    if not cuda_jit_available():
        return -1
    var n_cols = len(col_addrs)
    if not cuda_jit_supported(pred, body, aggs, dtypes, n_cols, n_groups, n_slots, keyed):
        return -2
    if n_rows <= 0 or blocks <= 0:
        return 0

    var col_has_data = List[Bool](length=n_cols, fill=False)
    for i in range(n_cols):
        col_has_data[i] = col_addrs[i] != 0

    var ptx = emit_ptx_agg(pred, body, aggs, pred_reg, n_regs, dtypes, col_has_data, n_groups, n_slots, keyed)
    var st = _rt_state()
    var cu_fn = _get_or_compile_ptx(st, ptx)
    if cu_fn == 0:
        return -3

    var n_params = n_cols + 6
    var arg_vals = List[UInt64](length=n_params, fill=0)
    for i in range(n_cols):
        arg_vals[i] = col_addrs[i]
    arg_vals[n_cols] = consts_addr
    arg_vals[n_cols + 1] = set_bytes_addr
    arg_vals[n_cols + 2] = set_meta_addr
    arg_vals[n_cols + 3] = UInt64(n_rows)
    arg_vals[n_cols + 4] = out_blocks_dev
    arg_vals[n_cols + 5] = ovf_blocks_dev

    var arg_ptrs = List[Int](length=n_params, fill=0)
    var base_a = Int(arg_vals.unsafe_ptr())
    for i in range(n_params):
        arg_ptrs[i] = base_a + i * 8

    var fn_launch_addr = Int(st[6])
    var fn_sync_addr = Int(st[7])
    var fn_launch = UnsafePointer(to=fn_launch_addr).bitcast[_FnCuLaunch]()[]    # lifetime: ok (read here)
    var fn_sync = UnsafePointer(to=fn_sync_addr).bitcast[_FnCuCtxSync]()[]       # lifetime: ok (read here)

    var rc_l = fn_launch(
        cu_fn,
        UInt32(blocks), UInt32(1), UInt32(1),
        UInt32(CUDA_JIT_BLOCK_DIM), UInt32(1), UInt32(1),
        UInt32(0), 0, Int(arg_ptrs.unsafe_ptr()), 0,
    )
    _ = len(arg_vals)
    _ = len(arg_ptrs)
    if rc_l != 0:
        return -4
    var rc_s = fn_sync()
    if rc_s != 0:
        return -5
    return 0
