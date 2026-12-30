"""F-292: an NVIDIA GPU older than the one omxcore's kernels are compiled for. MAX counts it, and the first kernel then fails with CUDA_ERROR_INVALID_PTX (a T4 did, on Colab's free machines, while the kernels were built for sm_80). `gpu_available()` asks here, and such a GPU counts as none.

The driver is asked through libcuda.so.1 for the first GPU's compute capability (a T4 is 7.5, "sm_75"). That starts CUDA in this process,
and a process that has done so can't use CUDA in a fork: so it's asked only by code that already asked MAX for the number of GPUs, never
to write a note about a query that stays on the CPU. What can't be read counts as new enough: only a card the driver itself calls old is
turned away. Only the first GPU is looked at (CUDA_VISIBLE_DEVICES picks it), the one `DeviceContext()` uses.
"""
from std.sys import CompilationTarget, is_defined
from std.os import getenv
from std.ffi import OwnedDLHandle, RTLD, _get_global
from std.memory.alloc import unsafe_alloc
from max.gpu.host.info import default_accelerator

comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]
comptime _FnInit = def(UInt32) thin abi("C") -> Int32
comptime _FnGet = def(Pointer[Int32, MutAnyOrigin], Int32) thin abi("C") -> Int32          # typed out-parameters: behind an Int
comptime _FnAttr = def(Pointer[Int32, MutAnyOrigin], Int32, Int32) thin abi("C") -> Int32  # address Mojo may miss C's write (lessons, 2026-11-13)
comptime _FnName = def(Pointer[UInt8, MutAnyOrigin], Int32, Int32) thin abi("C") -> Int32
comptime _NAME_AT = 16               # the state: Int32 capability x 10, then the name from byte 16
comptime _STATE_BYTES = 16 + 128


def _built_for() -> Int:
    """The compute capability x 10 the kernels are compiled for: scripts/gpu_target.sh's sm_75 is 75. 0 when not an NVIDIA build."""
    comptime arch = default_accelerator()._arch()
    var a = String(arch)
    if not a.startswith("sm_"):
        return 0
    var n = 0
    for b in a.as_bytes()[3:]:
        if b < 48 or b > 57:
            break
        n = n * 10 + Int(b) - 48
    return n


def _ask_driver(st: Pointer[UInt8, MutUntrackedOrigin]):
    """The first GPU's capability x 10 and its name into `st`; left at 0 when the driver doesn't say."""
    var mem = unsafe_alloc[OwnedDLHandle](1)                           # never closed: CUDA stays started in this process
    try:
        mem.unsafe_write(OwnedDLHandle("libcuda.so.1", RTLD.NOW | RTLD.LOCAL))
    except:
        mem.unsafe_free()
        return
    var init = mem[].get_symbol[_FnInit]("cuInit")
    var get = mem[].get_symbol[_FnGet]("cuDeviceGet")
    var attr = mem[].get_symbol[_FnAttr]("cuDeviceGetAttribute")
    var name = mem[].get_symbol[_FnName]("cuDeviceGetName")
    if not init or not get or not attr or not name:
        return
    var a_init = Int(init.value())
    var a_get = Int(get.value())
    var a_attr = Int(attr.value())
    var a_name = Int(name.value())
    var f_init = Pointer(to=a_init).unsafe_bitcast[_FnInit]()[]        # lifetime: ok (read here)
    var f_get = Pointer(to=a_get).unsafe_bitcast[_FnGet]()[]           # lifetime: ok (read here)
    var f_attr = Pointer(to=a_attr).unsafe_bitcast[_FnAttr]()[]        # lifetime: ok (read here)
    var f_name = Pointer(to=a_name).unsafe_bitcast[_FnName]()[]        # lifetime: ok (read here)
    var dev = Int32(0)
    var major = Int32(0)
    var minor = Int32(0)
    if f_init(0) != 0 or f_get(Pointer(to=dev), 0) != 0:
        return
    if f_attr(Pointer(to=major), 75, dev) != 0 or f_attr(Pointer(to=minor), 76, dev) != 0:      # COMPUTE_CAPABILITY_MAJOR, _MINOR
        return
    if f_name(st + _NAME_AT, Int32(_STATE_BYTES - _NAME_AT - 1), dev) != 0:
        st[_NAME_AT] = 0
    st.unsafe_bitcast[Int32]()[0] = major * 10 + minor


def _init() -> _OPQ:
    var st = unsafe_alloc[UInt8](_STATE_BYTES)
    for i in range(_STATE_BYTES):
        st[i] = 0
    _ask_driver(st)
    var fake = getenv("OMX_FAKE_GPU_ARCH")                             # a test knob: 60 makes the real card pass for a Tesla P100
    if fake.byte_length() > 0:
        try:
            st.unsafe_bitcast[Int32]()[0] = Int32(Int(fake))
        except:
            pass
    return _OPQ(st.unsafe_bitcast[NoneType]())


def _keep(p: _OPQ):
    pass


def _too_old_state() -> Int:
    """The address of the state when the GPU here is too old, else 0. Asked of the driver once a process."""
    comptime if CompilationTarget.is_linux() and not is_defined["MXFRAME_NO_GPU"]():
        try:
            var st = _get_global["omxcore.gpu_age", _init, _keep]().value().unsafe_bitcast[UInt8]()
            var g = Int(st.unsafe_bitcast[Int32]()[0])
            return Int(st) if g > 0 and g < _built_for() else 0
        except:
            return 0
    else:
        return 0


def gpu_too_old() -> Bool:
    return _too_old_state() != 0


def old_gpu_note() -> String:
    """": the Tesla P100 here (sm_60) is older than ..." to put after "no GPU", or "" when that isn't the reason. Call it only where
    `gpu_available()` was asked already."""
    var at = _too_old_state()
    if at == 0:
        return String()
    var st = Pointer[UInt8, MutUntrackedOrigin](unsafe_from_address=at)
    var name = String()
    var i = _NAME_AT
    while i < _STATE_BYTES and st[i] != 0:
        name += chr(Int(st[i]))
        i += 1
    var oldest = _built_for()
    return (": the " + (name if name.byte_length() > 0 else String("NVIDIA GPU")) + " here (sm_" + String(Int(st.unsafe_bitcast[Int32]()[0])) +
            ") is older than omxcore can use (it needs sm_" + String(oldest) + " or newer" +
            (", a T4 or an RTX 20 series card" if oldest == 75 else "") + ")")
