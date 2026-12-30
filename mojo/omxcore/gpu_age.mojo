"""F-292: an NVIDIA GPU older than the one omxcore's kernels are compiled for. MAX counts it (a T4 on Colab's free machines), and the
first kernel then failed with CUDA_ERROR_INVALID_PTX. `gpu_available()` asks here first, and such a GPU counts as none.

The driver is asked through libcuda.so.1: the device's compute capability ("sm_75" is 7.5). Anything that can't be read counts as new
enough, so a card is only turned away when the driver itself says it is old.
"""
from std.sys import CompilationTarget, is_defined
from std.os import getenv
from std.ffi import OwnedDLHandle, RTLD, _get_global, external_call
from std.memory.alloc import unsafe_alloc

comptime OLDEST_NVIDIA = 80          # what scripts/gpu_target.sh builds for (sm_80); tests/test_f292_old_gpu.py holds the two together
comptime OLDEST_NVIDIA_TEXT = "an A100, an RTX 30 series card or newer"
comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]
comptime _Fn1 = def(Int32) thin abi("C") -> Int32
comptime _FnGet = def(Int, Int32) thin abi("C") -> Int32
comptime _FnAttr = def(Int, Int32, Int32) thin abi("C") -> Int32


def _ask_driver() -> Int:
    """The first GPU's compute capability times ten (75 for a T4); 0 when the driver doesn't say."""
    try:
        var lib = OwnedDLHandle("libcuda.so.1", RTLD.NOW | RTLD.LOCAL)
        var init = lib.get_symbol[_Fn1]("cuInit")
        var get = lib.get_symbol[_FnGet]("cuDeviceGet")
        var attr = lib.get_symbol[_FnAttr]("cuDeviceGetAttribute")
        if not init or not get or not attr:
            return 0
        var a_init = Int(init.value())
        var a_get = Int(get.value())
        var a_attr = Int(attr.value())
        var f_init = Pointer(to=a_init).unsafe_bitcast[_Fn1]()[]       # lifetime: ok (read here)
        var f_get = Pointer(to=a_get).unsafe_bitcast[_FnGet]()[]       # lifetime: ok (read here)
        var f_attr = Pointer(to=a_attr).unsafe_bitcast[_FnAttr]()[]    # lifetime: ok (read here)
        var out = unsafe_alloc[Int32](3)
        for i in range(3):
            out[i] = 0
        var ok = f_init(0) == 0 and f_get(Int(out), 0) == 0
        ok = ok and f_attr(Int(out) + 4, 75, out[0]) == 0 and f_attr(Int(out) + 8, 76, out[0]) == 0      # ..._CAPABILITY_MAJOR, _MINOR
        var cc = Int(out[1]) * 10 + Int(out[2]) if ok else 0
        out.unsafe_free()
        _ = lib^                                                       # open until the last call
        return cc
    except:
        return 0


def _init() -> _OPQ:
    var p = unsafe_alloc[Int64](1)
    p[0] = Int64(_ask_driver())
    return _OPQ(p.unsafe_bitcast[NoneType]())


def _keep(p: _OPQ):
    pass


def nvidia_generation() -> Int:
    """Asked once a process. OMX_FAKE_GPU_ARCH=75 stands in for a T4 (a test knob, read every time)."""
    comptime if CompilationTarget.is_linux() and not is_defined["MXFRAME_NO_GPU"]():
        var fake = getenv("OMX_FAKE_GPU_ARCH")
        if fake.byte_length() > 0:
            try:
                return Int(fake)
            except:
                pass
        try:
            return Int(_get_global["omxcore.gpu_age", _init, _keep]().value().unsafe_bitcast[Int64]()[0])
        except:
            return 0
    else:
        return 0


def gpu_too_old() -> String:
    """Why the NVIDIA GPU here can't be used, or "" when it can (or there is none)."""
    var g = nvidia_generation()
    if g == 0 or g >= OLDEST_NVIDIA:
        return String()
    return "the NVIDIA GPU here (sm_" + String(g) + ") is older than omxcore can use: it needs " + OLDEST_NVIDIA_TEXT


def no_gpu_why(plain: String) -> String:
    """`plain`, or the reason when there is a GPU and it is too old."""
    var old = gpu_too_old()
    return old^ if old.byte_length() > 0 else plain
