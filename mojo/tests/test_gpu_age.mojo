"""F-292: the driver really tells how old the GPU is. Mojo once folded a C function's out-parameters to 0 (lessons, 2026-11-13), and 0 here means
"new enough": the guard would be off without a word."""
from max.gpu.host import DeviceContext
from omxcore.gpu import HAS_GPU, gpu_available
from omxcore.gpu_age import _ask_driver, _built_for, _STATE_BYTES, _NAME_AT, old_gpu_note
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget


def main() raises:
    comptime if HAS_GPU and CompilationTarget.is_linux():
        if DeviceContext.number_of_devices() == 0:
            print("ok (no GPU here)")
            return
        var st = unsafe_alloc[UInt8](_STATE_BYTES)
        for i in range(_STATE_BYTES):
            st[i] = 0
        _ask_driver(st)
        var g = Int(st.unsafe_bitcast[Int32]()[0])
        if g < 50 or g > 200:
            raise Error("the driver's compute capability x 10 reads " + String(g))
        if st[_NAME_AT] == 0:
            raise Error("the card has no name")
        if _built_for() < 50:
            raise Error("the kernels' own target reads " + String(_built_for()))
        if gpu_available() != (g >= _built_for()) or (old_gpu_note().byte_length() > 0) == gpu_available():
            raise Error("sm_" + String(g) + " against kernels for sm_" + String(_built_for()) + ": available " + String(gpu_available()))
        st.unsafe_free()
    print("ok")
