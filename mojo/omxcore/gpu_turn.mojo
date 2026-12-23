"""One thread at a time on a Mac's GPU (F-280).

    with gpu_turn():
        ...                      # anything that uses a DeviceContext or frees a DeviceBuffer

MAX's Metal device cannot be shared by threads: uploads and downloads from several, each with its own `DeviceContext()`, come back with
wrong bytes or crash (scripts/repro/metal_threads.mojo shows it without this engine). So on macOS every C API call that may touch the GPU, and
the loader's own thread while it makes a batch, takes one lock for the process. On other systems this is nothing at all: CUDA contexts
take calls from any thread.

Rules: take it before any other lock, except the loader's queue lock, which comes first; never wait for another thread that may need it
while holding it. The same thread may take it again (a plugin's callback that calls the engine).
"""
from std.ffi import _get_global, external_call
from std.memory import Pointer
from std.sys import CompilationTarget

comptime _ON = CompilationTarget.is_macos()
comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]


def _init() -> _OPQ:
    var mutex = external_call["calloc", Int](1, 128)       # pthread_mutex_t: 64 bytes on macOS
    var attr = external_call["calloc", Int](1, 64)
    _ = external_call["pthread_mutexattr_init", Int32](attr)
    _ = external_call["pthread_mutexattr_settype", Int32](attr, Int32(2))      # macOS's PTHREAD_MUTEX_RECURSIVE
    _ = external_call["pthread_mutex_init", Int32](mutex, attr)
    external_call["free", NoneType](attr)
    return _OPQ(Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=mutex))


def _keep(p: _OPQ):
    pass                                                   # for the life of the process


@fieldwise_init
struct gpu_turn(Copyable, Movable):
    """`with gpu_turn(needed)`: hold the process's turn on the GPU (nothing when `needed` is False, or off macOS)."""
    var needed: Bool

    def __init__(out self):
        self.needed = True

    def __enter__(self):
        comptime if _ON:
            if self.needed:
                _ = external_call["pthread_mutex_lock", Int32](Int(_get_global["OMXCORE_GPU_TURN", _init, _keep]().value()))

    def __exit__(self):
        comptime if _ON:
            if self.needed:
                _ = external_call["pthread_mutex_unlock", Int32](Int(_get_global["OMXCORE_GPU_TURN", _init, _keep]().value()))
