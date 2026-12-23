"""One thread at a time on a Mac's GPU (F-280).

    with gpu_turn():
        ...                      # anything that uses a DeviceContext or frees a DeviceBuffer
        with gpu_turn_down():
            ...                  # a plugin's callback, or a wait for a lock that a callback may be holding

MAX's Metal device cannot be shared by threads: uploads and downloads from several, each with its own `DeviceContext()`, come back with
wrong bytes or crash (scripts/repro/metal_threads.mojo shows it without this engine). So on macOS every C API call that may touch the GPU, and
the loader's own thread while it makes a batch, takes one lock for the process. On other systems this is nothing at all: CUDA contexts
take calls from any thread.

A thread may take its turn again while it has it. Two rules keep it free of deadlocks:
  - a turn is put down (`gpu_turn_down`) while code that is not the engine's runs: a plugin's callback may call the engine, wait for a
    thread that does, or (Python's garbage collector) end a loader whose thread is waiting for the turn;
  - nobody waits for a plugin's or a dataset's lock with the turn in hand: whoever holds that lock may be waiting for the turn. The
    loader's queue lock is taken before the turn, never after.
"""
from std.atomic import Atomic
from std.ffi import _get_global, external_call
from std.memory import Pointer, UnsafePointer
from std.sys import CompilationTarget

comptime _ON = CompilationTarget.is_macos()
comptime _OPQ = Optional[Pointer[NoneType, MutUntrackedOrigin]]
comptime _I64P = UnsafePointer[Int64, MutUntrackedOrigin]
comptime _OWNER = 16                                       # words of the block: 0 .. 15 the mutex (64 bytes on macOS), the thread
comptime _DEPTH = 17                                       # whose turn it is (0: nobody's), and how often it took it


def _init() -> _OPQ:
    var block = external_call["calloc", Int](18, 8)
    _ = external_call["pthread_mutex_init", Int32](block, 0)
    return _OPQ(Pointer[NoneType, MutUntrackedOrigin](unsafe_from_address=block))


def _keep(p: _OPQ):
    pass                                                   # for the life of the process


def _state() -> _I64P:
    return _I64P(unsafe_from_address=Int(_get_global["OMXCORE_GPU_TURN", _init, _keep]().value()))


def _me() -> Int64:
    return Int64(external_call["pthread_self", Int]())


def _mine(s: _I64P) -> Bool:
    """Whether this thread has the turn (another thread's id may change under the read, never into this one's)."""
    return Atomic[Int64].load(s + _OWNER) == _me()


def _take(depth: Int64):
    var s = _state()
    _ = external_call["pthread_mutex_lock", Int32](Int(s))
    Atomic[Int64].store(s + _OWNER, _me())
    s[_DEPTH] = depth


def _give() -> Int64:
    var s = _state()
    var depth = s[_DEPTH]
    s[_DEPTH] = 0
    Atomic[Int64].store(s + _OWNER, Int64(0))
    _ = external_call["pthread_mutex_unlock", Int32](Int(s))
    return depth


@fieldwise_init
struct gpu_turn(Copyable, Movable):
    """`with gpu_turn(needed)`: hold the process's turn on the GPU (nothing when `needed` is False, or off macOS)."""
    var needed: Bool

    def __init__(out self):
        self.needed = True

    def __enter__(self):
        comptime if _ON:
            if self.needed:
                var s = _state()
                if _mine(s):
                    s[_DEPTH] += 1
                else:
                    _take(1)

    def __exit__(self):
        comptime if _ON:
            if self.needed:
                var s = _state()
                if s[_DEPTH] > 1:
                    s[_DEPTH] -= 1
                else:
                    _ = _give()


struct gpu_turn_down(Movable):
    """`with gpu_turn_down()`: this thread's turn, if it has it, is free for others until the end of the block."""
    var depth: Int64

    def __init__(out self):
        self.depth = 0

    def __enter__(mut self):
        comptime if _ON:
            if _mine(_state()):
                self.depth = _give()

    def __exit__(mut self):
        comptime if _ON:
            if self.depth > 0:
                _take(self.depth)
                self.depth = 0
