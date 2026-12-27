"""Independent tasks on every thread the build has (F-187): `run_tasks(task, n, threads)` runs `task.run(0)` .. `task.run(n - 1)`,
each once, in any order, and returns when all are done. A task writes only its own slot of a result the caller made.

Which threads:
  - Linux and any build with the thread pool: `par_n` (kernels/_fpenv.mojo), the pool every kernel uses.
  - a serial build (`-D MXFRAME_SERIAL`, F-138b: an app whose link has no async runtime) runs the tasks in a loop
    on the calling thread (since F-210 a native Mac build is not serial: it has the pool).
  - a serial build with `-D MXFRAME_JOB_THREADS` (F-175) has pthreads: they are used here too, with the same libSystem calls
    the jobs already need (pthread_create, pthread_join, pthread_attr_init / _setstacksize / _destroy) and sysconf, which the
    package uses already. No async runtime is added.
`threads` caps the workers (0: the cores the build can use; 1: the calling thread only). The result never depends on it.
"""
from ._libc import pthread_create as _libc_pthread_create, pthread_join as _libc_pthread_join
from .addr import ptr_at
from std.atomic import Atomic
from std.ffi import external_call, c_int
from std.memory.alloc import unsafe_alloc
from std.sys import CompilationTarget
from .kernels._fpenv import SERIAL, par_n, core_count
from .job import THREADS

comptime _A = Atomic[Scalar[DType.int64]]
comptime _P = Pointer[Int64, MutUntrackedOrigin]
comptime FAN_STACK_BYTES = 16 * 1024 * 1024        # a worker's stack (Apple's threads get 512 KB)
comptime FAN_MAX_THREADS = 16                      # pthread fan-out only: workers are made per call


trait ParTask(Copyable, Movable, Deinitable):
    """One piece of work in `n` independent parts."""

    def run(self, i: Int):
        ...


struct _Fan[T: ParTask](Movable):
    var task: Self.T
    var next: Int            # the address of the shared counter: the next task to take
    var n: Int

    def __init__(out self, var task: Self.T, next: Int, n: Int):
        self.task = task^
        self.next = next
        self.n = n


def _fan_loop[T: ParTask](fan: Pointer[_Fan[T], MutUntrackedOrigin]):
    var counter = ptr_at[_P](fan[].next)
    while True:
        var i = Int(_A.fetch_add(counter, 1))
        if i >= fan[].n:
            return
        fan[].task.run(i)


def _fan_entry[T: ParTask](arg: Int) abi("C") -> Int:
    _fan_loop[T](ptr_at[Pointer[_Fan[T], MutUntrackedOrigin]](arg))
    return 0


def start_thread(entry: def(Int) thin abi("C") -> Int, arg: Int, mut tid: Int) -> Int:
    """A thread running `entry(arg)` with a stack of FAN_STACK_BYTES; 0, or errno. Join it with `pthread_join(tid, 0)`."""
    var attr = unsafe_alloc[UInt8](256)
    for i in range(256):
        attr[i] = 0
    _ = external_call["pthread_attr_init", c_int](attr)
    _ = external_call["pthread_attr_setstacksize", c_int](attr, Int(FAN_STACK_BYTES))
    var made = _libc_pthread_create(Int(attr), entry, arg)
    _ = external_call["pthread_attr_destroy", c_int](attr)
    attr.unsafe_free()
    tid = made[1]
    return Int(made[0])


def _cores() -> Int:
    """The cores of a build with pthreads and no pool: sysconf(_SC_NPROCESSORS_ONLN)."""
    comptime if CompilationTarget.is_linux():
        var n = external_call["sysconf", Int](Int32(84))
        return max(1, n)
    else:
        var n = external_call["sysconf", Int](Int32(58))             # Darwin's _SC_NPROCESSORS_ONLN
        return max(1, n)


def run_tasks[T: ParTask](task: T, n: Int, threads: Int = 0):
    """Runs `task.run(i)` for i in 0 ..< n on up to `threads` threads (0: all the build has); see the module doc."""
    if n <= 0:
        return
    comptime if not SERIAL:
        var workers = max(1, min(n, core_count() if threads <= 0 else threads))
        if workers == 1:
            for i in range(n):
                task.run(i)
            return

        var counter = unsafe_alloc[Int64](1)             # the workers take the next task as they finish one: the pages differ a lot in cost
        counter[0] = 0
        var cp = Int(counter)

        def work(w: Int) {imm}:
            var next = ptr_at[_P](cp)
            while True:
                var i = Int(_A.fetch_add(next, 1))
                if i >= n:
                    return
                task.run(i)

        par_n(work, workers, workers)
        counter.unsafe_free()
    elif not THREADS:
        for i in range(n):
            task.run(i)
    else:
        run_threads(task, n, threads)


def run_threads[T: ParTask](task: T, n: Int, threads: Int = 0):
    """`run_tasks` on threads of its own (the caller's and new ones) in every build that has threads: for tasks that wait, on a lock or on
    another device. In the pool they would keep its workers from whoever holds that lock and needs the pool to go on."""
    if n <= 0:
        return
    comptime if SERIAL and not THREADS:
        for i in range(n):
            task.run(i)
    else:
        var workers = max(1, min(n, min(FAN_MAX_THREADS, _cores()) if threads <= 0 else threads))
        if workers == 1:
            for i in range(n):
                task.run(i)
            return
        var counter = unsafe_alloc[Int64](1)
        counter[0] = 0
        var fan = unsafe_alloc[_Fan[T]](1)
        fan.unsafe_write(_Fan[T](task.copy(), Int(counter), n))
        var tids = unsafe_alloc[Int](workers)
        var started = 0
        for _ in range(workers - 1):                  # the calling thread is the last worker
            if start_thread(_fan_entry[T], Int(fan), tids[started]) != 0:
                break                                 # no more threads to be had: the rest of the work falls to the ones running
            started += 1
        _fan_loop[T](ptr_at[Pointer[_Fan[T], MutUntrackedOrigin]](Int(fan)))
        for k in range(started):
            _ = _libc_pthread_join(tids[k])
        tids.unsafe_free()
        _ = fan.unsafe_take_pointee()
        fan.unsafe_free()
        counter.unsafe_free()
