"""F-231d: writes that say when they failed. Mojo's FileHandle.write aborts the process on a failed write() (a full disk: `ABORT:
file.mojo write() syscall failed`) and does not finish a short one, so a file the engine or `mx` must not leave cut goes through
`write_all` (every byte written or the errno of the write that failed, EINTR retried) and `sync_fd` (fsync: an error the file system
reports only at the end, NFS or a full thin volume)."""
from .addr import ptr_at
from std.ffi import external_call, get_errno
from std.memory import Pointer
from std.sys import CompilationTarget, size_of


def fd_of(f: FileHandle) -> Int:
    """The descriptor `f` holds, as the number libc calls take. `f` must stay open while it is used: close it explicitly after."""
    var raw = f._get_raw_fd()                            # (RawFileDescriptor holds one C int and gives no way to read it: Mojo 1.3)
    comptime assert size_of[type_of(raw)]() == 4, "RawFileDescriptor is no longer one C int"
    return Int(Pointer(to=raw).unsafe_bitcast[Int32]()[])    # lifetime: ok (copied out at once)


comptime _EINTR = 4
comptime _ENOSPC = 28


def last_errno() -> Int:
    """The calling thread's errno."""
    return Int(get_errno().value)


def errno_text(err: Int) -> String:
    """A failed write's errno in words."""
    if err == _ENOSPC:
        return "no space left on the device"
    if err == 5:
        return "an I/O error on the device"
    if err == 27:
        return "the file is too big for the file system"
    comptime if CompilationTarget.is_linux():
        if err == 122:
            return "over the disk quota"
    else:
        if err == 69:
            return "over the disk quota"
    if err == 13 or err == 1:
        return "no permission to write it"
    if err == 30:
        return "the file system is read-only"
    if err == 32:
        return "the reader closed the pipe (EPIPE)"
    if err == 9:
        return "the descriptor is not open for writing (EBADF)"
    if err == 6:
        return "no reader (ENXIO): not a file mx can write"
    return "the write failed (errno " + String(err) + ")"


def write_error(path: String, err: Int) -> String:
    return "couldn't write `" + path + "`: " + errno_text(err)


def write_all(fd: Int, addr: Int, count: Int) -> Int:
    """Writes `count` bytes at `addr` to `fd`: 0 when all were written, else the errno of the write that failed (a write that writes
    nothing is the device being full: ENOSPC). The caller keeps the bytes alive for the call."""
    var done = 0
    while done < count:
        var n = external_call["write", Int](fd, ptr_at[Pointer[UInt8, MutAnyOrigin]](addr + done), count - done)
        if n < 0:
            var err = last_errno()
            if err == _EINTR:
                continue
            return err if err != 0 else _ENOSPC
        if n == 0:
            return _ENOSPC
        done += n
    return 0


def sync_fd(fd: Int) -> Int:
    """fsync(fd): 0, or its errno (EINVAL, a file that cannot be synced, such as a pipe, counts as done). On macOS fsync only hands the
    data to the drive, which may hold it in its cache: F_FULLFSYNC (fcntl 51) asks the drive to write it out, plain fsync where the
    file system refuses it (F-231e)."""
    comptime if CompilationTarget.is_macos():
        if external_call["fcntl", Int32](Int32(fd), Int32(51), Int32(0)) == 0:
            return 0
    while True:
        if external_call["fsync", Int32](Int32(fd)) == 0:
            return 0
        var err = last_errno()
        if err == _EINTR:
            continue
        return 0 if err == 22 else err
