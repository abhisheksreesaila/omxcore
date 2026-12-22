"""A read-only mapping of part of a file (Parquet column chunks, CSV row groups): in the process only while it is held."""
from std.ffi import external_call
from std.sys import CompilationTarget

comptime _PAGE = 4096 if CompilationTarget.is_x86() else 65536      # the page size on x86 Linux; elsewhere the biggest a Linux kernel uses
comptime _MAP_ALIGN = 16384          # mmap offsets must be page multiples: 4 KB (Linux x86), 16 KB (Apple arm64)


struct _Mapped(Movable):
    """A read-only mapping of `length` bytes of a file from `offset`; unmapped when released or dropped, so a
    chunk's pages are in the process only while it is decoded."""
    var addr: Int
    var span: Int
    var data: Int                    # the address of the byte at `offset`

    def __init__(out self):
        self.addr = 0
        self.span = 0
        self.data = 0

    def __init__(out self, fd: Int, offset: Int, length: Int, path: String) raises:
        var start = offset - offset % _MAP_ALIGN
        self.span = length + (offset - start)
        self.addr = external_call["mmap", Int](Int(0), self.span, Int32(1), Int32(2), fd, start)
        self.data = 0
        if self.addr == -1:
            self.span = 0
            raise Error("couldn't read `" + path + "`: part of the file could not be mapped into memory")
        self.data = self.addr + (offset - start)

    def release(mut self):
        if self.span > 0:
            _ = external_call["munmap", Int32](self.addr, self.span)
            self.span = 0

    def give_back(self, offset: Int, length: Int):
        """The whole pages inside [offset, offset + length) of the mapping leave the process (F-268): they are clean file pages, so
        the page cache keeps them and reading them again maps them again. The mapping itself stays. Linux only: macOS does not
        count clean file pages in a process's footprint, and the Mac app's libSystem stub has no madvise (scripts/check_mac_link.sh)."""
        comptime if CompilationTarget.is_linux():
            var a = (max(self.data + offset, self.addr) + _PAGE - 1) // _PAGE * _PAGE
            var b = min(self.data + offset + length, self.addr + self.span) // _PAGE * _PAGE
            if self.span > 0 and b > a:
                _ = external_call["madvise", Int32](a, b - a, Int32(4))       # MADV_DONTNEED

    def __del__(deinit self):
        if self.span > 0:
            _ = external_call["munmap", Int32](self.addr, self.span)


def file_seek(fd: Int, offset: Int, whence: Int) raises -> Int:
    """lseek with the engine's one declaration of it (fd and offset as Int, whence Int32): the stdlib's FileHandle.seek declares
    lseek another way, and one binary holding both fails to link ("existing function with conflicting signature"), so the
    package calls this, never `FileHandle.seek` (F-227: video and Parquet scans in one program)."""
    var r = external_call["lseek", Int](fd, offset, Int32(whence))
    if r < 0:
        raise Error("lseek failed")
    return r
