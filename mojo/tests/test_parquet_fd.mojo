# F-231h: the Parquet writer given a descriptor's name (/dev/fd/N, /proc/self/fd/N) writes a valid file or refuses, never a corrupt
# file reported as written. F-231g wrote through fd N from offset 0 only: a read-write descriptor on a longer file kept the old tail
# ("bad varint"), an O_APPEND one on a non-empty file put the rows after the old bytes ("no PAR1 magic"). Now a descriptor's file
# must be empty (D-W231h-1); a non-empty one is refused and left as it is.
from omxcore import Table, INT, write_parquet, read_parquet
from omxcore.parquet import _descriptor_changed
from std.ffi import external_call
from std.sys import CompilationTarget

comptime _O_RDWR = 2
comptime _O_WRONLY = 1
comptime _O_RDONLY = 0


def _append_flag() -> Int:
    comptime if CompilationTarget.is_macos():
        return 0x8
    return 0o2000


def tbl(n: Int) raises -> Table:
    var t = Table.empty()
    var c = t.add_column("x", INT)
    for i in range(n):
        t.append(c, Int64(i * 7))
    return t^


def open_fd(path: String, flags: Int) raises -> Int32:
    var c = String(path)
    var fd = external_call["openat", Int32](Int32(-100), c.as_c_string_slice().unsafe_ptr(), Int32(flags), Int32(0o600))
    _ = c^
    if fd < 0:
        raise Error("open " + path + " failed")
    return fd


def close_fd(fd: Int32):
    _ = external_call["close", Int32](fd)


def file_bytes(path: String) raises -> List[UInt8]:
    with open(path, "r") as h:
        return h.read_bytes()


def check_reads(path: String, rows: Int, what: String) raises:
    var r = read_parquet(path)
    if r.table.rows() != rows:
        raise Error(what + ": " + String(r.table.rows()) + " rows, wanted " + String(rows))
    for i in range(rows):
        if r.table.get(0, i) != Int64(i * 7):
            raise Error(what + ": row " + String(i) + " is wrong")


def refused(path: String, what: String, want: String) raises:
    try:
        write_parquet(path, tbl(3))
    except e:
        if want not in String(e):
            raise Error(what + ": refused, but with `" + String(e) + "` (wanted it to say `" + want + "`)")
        return
    raise Error(what + ": written, wanted a refusal")


def size_of(path: String) raises -> Int:
    return len(file_bytes(path))


def streams_and_second_writers(pre: String) raises:
    """F-231i: /dev/null and /dev/zero answer 0 to every lseek, so F-231h's finish check (the offset must be past the footer) failed
    them after every byte was written: a descriptor that does not seek is a stream now, written with no end check. And the end check
    reads the file's end (SEEK_END), not the descriptor's own offset, which a second writer never moves; a file cut and written again
    past the cut keeps its size but loses its magic (pread when the descriptor reads, else a hole at byte 0: SEEK_DATA)."""
    for dev in ["/dev/null", "/dev/zero"]:
        var d = open_fd(dev, _O_WRONLY)
        write_parquet(pre + String(d), tbl(3))         # (raised "changed while it was written" before)
        close_fd(d)
    write_parquet("w2.parquet", tbl(200000))
    var n = size_of("w2.parquet")
    var tail = file_bytes("w2.parquet")
    for mode in [_O_RDWR, _O_WRONLY]:
        var fd = open_fd("w2.parquet", mode)
        if _descriptor_changed(Int(fd), n).byte_length() != 0:
            raise Error(pre + ": a file as written was taken for changed: " + _descriptor_changed(Int(fd), n))
        var junk = List[UInt8](length=7, fill=0x47)                # a second writer extends it
        _ = external_call["pwrite", Int](fd, junk.unsafe_ptr(), 7, n + 100)
        _ = len(junk)
        var why = _descriptor_changed(Int(fd), n)
        if "its end is at byte" not in why:
            raise Error(pre + ": an extended file was not seen (" + why + ")")
        _ = external_call["ftruncate", Int32](fd, Int(0))          # cut, then the writer's last bytes land past the cut: same size
        _ = external_call["pwrite", Int](fd, tail.unsafe_ptr() + (n - 8), 8, n - 8)
        _ = len(tail)
        why = _descriptor_changed(Int(fd), n)
        if "cut and written again" not in why:
            raise Error(pre + ": a file cut and written again past the cut was not seen (mode " + String(mode) + ": `" + why + "`)")
        close_fd(fd)
        write_parquet("w2.parquet", tbl(200000))


def main() raises:
    var names = List[String]()
    names.append("/dev/fd/")
    comptime if CompilationTarget.is_linux():
        names.append("/proc/self/fd/")
    for k in range(len(names)):
        var pre = names[k]
        # a fresh (empty) file: written, valid, the same bytes as writing the file by name
        write_parquet("byname.parquet", tbl(3))
        var want = file_bytes("byname.parquet")
        with open("fresh.parquet", "w") as h:
            h.write("")
        var fd = open_fd("fresh.parquet", _O_WRONLY)
        write_parquet(pre + String(fd), tbl(3))
        close_fd(fd)
        check_reads("fresh.parquet", 3, pre + ": a fresh file")
        if file_bytes("fresh.parquet") != want:
            raise Error(pre + ": a fresh file's bytes differ from the file written by name")

        # read-write on a longer existing file: refused, the file and the descriptor's offset as they were
        write_parquet("big.parquet", tbl(5000))
        var before = file_bytes("big.parquet")
        var rw = open_fd("big.parquet", _O_RDWR)
        refused(pre + String(rw), pre + ": read-write on a longer file", "not empty")
        if external_call["lseek", Int](Int(rw), Int(0), Int32(1)) != 0:
            raise Error(pre + ": the descriptor's offset moved")
        close_fd(rw)
        if file_bytes("big.parquet") != before:
            raise Error(pre + ": a refused write changed the file")
        check_reads("big.parquet", 5000, pre + ": the refused file")

        # O_APPEND on a non-empty file: refused, untouched
        with open("ap.txt", "w") as h:
            h.write("hello world\n")
        var ap = open_fd("ap.txt", _O_WRONLY | _append_flag())
        refused(pre + String(ap), pre + ": O_APPEND on a non-empty file", "not empty")
        close_fd(ap)
        if String(unsafe_from_utf8=file_bytes("ap.txt")) != "hello world\n":
            raise Error(pre + ": O_APPEND file changed")

        # O_APPEND on an empty file: every write lands at the end, which is where the writer is: valid
        with open("ap0.parquet", "w") as h:
            h.write("")
        var ap0 = open_fd("ap0.parquet", _O_WRONLY | _append_flag())
        write_parquet(pre + String(ap0), tbl(3))
        close_fd(ap0)
        check_reads("ap0.parquet", 3, pre + ": O_APPEND on an empty file")

        # a descriptor open for reading only: refused at the first write, nothing written
        with open("ro.parquet", "w") as h:
            h.write("")
        var ro = open_fd("ro.parquet", _O_RDONLY)
        refused(pre + String(ro), pre + ": read-only", "not open for writing")
        close_fd(ro)
        if len(file_bytes("ro.parquet")) != 0:
            raise Error(pre + ": a read-only descriptor's file got bytes")
        streams_and_second_writers(pre)
    print("parquet to a descriptor: ok")
