# F-231h: the Parquet writer given a descriptor's name (/dev/fd/N, /proc/self/fd/N) writes a valid file or refuses, never a corrupt
# file reported as written. F-231g wrote through fd N from offset 0 only: a read-write descriptor on a longer file kept the old tail
# ("bad varint"), an O_APPEND one on a non-empty file put the rows after the old bytes ("no PAR1 magic"). Now a descriptor's file
# must be empty (D-W231h-1); a non-empty one is refused and left as it is.
from omxcore import Table, INT, write_parquet, read_parquet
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
    print("parquet to a descriptor: ok")
