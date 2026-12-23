"""scripts/check_list_lifetimes.py: a List whose address a kernel reads must be alive when it reads it (F-148, F-152). The shapes the
check must catch (the reviewer's mutations of F-152's code) fail it; the repo's own Mojo code passes."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_list_lifetimes.py"


def check(*paths):
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, paths)], capture_output=True, text=True)


def test_the_repos_mojo_code_passes():
    r = check()
    assert r.returncode == 0, r.stdout


BAD = {
    "a context returned out of a conditional expression": """
def host() raises -> DeviceContext:
    return DeviceContext(api="cpu") if MAC else engine_context()
""",
    "a context with a call among its arguments": """
def run() raises:
    ctx = DeviceContext(device_id=Int(id)) if gpu else other()
""",
    "a context assigned out of one": """
def run() raises:
    ctx = pick() if auto else DeviceContext()
""",
    "a list whose address goes into a call and is never named again": """
def run() -> Int:
    var xs = List[Int64](length=4, fill=0)
    return kernel(Int(xs.unsafe_ptr()))
""",
    "a struct method": """
struct S:
    def run(self) -> Int:
        var xs = List[Int64](length=4, fill=0)
        var addr = Int(xs.unsafe_ptr())
        return kernel(addr)
""",
    "a pointer held in a variable": """
def run() -> Int:
    var xs = List[Int64](length=4, fill=0)
    var p = xs.unsafe_ptr()
    return kernel(Int(p))
""",
    "the only later mention is a comment": """
def run() -> Int:
    var xs = List[Int64](length=4, fill=0)
    var r = kernel(Int(xs.unsafe_ptr()))
    # xs is read by the kernel
    return r
""",
    "the only later mention is a string": """
def run() -> Int:
    var xs = List[Int64](length=4, fill=0)
    var r = kernel(Int(xs.unsafe_ptr()))
    print("xs is read by the kernel")
    return r
""",
    "an indexed list of lists": """
def run() -> Int:
    var ranks = List[List[Int64]]()
    ranks.append(List[Int64](length=4, fill=0))
    var r = kernel(Int(ranks[len(ranks) - 1].unsafe_ptr()))
    return r
""",
    "a pointer taken from a KernelRun that is not used again": """
def run() -> Int:
    var run = KernelRun(p, sb, sm, t, 0)
    var r = run.region(4)
    var addr = Int(run.i64(r))
    return kernel(addr)
""",
    "the only later mention is another argument of the same call (F-231e)": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var err = write_all(fd, Int(b.unsafe_ptr()), len(b))
    return err
""",
    "another argument of the same call, the call spread over lines": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var err = write_all(fd,
                        Int(b.unsafe_ptr()),
                        len(b))
    return err
""",
    "the pointer kept in a variable, the list last named among the arguments of the call that uses it (F-231f)": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var p = Int(b.unsafe_ptr())
    _ = write_all(3, p, len(b))
    return 0
""",
    "the only later mention is a keyword argument named like the list (F-231f)": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var r = kernel(Int(b.unsafe_ptr()))
    return g(b=1) + r
""",
    "the only later mention is a field of the same name": """
def run(o: Thing) -> Int:
    var b = List[UInt8](length=4, fill=0)
    var r = kernel(Int(b.unsafe_ptr()))
    return o.b + r
""",
    "the pointer read by a later closure after the list's last use (sqlexec's _route, F-231f)": """
def run(n: Int) -> Int:
    var hashes = List[UInt64](length=n, fill=0)
    var hp = hashes.unsafe_ptr()
    var s = Int(hashes[0])

    def work(t: Int) {imm}:
        _ = hp[t]

    par_n(work, 4, 4)
    return s
""",
    "a field's address handed to a call and the field replaced right after (F-231g: the ACL never reached the file)": """
def placed(mut f: Out):
    _ = fsetxattr(f.fd, Int(f.acl.unsafe_ptr()), len(f.acl), 0)
    f.acl = List[UInt8]()
""",
    "the pointer copied to another variable, the copy used after the list's last mention (F-231g)": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var p = Int(b.unsafe_ptr())
    var q = p
    var n = len(b)
    return write_all(3, q, n)
""",
    "the list mentioned after the closure is defined but before the call that runs it (F-231g)": """
def run(n: Int) -> Int:
    var hashes = List[UInt64](length=n, fill=0)
    var hp = hashes.unsafe_ptr()

    def work(t: Int) {imm}:
        _ = hp[t]

    var m = len(hashes)
    par_n(work, m, 4)
    return 0
""",
    "a field's address kept in a variable, the field replaced after the call that uses it (F-231h)": """
def placed(mut f: Out):
    var a = Int(f.acl.unsafe_ptr())
    _ = fsetxattr(f.fd, n, a, len(f.acl), 0)
    f.acl = List[UInt8]()
""",
    "a field's address kept as an UnsafePointer, the field replaced after (F-231h)": """
def placed(mut f: Out):
    var a = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(f.acl.unsafe_ptr()))
    _ = fsetxattr(f.fd, n, a, 4, 0)
    f.acl = List[UInt8]()
""",
    "a field's address handed to a call and the field replaced in a branch after (F-231h)": """
def placed(mut f: Out):
    _ = fsetxattr(f.fd, n, Int(f.acl.unsafe_ptr()), 4, 0)
    if x:
        f.acl = List[UInt8]()
""",
    "the pointer copied through UnsafePointer(unsafe_from_address=p) (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    var u = UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=p)
    _ = len(b)
    _copy_bits(u, 0, 2)
""",
    "the pointer copied with an offset, p + k (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    var q = p + 8
    _ = len(b)
    _ = write_all(3, q, 2)
""",
    "the pointer kept in a struct's field (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var s = Holder()
    s.ptr = Int(b.unsafe_ptr())
    _ = len(b)
    _ = write_all(3, s.ptr, 2)
""",
    "the pointer kept in a tuple (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    var t = (p, 2)
    _ = len(b)
    _ = write_all(3, t[0], t[1])
""",
    "the pointer handed to a struct's constructor (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    var t = Task(n=4, addr=p)
    _ = len(b)
    run_tasks(t, 4)
""",
    "a closure stored in a variable and run through it (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    def work(i: Int) capturing:
        _ = write_all(3, p, i)
    _ = len(b)
    var w = work
    par_n(w, 4)
""",
    "the address written straight into a tuple, the tuple used after the list (F-231i)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var t = (2, Int(b.unsafe_ptr()))
    _ = len(b)
    _ = write_all(3, t[1], t[0])
""",
    "the address as the tuple's first element (F-231i)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var t = (Int(b.unsafe_ptr()), 2)
    _ = len(b)
    _ = write_all(3, t[0], t[1])
""",
    "the address written straight into a constructor's keyword argument (F-231i)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var t = Task(addr=Int(b.unsafe_ptr()), n=2)
    _ = len(b)
    run_it(t)
""",
    "a held address appended to a list (F-231i)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    var ptrs = List[Int]()
    ptrs.append(p)
    _ = len(b)
    _ = write_all(3, ptrs[0], 2)
""",
    "a field's held address, the field replaced before the call (F-231i)": """
def placed(mut f: Out):
    var a = Int(f.acl.unsafe_ptr())
    f.acl = List[UInt8]()
    _ = fsetxattr(f.fd, a, 4)
""",
    "a local list replaced while its address is held (F-231i)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    b = List[UInt8](length=20, fill=0)
    _ = write_all(3, p, 2)
    _ = len(b)
""",
    "a string's C slice pointer held, the string's last use before the call (F-231i)": """
def run():
    var s = String("hello")
    var p = s.as_c_string_slice().unsafe_ptr()
    _ = len(s)
    _ = external_call["puts", Int32](p)
""",
    "a string's C slice pointer as an argument, the string never named again (F-231i)": """
def run():
    var s = String("hello")
    _ = external_call["puts", Int32](s.as_c_string_slice().unsafe_ptr())
""",
}

for _name, _call in {"its address held in a variable": """        var p = Int(cs.unsafe_ptr())
        ctx.enqueue_function[k](p, Int64(8), grid_dim=1)
""", "its address held in a variable, its length read before the call": """        var p = Int(cs.unsafe_ptr())
        var n = len(cs)
        ctx.enqueue_function[k](p, Int64(n), grid_dim=1)
""", "a branch that returns in between": """        ctx.enqueue_function[k](Int(cs.unsafe_ptr()), grid_dim=1)
        if tiles == 7:
            return 0
""", "a keyword argument named like it in between": """        ctx.enqueue_function[k](Int(cs.unsafe_ptr()), grid_dim=1)
        helper(cs=1)
"""}.items():
    BAD["a buffer replaced after the call that reads it, " + _name + " (F-281)"] = """
def run():
    var cs = ctx.enqueue_create_buffer[DType.float32](8)
    while tiles > 1:
        var ns = ctx.enqueue_create_buffer[DType.float32](8)
""" + _call + """        cs = ns^
    return cs^
"""
BAD["a buffer replaced right after the call that reads it (F-281)"] = """
def run():
    var cs = ctx.enqueue_create_buffer[DType.float32](8)
    while tiles > 1:
        var ns = ctx.enqueue_create_buffer[DType.float32](8)
        ctx.enqueue_function[k](Int64(Int(cs.unsafe_ptr())),
            Int64(Int(ns.unsafe_ptr())), grid_dim=1)
        cs = ns^
    return cs^
"""
GOOD = {
    "a context out of an if statement": """
def host() raises -> DeviceContext:
    if MAC:
        return DeviceContext(api="cpu")
    return engine_context()
""",
    "a buffer kept until the call that reads it is made, then replaced (F-281)": """
def run():
    var cs = ctx.enqueue_create_buffer[DType.float32](8)
    while tiles > 1:
        var ns = ctx.enqueue_create_buffer[DType.float32](8)
        ctx.enqueue_function[k](Int64(Int(cs.unsafe_ptr())),
            Int64(Int(ns.unsafe_ptr())), grid_dim=1)
        _ = cs^
        cs = ns^
    return cs^
""",
    "kept alive by `_ = xs^`": """
def run() -> Int:
    var xs = List[Int64](length=4, fill=0)
    var r = kernel(Int(xs.unsafe_ptr()))
    _ = xs^
    return r
""",
    "read after the call": """
def run() -> Int:
    var xs = List[Int64](length=4, fill=0)
    var r = kernel(Int(xs.unsafe_ptr()))
    return r + Int(xs[0])
""",
    "a parameter (the caller owns it)": """
def run(xs: List[Int64]) -> Int:
    return kernel(Int(xs.unsafe_ptr()))
""",
    "a field": """
struct S:
    var xs: List[Int64]
    def run(self) -> Int:
        return kernel(Int(self.xs.unsafe_ptr()))
""",
    "the pointer kept in a variable and the list kept alive after the call that uses it": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var p = Int(b.unsafe_ptr())
    var err = write_all(3, p, 4)
    _ = b^
    return err
""",
    "a call's result assigned (the address only an argument) and the list kept alive after it": """
def run() -> Int:
    var d = List[UInt8](length=4, fill=0)
    var bad = kernel(1, Int(d.unsafe_ptr()))
    _ = d^
    if bad >= 0:
        return bad
    return 0
""",
    "a keyword argument named like the list beside a real use": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var r = kernel(Int(b.unsafe_ptr()))
    return g(b=len(b)) + r
""",
    "a field's address handed to a call and the field read after it": """
def placed(mut f: Out):
    _ = fsetxattr(f.fd, Int(f.acl.unsafe_ptr()), len(f.acl), 0)
    var n = len(f.acl)
    f.acl = List[UInt8]()
""",
    "the pointer copied and the list kept alive after the copy's last use": """
def run() -> Int:
    var b = List[UInt8](length=4, fill=0)
    var p = Int(b.unsafe_ptr())
    var q = p
    var err = write_all(3, q, 4)
    _ = b^
    return err
""",
    "the list kept alive after the call that runs the closure": """
def run(n: Int) -> Int:
    var hashes = List[UInt64](length=n, fill=0)
    var hp = hashes.unsafe_ptr()

    def work(t: Int) {imm}:
        _ = hp[t]

    par_n(work, len(hashes), 4)
    _ = hashes^
    return 0
""",
    "an offset copy of the pointer, the list kept alive after its use (F-231h)": """
def run():
    var b = List[UInt8](length=10, fill=0)
    var p = Int(b.unsafe_ptr())
    var q = p + 8
    _ = write_all(3, q, 2)
    _ = b^
""",
    "a field's address kept in a variable, the field read after the call (F-231h)": """
def placed(mut f: Out):
    var a = Int(f.acl.unsafe_ptr())
    _ = fsetxattr(f.fd, n, a, 4, 0)
    _ = len(f.acl)
    f.acl = List[UInt8]()
""",
    "the owner passed to the function that reads the region": """
def run() -> Int:
    var run = KernelRun(p, sb, sm, t, 0)
    var r = run.region(4)
    return read_it(run, r)
""",
    "a list made inside the closure that reads it, kept alive inside it (blocks.mojo's work, F-231i)": """
def run(n: Int) -> Int:
    def work(t: Int) {imm}:
        var vb = List[Int64](unsafe_uninit_length=8)
        var vp = LP(unsafe_from_address=Int(vb.unsafe_ptr()))
        for m in range(4):
            _ = fill(vp, m)
        _ = vb^

    par_n(work, n, 4)
    return 0
""",
    "a field's address kept in a field, the field replaced only on another path after a return (joincore's keys, F-231i)": """
def build(mut keys: Keys, one: Bool):
    if one:
        keys.bkeys = other.copy()
        keys.bk_addr = Int(keys.bkeys.unsafe_ptr())
        return
    keys.bkeys = List[Int64](length=4, fill=0)
    keys.bk_addr = Int(keys.bkeys.unsafe_ptr())
""",
    "a string's C slice pointer with the string kept alive after the call": """
def run():
    var s = String("hello")
    _ = external_call["puts", Int32](s.as_c_string_slice().unsafe_ptr())
    _ = s^
""",
}


@pytest.mark.parametrize("name", list(BAD))
def test_the_check_catches(tmp_path, name):
    f = tmp_path / "bad.mojo"
    f.write_text(BAD[name])
    r = check(f)
    assert r.returncode == 1 and ("is not used afterwards" in r.stdout or "is already freed" in r.stdout), (name, r.stdout)


@pytest.mark.parametrize("name", list(GOOD))
def test_the_check_lets_through(tmp_path, name):
    f = tmp_path / "good.mojo"
    f.write_text(GOOD[name])
    r = check(f)
    assert r.returncode == 0, (name, r.stdout)


def test_deleting_the_keep_alive_in_the_top_k_is_caught(tmp_path):
    """The reviewer's mutation: rows.mojo without `_ = ranks^` (the indexed shape) and without `_ = ctl^`-style keep-alives."""
    src = (ROOT / "mojo/omxcore/rows.mojo").read_text()
    assert "_ = ranks^" in src
    f = tmp_path / "rows_mut.mojo"
    f.write_text(src.replace("    _ = ranks^\n", ""))
    r = check(f)
    assert r.returncode == 1 and "`ranks`" in r.stdout, r.stdout
