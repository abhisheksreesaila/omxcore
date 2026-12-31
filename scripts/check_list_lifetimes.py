#!/usr/bin/env python3
"""Mojo frees a value at its last use. A List whose address is handed to a kernel or a hook has no use the compiler can see after that,
so it is freed before the kernel reads it, and the kernel reads freed memory (F-148, F-152 twice, F-152 review: a third time).

The structural fix is `mojo/omxcore/kargs.py`'s `KernelRun`: it owns the lists of a kernel call, hands out their addresses and makes the
call itself, so no list's address leaves its owner. This check covers whatever the owner does not: for every function (a method, a nested
function too) it finds each local value whose address is taken --

    xs.unsafe_ptr()          ranks[i].unsafe_ptr()          run.i64(r) / run.i32(r) / run.u8(r)   (a pointer into a KernelRun)

(also when the pointer is first held in a variable, or goes through Int(...)) -- and requires the name to appear again in the code
after the call that takes the address (another argument of that same call is evaluated before it: `f(Int(xs.unsafe_ptr()), len(xs))`
does not keep xs alive, F-231e) or, when the address is kept in a variable, after the last call that uses that variable
(`var p = Int(b.unsafe_ptr()); _ = write_all(3, p, len(b))` frees b first, F-231f), or of any copy of it (`var q = p`), a use inside
a closure counting where the closure is run (`par_n(work, ...)`), F-231g: a real use, or the keep-alive `_ = xs^`. F-231h: a copy
is also `UnsafePointer(unsafe_from_address=p)`, `p + k`, an element of a tuple / list / constructed struct (`(p, n)`, `Task(addr=p)`)
and a field it is stored in (`s.ptr = p`). A
keyword argument named like the list (`g(b=1)`) and a field (`x.b`) are not uses. A field's address (`f.acl.unsafe_ptr()`)
is the owner's, except when its next mention after the call (before a return) replaces it (`f.acl = List()`): that frees the old buffer
before the call reads it (F-231g); F-231h: when the field's address is kept in a variable, after the last call that uses it or
a copy of it. F-231i: an address written straight into a tuple / constructor element (`var t = (2, Int(b.unsafe_ptr()))`) is held
by it, a list it is appended to (`ptrs.append(p)`) is a copy, the list or field replaced (`b = List(...)`, `f.acl = List()`) between a
held address and the call that reads it frees the old buffer first, and `s.as_c_string_slice().unsafe_ptr()` is an address of `s`.
F-281: a local
whose next mention after the call replaces it (`kernel(Int(cs.unsafe_ptr())); cs = ns^`) is freed before the call as well; so is device memory
(a DeviceBuffer), where one thread never notices and a second one is handed the memory while the first still queues the kernel.
Not followed: an address taken inside a helper and returned (`var p = helper(b)`). A mention in a comment or a string does not count. Parameters, fields
(`self.x`, `look.table`) and `ref` bindings belong to the caller and are not checked. A line that is inside a loop which uses the list
again can say `# lifetime: ok`.

Usage: python3 scripts/check_list_lifetimes.py [files...]   (default: mojo/omxcore/**/*.mojo mojo/omxcore_robot/**/*.mojo mojo/cli/*.mojo mojo/tools/*.mojo mojo/capi/*.mojo)
"""
import glob
import os
import re
import sys

# an address taken from a local: `xs.unsafe_ptr()`, `xs[i].unsafe_ptr()`, `run.i64(`, `UnsafePointer(to=x)`,
# `s.as_bytes().unsafe_ptr()`, F-231i: `s.as_c_string_slice().unsafe_ptr()` (groups 1, 4, 5, 6 name the local)
TAKE = re.compile(r"(?<![\w.\])])([A-Za-z_]\w*)((?:\.\w+)*)((?:\[[^\]]*\])*)\.unsafe_ptr\(\)|(?<![\w.])([A-Za-z_]\w*)\.(?:i64|i32|u8)\("
                  r"|UnsafePointer\(to=([A-Za-z_]\w*)\)|(?<![\w.])([A-Za-z_]\w*)\.(?:as_bytes|as_bytes_mut|as_c_string_slice|as_string_slice)\(\)\.unsafe_ptr\(\)")
DEF = re.compile(r"^(\s*)def \w+")


def strip(lines):
    """The lines with comments and string literals (docstrings too) blanked, same line numbers."""
    out = []
    in_triple = None
    for line in lines:
        res = []
        i = 0
        while i < len(line):
            if in_triple:
                j = line.find(in_triple, i)
                if j < 0:
                    i = len(line)
                else:
                    i = j + 3
                    in_triple = None
                continue
            c = line[i]
            if line.startswith('"""', i) or line.startswith("'''", i):
                in_triple = line[i:i + 3]
                i += 3
                continue
            if c == '"' or c == "'":
                j = i + 1
                while j < len(line) and line[j] != c:
                    j += 2 if line[j] == "\\" else 1
                i = j + 1
                res.append('""')
                continue
            if c == "#":
                break
            res.append(c)
            i += 1
        out.append("".join(res))
    return out


def functions(raw, code):
    n = len(raw)
    for i in range(n):
        m = DEF.match(raw[i])
        if not m:
            continue
        indent = len(m.group(1))
        j = i + 1
        while j < n and (raw[j].strip() == "" or len(raw[j]) - len(raw[j].lstrip()) > indent):
            j += 1
        yield i, raw[i:j], code[i:j]


def after_call(cbody, at, col):
    """The code after the call whose arguments hold the address taken at (`at`, `col`): its other arguments are evaluated before the
    call, so `write_all(fd, Int(b.unsafe_ptr()), len(b))` frees `b` before write_all runs (F-231e: an export copy wrote freed bytes)."""
    before = "\n".join(cbody[:at]) + "\n" + cbody[at][:col]          # (from the function's start: a call can span lines)
    depth = before.count("(") - before.count(")") + before.count("[") - before.count("]")
    i, j = at, col
    while depth > 0 and i < len(cbody):
        text = cbody[i]
        while j < len(text) and depth > 0:
            if text[j] in "([":
                depth += 1
            elif text[j] in ")]":
                depth -= 1
            j += 1
        if depth > 0:
            i, j = i + 1, 0
    if i >= len(cbody):
        return ""
    return cbody[i][j:] + "\n" + "\n".join(cbody[i + 1:])


ASSIGN = re.compile(r"^\s*(?:var\s+)?([A-Za-z_]\w*(?:\.\w+)*)\s*(?::\s*[^=]+)?=(?!=)")   # (F-231h: a field too: `s.ptr = p`)


WRAP = re.compile(r"^(?:(?:Int|UInt|Int64|UInt64)\(|UnsafePointer(?:\[[^\]]*\])?\(unsafe_from_address=)")   # (F-231h: and a pointer made from it)


def held_in(line, start, end):
    """The variable a statement `var p = xs.unsafe_ptr()` (or `p = Int(xs.unsafe_ptr())`, `p = UnsafePointer(to=x).bitcast[...]()`)
    keeps the address taken at line[start:end] in: the right-hand side is that address, maybe through Int(...) and a bitcast. None
    when it is a call that only takes the address as an argument (`r = kernel(Int(xs.unsafe_ptr()))`: the call's own rule)."""
    m = ASSIGN.match(line)
    if not m or m.end() > start or m.group(1) == "_":
        return None
    take = line[start:end].strip()
    rhs = unwrap(line[m.end():])
    if rhs.startswith(take):
        return m.group(1)
    for x in parts(rhs):                            # F-231i: an element of a tuple / list / constructed struct (`(2, Int(b.unsafe_ptr()))`,
        if unwrap(x).startswith(take):              # `Task(addr=Int(b.unsafe_ptr()))`): the tuple holds the address
            return m.group(1)
    return None


def last_use_of(cbody, var, at, col):
    """(line, column just after) of the last mention of `var` after (`at`, `col`), or None."""
    found = None
    for i in range(at, len(cbody)):
        text = cbody[i]
        for m in re.finditer(rf"(?<![\w.]){re.escape(var)}\b", text):
            if i == at and m.start() < col:
                continue
            if text[:m.start()].rstrip().endswith(("(", ",")) and re.match(r"\s*=(?!=)", text[m.end():]):
                continue                           # a keyword argument named like it (`List(length=n, fill=0)` is not `fill`)
            found = (i, m.end())
    return found


APPEND = re.compile(r"^\s*([A-Za-z_]\w*(?:\.\w+)*)\.(?:append|insert|extend)\((.*)\)\s*$")


ALIAS = re.compile(r"^([A-Za-z_]\w*(?:\.\w+)*)(?:\s*[+-][^,]*|\.bitcast\[[^\]]*\]\(\))?$")


def unwrap(rhs):
    """`rhs` without the Int(...) / UnsafePointer(unsafe_from_address=...) around it."""
    rhs = rhs.strip()
    while WRAP.match(rhs) and rhs.endswith(")"):
        rhs = rhs[WRAP.match(rhs).end():-1].strip()
    return rhs


def parts(rhs):
    """The top-level elements of a tuple / list literal or of a constructor's arguments (`(p, 2)`, `[p]`, `Holder(p, n)`), else [rhs]."""
    m = re.match(r"^(?:[A-Z]\w*(?:\[[^\]]*\])?)?([(\[])", rhs)
    if not m or not rhs.endswith(")" if m.group(1) == "(" else "]"):
        return [rhs]
    inner, out, depth, cur = rhs[m.end():-1], [], 0, ""
    for c in inner:
        if c in "([":
            depth += 1
        elif c in ")]":
            depth -= 1
        if c == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += c
    out.append(cur)
    return [re.sub(r"^\s*\w+\s*=(?!=)", "", x) for x in out]      # (a keyword argument's value)


def aliases(rhs, names):
    """Whether `rhs` keeps (a copy of) one of `names`: itself, through Int(...), a bitcast, UnsafePointer(unsafe_from_address=...),
    an offset (`p + k`), or as an element of a tuple, a list or a constructed struct (F-231h)."""
    for x in parts(unwrap(rhs)):
        a = ALIAS.match(unwrap(x))
        if a and a.group(1) in names:
            return True
    return False


def holders(cbody, held, at):
    """F-231g: `held` and every variable a copy of it is kept in after line `at` (`var q = p`, `q = Int(p)`, `q = p.bitcast[T]()`;
    F-231h: `UnsafePointer(unsafe_from_address=p)`, `p + 8`, `(p, n)`, `s.ptr = p`), to any depth: the list must outlive the last use
    of any of them."""
    names = {held}
    grew = True
    while grew:
        grew = False
        for line in cbody[at + 1:]:
            a = APPEND.match(line)                  # F-231i: `ptrs.append(p)`: the list holds a copy
            if a and a.group(1) not in names and any(aliases(x, names) for x in parts("(" + a.group(2) + ")")):
                names.add(a.group(1))
                grew = True
                continue
            m = ASSIGN.match(line)
            if not m or m.group(1) == "_" or m.group(1) in names:
                continue
            if aliases(line[m.end():], names):
                names.add(m.group(1))
                grew = True
    return names


def last_run(cbody, held, at, col):
    """(line, column) of the last use of `held` or a copy of it after (`at`, `col`), a use in a closure at the call that runs it."""
    defs = nested_defs(cbody)
    uses = []
    for h in holders(cbody, held, at):
        u = last_use_of(cbody, h, at, col)
        if u is not None:
            uses.append(run_site(cbody, u, [d for d in defs if not d[1] < at < d[2]]))   # (F-231i: not out of the closure
                                                                                        # that takes the address itself)
    return max(uses) if uses else None


def nested_defs(cbody):
    """(name, first line, end line) of each function defined inside the body (a closure): its lines run when it is called, not where
    they stand."""
    out = []
    for i in range(1, len(cbody)):
        m = re.match(r"^(\s*)def (\w+)", cbody[i])
        if not m:
            continue
        indent = len(m.group(1))
        j = i + 1
        while j < len(cbody) and (cbody[j].strip() == "" or len(cbody[j]) - len(cbody[j].lstrip()) > indent):
            j += 1
        out.append((m.group(2), i, j))
    return out


def run_site(cbody, pos, defs, depth=0):
    """F-231g: where the code at `pos` runs. A line inside a closure runs at the last mention of the closure after its definition (the
    call that runs it, `par_n(work, m, 4)`), not where it is written: a use of the list between the two is before the closure reads."""
    inner = [d for d in defs if d[1] < pos[0] < d[2]]
    if not inner or depth > 8:
        return pos
    name, _, end = max(inner, key=lambda d: d[1])                     # (the innermost)
    call = last_use_of(cbody, name, end, 0) if end < len(cbody) else None
    return run_site(cbody, call, defs, depth + 1) if call is not None else pos


def used_in(name, text):
    """Whether `text` uses the local `name`: a mention that is not a field (`x.name`) and not a keyword argument (`g(name=1)`)."""
    for m in re.finditer(rf"(?<![\w.]){re.escape(name)}\b", text):
        before = text[:m.start()].rstrip()
        after = text[m.end():]
        if before.endswith(("(", ",")) and re.match(r"\s*=(?!=)", after):
            continue                               # a keyword argument named like the list
        return True
    return False


def replaced_between(cbody, name, at, end):
    """F-231i: whether `name` (a local or a field) is assigned anew (`b = List(...)`, `f.acl = List()`) on a line after `at`, up to and
    including line `end`'s start: a held address of its old buffer is then dead before the call that reads it."""
    for line in cbody[at + 1:end + 1]:
        if re.match(r"\s*(return|raise)\b", line):
            break                                   # (a branch that ends here: what follows is another path, as for fields)
        if re.match(rf"^\s*(?:var\s+)?{re.escape(name)}\s*(?::\s*[^=]+)?=(?!=)", line):
            return True
    return False


# F-283: `return DeviceContext(...) if c else f()` (or `ctx = ...`): Mojo frees the context that comes out of it
TERNARY = re.compile(r"\b(?:DeviceContext|engine_context|host_context)\((?:[^()]|\([^()]*\))*\)\s+if\b|\bif\b.+\belse\s+(?:DeviceContext|engine_context|host_context)\(")


def ternary_contexts(path):
    return [i + 1 for i, line in enumerate(strip(open(path).read().split("\n"))) if TERNARY.search(line)]


def check(path):
    raw = open(path).read().split("\n")
    code = strip(raw)
    bad = []
    for start, rbody, cbody in functions(raw, code):
        last = {}
        fields = []
        takes = []
        for i, line in enumerate(cbody):
            if "# lifetime: ok" in rbody[i]:
                continue
            for m in TAKE.finditer(line):
                root = m.group(1) or m.group(4) or m.group(5) or m.group(6)
                if m.group(1) and m.group(2):                        # a field of something: `self.x`, `look.table` (the owner keeps it)
                    if not m.group(3):
                        fields.append((m.group(1) + m.group(2), i, m.start(), m.end()))
                    continue
                last[root] = (i, m.start(), m.end())
                takes.append((root, i, m.start(), m.end()))
        for field, at, start_col, col in fields:   # F-231g: a field's address handed to a call, and the field's next mention after the call
            later = after_call(cbody, at, col)     # replacing it (`f.acl = List()`, before any return): its old buffer is dead after the
            held = held_in(cbody[at], start_col, col)    # arguments are read, and was freed before fsetxattr read it. F-231h: the
            if held:                                # address kept in a variable (`var a = Int(f.acl.unsafe_ptr())`): after the last call
                u = last_run(cbody, held, at, col)  # that uses it or a copy of it
                if u is None:
                    continue
                if replaced_between(cbody, field, at, u[0]):     # F-231i: or replaced before that call
                    bad.append((path, start + at + 1, field))
                    continue
                later = after_call(cbody, *u)
            for line in later.split("\n"):
                if re.match(r"\s*(return|raise)\b", line):
                    break
                m = re.search(rf"(?<![\w.]){re.escape(field)}\b(?!\.)", line)
                if m:
                    if re.match(r"\s*=(?!=)", line[m.end():]) and line[:m.start()].strip() == "":
                        bad.append((path, start + at + 1, field))
                    break
        flagged = set()
        for name, at, start_col, col in takes:     # F-281: a local's address handed to a call, and the local's next mention after the call
            if name == "self" or not any(re.search(rf"\bvar {name}\b", l) for l in cbody[:at + 1]):
                continue                           # replacing it (`cs = ns^`): the old buffer's last use was the address, so it is freed
            deep = len(cbody[at]) - len(cbody[at].lstrip())      # before the call that reads it
            later = after_call(cbody, at, col)
            held = held_in(cbody[at], start_col, col)
            if held:                               # the address in a variable: the last call that uses it, in this round of a loop
                u = last_run(cbody, held, at, col)
                if u is None:
                    continue
                deep = min(deep, len(cbody[u[0]]) - len(cbody[u[0]].lstrip()))
                if replaced_between(cbody, name, at, u[0]):      # (the general rule below reports it)
                    continue
                later = after_call(cbody, *u)
            for line in later.split("\n"):
                shallow = len(line) - len(line.lstrip()) <= deep
                if re.match(r"\s*(return|raise)\b", line) and shallow:
                    break                          # (a deeper one ends a branch only: what follows is still reached)
                if re.match(r"\s*(else|elif|except)\b", line) and len(line) - len(line.lstrip()) < deep:
                    break                          # another branch: it does not follow the call
                if used_in(name, line) or re.match(rf"\s*{re.escape(name)}\s*=(?!=)", line):
                    m = re.match(rf"\s*{re.escape(name)}\s*=(?!=)", line)
                    if m and not used_in(name, line[m.end():]):
                        bad.append((path, start + at + 1, name))
                        flagged.add(name)
                    break
        for name, (at, start_col, col) in last.items():
            if name in flagged:
                continue
            if name == "self":
                continue
            declared = any(re.search(rf"\bvar {name}\b", l) for l in cbody[:at + 1])
            if not declared:                                         # a parameter or a `ref`: the caller owns it
                continue
            later = after_call(cbody, at, col)     # a use after the call counts (`f(UnsafePointer(to=n)) or n != 0`), one among its arguments not
            held = held_in(cbody[at], start_col, col)
            if held:                               # F-231f: the address kept in a variable: the list must outlive the last call that uses it
                u = last_run(cbody, held, at, col) # F-231g: and of every copy of it (`var q = p`), a use inside a closure counting at the
                if u is not None:                  # call that runs the closure
                    later = after_call(cbody, *u)
                    if replaced_between(cbody, name, at, u[0]):  # F-231i: the list replaced (`b = List(...)`) while its old address is
                        bad.append((path, start + at + 1, name)) # held: the old buffer is freed before the call reads it
                        continue
            if not used_in(name, later):
                bad.append((path, start + at + 1, name))
    return bad


if __name__ == "__main__":
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    files = sys.argv[1:] or sorted(glob.glob(root + "/mojo/omxcore/**/*.mojo", recursive=True)
                                   + glob.glob(root + "/mojo/omxcore_robot/**/*.mojo", recursive=True) + glob.glob(root + "/mojo/cli/*.mojo") + glob.glob(root + "/mojo/tools/*.mojo") + glob.glob(root + "/mojo/capi/*.mojo"))
    problems = []
    for f in files:
        problems += check(f)
    for path, line, name in problems:
        print(f"{path}:{line}: `{name}` has its address taken here and is not used afterwards: it is freed before the kernel reads it "
              f"(own it in a KernelRun, or add `_ = {name}^` after the call)")
    contexts = [(f, line) for f in files for line in ternary_contexts(f)]
    for path, line in contexts:
        print(f"{path}:{line}: a DeviceContext out of `a if c else b` is already freed: write `if` and `else` as statements")
    sys.exit(1 if problems or contexts else 0)
