"""F-247c: a hand-built Arrow C stream (ctypes, no pyarrow) whose batches live in arenas, for the dictionary hold tests of
tests/test_robot_arrow_import.py.

Each column is a dictionary of utf8 words over int32 indices. A batch takes one arena (a fixed block) for its new
dictionaries and its indices; a column may instead hand the dictionary of an earlier batch again (the same buffers, in that
batch's arena). An arena is freed (poisoned with '#', put on a free list) when nothing refers to it: the batches that use it
(each until its parent's release) and the producer, which keeps each column's current dictionary until it hands a new one.
The next batch takes the most recently freed arena, so a dictionary written there lands at the addresses of the one that was
there before: what a real arena or pool allocator does. A dictionary's own release is a marker only (its buffers are the
parent's), which the C Data Interface allows.

`single=True` is the reviewer's F-247b probe instead: one arena rewritten for every batch whether or not the last is released
(a producer that changes buffers it handed out: the interface asks it not to). `evil` (with single) writes batch 2's word 1 and
2 offsets far past the text. `fail_at` makes get_next return an errno at that batch (0-based); `bad_index_at` puts an index
outside its dictionary into that batch's column 0.
"""
import ctypes as C

import numpy as np

SIZE = 4096
SLOT = 1024          # bytes a column's dictionary takes in an arena (offsets then words), from c * SLOT
IDX = 3072           # each column's indices: IDX + c * 128


class Schema(C.Structure):
    pass


class Array(C.Structure):
    pass


Schema._fields_ = [("format", C.c_void_p), ("name", C.c_void_p), ("metadata", C.c_void_p), ("flags", C.c_int64),
                   ("n_children", C.c_int64), ("children", C.c_void_p), ("dictionary", C.c_void_p),
                   ("release", C.c_void_p), ("private_data", C.c_void_p)]
Array._fields_ = [("length", C.c_int64), ("null_count", C.c_int64), ("offset", C.c_int64), ("n_buffers", C.c_int64),
                  ("n_children", C.c_int64), ("buffers", C.c_void_p), ("children", C.c_void_p),
                  ("dictionary", C.c_void_p), ("release", C.c_void_p), ("private_data", C.c_void_p)]


class Stream(C.Structure):
    _fields_ = [("get_schema", C.c_void_p), ("get_next", C.c_void_p), ("get_last_error", C.c_void_p),
                ("release", C.c_void_p), ("private_data", C.c_void_p)]


GET = C.CFUNCTYPE(C.c_int, C.c_void_p, C.c_void_p)
LAST = C.CFUNCTYPE(C.c_void_p, C.c_void_p)
RELEASE = C.CFUNCTYPE(None, C.c_void_p)


class Arenas:
    """batches: a list of batches, each a list of columns, each ("new", [words], [indices]) or ("same", batch, [indices])."""

    def __init__(self, ncols, batches, single=False, evil=False, fail_at=None, bad_index_at=None):
        self.ncols, self.batches, self.single, self.evil = ncols, batches, single, evil
        self.fail_at, self.bad_index_at = fail_at, bad_index_at
        self.mem, self.refs, self.free = [], [], []
        self.keep, self.pulls, self.released, self.stream_released = [], 0, [], 0
        self.released_after = []                # the get_next calls made when each batch was released
        self.uses = []                          # the arenas each batch refers to
        self.dicts = {}                         # (batch, column) -> (offsets addr, words addr, n, arena)
        self.current = [None] * ncols           # the arena of each column's current dictionary (the producer's own ref)
        self.err = C.create_string_buffer(b"producer failed")
        self.cb = [GET(self._schema), GET(self._next), LAST(lambda s: C.addressof(self.err)), RELEASE(self._release_stream),
                   RELEASE(self._release_parent), RELEASE(self._marker), RELEASE(self._marker_schema)]
        self.st = Stream(*[C.cast(f, C.c_void_p) for f in self.cb[:4]], None)

    def addr(self):
        return C.addressof(self.st)

    def _fn(self, i):
        return C.cast(self.cb[i], C.c_void_p).value

    def _marker(self, a):
        Array.from_address(a).release = None

    def _marker_schema(self, s):
        Schema.from_address(s).release = None

    def _hold(self, b):
        self.keep.append(b)
        return C.addressof(b)

    def _unref(self, k):
        self.refs[k] -= 1
        if self.refs[k] == 0:
            self.mem[k][:] = ord("#")
            self.free.append(k)

    def _take(self):
        if self.single:
            if not self.mem:
                self.mem.append(np.zeros(SIZE, np.uint8))
                self.refs.append(0)
            return 0
        if self.free:
            return self.free.pop()
        self.mem.append(np.zeros(SIZE, np.uint8))
        self.refs.append(0)
        return len(self.mem) - 1

    def _schema(self, _st, out):
        kids = (C.c_void_p * self.ncols)()
        for c in range(self.ncols):
            ds = Schema(format=self._hold(C.create_string_buffer(b"u")), name=self._hold(C.create_string_buffer(b"")),
                        flags=2, release=self._fn(6))
            cs = Schema(format=self._hold(C.create_string_buffer(b"i")),
                        name=self._hold(C.create_string_buffer(f"c{c}".encode())), flags=2, release=self._fn(6))
            cs.dictionary = self._hold(ds)
            kids[c] = self._hold(cs)
        o = Schema.from_address(out)
        o.format = self._hold(C.create_string_buffer(b"+s"))
        o.name = self._hold(C.create_string_buffer(b""))
        o.n_children, o.children, o.release = self.ncols, self._hold(kids), self._fn(6)
        return 0

    def _next(self, _st, out):
        k = self.pulls
        self.pulls += 1
        o = Array.from_address(out)
        if k == self.fail_at:
            return 5
        if k >= len(self.batches):
            o.release = None
            return 0
        for c, col in enumerate(self.batches[k]):     # the producer lets go of each column's dictionary it replaces
            if col[0] == "new" and self.current[c] is not None:
                self._unref(self.current[c])
                self.current[c] = None
        ar = self._take()
        m = self.mem[ar]
        base = m.ctypes.data
        uses = {ar}
        kids = (C.c_void_p * self.ncols)()
        n = None
        for c, col in enumerate(self.batches[k]):
            if col[0] == "new":
                words = col[1]
                offs = np.zeros(len(words) + 1, np.int32)
                data = b"".join(w.encode() for w in words)
                offs[1:] = np.cumsum([len(w.encode()) for w in words])
                if self.evil and k == 1:
                    offs[2], offs[3] = 2_000_000_000, 2_000_000_002
                at = c * SLOT
                ob = offs.tobytes()
                m[at:at + len(ob)] = np.frombuffer(ob, np.uint8)
                m[at + 512:at + 512 + len(data)] = np.frombuffer(data, np.uint8)
                self.dicts[(k, c)] = (base + at, base + at + 512, len(words), ar)
                self.current[c] = ar
                self.refs[ar] += 1                        # the producer's own ref on its current dictionary
            else:
                self.dicts[(k, c)] = self.dicts[(col[1], c)]
            d_offs, d_data, nw, d_ar = self.dicts[(k, c)]
            uses.add(d_ar)
            idx = np.array(col[2], np.int32)
            if k == self.bad_index_at and c == 0:
                idx[-1] = 1 << 20
            at = IDX + c * 128
            m[at:at + 4 * len(idx)] = np.frombuffer(idx.tobytes(), np.uint8)
            n = len(idx)
            d = Array(length=nw, null_count=0, offset=0, n_buffers=3, n_children=0,
                      buffers=self._hold((C.c_void_p * 3)(None, d_offs, d_data)), release=self._fn(5))
            ch = Array(length=n, null_count=0, offset=0, n_buffers=2, n_children=0,
                       buffers=self._hold((C.c_void_p * 2)(None, base + at)), dictionary=self._hold(d), release=self._fn(5))
            kids[c] = self._hold(ch)
        for u in uses:
            self.refs[u] += 1
        self.uses.append(uses)
        self.released.append(0)
        self.released_after.append(None)
        o.length, o.null_count, o.offset, o.n_buffers = n, 0, 0, 1
        o.buffers = self._hold((C.c_void_p * 1)(None))
        o.n_children, o.children, o.dictionary = self.ncols, self._hold(kids), None
        o.release, o.private_data = self._fn(4), k
        return 0

    def _release_parent(self, a):
        arr = Array.from_address(a)                   # the consumer may have moved the struct: the batch is its private_data
        k = arr.private_data or 0
        self.released[k] += 1
        self.released_after[k] = self.pulls
        kids = C.cast(arr.children, C.POINTER(C.c_void_p))
        for c in range(arr.n_children):
            ch = Array.from_address(kids[c])
            if ch.dictionary and Array.from_address(ch.dictionary).release:
                RELEASE(Array.from_address(ch.dictionary).release)(ch.dictionary)
            if ch.release:
                RELEASE(ch.release)(kids[c])
        for u in self.uses[k]:
            self._unref(u)
        arr.release = None

    def _release_stream(self, _st):
        self.stream_released += 1
        for c in range(self.ncols):
            if self.current[c] is not None:
                self._unref(self.current[c])
                self.current[c] = None
        self.st.release = None

    def all_free(self):
        return all(r == 0 for r in self.refs)


def run(lib_module, ts):
    """Imports the stream: ("OK", rows of words per column) or ("REFUSED", status, message)."""
    r = C.c_void_p()
    status = lib_module.lib().omx_result_from_arrow_stream(C.byref(ts.st), C.byref(r))
    if status:
        return ("REFUSED", status, lib_module.lib().omx_last_error().decode())
    res = lib_module.Result(r)
    t = res.to_arrow_copy()
    res.close()
    return ("OK", [t.column(c).to_pylist() for c in range(t.num_columns)])
