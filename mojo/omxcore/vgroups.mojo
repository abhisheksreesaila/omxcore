"""The groups of a column, kept with its table (F-225 review): nearest-k per group (`max(dot(v, ?)) ... GROUP BY g`) needs a dense group id per row
and the rows of each group in order, and building them is a pass over the column that cost more than the search itself (2M rows: a Dict lookup a row,
then a counting sort, every query). A shared table never changes, so the layout of column c is built once and kept here, on the table, for every
later query (and its device copy on the DeviceTable, `DeviceTable.group_buffers`).

    ids     a dense id per row, the group seen first in row order first (NULL is a group of its own)
    order   the rows of each group, stable: group g's rows are order[offs[g] .. offs[g + 1])
    offs    G + 1 offsets; the first row of group g is order[offs[g]]

A layout is immutable once built and shared by handle (`ArcPointer`), so a reader needs no lock; the list of layouts is guarded by a spin lock held
only while it is read or appended to (never while a layout is built), reached through a raw pointer made after the lock is taken (viewcache.mojo's rule).
"""
from std.atomic import Atomic
from std.memory import Pointer, ArcPointer
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from .job import THREADS


struct GroupLayout(Movable):
    var ids: List[Int32]
    var order: List[Int32]
    var offs: List[Int32]
    var n_groups: Int

    def __init__(out self, var ids: List[Int32], n_groups: Int):
        """The layout of `ids` (dense, 0 .. n_groups-1): the stable counting sort of the rows by group."""
        var count = List[Int32](length=n_groups + 1, fill=0)
        for r in range(len(ids)):
            count[Int(ids[r]) + 1] += 1
        for g in range(n_groups):
            count[g + 1] += count[g]
        var order = List[Int32](length=len(ids), fill=0)
        var at = count.copy()
        for r in range(len(ids)):
            var g = Int(ids[r])
            order[Int(at[g])] = Int32(r)
            at[g] += 1
        self.ids = ids^
        self.order = order^
        self.offs = count^
        self.n_groups = n_groups

    def first_row(self, g: Int) -> Int:
        return Int(self.order[Int(self.offs[g])])


struct _GroupState(Movable):
    var cols: List[Int]
    var layouts: List[ArcPointer[GroupLayout]]

    def __init__(out self):
        self.cols = List[Int]()
        self.layouts = List[ArcPointer[GroupLayout]]()


struct GroupCache(Movable):
    """The layouts built for a table's columns. Two heap blocks (the lock word and the state), as `ResultCache`."""
    var state: Int
    var lock: Int

    def __init__(out self):
        var st = unsafe_alloc[_GroupState](1)
        st.unsafe_write(_GroupState())
        self.state = Int(st)
        var l = unsafe_alloc[Int64](1)
        l[0] = 0
        self.lock = Int(l)

    def __del__(deinit self):
        var st = Pointer[_GroupState, MutAnyOrigin](unsafe_from_address=self.state)
        _ = st.take_pointee()
        st.free()
        Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=self.lock).free()

    def _acquire(self):
        var l = Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=self.lock)
        while True:
            var free = Int64(0)
            if Atomic[Scalar[DType.int64]].compare_exchange(l, free, 1):
                break
            comptime if THREADS:
                _ = external_call["sched_yield", Int32]()

    def _release(self):
        Atomic[Scalar[DType.int64]].store(Pointer[Int64, MutUntrackedOrigin](unsafe_from_address=self.lock), 0)

    def find(self, c: Int) -> Optional[ArcPointer[GroupLayout]]:
        self._acquire()
        var st = Pointer[_GroupState, MutAnyOrigin](unsafe_from_address=self.state)
        var out = Optional[ArcPointer[GroupLayout]]()
        for i in range(len(st[].cols)):
            if st[].cols[i] == c:
                out = st[].layouts[i]
                break
        self._release()
        return out

    def put(self, c: Int, var layout: GroupLayout) -> ArcPointer[GroupLayout]:
        """Keeps the layout of column c; when another query kept one first, that one is returned (they are equal)."""
        var mine = ArcPointer(layout^)
        self._acquire()
        var st = Pointer[_GroupState, MutAnyOrigin](unsafe_from_address=self.state)
        var out = mine
        var found = False
        for i in range(len(st[].cols)):
            if st[].cols[i] == c:
                out = st[].layouts[i]
                found = True
                break
        if not found:
            st[].cols.append(c)
            st[].layouts.append(mine)
        self._release()
        return out

    def size(self) -> Int:
        """How many columns have a layout kept (tests: the second query builds none)."""
        self._acquire()
        var n = len(Pointer[_GroupState, MutAnyOrigin](unsafe_from_address=self.state)[].cols)
        self._release()
        return n
