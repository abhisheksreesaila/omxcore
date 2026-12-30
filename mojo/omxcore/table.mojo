"""Tables and columns (docs/omxcore-mojo-api.md section 1).

Every value is an Int64 underneath, column-major and contiguous, so the app borrows a column as `Span[Int64]` and
the kernels read it as an int64 column with no conversion:
  INT      the integer
  DECIMAL  the value times 10^scale (scale 2: cents), so sums stay exact
  TEXT     a dictionary code (0, 1, ... in first-seen order); the words are the column's dictionary
  DATE     days since 1970-01-01
  BOOL     0 or 1
  FLOAT    a float64's bits (F-157): `append_float`, `get_float`; -0.0, NaN payloads and subnormals are kept as given
  VECTOR   F-224: `dim` float32 values a row (`add_vector_column`, `append_vector`, `vector`, `vectors`), stored contiguously
           row-major in the column's `vecs` beside the slot, which holds 0 (it keeps the row count). A NULL row holds zeros.
           Only nearest-k SQL (`ORDER BY dot(v, ?) DESC LIMIT k`, docs/omxcore-mojo-api.md "Vectors"), Parquet and the
           GPU upload read one; every other path raises "column `x` is a VECTOR: ...".
A null is a cleared bit in the column's validity bitmap (Arrow's layout: bit i of byte i // 8, least significant
first); its value slot holds 0. A column with no nulls has no bitmap.

A `Table` is built by one owner (`add_column`, `append*`), then `share()`d: a `SharedTable` is a read-only handle
that any number of sessions copy without copying the columns.
"""
from .addr import ptr_at
from std.atomic import Atomic
from std.collections import Dict
from std.ffi import external_call
from std.memory import ArcPointer
from .vgroups import GroupCache


struct ColumnKind(Equatable, ImplicitlyCopyable, Writable):
    var value: Int

    def __init__(out self, value: Int):
        self.value = value

    def __eq__(self, other: Self) -> Bool:
        return self.value == other.value

    def __ne__(self, other: Self) -> Bool:
        return self.value != other.value

    def write_to(self, mut writer: Some[Writer]):
        var names: List[String] = ["INT", "DECIMAL", "TEXT", "DATE", "BOOL", "FLOAT", "VECTOR", "TIMESTAMP"]
        writer.write(names[self.value] if 0 <= self.value < len(names) else "kind " + String(self.value))


comptime INT = ColumnKind(0)
comptime DECIMAL = ColumnKind(1)
comptime TEXT = ColumnKind(2)
comptime DATE = ColumnKind(3)
comptime BOOL = ColumnKind(4)
comptime FLOAT = ColumnKind(5)     # float64 (F-157): the value slot holds the float64's bits; the validity layout is the others'
comptime VECTOR = ColumnKind(6)    # F-224: `dim` float32 values a row in `Column.vecs`; the slot holds 0
comptime TIMESTAMP = ColumnKind(7) # F-249: int64 nanoseconds since 1970-01-01 00:00:00; scale = 0 (naive) or TS_UTC = 1 (UTC)
comptime TS_UTC = 1                # a TIMESTAMP's `scale` when Parquet `isAdjustedToUTC` or Arrow `"ts*:..."` marks UTC instants
comptime VECTOR_MAX_DIM = 65536    # the widest vector a column takes
comptime F32_COLUMN = 32           # a FLOAT's `scale` when the file stored 32-bit floats (read widened to float64): SQL compares such a column with a
                                   # literal in 32 bits, as DuckDB does (`l_discount <= 0.07` keeps the rows holding 0.07). 0 for a float64 column.
# F-229 review: a VECTOR's `scale` when its values are also held exactly, in `Column.vecs64` (float64, row-major beside `vecs`), for the Parquet
# writer's pyarrow style: list<double> (VEC_F64), list<int64> (VEC_I64, integers held exactly as float64), or list<list<list<double>>> of
# shape (dim, 1, 1) (VEC_F64_C11: lerobot's per-channel image stats). 0: float32 only (every engine operation reads `vecs`, float32).
comptime VEC_F64 = 64
comptime VEC_I64 = 65
comptime VEC_F64_C11 = 66

# W6.1: physical column buffer dtypes (matching pipeline_cpu.mojo / pipeline_gpu.mojo / gpu.mojo).
comptime COL_DT_I32: Int32 = 0
comptime COL_DT_I64: Int32 = 1
comptime COL_DT_F32: Int32 = 2
comptime COL_DT_F64: Int32 = 3
comptime COL_DT_U8: Int32 = 4


def col_elem_bytes(dtype: Int32) -> Int:
    """Byte width of one element in a physical column buffer."""
    var lo = dtype & 255
    if lo == COL_DT_U8:
        return 1
    if lo == COL_DT_I32 or lo == COL_DT_F32:
        return 4
    return 8


struct ColumnView(ImplicitlyCopyable):
    """W6.1: physical read-only descriptor of a column's data buffer and validity bitmap."""
    var addr: Int
    var dtype: Int32            # COL_DT_I32 (0), COL_DT_I64 (1), COL_DT_F64 (3), COL_DT_U8 (4)
    var rows: Int
    var validity: Int           # Arrow validity bitmap address, or 0 when null-free

    def __init__(out self, addr: Int, dtype: Int32, rows: Int, validity: Int):
        self.addr = addr
        self.dtype = dtype
        self.rows = rows
        self.validity = validity

    def elem_bytes(self) -> Int:
        return col_elem_bytes(self.dtype)

    def get(self, row: Int) -> Int64:
        """Reads row `row` as a widened Int64 (sign-extended for Int32, zero-extended for UInt8, widened Float64 bits for Float32)."""
        var lo = self.dtype & 255
        if lo == COL_DT_U8:
            return Int64(ptr_at[Pointer[UInt8, ImmutAnyOrigin]](self.addr)[row])
        if lo == COL_DT_I32:
            return Int64(ptr_at[Pointer[Int32, ImmutAnyOrigin]](self.addr)[row])
        if lo == COL_DT_F32:
            var f = Float64(ptr_at[Pointer[Float32, ImmutAnyOrigin]](self.addr)[row])
            return Int64(f.to_bits())
        return ptr_at[Pointer[Int64, ImmutAnyOrigin]](self.addr)[row]

    def get_float(self, row: Int) -> Float64:
        return Float64(from_bits=UInt64(self.get(row)))

    def is_null(self, row: Int) -> Bool:
        if self.validity == 0:
            return False
        var bits = ptr_at[Pointer[UInt8, ImmutAnyOrigin]](self.validity)
        return (bits[row >> 3] >> UInt8(row & 7)) & 1 == 0

    def copy_range_to_i64(self, start: Int, count: Int, dst_addr: Int):
        """W6.3a: copies `count` rows starting at `start` into `dst_addr` widened to Int64."""
        if count <= 0:
            return
        var lo = self.dtype & 255
        if lo == COL_DT_U8:
            var src = ptr_at[Pointer[UInt8, ImmutAnyOrigin]](self.addr) + start
            var dst = ptr_at[Pointer[Int64, MutAnyOrigin]](dst_addr)
            for i in range(count):
                dst[i] = Int64(src[i])
        elif lo == COL_DT_I32:
            var src = ptr_at[Pointer[Int32, ImmutAnyOrigin]](self.addr) + start
            var dst = ptr_at[Pointer[Int64, MutAnyOrigin]](dst_addr)
            for i in range(count):
                dst[i] = Int64(src[i])
        elif lo == COL_DT_F32:
            var src = ptr_at[Pointer[Float32, ImmutAnyOrigin]](self.addr) + start
            var dst = ptr_at[Pointer[Int64, MutAnyOrigin]](dst_addr)
            for i in range(count):
                dst[i] = Int64(Float64(src[i]).to_bits())
        else:
            _ = external_call["memcpy", Int](dst_addr, self.addr + start * 8, count * 8)

    def to_i64_list(self) -> List[Int64]:
        """W6.3a: returns a widened Int64 copy of all `self.rows` values."""
        var out = List[Int64](unsafe_uninit_length=self.rows)
        if self.rows > 0:
            self.copy_range_to_i64(0, self.rows, Int(out.unsafe_ptr()))
        return out^


struct WordDict(Movable):
    """A TEXT column's dictionary: the words by code and the code of each word. Columns hold it through an `ArcPointer`, so a table made from another's
    columns (a join's gather, a query's result) shares the dictionary instead of copying it; the first `add_word` on a shared one copies it first."""
    var words: List[String]            # by code
    var codes: Dict[String, Int]       # word -> code

    def __init__(out self):
        self.words = List[String]()
        self.codes = Dict[String, Int]()


struct Column(Movable):
    var name: String
    var kind: ColumnKind
    var scale: Int
    var values: List[Int64]
    var values_i32: List[Int32]        # W6.3b: compact 4-byte host storage when storage_dt == COL_DT_I32
    var values_u8: List[UInt8]         # W6.3b: compact 1-byte host storage when storage_dt == COL_DT_U8
    var storage_dt: Int32              # W6.3b: physical buffer dtype (COL_DT_I64, COL_DT_F64, COL_DT_I32, COL_DT_U8)
    var high: List[Int64]              # F-192: a total past int64 (a SUM, a window SUM): the upper 64 bits of each 128-bit value, `values` holding the lower 64; empty while every value fits int64
    var validity: List[UInt8]          # empty: no nulls
    var nulls: Int
    var dict: ArcPointer[WordDict]     # TEXT: the dictionary (shared between columns that hold the same words)
    var dim: Int                       # VECTOR: values a row (0 for every other kind)
    var vecs: List[Float32]            # VECTOR: rows * dim float32 values, row-major (a NULL row holds zeros)
    var vecs64: List[Float64]          # VECTOR with scale VEC_F64 / VEC_I64 / VEC_F64_C11: the same values exactly (empty otherwise)
    var ordered_rows: Int              # F-249: row_count() when verified non-decreasing & null-free, -1 when known unsorted/nullable, else unknown
    var ndv_cache: Int64               # cached column_ndv on immutable SharedTable (-1: uncomputed); reset on mutation
    var undecoded: Int                 # F-293: the rows of a file's column that was left undecoded (it holds no values, and no query may read it); 0 for every other column

    def __init__(out self, name: String, kind: ColumnKind, scale: Int, dim: Int = 0):
        self.name = name
        self.kind = kind
        self.scale = scale
        self.dim = dim
        self.vecs = List[Float32]()
        self.vecs64 = List[Float64]()
        self.values = List[Int64]()
        self.values_i32 = List[Int32]()
        self.values_u8 = List[UInt8]()
        self.storage_dt = COL_DT_F64 if kind == FLOAT else COL_DT_I64
        self.high = List[Int64]()
        self.validity = List[UInt8]()
        self.nulls = 0
        self.dict = ArcPointer(WordDict())
        var track = kind == INT or kind == DECIMAL or kind == DATE or kind == TIMESTAMP or kind == BOOL
        self.ordered_rows = 0 if track else -2
        self.ndv_cache = -1
        self.undecoded = 0

    def row_count(self) -> Int:
        """Number of rows of this column (stored, or left in the file: `undecoded`)."""
        if self.storage_dt == COL_DT_U8:
            return len(self.values_u8)
        if self.storage_dt == COL_DT_I32:
            return len(self.values_i32)
        return len(self.values) + self.undecoded

    def data_dtype(self) -> Int32:
        """Physical dtype code of this column's value buffer (COL_DT_*)."""
        return self.storage_dt

    def get(self, row: Int) -> Int64:
        """Reads row `row` as a widened Int64 (0 for NULL; check `is_null`)."""
        if self.storage_dt == COL_DT_U8:
            return Int64(self.values_u8[row])
        if self.storage_dt == COL_DT_I32:
            return Int64(self.values_i32[row])
        return self.values[row]

    def view(self) -> ColumnView:
        """Physical descriptor of this column's data buffer and validity bitmap (address 0 for an undecoded column)."""
        if self.undecoded > 0:
            return ColumnView(0, self.storage_dt, self.undecoded, 0)
        if self.storage_dt == COL_DT_U8:
            return ColumnView(Int(self.values_u8.unsafe_ptr()), COL_DT_U8, len(self.values_u8), self.validity_address())
        if self.storage_dt == COL_DT_I32:
            return ColumnView(Int(self.values_i32.unsafe_ptr()), COL_DT_I32, len(self.values_i32), self.validity_address())
        return ColumnView(Int(self.values.unsafe_ptr()), self.storage_dt, len(self.values), self.validity_address())

    def widen_to_i64(mut self):
        """W6.3b: widens a compact unshared column to 8-byte Int64 storage (called before any single-owner mutation)."""
        if self.storage_dt == COL_DT_U8:
            var n = len(self.values_u8)
            var out = List[Int64](unsafe_uninit_length=n)
            for i in range(n):
                out[i] = Int64(self.values_u8[i])
            self.values = out^
            self.values_u8 = List[UInt8]()
            self.storage_dt = COL_DT_F64 if self.kind == FLOAT else COL_DT_I64
            self.ndv_cache = -1
        elif self.storage_dt == COL_DT_I32:
            var n = len(self.values_i32)
            var out = List[Int64](unsafe_uninit_length=n)
            for i in range(n):
                out[i] = Int64(self.values_i32[i])
            self.values = out^
            self.values_i32 = List[Int32]()
            self.storage_dt = COL_DT_F64 if self.kind == FLOAT else COL_DT_I64
            self.ndv_cache = -1

    def shrink_values(mut self, n: Int):
        """W6.3b: trims the active physical value buffer to `n` rows."""
        if self.storage_dt == COL_DT_U8:
            if len(self.values_u8) > n:
                self.values_u8.shrink(n)
        elif self.storage_dt == COL_DT_I32:
            if len(self.values_i32) > n:
                self.values_i32.shrink(n)
        else:
            if len(self.values) > n:
                self.values.shrink(n)

    def copy_values_from(mut self, src: Column):
        """W6.3b: copies `src`'s physical value buffer (preserving compact UInt8/Int32 storage) into this unshared column."""
        self.storage_dt = src.storage_dt
        self.undecoded = src.undecoded
        if src.storage_dt == COL_DT_U8:
            self.values = List[Int64]()
            self.values_i32 = List[Int32]()
            self.values_u8 = src.values_u8.copy()
        elif src.storage_dt == COL_DT_I32:
            self.values = List[Int64]()
            self.values_i32 = src.values_i32.copy()
            self.values_u8 = List[UInt8]()
        else:
            self.values = src.values.copy()
            self.values_i32 = List[Int32]()
            self.values_u8 = List[UInt8]()
        self.ndv_cache = -1

    def append_range_nonnull(mut self, src: Column, lo: Int, hi: Int):
        """W6.3b: bulk-appends non-null rows `[lo, hi)` of `src` into a non-null unshared column (avoids per-row `push`)."""
        var count = hi - lo
        if count <= 0:
            return
        if self.storage_dt == COL_DT_U8 or self.storage_dt == COL_DT_I32:
            self.widen_to_i64()
        self.ndv_cache = -1
        var old_n = len(self.values)
        if self.ordered_rows == old_n:
            if src.ordered_state() == 1 and (old_n == 0 or src.get(lo) >= self.values[old_n - 1]):
                self.ordered_rows = old_n + count
            else:
                self.ordered_rows = -1
        self.values.resize(old_n + count, 0)
        var sv = src.view()
        sv.copy_range_to_i64(lo, count, Int(self.values.unsafe_ptr()) + old_n * 8)
        _ = src.row_count()

    def clear_values(mut self):
        """W6.3b: clears this column's physical value buffer and resets storage to default 8-byte width."""
        self.values.clear()
        self.values_i32 = List[Int32]()
        self.values_u8 = List[UInt8]()
        self.high.clear()
        self.storage_dt = COL_DT_F64 if self.kind == FLOAT else COL_DT_I64
        self.ndv_cache = -1
        var track = self.kind == INT or self.kind == DECIMAL or self.kind == DATE or self.kind == TIMESTAMP or self.kind == BOOL
        self.ordered_rows = 0 if track else -2

    def byte_size(self) -> Int:
        """W6.3a: resident byte footprint of this column's values and validity bitmap."""
        return (self.row_count() - self.undecoded) * col_elem_bytes(self.data_dtype()) + len(self.validity)

    def push(mut self, value: Int64, valid: Bool):
        if self.storage_dt == COL_DT_U8 or self.storage_dt == COL_DT_I32:
            self.widen_to_i64()
        self.ndv_cache = -1
        var i = self.row_count()
        if not valid:
            self.ordered_rows = -1
        elif self.ordered_rows == i:
            if i == 0 or value >= self.get(i - 1):
                self.ordered_rows = i + 1
            else:
                self.ordered_rows = -1
        self.values.append(value if valid else 0)
        if not valid and len(self.validity) == 0:      # first null: every earlier row was valid
            for _ in range((i + 8) // 8):
                self.validity.append(0xFF)
        if len(self.validity) > 0:
            if i // 8 >= len(self.validity):
                self.validity.append(0xFF)
            if not valid:
                self.validity[i // 8] &= ~(UInt8(1) << UInt8(i % 8))
                self.nulls += 1

    def begin_dense_i64(mut self, n: Int) -> Int:
        """Resizes 8-byte storage for `n` valid rows (no nulls) and returns the address of the first new Int64 slot.
        Leaves rows [start, start + n) uninitialized until the caller fills them (safe on error only if the owning Table is dropped).
        Caller must keep this Column alive (`_ = col.row_count()`) while writing and call `finish_dense_i64(start, n)` after."""
        if self.storage_dt == COL_DT_U8 or self.storage_dt == COL_DT_I32:
            self.widen_to_i64()
        self.ndv_cache = -1
        var start = len(self.values)
        if len(self.validity) > 0:
            var need_v = (start + n + 7) // 8
            if len(self.validity) < need_v:
                self.validity.resize(need_v, 0xFF)
        self.values.resize(unsafe_uninit_length=start + n)
        var addr = Int(self.values.unsafe_ptr() + start)
        _ = len(self.values)
        return addr

    def finish_dense_i64(mut self, start: Int, n: Int):
        """Updates `ordered_rows` monotonicity tracking after `begin_dense_i64(n)` has filled rows [start, start + n)."""
        if self.ordered_rows != start or n <= 0:
            if self.ordered_rows > start:
                self.ordered_rows = -1
            return
        if start > 0 and self.values[start] < self.values[start - 1]:
            self.ordered_rows = -1
            return
        for i in range(1, n):
            if self.values[start + i] < self.values[start + i - 1]:
                self.ordered_rows = -1
                return
        self.ordered_rows = start + n

    def ordered_state(self) -> Int:
        """1 when verified non-decreasing and null-free for every row in `values`, -1 when known unsorted or holding nulls, 0 when unchecked."""
        if self.nulls > 0 or self.ordered_rows == -1:
            return -1
        if len(self.high) > 0 or self.ordered_rows < 0:
            return 0
        return 1 if self.ordered_rows == self.row_count() else 0

    def validity_address(self) -> Int:
        """The validity bitmap's address (Arrow layout), 0 when the column has no nulls (for the kernels)."""
        return Int(self.validity.unsafe_ptr()) if len(self.validity) > 0 else 0

    def is_null(self, row: Int) -> Bool:
        if len(self.validity) == 0:
            return False
        return (self.validity[row // 8] >> UInt8(row % 8)) & 1 == 0


struct Table(Movable):
    var cols: List[Column]
    var by_name: Dict[String, Int]
    var groups: ArcPointer[GroupCache]   # F-225 review: the group layouts nearest-k per group built over this table once shared (vgroups.mojo)

    def __init__(out self):
        self.cols = List[Column]()
        self.by_name = Dict[String, Int]()
        self.groups = ArcPointer(GroupCache())

    @staticmethod
    def empty() -> Table:
        """A table with no columns ("New blank sheet")."""
        return Table()

    # ── shape and metadata ──────────────────────────────────────────────────────────────────────

    def add_column(mut self, name: String, kind: ColumnKind, scale: Int = 0) raises -> Int:
        """Adds an empty column; returns its index. A DECIMAL's scale is its number of decimal places."""
        if name in self.by_name:
            raise Error("column `" + name + "` already exists")
        if kind == VECTOR:
            raise Error("column `" + name + "`: a VECTOR has a dimension: use add_vector_column(name, dim)")
        if kind.value < 0 or (kind.value > 5 and kind != TIMESTAMP):
            raise Error("column `" + name + "`: unknown kind " + String(kind.value))
        if kind == FLOAT:
            if scale != 0 and scale != F32_COLUMN:
                raise Error("column `" + name + "`: a FLOAT's scale is 0 (float64) or " + String(F32_COLUMN) + " (a column the file stored as 32-bit floats)")
        elif kind == TIMESTAMP:
            if scale != 0 and scale != TS_UTC:
                raise Error("column `" + name + "`: a TIMESTAMP's scale is 0 (naive) or " + String(TS_UTC) + " (UTC)")
        elif scale < 0 or scale > 18:
            raise Error("column `" + name + "`: scale " + String(scale) + " is outside 0..18")
        elif kind != DECIMAL and scale != 0:
            raise Error("column `" + name + "`: only a DECIMAL has a scale")
        self.by_name[name] = len(self.cols)
        self.cols.append(Column(name, kind, scale))
        return len(self.cols) - 1

    def add_vector_column(mut self, name: String, dim: Int, scale: Int = 0) raises -> Int:
        """F-224: adds an empty VECTOR column of `dim` float32 values a row; returns its index. `scale` VEC_F64 / VEC_I64 / VEC_F64_C11
        (F-229 review): its rows are also held exactly (`append_vector64`) and written as that Parquet list type."""
        if name in self.by_name:
            raise Error("column `" + name + "` already exists")
        if dim < 1 or dim > VECTOR_MAX_DIM:
            raise Error("column `" + name + "`: a VECTOR's dimension is 1 .. " + String(VECTOR_MAX_DIM) + ", got " + String(dim))
        if scale != 0 and scale != VEC_F64 and scale != VEC_I64 and scale != VEC_F64_C11:
            raise Error("column `" + name + "`: a VECTOR's scale is 0, VEC_F64, VEC_I64 or VEC_F64_C11, got " + String(scale))
        self.by_name[name] = len(self.cols)
        self.cols.append(Column(name, VECTOR, scale, dim))
        return len(self.cols) - 1

    def has_vectors(self) -> Bool:
        for c in range(len(self.cols)):
            if self.cols[c].kind == VECTOR:
                return True
        return False

    def rows(self) -> Int:
        return self.cols[0].row_count() if len(self.cols) > 0 else 0

    def columns(self) -> Int:
        return len(self.cols)

    def name(self, c: Int) -> String:
        return self.cols[c].name

    def kind(self, c: Int) -> ColumnKind:
        return self.cols[c].kind

    def scale(self, c: Int) -> Int:
        return self.cols[c].scale

    def index(self, name: String) -> Int:
        """The column's index, or -1 when there is none."""
        return self.by_name.get(name, -1)

    def column(self, name: String) raises -> Int:
        """The column's index; raises "column `x` not found" when there is none."""
        var c = self.index(name)
        if c < 0:
            raise Error("column `" + name + "` not found")
        return c

    def check(self) raises:
        """Raises when the columns do not all have the same number of rows (or a wide column's upper words are not one per row, or a VECTOR's values are not dim a row)."""
        for c in range(len(self.cols)):
            var nr = self.cols[c].row_count()
            if self.cols[c].kind == VECTOR and self.cols[c].undecoded == 0 and len(self.cols[c].vecs) != nr * self.cols[c].dim:
                raise Error("column `" + self.cols[c].name + "` has " + _rows(nr) + " but " + String(len(self.cols[c].vecs)) +
                            " values (a VECTOR of " + String(self.cols[c].dim) + " holds that many a row)")
            if len(self.cols[c].high) != 0 and len(self.cols[c].high) != nr:
                raise Error("column `" + self.cols[c].name + "` has " + _rows(nr) + " but " + String(len(self.cols[c].high)) + " upper words")
        for c in range(1, len(self.cols)):
            var nr = self.cols[c].row_count()
            if nr != self.rows():
                raise Error("column `" + self.cols[c].name + "` has " + _rows(nr) +
                            ", column `" + self.cols[0].name + "` has " + _rows(self.rows()))

    # ── building ────────────────────────────────────────────────────────────────────────────────

    def append(mut self, c: Int, value: Int64) raises:
        """Appends a stored value (scaled for a DECIMAL, a code for TEXT, days for DATE, 0 / 1 for BOOL). A TEXT
        code must be one of the column's words (`add_word`), a BOOL 0 or 1."""
        ref col = self.cols[c]
        if col.kind == VECTOR:
            raise Error("column `" + col.name + "` is a VECTOR: append its rows with append_vector or append_vectors")
        if col.kind == TEXT and (value < 0 or value >= Int64(len(col.dict[].words))):
            raise Error("column `" + col.name + "`: code " + String(value) + " is not one of its " +
                        String(len(col.dict[].words)) + " words")
        if col.kind == BOOL and value != 0 and value != 1:
            raise Error("column `" + col.name + "` is BOOL: " + String(value) + " is not 0 or 1")
        col.push(value, True)

    def append_float(mut self, c: Int, value: Float64) raises:
        """Appends a FLOAT value (its bits are stored as they are: -0.0 and every NaN payload keep their bits)."""
        if self.cols[c].kind != FLOAT:
            raise Error("column `" + self.cols[c].name + "` is " + String(self.cols[c].kind) + ", not FLOAT")
        self.cols[c].push(Int64(value.to_bits()), True)

    def append_null(mut self, c: Int):
        if self.cols[c].kind == VECTOR:                     # a NULL vector row holds zeros, so the buffer stays dim values a row
            for _ in range(self.cols[c].dim):
                self.cols[c].vecs.append(0)
                if self.cols[c].scale != 0:
                    self.cols[c].vecs64.append(0)
        self.cols[c].push(0, False)

    def append_vector64(mut self, c: Int, values: List[Float64]) raises:
        """F-229 review: appends one row of a VECTOR column whose scale is VEC_F64 / VEC_I64 / VEC_F64_C11: the values exactly (`vecs64`)
        and rounded to float32 (`vecs`). A VEC_I64 row must hold integers."""
        ref col = self.cols[c]
        if col.kind != VECTOR or col.scale == 0:
            raise Error("column `" + col.name + "` holds no exact values (a VECTOR made with scale VEC_F64, VEC_I64 or VEC_F64_C11 does)")
        if len(values) != col.dim:
            raise Error("column `" + col.name + "` is a VECTOR of " + String(col.dim) + ": a row of " + String(len(values)) + " values")
        for x in values:
            if col.scale == VEC_I64 and not (Float64(Int64(x)) == x and abs(x) < 9007199254740992.0):
                raise Error("column `" + col.name + "` holds int64 values: " + String(x) + " is not an integer float64 holds exactly")
        for x in values:
            col.vecs.append(Float32(x))
        col.vecs64.extend(values.copy())
        col.push(0, True)

    def append_vector(mut self, c: Int, values: List[Float32]) raises:
        """F-224: appends one row of a VECTOR column (exactly `dim(c)` values; copied)."""
        if self.cols[c].kind != VECTOR:
            raise Error("column `" + self.cols[c].name + "` is " + String(self.cols[c].kind) + ", not VECTOR")
        if len(values) != self.cols[c].dim:
            raise Error("column `" + self.cols[c].name + "` is a VECTOR of " + String(self.cols[c].dim) + ": a row of " + String(len(values)) + " values")
        self.cols[c].vecs.extend(values.copy())
        self.cols[c].push(0, True)

    def append_vectors(mut self, c: Int, data: Pointer[Float32, _], count: Int) raises:
        """F-224: appends `count` rows from a raw row-major float32 buffer of count * dim(c) values (one copy into the column,
        no per-row work). The caller keeps `data` alive for the call."""
        if self.cols[c].kind != VECTOR:
            raise Error("column `" + self.cols[c].name + "` is " + String(self.cols[c].kind) + ", not VECTOR")
        if count < 0:
            raise Error("append_vectors: a negative count")
        ref col = self.cols[c]
        var n = count * col.dim
        var at = len(col.vecs)
        col.vecs.resize(at + n, 0)
        var dst = col.vecs.unsafe_ptr() + at
        for i in range(n):
            dst[i] = data[i]
        for _ in range(count):
            col.push(0, True)

    def add_word(mut self, c: Int, word: String) raises -> Int:
        """A TEXT column's code for `word`, adding it to the dictionary when new (no row is added): load a
        dictionary once, then `append` codes."""
        if self.cols[c].kind != TEXT:
            raise Error("column `" + self.cols[c].name + "` is " + String(self.cols[c].kind) + ", not TEXT")
        var code = self.cols[c].dict[].codes.get(word, -1)
        if code < 0:
            if self.cols[c].dict.count() > 1:                       # shared with another column: this one gets a copy before it changes
                var own = WordDict()
                own.words = self.cols[c].dict[].words.copy()
                own.codes = self.cols[c].dict[].codes.copy()
                self.cols[c].dict = ArcPointer(own^)
            code = len(self.cols[c].dict[].words)
            self.cols[c].dict[].words.append(word)
            self.cols[c].dict[].codes[word] = code
        return code

    def append_text(mut self, c: Int, word: String) raises:
        """Appends a TEXT value: an existing word keeps its code, a new word gets the next one."""
        var code = self.add_word(c, word)
        self.cols[c].push(Int64(code), True)

    # ── reading ─────────────────────────────────────────────────────────────────────────────────

    def get(self, c: Int, row: Int) -> Int64:
        """The stored value (0 for a null: ask `is_null`). Not range-checked (the hot path): c and row must exist."""
        return self.cols[c].get(row)

    def get_float(self, c: Int, row: Int) -> Float64:
        """A FLOAT cell (a null reads 0.0: ask `is_null`)."""
        return Float64(from_bits=UInt64(self.cols[c].get(row)))

    def dim(self, c: Int) -> Int:
        """A VECTOR column's values a row (0 for every other kind)."""
        return self.cols[c].dim

    def vector(self, c: Int, row: Int) -> Span[Float32, origin_of(self)]:
        """F-224: row `row` of a VECTOR column, without a copy (zeros for a NULL: ask `is_null`), valid until the column next changes."""
        var d = self.cols[c].dim
        var p = ptr_at[Pointer[Float32, origin_of(self)]](Int(self.cols[c].vecs.unsafe_ptr()) + 4 * row * d)
        return Span[Float32, origin_of(self)](unsafe_ptr=p, length=d)

    def vectors(self, c: Int) -> Span[Float32, origin_of(self)]:
        """F-224: a VECTOR column's rows * dim values, row-major, without a copy."""
        var p = ptr_at[Pointer[Float32, origin_of(self)]](Int(self.cols[c].vecs.unsafe_ptr()))
        return Span[Float32, origin_of(self)](unsafe_ptr=p, length=len(self.cols[c].vecs))

    def is_wide(self, c: Int) -> Bool:
        """Whether the column holds a total past int64 (F-192): `get` is then only the lower 64 bits; `get_high` the upper ones."""
        return len(self.cols[c].high) > 0

    def get_high(self, c: Int, row: Int) -> Int64:
        """The upper 64 bits of a cell: its sign extension for a column that is not wide."""
        return self.cols[c].high[row] if len(self.cols[c].high) > 0 else self.cols[c].get(row) >> 63

    def any_wide(self) -> Bool:
        for c in range(len(self.cols)):
            if len(self.cols[c].high) > 0:
                return True
        return False

    def is_null(self, c: Int, row: Int) -> Bool:
        return self.cols[c].is_null(row)

    def null_count(self, c: Int) -> Int:
        return self.cols[c].nulls

    def ordered_state(self, c: Int) -> Int:
        """1 when verified non-decreasing and null-free, -1 when unsorted or holding nulls, 0 when unchecked."""
        return self.cols[c].ordered_state()

    def mark_ordered(mut self, c: Int, ordered: Bool):
        """Records whether column `c` was verified non-decreasing across all current rows (only when null-free)."""
        if ordered and self.cols[c].nulls == 0 and len(self.cols[c].high) == 0:
            self.cols[c].ordered_rows = self.cols[c].row_count()
        else:
            self.cols[c].ordered_rows = -1

    def col_view(self, c: Int) -> ColumnView:
        """Physical descriptor of column `c` (data address, COL_DT_* dtype, row count, validity bitmap)."""
        return self.cols[c].view()

    def col_dtype(self, c: Int) -> Int32:
        return self.cols[c].data_dtype()

    def col_elem_bytes(self, c: Int) -> Int:
        return col_elem_bytes(self.cols[c].data_dtype())

    def values(self, c: Int) -> Span[Int64, origin_of(self)]:
        """The column's 8-byte Int64 backing values without a copy, valid until the column next changes.
        Only valid for 8-byte columns (`COL_DT_I64` / `COL_DT_F64`, e.g. tables built via `append` or
        `read_parquet(..., compact=False)`); compact Parquet columns (`COL_DT_U8` / `COL_DT_I32`) hold an
        empty `values` buffer — use `col_view(c)` or `get(c, row)` for width-agnostic reads."""
        debug_assert(self.cols[c].data_dtype() == COL_DT_I64 or self.cols[c].data_dtype() == COL_DT_F64,
                     "Table.values(c) called on compact column; use col_view(c), get(c, row), or read_parquet(..., compact=False)")
        var p = ptr_at[Pointer[Int64, origin_of(self)]](Int(self.cols[c].values.unsafe_ptr()))
        return Span[Int64, origin_of(self)](unsafe_ptr=p, length=len(self.cols[c].values))

    def dictionary(self, c: Int) -> Span[String, origin_of(self)]:
        """A TEXT column's words, by code, read-only."""
        var p = ptr_at[Pointer[String, origin_of(self)]](Int(self.cols[c].dict[].words.unsafe_ptr()))
        return Span[String, origin_of(self)](unsafe_ptr=p, length=len(self.cols[c].dict[].words))

    def share_dictionary(mut self, c: Int, other: SharedTable, oc: Int):
        """TEXT column `c` takes column `oc` of `other` as its dictionary (no word is copied: the two share it until one of them adds a word)."""
        self.cols[c].dict = other._table[].cols[oc].dict

    def text_of(self, c: Int, code: Int) -> String:
        return self.cols[c].dict[].words[code]

    def code_of(self, c: Int, word: String) -> Int:
        """The word's code, or -1 when the column has never held it."""
        return self.cols[c].dict[].codes.get(word, -1)

    def share(deinit self) -> SharedTable:
        """Hands the table over as a read-only table every session can hold (no copy)."""
        return SharedTable(self^)


struct SharedTable(ImplicitlyCopyable):
    """A read-only handle on a shared table. Copies share the columns; the table lives while any handle does.
    Everything public reads: `_table` is internal (Mojo has no private fields), never write through it."""
    var _table: ArcPointer[Table]

    def __init__(out self, var table: Table):
        self._table = ArcPointer(table^)

    def rows(self) -> Int:
        return self._table[].rows()

    def columns(self) -> Int:
        return self._table[].columns()

    def name(self, c: Int) -> String:
        return self._table[].name(c)

    def kind(self, c: Int) -> ColumnKind:
        return self._table[].kind(c)

    def scale(self, c: Int) -> Int:
        return self._table[].scale(c)

    def index(self, name: String) -> Int:
        return self._table[].index(name)

    def column(self, name: String) raises -> Int:
        return self._table[].column(name)

    def get(self, c: Int, row: Int) -> Int64:
        return self._table[].get(c, row)

    def get_float(self, c: Int, row: Int) -> Float64:
        return self._table[].get_float(c, row)

    def dim(self, c: Int) -> Int:
        return self._table[].cols[c].dim

    def has_vectors(self) -> Bool:
        return self._table[].has_vectors()

    def vector(self, c: Int, row: Int) -> Span[Float32, origin_of(self)]:
        """F-224: row `row` of a VECTOR column, without a copy; lives no longer than this handle."""
        var d = self._table[].cols[c].dim
        var p = ptr_at[Pointer[Float32, origin_of(self)]](Int(self._table[].cols[c].vecs.unsafe_ptr()) + 4 * row * d)
        return Span[Float32, origin_of(self)](unsafe_ptr=p, length=d)

    def vectors(self, c: Int) -> Span[Float32, origin_of(self)]:
        """F-224: a VECTOR column's rows * dim values, row-major, without a copy; lives no longer than this handle."""
        var p = ptr_at[Pointer[Float32, origin_of(self)]](Int(self._table[].cols[c].vecs.unsafe_ptr()))
        return Span[Float32, origin_of(self)](unsafe_ptr=p, length=len(self._table[].cols[c].vecs))

    def is_wide(self, c: Int) -> Bool:
        return self._table[].is_wide(c)

    def refuse_unreadable(self, c: Int) raises:
        """What reads a column's slots calls this first: it says no to a column of 128-bit values, whose int64 slots are only their lower halves (F-288),
        and to a file's column that was never decoded, which has no slots at all (F-293)."""
        if self._table[].is_wide(c):
            raise Error(wide_refusal(self.name(c)))
        if not self.is_decoded(c):
            raise Error(undecoded_refusal(self.name(c)))

    def is_decoded(self, c: Int) -> Bool:
        """F-293: False for a file's column no query may read (`read_parquet_named` left it in the file)."""
        return self._table[].cols[c].undecoded == 0

    def refuse_any_wide(self) raises:
        for c in range(self.columns()):
            if self._table[].is_wide(c):
                raise Error(wide_refusal(self.name(c)))

    def get_high(self, c: Int, row: Int) -> Int64:
        return self._table[].get_high(c, row)

    def is_null(self, c: Int, row: Int) -> Bool:
        return self._table[].is_null(c, row)

    def null_count(self, c: Int) -> Int:
        return self._table[].null_count(c)

    def ordered_state(self, c: Int) -> Int:
        return self._table[].ordered_state(c)

    def cached_ndv(self, c: Int) -> Int:
        var p = ptr_at[Pointer[Int64, MutUntrackedOrigin]](Int(Pointer(to=self._table[].cols[c].ndv_cache)))
        return Int(Atomic[Scalar[DType.int64]].load(p))

    def cache_ndv(self, c: Int, val: Int):
        var p = ptr_at[Pointer[Int64, MutUntrackedOrigin]](Int(Pointer(to=self._table[].cols[c].ndv_cache)))
        Atomic[Scalar[DType.int64]].store(p, Int64(val))

    def col_view(self, c: Int) -> ColumnView:
        """Physical descriptor of column `c` (data address, COL_DT_* dtype, row count, validity bitmap)."""
        return self._table[].col_view(c)

    def col_dtype(self, c: Int) -> Int32:
        return self._table[].col_dtype(c)

    def col_elem_bytes(self, c: Int) -> Int:
        return self._table[].col_elem_bytes(c)

    def values(self, c: Int) -> Span[Int64, origin_of(self)]:
        """The column's 8-byte Int64 backing values without a copy; the span lives no longer than this handle.
        Only valid for 8-byte columns (`COL_DT_I64` / `COL_DT_F64`); compact Parquet columns (`COL_DT_U8` / `COL_DT_I32`)
        hold an empty `values` buffer — use `col_view(c)` or `get(c, row)` (or load with `read_parquet(..., compact=False)`)."""
        debug_assert(self._table[].cols[c].data_dtype() == COL_DT_I64 or self._table[].cols[c].data_dtype() == COL_DT_F64,
                     "SharedTable.values(c) called on compact column; use col_view(c), get(c, row), or read_parquet(..., compact=False)")
        var p = ptr_at[Pointer[Int64, origin_of(self)]](Int(self._table[].cols[c].values.unsafe_ptr()))
        return Span[Int64, origin_of(self)](unsafe_ptr=p, length=len(self._table[].cols[c].values))

    def dictionary(self, c: Int) -> Span[String, origin_of(self)]:
        """A TEXT column's words, by code, read-only."""
        var p = ptr_at[Pointer[String, origin_of(self)]](Int(self._table[].cols[c].dict[].words.unsafe_ptr()))
        return Span[String, origin_of(self)](unsafe_ptr=p, length=len(self._table[].cols[c].dict[].words))

    def text_of(self, c: Int, code: Int) -> String:
        return self._table[].text_of(c, code)

    def code_of(self, c: Int, word: String) -> Int:
        return self._table[].code_of(c, word)


def undecoded_refusal(name: String) -> String:
    """F-293: what a query that would read a column left in its file is told. The loader decodes every column a statement names, so this says the loader was wrong."""
    return ("column `" + name + "` was not read from its file, because the statement does not name it, and this query needs it: " +
            "this is a bug in omxcore; name the column in the query, or register the file as a table")


def wide_refusal(name: String) -> String:
    return ("column `" + name + "` holds values past int64 (128 bits), which a query cannot read yet: leave it out of the query, " +
            "or store it as DOUBLE or with fewer digits first")


def take_rows(t: SharedTable, rows: List[Int], cols: List[Int] = List[Int]()) raises -> Table:
    """F-224: a new table of `t`'s rows `rows` (in that order, repeats allowed) and columns `cols` (empty: every column), every kind
    including VECTOR: values, nulls, a wide column's upper words, TEXT columns sharing `t`'s dictionaries."""
    var which = cols.copy()
    if len(which) == 0:
        for c in range(t.columns()):
            which.append(c)
    var n = t.rows()
    for r in rows:
        if r < 0 or r >= n:
            raise Error("take_rows: row " + String(r) + " is outside the table's " + _rows(n))
    var n_out = len(rows)
    var out = Table()
    for c in which:
        ref src = t._table[].cols[c]
        var oc = out.add_vector_column(src.name, src.dim) if src.kind == VECTOR else out.add_column(src.name, src.kind, scale=src.scale)
        ref dst = out.cols[oc]
        if src.kind == TEXT:
            dst.dict = src.dict
        if src.undecoded > 0:                            # F-293: a column left in its file stays so
            dst.undecoded = n_out
            continue
        var wide = len(src.high) > 0
        for r in rows:
            dst.push(src.get(r), not src.is_null(r))
            if wide:
                dst.high.append(src.high[r])
            if src.kind == VECTOR:
                var p = src.vecs.unsafe_ptr() + r * src.dim
                for d in range(src.dim):
                    dst.vecs.append(p[d])
    return out^


def _rows(n: Int) -> String:
    return String(n) + (" row" if n == 1 else " rows")
