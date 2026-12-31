"""Parquet files with no Python (docs/omxcore-mojo-api.md section 2): `write_parquet` and `read_parquet`.

The `.omx` document is one Parquet file whose key-value metadata holds one JSON string under the key "omx".

How omxcore's kinds are stored (any Parquet reader understands them):
  INT      INT64
  DECIMAL  INT64 with the DECIMAL(18, scale) logical type (the stored value is the scaled integer, as in memory)
  DATE     INT32 with the DATE logical type (days since 1970)
  BOOL     BOOLEAN
  FLOAT    DOUBLE (read: DOUBLE, and FLOAT widened to float64)
  TEXT     BYTE_ARRAY (STRING): a dictionary page with the column's words, data pages of dictionary indices
  VECTOR   F-224: Arrow's fixed_size_list<float32, d> as pyarrow writes it: a LIST group, a repeated `list` group, an optional FLOAT
           `element` (repetition and definition levels), and an `ARROW:schema` that states the fixed size (`arrowschema.mojo`), so
           pyarrow reads it back as a fixed-size list (a column with NULL rows as list<float32>: pyarrow cannot read NULL rows of a
           fixed-size list from Parquet). Reading takes such a list of float32 (any LIST of FLOAT whose rows all hold d
           values, d from Arrow's schema or the first row) as VECTOR(d); a NULL row is a NULL vector, a NULL value inside one is
           refused. F-228: a one-level LIST / LARGE_LIST / FIXED_SIZE_LIST of float64, int32 or int64 (signed or unsigned) whose rows
           all hold d values reads as VECTOR(d) too, each value rounded to the nearest float32 (integers are exact up to 2^24; a
           finite float64 past float32's range raises, naming the row); rows of varying length or an empty list raise naming the
           column and the first row that differs. A list of strings reads as TEXT when every row holds exactly one string
           (LeRobot's episodes `tasks`), else raises naming the row. Lists of lists, structs and maps raise, naming the column;
           `read_parquet(path, columns)` reads the other columns of such a file. `scan_parquet` refuses a file with a nested
           column (read it with `read_parquet`).
F-229, `ParquetStyle.pyarrow(text_lists)`: the layout pyarrow gives a table it builds itself (LeRobot's data and episodes files), so pyarrow reads
the file back with the source's Arrow types: every column OPTIONAL (nullable), a FLOAT column read from 32-bit floats (scale F32_COLUMN) written as
FLOAT again (4 bytes, exact: its values are float32s widened), VECTOR as a plain LIST (no ARROW:schema stating the fixed size: list<float>), and the
TEXT columns named in `text_lists` as a LIST of one string a row (list<string>, LeRobot's episodes `tasks`).
A column with nulls is OPTIONAL: its definition levels are the validity bitmap's bits (Parquet packs them the same
way, least significant first), written as bit-packed runs. Pages are compressed with zstd (default), snappy or not
at all; a column of a row group is cut into data pages of about 1 MB (PAGE_RAW_BYTES). `write_parquet` writes to `path + ".tmp"` and renames it into place,
so a crash or a refused table never destroys an existing file. A descriptor's name (`/proc/self/fd/N`, `/dev/fd/N`) is written through
fd N itself from its start, never reopened or renamed (F-231g: mx's own --out file).

Reading takes what other writers produce: signed and unsigned integers of 8 to 64 bits (a UINT_64 past the int64 range
is refused, naming the column), TEXT only for string types (a BYTE_ARRAY with no string type is BINARY and is refused,
as are TIME columns, so invalid UTF-8 never reaches a table), and a TIMESTAMP (nanoseconds, microseconds or milliseconds,
logical or legacy converted type) is held at nanosecond precision (`TIMESTAMP`, `scale = TS_UTC` when adjusted to UTC).

The file is untrusted input: every length, count, run and bit width is checked against what the page or footer can
hold before anything is allocated or read, and a bad file raises "(corrupt file)", never crashes.

F-138b / F-180, the codecs: on Linux zstd and snappy are the C libraries (libzstd, libsnappy). An Apple app links
neither, so every other target (and `-D MXFRAME_NO_CODECS` on Linux, to test it) uses `codec.mojo`: zstd and snappy
written in Mojo, with no symbol from outside the package. Files are the same either way: each reads the other's.
"""
from ._libc import read as _libc_read, unlink as _libc_unlink
from .fdio import fd_of
from .addr import ptr_at
from std.atomic import Atomic
from std.time import perf_counter_ns
from std.memory.alloc import unsafe_alloc
from std.ffi import external_call
from std.sys import is_defined, CompilationTarget
from std.bit import pop_count, byte_swap
from .codec import zstd_compress, zstd_decompress, snappy_compress, snappy_decompress
from .job import JobCtl, STAGE_READ, STAGE_WRITE, THREADS      # F-175
from .fan import ParTask, run_tasks                              # F-187
from .kernels._fpenv import par_n, core_count
from std.collections import Dict
from std.memory import ArcPointer
from .table import Table, SharedTable, Column, ColumnKind, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, F32_COLUMN, VECTOR, VECTOR_MAX_DIM, VEC_F64, VEC_I64, VEC_F64_C11, TIMESTAMP, TS_UTC, COL_DT_I32, COL_DT_I64, COL_DT_F64, COL_DT_U8
from .arrowschema import arrow_fixed_sizes, arrow_timestamp_zones, arrow_schema_of
from .mapped import _Mapped, _MAP_ALIGN, file_seek
from .csv import CsvOptions
from .fdio import write_all, write_error             # F-231d: a failed write is an error, never an abort or a cut file
from .csvscan import CsvSource, CsvReport, csv_open, csv_parse_group, csv_table
from .sql import lower_ascii
from .thrift import ThriftWriter, ThriftReader, T_I32, T_I64, T_BINARY, T_LIST, T_STRUCT, T_TRUE, T_FALSE, T_STOP, _valid_utf8

# Parquet enums (parquet.thrift)
comptime PT_BOOLEAN = 0
comptime PT_INT32 = 1
comptime PT_INT64 = 2
comptime PT_INT96 = 3
comptime PT_FLOAT = 4
comptime PT_DOUBLE = 5
comptime PT_BYTE_ARRAY = 6
comptime PT_FIXED = 7
comptime REQUIRED = 0
comptime OPTIONAL = 1
comptime REPEATED = 2
comptime CT_UTF8 = 0
comptime CT_ENUM = 4
comptime CT_DECIMAL = 5
comptime CT_DATE = 6
comptime CT_TIME_MILLIS = 7
comptime CT_TIME_MICROS = 8
comptime CT_TIMESTAMP_MILLIS = 9
comptime CT_TIMESTAMP_MICROS = 10
comptime CT_UINT_8 = 11
comptime CT_UINT_64 = 14
comptime CT_JSON = 19
comptime ENC_PLAIN = 0
comptime ENC_PLAIN_DICTIONARY = 2
comptime ENC_RLE = 3
comptime ENC_BIT_PACKED = 4
comptime ENC_DELTA_BINARY_PACKED = 5
comptime ENC_RLE_DICTIONARY = 8
comptime ENC_BYTE_STREAM_SPLIT = 9
comptime PAGE_DATA = 0
comptime PAGE_DICTIONARY = 2
comptime PAGE_DATA_V2 = 3

# compression
comptime UNCOMPRESSED = 0
comptime SNAPPY = 1
comptime GZIP = 2
comptime ZSTD = 6

comptime NO_CODECS = is_defined["MXFRAME_NO_CODECS"]() or not CompilationTarget.is_linux()    # no C codec libraries: codec.mojo

comptime DEFAULT_ROW_GROUP = 1 << 20
comptime ZSTD_SCRATCH = 12 << 20          # F-188: what compressing one 1 MB page holds besides its body and output (see _scratch)
comptime WRITE_BUDGET = 256 << 20       # F-188: bytes a save holds in flight when the caller gives no budget: a page being made counts its body, its compressed
                                        # bytes and its coder's scratch, a finished one waiting for its turn in the file its compressed bytes. A table is resident
                                        # already, and a 2M-row save with this budget is as fast as with none
comptime STREAM_WRITE_BUDGET = 43 << 20 # the same for a streamed save (Frame over a scan): three pages being made (3 x 14 MB).
                                        # The save's floor is the decoded row group, not its pages
                                        # (tests/test_mojo_parquet.py bounds the peak at a third of the file)
comptime INT32_MAX = 2147483647
comptime MAX_DECIMAL = 1_000_000_000_000_000_000      # DECIMAL(18, s): the stored integer has at most 18 digits


comptime LAYOUT_PLAIN = 0                # how a column is laid out in the file (ParquetStyle): the engine's own way ...
comptime LAYOUT_REAL32 = 1               # ... a FLOAT of 32-bit floats as FLOAT (4 bytes)
comptime LAYOUT_TEXT_LIST = 2            # ... a TEXT column as a LIST of one string a row


struct ParquetStyle(Copyable, Movable):
    """F-229: how `write_parquet` lays columns out. The default is the engine's own layout (above); `ParquetStyle.like_pyarrow(text_lists)`
    is pyarrow's for a table it builds itself: every column nullable, 32-bit floats as FLOAT, VECTOR as list<float> (no fixed size in an
    ARROW:schema), the TEXT columns in `text_lists` as list<string> with one string a row. A VECTOR whose scale is VEC_F64 / VEC_I64 /
    VEC_F64_C11 (its values held exactly in `vecs64`) is written as list<double> / list<int64> / list<list<list<double>>> (each value a
    [[v]]: lerobot's (C, 1, 1) image stats), in this style only (F-229 review)."""
    var pyarrow: Bool
    var text_lists: List[String]

    def __init__(out self):
        self.pyarrow = False
        self.text_lists = List[String]()

    @staticmethod
    def like_pyarrow(text_lists: List[String] = List[String]()) -> ParquetStyle:
        var s = ParquetStyle()
        s.pyarrow = True
        s.text_lists = text_lists.copy()
        return s^

    def layout(self, col: Column) -> Int:
        if not self.pyarrow:
            return LAYOUT_PLAIN
        if col.kind == FLOAT and col.scale == F32_COLUMN:
            return LAYOUT_REAL32
        if col.kind == TEXT:
            for n in self.text_lists:
                if n == col.name:
                    return LAYOUT_TEXT_LIST
        return LAYOUT_PLAIN


# ── bytes ────────────────────────────────────────────────────────────────────────────────────────────

def _put32(mut b: List[UInt8], v: Int):
    for k in range(4):
        b.append(UInt8((v >> (8 * k)) & 0xFF))


def _put64(mut b: List[UInt8], v: Int64):
    for k in range(8):
        b.append(UInt8((v >> Int64(8 * k)) & 0xFF))


def _put_varint(mut b: List[UInt8], v: Int):
    var x = UInt64(v)
    while x >= 0x80:
        b.append(UInt8(x & 0x7F) | 0x80)
        x >>= 7
    b.append(UInt8(x))


def _bit_width(max_value: Int) -> Int:
    var w = 0
    while (1 << w) <= max_value:
        w += 1
    return w


def _compress(codec: Int, src: List[UInt8]) raises -> List[UInt8]:
    if codec == UNCOMPRESSED:
        return src.copy()
    comptime if NO_CODECS:
        if codec == ZSTD:
            return zstd_compress(src)
        if codec == SNAPPY:
            return snappy_compress(src)
        raise Error("compression codec " + String(codec) + " is not supported (UNCOMPRESSED, SNAPPY, ZSTD)")
    else:
        if codec == ZSTD:
            var cap = external_call["ZSTD_compressBound", Int](len(src))
            var out = List[UInt8](length=max(cap, 1), fill=0)
            var n = external_call["ZSTD_compress", Int](out.unsafe_ptr(), cap, src.unsafe_ptr(), len(src), Int32(3))
            if external_call["ZSTD_isError", UInt32](n) != 0:
                raise Error("zstd compression failed")
            out.resize(n, 0)
            return out^
        if codec == SNAPPY:
            var cap = external_call["snappy_max_compressed_length", Int](len(src))
            var out = List[UInt8](length=max(cap, 1), fill=0)
            var n = cap
            if external_call["snappy_compress", Int32](src.unsafe_ptr(), len(src), out.unsafe_ptr(), Pointer(to=n)) != 0:
                raise Error("snappy compression failed")
            out.resize(n, 0)
            return out^
        raise Error("compression codec " + String(codec) + " is not supported (UNCOMPRESSED, SNAPPY, ZSTD)")


def _decompress(codec: Int, src: Int, n: Int, size: Int) raises -> List[UInt8]:
    """`n` compressed bytes at address `src` into `size` bytes. Both sizes come from the file: they are checked
    (and the codec's own stated size compared) before the output is allocated."""
    if n < 0 or size < 0 or size > INT32_MAX:
        raise Error("a Parquet page has an impossible size (corrupt file)")
    if codec == UNCOMPRESSED:
        if n != size:
            raise Error("an uncompressed Parquet page has two different sizes (corrupt file)")
        var out = List[UInt8](unsafe_uninit_length=max(size, 1))
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](src)
        for i in range(size):
            out[i] = p[i]
        out.resize(size, 0)
        return out^
    comptime if NO_CODECS:
        if codec == ZSTD:
            try:
                return zstd_decompress(src, n, size)
            except:
                raise Error("a zstd page did not decompress to its stated size (corrupt file)")
        if codec == SNAPPY:
            try:
                return snappy_decompress(src, n, size)
            except:
                raise Error("a snappy page did not decompress to its stated size (corrupt file)")
        raise Error("compression codec " + String(codec) + " is not supported yet (UNCOMPRESSED, SNAPPY, ZSTD)")
    else:
        if codec == ZSTD:
            var stated = external_call["ZSTD_getFrameContentSize", UInt64](src, n)
            if stated < (UInt64(1) << 62) and stated != UInt64(size):
                raise Error("a zstd page did not decompress to its stated size (corrupt file)")
            var out = List[UInt8](unsafe_uninit_length=max(size, 1))
            var got = external_call["ZSTD_decompress", Int](out.unsafe_ptr(), size, src, n)
            if external_call["ZSTD_isError", UInt32](got) != 0 or got != size:
                raise Error("a zstd page did not decompress to its stated size (corrupt file)")
            out.resize(size, 0)
            return out^
        if codec == SNAPPY:
            var stated = 0
            if external_call["snappy_uncompressed_length", Int32](src, n, Pointer(to=stated)) != 0 or stated != size:
                raise Error("a snappy page did not decompress to its stated size (corrupt file)")
            var out = List[UInt8](unsafe_uninit_length=max(size, 1))
            var got = size
            if external_call["snappy_uncompress", Int32](src, n, out.unsafe_ptr(), Pointer(to=got)) != 0 or got != size:
                raise Error("a snappy page did not decompress to its stated size (corrupt file)")
            out.resize(size, 0)
            return out^
        raise Error("compression codec " + String(codec) + " is not supported yet (UNCOMPRESSED, SNAPPY, ZSTD)")


# ── writing ──────────────────────────────────────────────────────────────────────────────────────────

@fieldwise_init
struct _Chunk(Copyable, Movable):
    var offset: Int              # where the column chunk starts (its dictionary page, else its data page)
    var data_offset: Int
    var dict_offset: Int         # -1 without a dictionary
    var compressed: Int
    var uncompressed: Int
    var values: Int
    var has_stats: Bool
    var nulls: Int
    var min_val: Int64
    var max_val: Int64


def write_parquet(path: String, t: SharedTable, metadata: String = "", compression: Int = ZSTD,
                  row_group_rows: Int = DEFAULT_ROW_GROUP, job: JobCtl = JobCtl(), threads: Int = 0, budget: Int = 0,
                  extra: List[String] = List[String]()) raises:
    """Writes the table to `path`; `metadata` (a JSON string) is stored under the key "omx". `job` (F-175): the background job it
    runs for; a cancel is seen between row groups, and a cancelled write leaves `path` as it was. `threads` (F-187): at most
    this many threads compress the columns of a row group (0: every thread the build has; 1: the calling thread); the file is
    the same bytes for any number. `budget` (F-188): at most this many bytes of page bodies and compressed pages are
    in flight at once (0: WRITE_BUDGET; a page is never split, so one page is the least); the file is the same bytes for any budget.
    `extra` (F-237): other key-value metadata to store, key then value, key then value... (e.g. "omxcore.embedder" and its JSON);
    the keys "omx" and "ARROW:schema" are the writer's own and refused here."""
    _write(path, t._table[], metadata, compression, row_group_rows, job, threads, budget, extra=extra)


def write_parquet(path: String, t: Table, metadata: String = "", compression: Int = ZSTD,
                  row_group_rows: Int = DEFAULT_ROW_GROUP, job: JobCtl = JobCtl(), threads: Int = 0, budget: Int = 0,
                  style: ParquetStyle = ParquetStyle(), extra: List[String] = List[String]()) raises:
    """`style` (F-229): the engine's layout (the default) or pyarrow's (`ParquetStyle.like_pyarrow(...)`). `extra` (F-237): as above."""
    _write(path, t, metadata, compression, row_group_rows, job, threads, budget, style, extra)


def _page_header(mut b: List[UInt8], kind: Int, uncompressed: Int, compressed: Int, values: Int, encoding: Int):
    var w = ThriftWriter()
    w.i32(1, kind)
    w.i32(2, uncompressed)
    w.i32(3, compressed)
    if kind == PAGE_DICTIONARY:
        w.begin_struct(7)
        w.i32(1, values)
        w.i32(2, encoding)
        w.end_struct()
    else:
        w.begin_struct(5)
        w.i32(1, values)
        w.i32(2, encoding)
        w.i32(3, ENC_RLE)          # definition levels
        w.i32(4, ENC_RLE)          # repetition levels (none)
        w.end_struct()
    w.end()
    b.extend(w^.take())


def _check_page(col: Column, uncompressed: Int, compressed: Int) raises:
    """A page header stores both sizes as int32."""
    if uncompressed > INT32_MAX - 4096 or compressed > INT32_MAX - 4096:
        raise Error("column `" + col.name + "`: a page of " + String(uncompressed) + " bytes does not fit a Parquet page" +
                    " (use a smaller row_group_rows)")


comptime PAGE_RAW_BYTES = 1 << 20        # a data page holds about this much before compression (F-187): a big column is cut into pages,
                                          # which threads compress side by side. Readers take any number of pages (every other writer makes them).


def _page_rows(col: Column) -> Int:
    """Rows in a full data page of `col`: PAGE_RAW_BYTES of its values, a multiple of 8 (the bit-packed runs count groups of 8)."""
    var bits = 64
    if col.kind == TEXT:
        bits = max(_bit_width(len(col.dict[].words) - 1), 1)
    elif col.kind == BOOL:
        bits = 1
    elif col.kind == DATE:
        bits = 32
    elif col.kind == VECTOR:
        bits = (64 if col.scale != 0 else 32) * col.dim
    return max(8, ((PAGE_RAW_BYTES * 8) // bits) & ~7)


def _scratch(codec: Int, raw: Int) -> Int:
    """What compressing a page of `raw` bytes holds besides its body and its output (F-188): zstd's match table (the Mojo coder's is 2 MB, libzstd's context
    about 1.5 MB), the Mojo coder's growing output (up to twice its size), block lists, and what the allocator keeps after a free. Calibrated on a 125 MB
    table, 24 threads, random and compressible values, both builds (tests/test_mojo_parquet.py): the memory a save adds stays under its budget with
    12 MB a 1 MB page (6-47 MB added at a 64 MB budget); 4 MB and 8 MB did not (+95 MB). With Linux's transparent huge pages on `always` the kernel
    may round this up (85 MB seen at a 64 MB budget, F-268). Snappy's table is 64 KB."""
    if codec == ZSTD:
        return ZSTD_SCRATCH if raw >= (64 << 10) else ZSTD_SCRATCH // 4
    if codec == SNAPPY:
        return 256 << 10
    return 0


def _page_bytes(col: Column, job: _PageJob, optional: Bool, codec: Int) -> Int:
    """What making a page holds at once (F-188): its body and its compressed bytes, each about the page's size before compression, and the coder's scratch."""
    if job.dict:
        var n = 0
        for w in col.dict[].words:
            n += w.byte_length() + 4
        return 2 * n + _scratch(codec, n) + 64
    var rows = job.hi - job.lo
    var bits = 64
    if col.kind == TEXT:
        bits = max(_bit_width(len(col.dict[].words) - 1), 1)
    elif col.kind == BOOL:
        bits = 1
    elif col.kind == DATE:
        bits = 32
    elif col.kind == VECTOR:
        bits = (66 if col.scale != 0 else 34) * col.dim     # the values and two levels a value

    var raw = (rows * bits + 7) // 8 + (rows // 8 if optional else 0)
    return 2 * raw + _scratch(codec, raw) + 64


def _dict_page(mut file: List[UInt8], col: Column, codec: Int) raises -> Int:
    """Appends the dictionary page of a TEXT column (every word, PLAIN); returns its header plus uncompressed bytes."""
    var d = List[UInt8]()
    for word in col.dict[].words:
        var bytes = word.as_bytes()
        _put32(d, len(bytes))
        for c in bytes:
            d.append(c)
    var cd = _compress(codec, d)
    _check_page(col, len(d), len(cd))
    var at = len(file)
    _page_header(file, PAGE_DICTIONARY, len(d), len(cd), len(col.dict[].words), ENC_PLAIN)
    var uncompressed = len(file) - at + len(d)
    file.extend(cd^)
    return uncompressed


comptime _BytePtr = Pointer[UInt8, MutAnyOrigin]
comptime _WordPtr = Pointer[Int64, MutAnyOrigin]


def _page_body(col: Column, lo: Int, hi: Int, optional: Bool, real32: Bool = False) raises -> List[UInt8]:
    """The bytes of a data page before compression: definition levels (an OPTIONAL column), then the values of the rows that are not null."""
    var n = hi - lo
    var has = len(col.validity) > 0
    var vp = ptr_at[_BytePtr](Int(col.validity.unsafe_ptr()))
    var cv = col.view()
    var present = n
    if has:
        present = 0
        for row in range(lo, hi):
            present += Int((vp[row >> 3] >> UInt8(row & 7)) & 1)
    var body = List[UInt8]()
    if optional:                                        # definition levels: the validity bits, bit-packed runs
        var levels = List[UInt8]()
        var groups = (n + 7) // 8
        _put_varint(levels, (groups << 1) | 1)
        var at = len(levels)
        levels.resize(at + groups, 0)
        var lp = ptr_at[_BytePtr](Int(levels.unsafe_ptr())) + at
        for g in range(groups):
            var byte = UInt8(0)
            if lo % 8 == 0 and has:                     # the validity bitmap is the levels' layout: copy the byte, mask what is past `hi`
                byte = vp[(lo >> 3) + g]
                if g == groups - 1 and n % 8 != 0:
                    byte &= UInt8((1 << (n % 8)) - 1)
            else:
                for k in range(8):
                    var row = lo + 8 * g + k
                    if row < hi and ((not has) or ((vp[row >> 3] >> UInt8(row & 7)) & 1) != 0):
                        byte |= UInt8(1) << UInt8(k)
            lp[g] = byte
        _put32(body, len(levels))
        body.extend(levels^)
    if col.kind == TEXT:                                # dictionary indices: bit width, then bit-packed runs
        var w = max(_bit_width(len(col.dict[].words) - 1), 1)
        body.append(UInt8(w))
        var groups = (present + 7) // 8
        _put_varint(body, (groups << 1) | 1)
        var at = len(body)
        body.resize(at + groups * w, 0)                 # 8 values of w bits are w bytes
        var bp = ptr_at[_BytePtr](Int(body.unsafe_ptr())) + at
        var acc: UInt64 = 0
        var nbits = 0
        var o = 0
        var left = groups * 8 - present                 # the last group is padded with zeros
        for row in range(lo, hi):
            if has and ((vp[row >> 3] >> UInt8(row & 7)) & 1) == 0:
                continue
            acc |= UInt64(cv.get(row)) << UInt64(nbits)
            nbits += w
            while nbits >= 8:
                bp[o] = UInt8(acc & 0xFF)
                o += 1
                acc >>= 8
                nbits -= 8
        for _ in range(left):
            nbits += w
            while nbits >= 8:
                bp[o] = UInt8(acc & 0xFF)
                o += 1
                acc >>= 8
                nbits -= 8
        if nbits > 0:
            bp[o] = UInt8(acc & 0xFF)
    elif col.kind == BOOL:                              # PLAIN booleans: one bit each, least significant first
        var at = len(body)
        body.resize(at + (present + 7) // 8, 0)
        var bp = ptr_at[_BytePtr](Int(body.unsafe_ptr())) + at
        var k = 0
        for row in range(lo, hi):
            if has and ((vp[row >> 3] >> UInt8(row & 7)) & 1) == 0:
                continue
            if cv.get(row) != 0:
                bp[k >> 3] |= UInt8(1) << UInt8(k & 7)
            k += 1
    elif col.kind == DATE:
        var at = len(body)
        body.resize(at + present * 4, 0)
        var bp = ptr_at[_BytePtr](Int(body.unsafe_ptr())) + at
        var o = 0
        for row in range(lo, hi):
            if has and ((vp[row >> 3] >> UInt8(row & 7)) & 1) == 0:
                continue
            var v = cv.get(row)
            if v < Int64(Int32.MIN) or v > Int64(Int32.MAX):
                raise Error("column `" + col.name + "`: day " + String(v) + " does not fit a Parquet DATE")
            (bp + o).unsafe_bitcast[Int32]().unsafe_store[alignment=1](Int32(v))
            o += 4
    elif real32:                                        # F-229: a FLOAT of 32-bit floats as PLAIN float32 (exact: each value is a float32 widened)
        var at = len(body)
        body.resize(at + present * 4, 0)
        var bp = ptr_at[_BytePtr](Int(body.unsafe_ptr())) + at
        var o = 0
        for row in range(lo, hi):
            if has and ((vp[row >> 3] >> UInt8(row & 7)) & 1) == 0:
                continue
            (bp + o).unsafe_bitcast[Float32]().unsafe_store[alignment=1](Float32(Float64(from_bits=UInt64(cv.get(row)))))
            o += 4
    else:                                               # INT, DECIMAL, FLOAT: PLAIN int64 (a FLOAT's bits are the DOUBLE's)
        var at = len(body)
        body.resize(at + present * 8, 0)
        var bp = ptr_at[_BytePtr](Int(body.unsafe_ptr())) + at
        var o = 0
        var decimal = col.kind == DECIMAL
        for row in range(lo, hi):
            if has and ((vp[row >> 3] >> UInt8(row & 7)) & 1) == 0:
                continue
            var v = cv.get(row)
            if decimal and (v >= Int64(MAX_DECIMAL) or v <= -Int64(MAX_DECIMAL)):
                raise Error("column `" + col.name + "`: " + String(v) + " does not fit DECIMAL(18, " +
                            String(col.scale) + ") (more than 18 digits)")
            (bp + o).unsafe_bitcast[Int64]().unsafe_store[alignment=1](v)
            o += 8
    return body^


def _rle_levels(levels: List[UInt8]) -> List[UInt8]:
    """Levels (each below 128) as RLE runs, one byte a value, with the 4-byte length a v1 page puts before them."""
    var runs = List[UInt8]()
    var i = 0
    while i < len(levels):
        var j = i
        while j < len(levels) and levels[j] == levels[i]:
            j += 1
        _put_varint(runs, (j - i) << 1)
        runs.append(levels[i])
        i = j
    var out = List[UInt8]()
    _put32(out, len(runs))
    out.extend(runs^)
    return out^


def vector_entries(col: Column, lo: Int, hi: Int) -> Int:
    """F-224: the level entries rows lo..hi of a VECTOR column take in Parquet: dim a row, one for a NULL row."""
    var e = 0
    for r in range(lo, hi):
        e += 1 if col.is_null(r) else col.dim
    return e


def _vector_page_body(col: Column, lo: Int, hi: Int) raises -> List[UInt8]:
    """F-224: a data page of a VECTOR column as pyarrow writes a fixed_size_list<float32>: repetition levels (0 starts a row, 1 goes on),
    definition levels (3 a value, 0 a NULL row: optional list, repeated `list`, optional `element`), then the values, PLAIN float32."""
    var reps = List[UInt8]()
    var defs = List[UInt8]()
    var present = 0
    var full = UInt8(7) if col.scale == VEC_F64_C11 else UInt8(3)   # (C, 1, 1): three optional lists and their repeated nodes, then the value
    for r in range(lo, hi):
        if col.is_null(r):
            reps.append(0)
            defs.append(0)
            continue
        for d in range(col.dim):
            reps.append(UInt8(0) if d == 0 else UInt8(1))
            defs.append(full)
        present += col.dim
    var body = _rle_levels(reps)
    body.extend(_rle_levels(defs))
    var at = len(body)
    var width = 8 if col.scale != 0 else 4
    if col.scale != 0 and len(col.vecs64) != len(col.vecs):
        raise Error("column `" + col.name + "`: " + String(len(col.vecs64)) + " exact values for " + String(len(col.vecs)) + " (append rows with append_vector64)")
    body.resize(at + present * width, 0)
    var bp = ptr_at[_BytePtr](Int(body.unsafe_ptr())) + at
    var o = 0
    var vp = col.vecs.unsafe_ptr()
    var wp = col.vecs64.unsafe_ptr()
    for r in range(lo, hi):
        if col.is_null(r):
            continue
        for d in range(col.dim):
            if col.scale == VEC_I64:
                (bp + o).unsafe_bitcast[Int64]().unsafe_store[alignment=1](Int64(wp[r * col.dim + d]))
            elif col.scale != 0:
                (bp + o).unsafe_bitcast[Float64]().unsafe_store[alignment=1](wp[r * col.dim + d])
            else:
                (bp + o).unsafe_bitcast[Float32]().unsafe_store[alignment=1](vp[r * col.dim + d])
            o += width
    return body^


def _text_list_page_body(col: Column, lo: Int, hi: Int) raises -> List[UInt8]:
    """F-229: a data page of a TEXT column written as a LIST of one string a row: repetition levels (all 0: each row starts a list), definition
    levels (3 a string, 0 a NULL row), then the dictionary indices of the strings."""
    var reps = List[UInt8](length=hi - lo, fill=0)
    var defs = List[UInt8](capacity=hi - lo)
    for r in range(lo, hi):
        defs.append(UInt8(0) if col.is_null(r) else UInt8(3))
    var body = _rle_levels(reps)
    body.extend(_rle_levels(defs))
    body.extend(_page_body(col, lo, hi, False))
    return body^


def _data_page(mut file: List[UInt8], col: Column, lo: Int, hi: Int, optional: Bool, codec: Int, layout: Int = LAYOUT_PLAIN) raises -> Int:
    """Appends one data page (rows lo..hi of `col`); returns its header plus uncompressed bytes."""
    if layout == LAYOUT_TEXT_LIST:
        var tb = _text_list_page_body(col, lo, hi)
        var tc = _compress(codec, tb)
        _check_page(col, len(tb), len(tc))
        var tat = len(file)
        _page_header(file, PAGE_DATA, len(tb), len(tc), hi - lo, ENC_RLE_DICTIONARY)
        var tun = len(file) - tat + len(tb)
        file.extend(tc^)
        return tun
    if col.kind == VECTOR:
        var vb = _vector_page_body(col, lo, hi)
        var vc = _compress(codec, vb)
        _check_page(col, len(vb), len(vc))
        var vat = len(file)
        _page_header(file, PAGE_DATA, len(vb), len(vc), vector_entries(col, lo, hi), ENC_PLAIN)
        var vun = len(file) - vat + len(vb)
        file.extend(vc^)
        return vun
    var body = _page_body(col, lo, hi, optional, layout == LAYOUT_REAL32)
    var cb = _compress(codec, body)
    _check_page(col, len(body), len(cb))
    var at = len(file)
    _page_header(file, PAGE_DATA, len(body), len(cb), hi - lo, ENC_RLE_DICTIONARY if col.kind == TEXT else ENC_PLAIN)
    var uncompressed = len(file) - at + len(body)
    file.extend(cb^)
    return uncompressed


def _refuse_wide(t: Table) raises:
    """F-192: a total past int64 is two words per value; the Parquet writer writes one."""
    for c in range(t.columns()):
        if t.is_wide(c):
            raise Error("column `" + t.name(c) + "` holds totals past int64 (128 bits), which a Parquet file written here cannot hold yet")


def _write(path: String, t: Table, metadata: String, requested: Int, row_group_rows: Int, job: JobCtl = JobCtl(), threads: Int = 0, budget: Int = 0,
           style: ParquetStyle = ParquetStyle(), extra: List[String] = List[String]()) raises:
    t.check()
    _refuse_wide(t)
    if len(extra) % 2 != 0:
        raise Error("Parquet key-value metadata is key, value pairs: " + String(len(extra)) + " strings given")
    for i in range(0, len(extra), 2):
        if extra[i] == "omx" or extra[i] == "ARROW:schema" or extra[i].byte_length() == 0:
            raise Error("the Parquet key-value key `" + extra[i] + "` is the writer's own (or empty)")
    if t.columns() == 0:
        raise Error("a table with no columns cannot be written as Parquet")
    if row_group_rows < 8 or row_group_rows % 8 != 0:
        raise Error("row_group_rows must be a positive multiple of 8, got " + String(row_group_rows))
    var optional = List[Bool]()
    for c in range(t.columns()):
        optional.append(t.cols[c].nulls > 0 or style.pyarrow)
    var w = ParquetWriter(path, t, optional, requested)
    w.set_style(style)
    w.threads = threads
    w.budget = budget
    try:
        var n = t.rows()
        var lo = 0
        job.stage(STAGE_WRITE)
        job.add_total(n)
        while lo < n or (n == 0 and w.group_count() == 0):
            job.check()                                      # F-175: between row groups
            var hi = min(lo + row_group_rows, n)
            w.write_rows(t, lo, hi)
            job.advance(hi - lo)
            if n == 0:
                break
            lo = hi
        job.commit()                                         # (raises when cancelled: the temporary file goes, the old one stays)
        w.finish(metadata, extra)
    except e:
        w.abort()
        raise e^


@fieldwise_init
struct _PageJob(Copyable, Movable):
    """One page to make: rows lo..hi of column `col`, or the column's dictionary."""
    var col: Int
    var lo: Int
    var hi: Int
    var dict: Bool


struct _PageOut(Movable):
    """A page as a thread made it: header and compressed bytes."""
    var bytes: List[UInt8]
    var uncompressed: Int            # header plus the page before compression
    var error: String                # set when the page cannot be written (checked in page order, so the error never depends on timing)

    def __init__(out self):
        self.bytes = List[UInt8]()
        self.uncompressed = 0
        self.error = String()


comptime _AI = Atomic[Scalar[DType.int64]]
comptime _IP = Pointer[Int64, MutUntrackedOrigin]
comptime _W_WRITTEN = 0                # pages 0 .. written - 1 are in the file
comptime _W_LOCK = 1                   # 1 while a thread is laying finished pages out
comptime _W_STOP = 2                   # 1 once a page failed: nothing more is made or written
comptime _W_USED = 3                   # bytes the pages hold now: a page being made its whole cost, a finished one not yet in the file its compressed bytes
comptime _WORDS = 4


@fieldwise_init
struct _PageTask(ParTask):
    """Page `i` of a row group (F-187, F-188). A page waits until what the pages hold now (the cost of those being made, the compressed bytes of those
    made and not yet in the file) plus its own cost fit the budget (the oldest page always goes), is built and compressed on its own, and then
    whichever thread holds the file lock lays out every finished page from the front, in order, and frees it. So the memory follows the budget
    however many threads there are, and the bytes do not depend on either."""
    var table: Int                   # address of the Table (only read)
    var optional: Int                # address of the Bool per column
    var jobs: Int                    # address of the first _PageJob
    var outs: Int                    # address of the first _PageOut
    var cost: Int                    # address of n + 1 prefix sums of the pages' costs
    var done: Int                    # address of n flags, 1 once the page is made
    var words: Int                   # address of the _W_ words
    var writer: Int                  # address of the ParquetWriter
    var chunks: Int                  # address of the first of the row group's _Chunk
    var layouts: Int                 # address of the LAYOUT_ of each column (F-229)
    var n: Int
    var budget: Int
    var codec: Int

    def run(self, i: Int):
        var w = ptr_at[_IP](self.words)
        var cost = ptr_at[Pointer[Int, MutAnyOrigin]](self.cost)
        var mine = cost[i + 1] - cost[i]
        while True:
            if _AI.load(w + _W_STOP) != 0:
                return
            var held = _AI.load(w + _W_USED)
            if i == Int(_AI.load(w + _W_WRITTEN)):
                _ = _AI.fetch_add(w + _W_USED, Int64(mine))
                break
            if Int(held) + mine <= self.budget and _AI.compare_exchange(w + _W_USED, held, held + Int64(mine)):
                break
            comptime if THREADS:                         # (a serial build never waits: its one thread makes the pages in order)
                _ = external_call["sched_yield", Int32]()
        var t = ptr_at[Pointer[Table, MutAnyOrigin]](self.table)
        var opt = ptr_at[Pointer[Bool, MutAnyOrigin]](self.optional)
        var job = ptr_at[Pointer[_PageJob, MutAnyOrigin]](self.jobs) + i
        var slot = ptr_at[Pointer[_PageOut, MutAnyOrigin]](self.outs) + i
        try:
            var buf = List[UInt8]()
            if job[].dict:
                slot[].uncompressed = _dict_page(buf, t[].cols[job[].col], self.codec)
            else:
                var lay = ptr_at[Pointer[Int, MutAnyOrigin]](self.layouts)
                slot[].uncompressed = _data_page(buf, t[].cols[job[].col], job[].lo, job[].hi, opt[job[].col], self.codec, lay[job[].col])
            slot[].bytes = buf.copy()        # (a copy holds no more than its bytes; a list grown by appends holds up to twice that, and a finished page waits for its turn in the file)
        except e:
            slot[].error = String(e)
        _ = _AI.fetch_add(w + _W_USED, Int64(len(slot[].bytes) - mine))      # (the body and the coder's scratch are gone)
        _ = _AI.fetch_add(ptr_at[_IP](self.done) + i, 1)
        self._lay_out()

    def _lay_out(self):
        var w = ptr_at[_IP](self.words)
        var done = ptr_at[_IP](self.done)
        var outs = ptr_at[Pointer[_PageOut, MutAnyOrigin]](self.outs)
        var jobs = ptr_at[Pointer[_PageJob, MutAnyOrigin]](self.jobs)
        var wr = ptr_at[Pointer[ParquetWriter, MutAnyOrigin]](self.writer)
        var chunks = ptr_at[Pointer[_Chunk, MutAnyOrigin]](self.chunks)
        while True:
            var expect = Int64(0)
            if not _AI.compare_exchange(w + _W_LOCK, expect, 1):
                return                                       # the thread that holds the lock sees this page: it looks again after it lets go
            while _AI.load(w + _W_STOP) == 0:
                var k = Int(_AI.load(w + _W_WRITTEN))
                if k >= self.n or _AI.load(done + k) == 0:
                    break
                if outs[k].error.byte_length() > 0:
                    _AI.store(w + _W_STOP, 1)
                    break
                try:
                    var c = jobs[k].col
                    ref ch = chunks[c]
                    if ch.offset < 0:
                        ch.offset = wr[].offset
                    if jobs[k].dict:
                        ch.dict_offset = wr[].offset
                    elif ch.data_offset == 0:
                        ch.data_offset = wr[].offset
                    ch.uncompressed += outs[k].uncompressed
                    ch.compressed += len(outs[k].bytes)
                    _put_bytes(wr[].fd, outs[k].bytes, wr[].path)
                    wr[].offset += len(outs[k].bytes)
                    _ = _AI.fetch_add(w + _W_USED, Int64(-len(outs[k].bytes)))
                    outs[k].bytes = List[UInt8]()
                except e:
                    outs[k].error = String(e)
                    _AI.store(w + _W_STOP, 1)
                    break
                _AI.store(w + _W_WRITTEN, Int64(k + 1))
            _AI.store(w + _W_LOCK, 0)
            var k = Int(_AI.load(w + _W_WRITTEN))
            if _AI.load(w + _W_STOP) != 0 or k >= self.n or _AI.load(done + k) == 0:
                return


def _put_bytes(fd: Int, data: List[UInt8], path: String) raises:
    """All of `data` to the writer's file, or an error naming `path` (F-231d: FileHandle.write_bytes aborted on a full disk)."""
    var err = write_all(fd, Int(data.unsafe_ptr()), len(data))
    if err != 0:
        raise Error(write_error(path, err))


def descriptor_named(path: String) -> Int:
    """F-231g: N when `path` is `/proc/self/fd/N` or `/dev/fd/N` (digits only), else -1."""
    var rest = String()
    if path.startswith("/proc/self/fd/"):
        rest = String(path[byte=14:])
    elif path.startswith("/dev/fd/"):
        rest = String(path[byte=8:])
    else:
        return -1
    var b = rest.as_bytes()
    if len(b) == 0 or len(b) > 9:
        return -1
    var n = 0
    for i in range(len(b)):
        if b[i] < UInt8(48) or b[i] > UInt8(57):
            return -1
        n = n * 10 + Int(b[i]) - 48
    return n


def _descriptor_ready(fd: Int, path: String) raises -> Bool:
    """F-231h: a descriptor the writer writes through (`/dev/fd/N`, `/proc/self/fd/N`) is an empty file (or a pipe or a device with no
    size), and is written from byte 0. A file with bytes in it is refused, left as it is (its offset too): written from the start it
    would keep its old tail past the footer (`bad varint` on read), and with O_APPEND the rows go after the old bytes and the footer's
    offsets miss them (`no PAR1 magic`). Only lseek, no fcntl / fstat / ftruncate: the Mac app's libSystem stub has lseek (D-W231h-1).
    A descriptor not open for writing fails at the first write (EBADF), before any byte is written. F-231i: True when it is a stream
    (a pipe, a socket, or a device whose offset does not move: /dev/null and /dev/zero answer 0 to every lseek), which `finish` does not
    check; seekable means lseek(fd, 1, SEEK_SET) lands on 1."""
    var at = -1
    try:
        at = file_seek(fd, 0, 1)
    except:
        return True                                      # (a pipe or a socket: no offset, written as a stream)
    var moved = -1
    try:
        moved = file_seek(fd, 1, 0)
    except:
        moved = -1
    if moved != 1:
        try:
            _ = file_seek(fd, at, 0)
        except:
            pass
        return True                                      # (a device that does not seek: written as a stream)
    var size = 0
    try:
        size = file_seek(fd, 0, 2)
    except:
        size = 0
    if size > 0:
        try:
            _ = file_seek(fd, at, 0)                     # (the caller's offset as it was)
        except:
            pass
        raise Error("couldn't write `" + path + "`: descriptor " + String(fd) + " is open on a file that is not empty (" + String(size) +
                    " bytes); the Parquet writer writes a descriptor's file only when it is empty: open it truncated (O_TRUNC, `3>file`), " +
                    "or name the file itself")
    _ = file_seek(fd, 0, 0)
    return False


def _descriptor_changed(fd: Int, end: Int) -> String:
    """F-231i: why a seekable descriptor's file is not the one written (empty when it is): its end must be where the footer says
    (lseek SEEK_END: another writer that extended it; F-231h read the descriptor's own offset, which another writer never moves), and
    its first bytes the magic: read back with pread on Linux when the descriptor is readable; else (write-only, or macOS, whose stub has
    no pread) the first byte must not be in a hole (SEEK_DATA: a truncation followed by this writer's later bytes leaves one, on a file
    system that reports holes). What no check sees: another writer's bytes inside the file that leave its size and its first bytes alone."""
    var size = -1
    try:
        size = file_seek(fd, 0, 2)
    except:
        return String()
    if size != end:
        return "its end is at byte " + String(size) + ", the footer's at " + String(end)
    comptime if CompilationTarget.is_linux():
        var head = List[UInt8](length=4, fill=0)
        var n = external_call["pread", Int](fd, head.unsafe_ptr(), 4, 0)
        if n >= 0:
            if n != 4 or head[0] != 0x50 or head[1] != 0x41 or head[2] != 0x52 or head[3] != 0x31:
                return "its first bytes are not the PAR1 magic this writer wrote (it was cut and written again past the cut)"
            return String()
    var data = 0
    try:
        data = file_seek(fd, 0, 3 if CompilationTarget.is_linux() else 4)      # SEEK_DATA
    except:
        data = 0                                         # (no hole support: nothing to say)
    if data > 0:
        return "its first " + String(data) + " bytes are a hole (it was cut and written again past the cut)"
    return String()


struct ParquetWriter(Movable):
    """A Parquet file written one row group at a time (F-147): the row groups go to a temporary file as they are
    given, so the memory is one group, whatever the file's size; `finish` writes the footer and renames the file into
    place (atomic: a crash or an error never loses an existing file; `abort` removes the temporary file).

        var w = ParquetWriter(path, schema_table, optional, compression)
        w.write_group(group_table)      # once per row group: the same columns, TEXT words and all
        w.finish(metadata)

    `optional[c]`: the column is written with definition levels (it may hold a null); a column not marked must hold
    none. The TEXT dictionary of every group is the group table's words (each group page holds all of them)."""
    var path: String
    var tmp: String
    var file: Optional[FileHandle]       # None: written through the caller's descriptor (`dup`), or closed
    var fd: Int                          # what is written: the file's descriptor, or the descriptor `path` names (F-231g)
    var dup: Bool
    var stream: Bool                     # F-231i: the descriptor is a pipe, a socket or a device that does not seek: finish checks no end
    var offset: Int
    var codec: Int
    var schema: Table                    # the columns (name, kind, scale), no rows
    var optional: List[Bool]
    var groups: List[List[_Chunk]]
    var rows: List[Int]
    var total: Int
    var threads: Int                     # F-187: most threads that compress the columns of a group (0: all the build has)
    var budget: Int                      # F-188: bytes of pages (bodies and compressed bytes) made at once (0: WRITE_BUDGET)
    var layouts: List[Int]               # F-229: each column's LAYOUT_ (set_style)
    var arrow_schema: Bool               # F-229: write ARROW:schema for VECTOR columns (the engine's layout; pyarrow's has none)
    var sorting_cols: List[Int]          # F-249: explicit sorting_columns indices (empty: auto-detect ordered TIMESTAMP column)
    var group_sorting: List[List[Int]]   # F-249: sorting_columns recorded per row group

    def __init__(out self, path: String, shape: Table, optional: List[Bool], compression: Int) raises:
        self.codec = compression
        self.layouts = List[Int](length=shape.columns(), fill=LAYOUT_PLAIN)
        self.arrow_schema = True
        self.sorting_cols = List[Int]()
        self.group_sorting = List[List[Int]]()
        self.threads = 0
        self.budget = 0
        self.path = path
        # The temp name carries the process id, so two processes saving the same path never share a temp file.
        # (F-175) and the address of a fresh allocation and the clock: two saves to one path in one process (a cancelled save that is
        # still unwinding beside the one that replaced it, two jobs at once) must never share a temporary file.
        # F-231c: a path under /proc/self/fd/ is a file the caller already holds open with no name (mx's O_TMPFILE --out) and links into
        # place itself: written in place, never renamed. F-231g: it, and /dev/fd/N, is written through fd N itself (the caller's) from the file's start
        # (it was reopened by name, a fresh handle with O_TRUNC: a descriptor open on another file cut that file), never opened by name.
        var named_fd = descriptor_named(path)
        self.dup = named_fd >= 0
        self.stream = False
        self.fd = -1
        if self.dup:
            self.tmp = path
        else:
            var uniq = unsafe_alloc[Int64](1)
            self.tmp = path + "." + String(external_call["getpid", Int32]()) + "." + String(Int(uniq)) + "." + String(perf_counter_ns()) + ".tmp"
            uniq.unsafe_free()
        self.offset = 0
        self.schema = Table()
        for c in range(shape.columns()):
            if shape.cols[c].kind == VECTOR:
                _ = self.schema.add_vector_column(shape.cols[c].name, shape.cols[c].dim, shape.cols[c].scale)
            else:
                _ = self.schema.add_column(shape.cols[c].name, shape.cols[c].kind, scale=shape.cols[c].scale)
        self.optional = optional.copy()
        self.groups = List[List[_Chunk]]()
        self.rows = List[Int]()
        self.total = 0
        if self.dup:
            self.file = None
            self.fd = named_fd                           # (the caller's: written through, never closed here; a closed one fails the first write)
            self.stream = _descriptor_ready(self.fd, path)
        else:
            try:
                self.file = open(self.tmp, "w")
            except:
                raise Error("couldn't write `" + path + "`: no such folder, or no permission to write there")
            self.fd = fd_of(self.file.value())
        var magic: List[UInt8] = [0x50, 0x41, 0x52, 0x31]                 # "PAR1"
        _put_bytes(self.fd, magic, path)
        self.offset = 4

    def group_count(self) -> Int:
        return len(self.groups)

    def set_style(mut self, style: ParquetStyle):
        """F-229: lay the columns out the way `style` says (before the first row group). A pyarrow style writes no ARROW:schema."""
        for c in range(self.schema.columns()):
            self.layouts[c] = style.layout(self.schema.cols[c])
        self.arrow_schema = not style.pyarrow

    def set_sorting_columns(mut self, cols: List[Int]):
        """F-249: declare lexicographical ascending `sorting_columns` for row groups whose rows satisfy that order."""
        self.sorting_cols = cols.copy()

    def write_group(mut self, t: Table) raises:
        """Appends all of `t`'s rows as one row group (its columns are the writer's, in order)."""
        self.write_rows(t, 0, t.rows())

    def write_rows(mut self, t: Table, lo: Int, hi: Int) raises:
        """Appends rows lo..hi of `t` as one row group."""
        _refuse_wide(t)
        if self.arrow_schema:
            for c in range(t.columns()):
                if t.cols[c].kind == VECTOR and t.cols[c].scale != 0:
                    raise Error("column `" + t.cols[c].name + "`: a VECTOR of exact (float64 / int64) values is written in the pyarrow style " +
                                "only (ParquetStyle.like_pyarrow)")
        if t.columns() != self.schema.columns():
            raise Error("a row group has " + String(t.columns()) + " columns, the file " + String(self.schema.columns()))
        var cols = t.columns()
        var jobs = List[_PageJob]()                          # per column: its dictionary page, then its data pages, in file order
        for c in range(cols):
            if t.cols[c].kind == TEXT:
                jobs.append(_PageJob(c, 0, 0, True))
            var step = _page_rows(t.cols[c])
            var r = lo
            while True:                                      # (a group with no rows still has one page)
                var e = min(r + step, hi)
                jobs.append(_PageJob(c, r, e, False))
                r = e
                if r >= hi:
                    break
        var chunks = List[_Chunk]()
        for c in range(cols):                                # (a VECTOR's chunk counts its level entries, not its rows)
            ref col = t.cols[c]
            var want_stats = col.kind == INT or col.kind == DECIMAL or col.kind == DATE or col.kind == TIMESTAMP
            if want_stats:
                var c_nulls = 0
                var lo_v = Int64.MAX
                var hi_v = Int64.MIN
                var has_bm = len(col.validity) > 0
                for r in range(lo, hi):
                    if has_bm and col.is_null(r):
                        c_nulls += 1
                    else:
                        var v = col.get(r)
                        if v < lo_v:
                            lo_v = v
                        if v > hi_v:
                            hi_v = v
                chunks.append(_Chunk(-1, 0, -1, 0, 0, hi - lo, True, c_nulls, lo_v, hi_v))
            else:
                chunks.append(_Chunk(-1, 0, -1, 0, 0, vector_entries(col, lo, hi) if col.kind == VECTOR else hi - lo, False, 0, 0, 0))
        var scols = List[Int]()
        if len(self.sorting_cols) > 0:
            var ok = True
            for sc in self.sorting_cols:
                if sc < 0 or sc >= cols or (t.cols[sc].kind != INT and t.cols[sc].kind != DECIMAL and t.cols[sc].kind != DATE and t.cols[sc].kind != TIMESTAMP):
                    ok = False
                elif len(t.cols[sc].validity) > 0:
                    for r in range(lo, hi):
                        if t.cols[sc].is_null(r):
                            ok = False
                            break
            if ok and hi - lo > 1:
                for r in range(lo + 1, hi):
                    for sc in self.sorting_cols:
                        var a = t.cols[sc].get(r - 1)
                        var b = t.cols[sc].get(r)
                        if a < b:
                            break
                        if a > b:
                            ok = False
                            break
                    if not ok:
                        break
            if ok:
                scols = self.sorting_cols.copy()
        else:
            for c in range(cols):
                if t.cols[c].kind == TIMESTAMP and chunks[c].nulls == 0:
                    var ord = t.cols[c].ordered_rows >= hi
                    if not ord and hi - lo <= 1:
                        ord = True
                    elif not ord:
                        ord = True
                        for r in range(lo + 1, hi):
                            if t.cols[c].get(r) < t.cols[c].get(r - 1):
                                ord = False
                                break
                    if ord:
                        scols.append(c)
                        break
        var budget = self.budget if self.budget > 0 else WRITE_BUDGET
        var n = len(jobs)
        var cost = List[Int]()                               # F-188: what the pages before page i hold, summed
        cost.append(0)
        for j in range(n):
            cost.append(cost[j] + _page_bytes(t.cols[jobs[j].col], jobs[j], self.optional[jobs[j].col], self.codec))
        var inflight = 1                                     # the most pages the budget lets run together: no use in more threads than that (waiting ones cost stacks)
        var lo_page = 0
        for hi_page in range(1, n + 1):
            while lo_page < hi_page - 1 and cost[hi_page] - cost[lo_page] > budget:
                lo_page += 1
            inflight = max(inflight, hi_page - lo_page)
        var workers = self.threads
        if inflight < 16 and inflight < n and (workers <= 0 or inflight < workers):
            workers = inflight
        var outs = List[_PageOut]()
        for _ in range(n):
            outs.append(_PageOut())
        var done = unsafe_alloc[Int64](n + _WORDS)           # the page flags, then the words of the task
        for j in range(n + _WORDS):
            done[j] = 0
        # every page is built and compressed on its own (F-187) and laid out in order as the window of pages in flight advances: the same bytes
        # for any thread count and any budget
        run_tasks(_PageTask(Int(Pointer(to=t)), Int(self.optional.unsafe_ptr()), Int(jobs.unsafe_ptr()), Int(outs.unsafe_ptr()),
                            Int(cost.unsafe_ptr()), Int(done), Int(done + n), Int(Pointer(to=self)), Int(chunks.unsafe_ptr()),
                            Int(self.layouts.unsafe_ptr()), n, budget, self.codec),
                  n, workers)
        done.unsafe_free()
        for k in range(n):                                   # (the first bad page in file order raises, whatever the threads or the budget)
            if outs[k].error.byte_length() > 0:
                raise Error(outs[k].error)
        _ = len(cost) + len(jobs) + len(chunks)              # (the lists the task read by address live to here; an empty one is fine)
        self.groups.append(chunks^)
        self.group_sorting.append(scols^)
        self.rows.append(hi - lo)
        self.total += hi - lo

    def _close(mut self) raises:
        if self.dup:                                     # (the caller's descriptor: it syncs and closes it)
            self.fd = -1
            return
        if self.file:                                    # (closed once: finish, then abort after a failure, may both come here)
            var file = self.file.take()
            file^.close()

    def abort(mut self):
        try:
            self._close()
        except:
            pass
        if self.tmp != self.path:
            _ = _libc_unlink(self.tmp)

    def finish(mut self, metadata: String, extra: List[String] = List[String]()) raises:
        """Writes the footer and moves the file into place. `extra`: other key-value metadata to keep, key then value,
        key then value... (a scan's `extra_metadata()`)."""
        var meta = _footer(self.schema, self.optional, self.total, self.groups, self.rows, metadata, self.codec, extra, self.layouts, self.arrow_schema, self.group_sorting)
        var tail = List[UInt8]()
        var footer = len(meta)
        tail.extend(meta^)
        _put32(tail, footer)
        tail.extend([UInt8(0x50), UInt8(0x41), UInt8(0x52), UInt8(0x31)])
        _put_bytes(self.fd, tail, self.path)
        if self.dup and not self.stream:                 # F-231h: every byte went where the footer says (another writer on the file, or
            var why = _descriptor_changed(self.fd, self.offset + len(tail))     # an O_APPEND set after the check, moves the end)
            if why.byte_length() > 0:
                raise Error("couldn't write `" + self.path + "`: descriptor " + String(self.fd) + "'s file changed while it was written (" +
                            why + ")")
        self._close()
        var dest = self.path
        if self.tmp != self.path and external_call["rename", Int32](self.tmp.as_c_string_span().ptr(), dest.as_c_string_span().ptr()) != 0:
            _ = _libc_unlink(self.tmp)
            raise Error("could not move `" + self.tmp + "` to `" + self.path + "`")


def _vector_leaf(col: Column) -> Int:
    """A VECTOR's Parquet leaf type: FLOAT (float32), DOUBLE (VEC_F64, VEC_F64_C11) or INT64 (VEC_I64)."""
    if col.scale == VEC_I64:
        return PT_INT64
    if col.scale == VEC_F64 or col.scale == VEC_F64_C11:
        return PT_DOUBLE
    return PT_FLOAT


def _footer(t: Table, optional: List[Bool], n: Int, groups: List[List[_Chunk]], rows_of: List[Int], metadata: String,
            codec: Int, extra: List[String], layouts: List[Int], arrow_schema: Bool,
            group_sorting: List[List[Int]] = List[List[Int]]()) raises -> List[UInt8]:
    """The file metadata (Thrift) for the row groups written: `t` supplies the columns' names, kinds and scales."""
    var ncols = t.columns()
    var nvec = 0
    var nlist = 0                                       # F-229: TEXT columns written as list<string> (three schema elements each too)
    var nc11 = 0                                        # F-229 review: (C, 1, 1) lists: seven schema elements each
    for c in range(ncols):
        if t.cols[c].kind == VECTOR:
            nvec += 1
            if t.cols[c].scale == VEC_F64_C11:
                nc11 += 1
        elif layouts[c] == LAYOUT_TEXT_LIST:
            nlist += 1
    var w = ThriftWriter()
    w.i32(1, 1)                                         # version
    w.list_header(2, T_STRUCT, ncols + 1 + 2 * (nvec + nlist) + 4 * nc11)    # schema: the root, then one element per column (three for a list)
    w.begin_list_element_struct()
    w.binary(4, "schema")
    w.i32(5, ncols)
    w.end_struct()
    for c in range(ncols):
        ref col = t.cols[c]
        if col.kind == VECTOR:                          # F-224: optional group v (LIST) { repeated group list { optional float element } }
            w.begin_list_element_struct()
            w.i32(3, OPTIONAL)
            w.binary(4, col.name)
            w.i32(5, 1)
            w.i32(6, 3)                                 # ConvertedType LIST
            w.begin_struct(10)
            w.begin_struct(3)                           # LogicalType.LIST
            w.end_struct()
            w.end_struct()
            w.end_struct()
            w.begin_list_element_struct()
            w.i32(3, REPEATED)
            w.binary(4, "list")
            w.i32(5, 1)
            w.end_struct()
            if col.scale == VEC_F64_C11:                # two more levels: element (LIST) { repeated list { ... } }, twice
                for _ in range(2):
                    w.begin_list_element_struct()
                    w.i32(3, OPTIONAL)
                    w.binary(4, "element")
                    w.i32(5, 1)
                    w.i32(6, 3)                         # ConvertedType LIST
                    w.begin_struct(10)
                    w.begin_struct(3)                   # LogicalType.LIST
                    w.end_struct()
                    w.end_struct()
                    w.end_struct()
                    w.begin_list_element_struct()
                    w.i32(3, REPEATED)
                    w.binary(4, "list")
                    w.i32(5, 1)
                    w.end_struct()
            w.begin_list_element_struct()
            w.i32(1, _vector_leaf(col))
            w.i32(3, OPTIONAL)
            w.binary(4, "element")
            w.end_struct()
            continue
        if layouts[c] == LAYOUT_TEXT_LIST:              # F-229: optional group t (LIST) { repeated group list { optional binary element (STRING) } }
            w.begin_list_element_struct()
            w.i32(3, OPTIONAL)
            w.binary(4, col.name)
            w.i32(5, 1)
            w.i32(6, 3)                                 # ConvertedType LIST
            w.begin_struct(10)
            w.begin_struct(3)                           # LogicalType.LIST
            w.end_struct()
            w.end_struct()
            w.end_struct()
            w.begin_list_element_struct()
            w.i32(3, REPEATED)
            w.binary(4, "list")
            w.i32(5, 1)
            w.end_struct()
            w.begin_list_element_struct()
            w.i32(1, PT_BYTE_ARRAY)
            w.i32(3, OPTIONAL)
            w.binary(4, "element")
            w.i32(6, CT_UTF8)
            w.begin_struct(10)
            w.begin_struct(1)                           # LogicalType.STRING
            w.end_struct()
            w.end_struct()
            w.end_struct()
            continue
        w.begin_list_element_struct()
        var pt = PT_BYTE_ARRAY if col.kind == TEXT else PT_BOOLEAN if col.kind == BOOL else PT_INT32 if col.kind == DATE else PT_DOUBLE if col.kind == FLOAT else PT_INT64
        if layouts[c] == LAYOUT_REAL32:
            pt = PT_FLOAT
        w.i32(1, pt)
        w.i32(3, OPTIONAL if optional[c] else REQUIRED)
        w.binary(4, col.name)
        if col.kind == TEXT:
            w.i32(6, CT_UTF8)
            w.begin_struct(10)
            w.begin_struct(1)                           # LogicalType.STRING
            w.end_struct()
            w.end_struct()
        elif col.kind == DATE:
            w.i32(6, CT_DATE)
            w.begin_struct(10)
            w.begin_struct(6)                           # LogicalType.DATE
            w.end_struct()
            w.end_struct()
        elif col.kind == TIMESTAMP:
            w.begin_struct(10)
            w.begin_struct(8)                           # LogicalType.TIMESTAMP
            w.boolean(1, col.scale == TS_UTC)
            w.begin_struct(2)                           # TimeUnit
            w.begin_struct(3)                           # NANOS
            w.end_struct()
            w.end_struct()
            w.end_struct()
            w.end_struct()
        elif col.kind == DECIMAL:
            w.i32(6, CT_DECIMAL)
            w.i32(7, col.scale)
            w.i32(8, 18)
            w.begin_struct(10)
            w.begin_struct(5)                           # LogicalType.DECIMAL
            w.i32(1, col.scale)
            w.i32(2, 18)
            w.end_struct()
            w.end_struct()
        w.end_struct()
    w.i64(3, Int64(n))
    w.list_header(4, T_STRUCT, len(groups))             # row groups
    for g in range(len(groups)):
        var rows = rows_of[g]
        var total = 0
        w.begin_list_element_struct()
        w.list_header(1, T_STRUCT, ncols)
        for c in range(ncols):
            ref ch = groups[g][c]
            ref col = t.cols[c]
            total += ch.uncompressed
            w.begin_list_element_struct()
            w.i64(2, Int64(ch.offset))
            w.begin_struct(3)                           # ColumnMetaData
            var pt = PT_BYTE_ARRAY if col.kind == TEXT else PT_BOOLEAN if col.kind == BOOL else PT_INT32 if col.kind == DATE else PT_DOUBLE if col.kind == FLOAT else PT_INT64
            if col.kind == VECTOR:
                pt = _vector_leaf(col)
            elif layouts[c] == LAYOUT_REAL32:
                pt = PT_FLOAT
            w.i32(1, pt)
            if col.kind == TEXT:
                w.list_header(2, T_I32, 3)
                w.zigzag(ENC_PLAIN)
                w.zigzag(ENC_RLE)
                w.zigzag(ENC_RLE_DICTIONARY)
            else:
                w.list_header(2, T_I32, 2)
                w.zigzag(ENC_PLAIN)
                w.zigzag(ENC_RLE)
            if col.kind == VECTOR and col.scale == VEC_F64_C11:
                w.list_header(3, T_BINARY, 7)
                w.raw_binary(col.name)
                for _ in range(3):
                    w.raw_binary("list")
                    w.raw_binary("element")
            elif col.kind == VECTOR or layouts[c] == LAYOUT_TEXT_LIST:
                w.list_header(3, T_BINARY, 3)
                w.raw_binary(col.name)
                w.raw_binary("list")
                w.raw_binary("element")
            else:
                w.list_header(3, T_BINARY, 1)
                w.raw_binary(col.name)
            w.i32(4, codec)
            w.i64(5, Int64(ch.values))
            w.i64(6, Int64(ch.uncompressed))
            w.i64(7, Int64(ch.compressed))
            w.i64(9, Int64(ch.data_offset))
            if ch.dict_offset >= 0:
                w.i64(11, Int64(ch.dict_offset))
            if ch.has_stats:
                w.begin_struct(12)                      # Statistics
                w.i64(3, Int64(ch.nulls))
                if rows - ch.nulls > 0:
                    var max_b = List[UInt8]()
                    var min_b = List[UInt8]()
                    if col.kind == DATE:
                        _put32(max_b, Int(ch.max_val))
                        _put32(min_b, Int(ch.min_val))
                    else:
                        _put64(max_b, ch.max_val)
                        _put64(min_b, ch.min_val)
                    w.raw_bytes(5, max_b)               # max_value
                    w.raw_bytes(6, min_b)               # min_value
                w.end_struct()
            w.end_struct()
            w.end_struct()
        w.i64(2, Int64(total))
        w.i64(3, Int64(rows))
        if g < len(group_sorting) and len(group_sorting[g]) > 0:
            w.list_header(4, T_STRUCT, len(group_sorting[g]))
            for sc in group_sorting[g]:
                w.begin_list_element_struct()
                w.i32(1, sc)                            # column_idx
                w.boolean(2, False)                     # descending = false
                w.boolean(3, False)                     # nulls_first = false
                w.end_struct()
        w.end_struct()
    var arrow = String()
    if nvec > 0 and arrow_schema:                       # F-224: Arrow's schema states the fixed size, so pyarrow reads fixed_size_list<float32, d> back
        var nullable = List[Bool]()
        for c in range(ncols):
            nullable.append(optional[c] or t.cols[c].kind == VECTOR)
        arrow = arrow_schema_of(t, nullable, optional, extra)   # F-237: the key-value metadata in the Arrow schema too (pyarrow reads it there)
    var pairs = len(extra) // 2 + (1 if metadata.byte_length() > 0 else 0) + (1 if arrow.byte_length() > 0 else 0)
    if pairs > 0:
        w.list_header(5, T_STRUCT, pairs)
        if metadata.byte_length() > 0:
            w.begin_list_element_struct()
            w.binary(1, "omx")
            w.binary(2, metadata)
            w.end_struct()
        if arrow.byte_length() > 0:
            w.begin_list_element_struct()
            w.binary(1, "ARROW:schema")
            w.binary(2, arrow)
            w.end_struct()
        for i in range(len(extra) // 2):
            w.begin_list_element_struct()
            w.binary(1, extra[2 * i])
            w.binary(2, extra[2 * i + 1])
            w.end_struct()
    w.binary(6, "omxcore version 0.6.0")
    w.list_header(7, T_STRUCT, ncols)                   # column_orders, one a leaf: without it a reader must ignore min_value / max_value (F-266)
    for _ in range(ncols):
        w.begin_list_element_struct()
        w.begin_struct(1)                               # TYPE_ORDER: the order the column's type defines
        w.end_struct()
        w.end_struct()
    w.end()
    return w^.take()


# ── reading ──────────────────────────────────────────────────────────────────────────────────────────

struct ParquetResult(Movable):
    var table: Table
    var metadata: String             # the "omx" key-value metadata, "" when there is none
    var extra: List[String]          # F-237: the file's other key-value metadata (not "omx", not ARROW:schema), key then value, in the file's order

    def __init__(out self, var table: Table, var metadata: String, var extra: List[String] = List[String]()):
        self.table = table^
        self.metadata = metadata^
        self.extra = extra^

    def value(self, key: String) -> Optional[String]:
        """F-237: the key-value metadata stored under `key` (the first, when the file repeats a key), or None."""
        if key == "omx":
            return Optional(self.metadata) if self.metadata.byte_length() > 0 else None
        for i in range(0, len(self.extra) - 1, 2):
            if self.extra[i] == key:
                return Optional(self.extra[i + 1])
        return None

    def take_table(mut self) -> Table:
        """The table, moved out (the result keeps an empty one), so `.share()` works while `metadata` is still read."""
        var t = Table.empty()
        swap(t, self.table)
        return t^


@fieldwise_init
struct _Leaf(Copyable, Movable):
    var name: String
    var ptype: Int
    var type_length: Int
    var repetition: Int
    var converted: Int               # -1 when absent
    var scale: Int
    var precision: Int
    var logical: Int                 # the LogicalType union's field id, -1 when absent
    var ts_unit: Int                 # TIMESTAMP: 1 millis, 2 micros, 3 nanos
    var children: Int
    var unsigned: Bool               # an INTEGER logical type with isSigned false
    var ts_utc: Bool                 # TIMESTAMP: isAdjustedToUTC (or legacy CT_TIMESTAMP_*)


@fieldwise_init
struct _ChunkMeta(Copyable, Movable):
    var ptype: Int
    var codec: Int
    var values: Int
    var data_off: Int
    var dict_off: Int
    var size: Int                    # total_compressed_size: the bytes of the chunk's pages (headers included)
    var group_rows: Int              # its row group's num_rows, -1 when the footer has none
    var nulls: Int                   # its Statistics' null_count, -1 when absent
    var stat_n: Int                  # the byte length of its Statistics' minimum and maximum (0: it states none)
    var min_le: Int64                # the minimum and maximum read little-endian (INT32 / INT64) and big-endian (a short decimal)
    var max_le: Int64
    var min_be: Int64
    var max_be: Int64

    def value_count(self) -> Int:
        return self.values

    def rows_stated(self) -> Int:
        """Its row group's rows as the footer states them; its value count when the footer has none."""
        return self.group_rows if self.group_rows >= 0 else self.value_count()


struct _Bytes(Copyable, Movable):
    """A cursor over `n` bytes at `base`."""
    var base: Int
    var n: Int
    var pos: Int

    def __init__(out self, base: Int, n: Int):
        self.base = base
        self.n = n
        self.pos = 0

    def at(self, i: Int) -> Int:
        return Int(ptr_at[Pointer[UInt8, MutAnyOrigin]](self.base)[i])

    def need(self, k: Int) raises:
        if k < 0 or k > self.n - self.pos:
            raise Error("a Parquet page ends early (corrupt file)")

    def byte(mut self) raises -> Int:
        self.need(1)
        self.pos += 1
        return self.at(self.pos - 1)

    def le(mut self, k: Int) raises -> Int64:
        self.need(k)
        var v: UInt64 = 0
        for i in range(k):
            v |= UInt64(self.at(self.pos + i)) << UInt64(8 * i)
        self.pos += k
        if k < 8 and (v >> UInt64(8 * k - 1)) & 1 == 1:          # sign-extend
            v |= ~UInt64(0) << UInt64(8 * k)
        return Int64(v)

    def varint(mut self) raises -> UInt64:
        var v: UInt64 = 0
        var shift = 0
        while True:
            var b = self.byte()
            v |= UInt64(b & 0x7F) << UInt64(shift)
            if b < 0x80:
                return v
            shift += 7
            if shift > 63:
                raise Error("a Parquet page has a bad varint (corrupt file)")

    def zigzag(mut self) raises -> Int64:
        var u = self.varint()
        return Int64(u >> 1) ^ -Int64(u & 1)

    def small(mut self) raises -> Int:
        """A varint count or header: below 2^62, so doubling or multiplying by 8 cannot overflow."""
        var u = self.varint()
        if u >= (UInt64(1) << 62):
            raise Error("a Parquet page has an impossible count (corrupt file)")
        return Int(u)


def _unpack(mut c: _Bytes, width: Int, count: Int, mut out: List[Int64]) raises:
    """`count` values of `width` bits, least significant first (Parquet's bit packing)."""
    if width < 0 or width > 64:
        raise Error("a Parquet page has a bit width of " + String(width) + " (corrupt file)")
    if count < 0:
        raise Error("a Parquet page has a negative count (corrupt file)")
    if width == 0:                                      # the callers cap `count` at the values still needed
        for _ in range(count):
            out.append(0)
        return
    if count > ((c.n - c.pos) * 8) // width:            # checked before count * width, which could overflow
        raise Error("a Parquet page ends early (corrupt file)")
    var nbytes = (count * width + 7) // 8
    var acc: UInt64 = 0
    var have = 0
    var p = c.pos
    var mask = (UInt64(1) << UInt64(width)) - 1 if width < 64 else ~UInt64(0)
    for _ in range(count):
        while have < width:
            acc |= UInt64(c.at(p)) << UInt64(have)
            p += 1
            have += 8
            if have > 56 and have < width:      # widths past 56 bits: take the rest in a second word
                break
        if have >= width:
            out.append(Int64(acc & mask))
            acc = acc >> UInt64(width) if width < 64 else 0
            have -= width
        else:
            var lo = acc
            var got = have
            acc = 0
            have = 0
            while got + have < width:
                acc |= UInt64(c.at(p)) << UInt64(have)
                p += 1
                have += 8
            var need = width - got
            out.append(Int64(lo | ((acc & ((UInt64(1) << UInt64(need)) - 1)) << UInt64(got))))
            acc >>= UInt64(need)
            have -= need
    c.pos += nbytes


def _rle_hybrid(mut c: _Bytes, width: Int, count: Int, mut out: List[Int64]) raises:
    """The RLE / bit-packing hybrid: runs of one repeated value and groups of 8 bit-packed values. Exactly `count`
    values are produced: a run longer than what is still needed is cut, never built."""
    if width < 0 or width > 64:
        raise Error("a Parquet page has a bit width of " + String(width) + " (corrupt file)")
    var start = len(out)
    while len(out) - start < count:
        var h = c.small()
        var left = count - (len(out) - start)
        if h & 1 == 1:
            var groups = h >> 1
            _unpack(c, width, left if groups >= (left + 7) // 8 else groups * 8, out)
        else:
            var v = c.le((width + 7) // 8) if width > 0 else 0
            if width > 0 and width < 64:
                v &= Int64((UInt64(1) << UInt64(width)) - 1)
            for _ in range(min(h >> 1, left)):
                out.append(v)


def _wrap32(v: Int64) -> Int64:
    """An INT32 column's value: the low 32 bits, sign-extended (its deltas wrap modulo 2^32)."""
    var low = v & 0xFFFFFFFF
    return low - (Int64(1) << 32) if low >= (Int64(1) << 31) else low


def _delta_binary_packed(mut c: _Bytes, int32: Bool, limit: Int, mut out: List[Int64]) raises -> Int:
    """DELTA_BINARY_PACKED integers (at most `limit`); returns how many were read. INT32 arithmetic wraps modulo 2^32, as the writer's."""
    var block = c.small()
    var minis = c.small()
    var total = c.small()
    var prev = c.zigzag()
    if total > limit:
        raise Error("a Parquet page holds more delta values than its count says (corrupt file)")
    if total == 0:
        return 0
    if block <= 0 or minis <= 0 or block % minis != 0:
        raise Error("a Parquet delta block has a bad shape (corrupt file)")
    out.append(prev)
    var got = 1
    var per_mini = block // minis
    while got < total:
        var min_delta = c.zigzag()
        var widths = List[Int]()
        for _ in range(minis):
            widths.append(c.byte())
        for m in range(minis):
            if got >= total:
                break                                   # trailing miniblocks of the last block may be absent
            var deltas = List[Int64]()
            _unpack(c, widths[m], min(per_mini, total - got), deltas)
            for d in deltas:
                prev = prev + min_delta + d
                if int32:
                    prev = _wrap32(prev)
                out.append(prev)
                got += 1
    return total


def _ptype_name(p: Int) -> String:
    var names: List[String] = ["BOOLEAN", "INT32", "INT64", "INT96", "FLOAT", "DOUBLE", "BYTE_ARRAY", "FIXED_LEN_BYTE_ARRAY"]
    return names[p] if 0 <= p < len(names) else "physical type " + String(p)


def _is_unsigned(leaf: _Leaf) -> Bool:
    return leaf.unsigned or (CT_UINT_8 <= leaf.converted <= CT_UINT_64)


def _is_timestamp(leaf: _Leaf) -> Bool:
    return leaf.ptype == PT_INT64 and (leaf.logical == 8 or leaf.converted == CT_TIMESTAMP_MILLIS or
                                       leaf.converted == CT_TIMESTAMP_MICROS)


def _kind_of(leaf: _Leaf) raises -> Tuple[ColumnKind, Int]:
    """The omxcore kind (and scale) a Parquet leaf column becomes."""
    if leaf.ptype < 0 or leaf.ptype > PT_FIXED:
        raise Error("column `" + leaf.name + "` has an unknown physical type (" + String(leaf.ptype) + ", corrupt file)")
    if leaf.logical == 7 or leaf.converted == CT_TIME_MILLIS or leaf.converted == CT_TIME_MICROS:
        raise Error("column `" + leaf.name + "` is a TIME: omxcore has no kind for it yet")
    var decimal = leaf.converted == CT_DECIMAL or leaf.logical == 5
    if decimal:
        if leaf.precision > 18:
            raise Error("column `" + leaf.name + "`: DECIMAL(" + String(leaf.precision) + ", " + String(leaf.scale) +
                        ") has more digits than an int64 holds (18)")
        if leaf.ptype == PT_INT32 or leaf.ptype == PT_INT64 or leaf.ptype == PT_FIXED:
            return (DECIMAL, leaf.scale)
        if leaf.ptype == PT_BYTE_ARRAY:
            raise Error("column `" + leaf.name + "` is a DECIMAL stored as BYTE_ARRAY: omxcore reads DECIMAL on INT32, INT64 and FIXED_LEN_BYTE_ARRAY only")
    if leaf.ptype == PT_BOOLEAN:
        return (BOOL, 0)
    if leaf.ptype == PT_BYTE_ARRAY:
        if leaf.logical == 1 or leaf.logical == 4 or leaf.logical == 12 or leaf.converted == CT_UTF8 or \
           leaf.converted == CT_ENUM or leaf.converted == CT_JSON:
            return (TEXT, 0)
        raise Error("column `" + leaf.name + "` is BINARY (BYTE_ARRAY without a string type): omxcore has no kind for it yet")
    if leaf.converted == CT_DATE or leaf.logical == 6:
        return (DATE, 0)
    if _is_timestamp(leaf):
        return (TIMESTAMP, TS_UTC if leaf.ts_utc else 0)
    if leaf.ptype == PT_INT32 or leaf.ptype == PT_INT64:
        return (INT, 0)
    if leaf.ptype == PT_FLOAT:
        return (FLOAT, F32_COLUMN)                      # widened to float64 (exact); the scale remembers the 32 bits; saved as DOUBLE
    if leaf.ptype == PT_DOUBLE:
        return (FLOAT, 0)
    raise Error("column `" + leaf.name + "` is " + _ptype_name(leaf.ptype) + ": omxcore has no kind for it yet")


def _to_stored(leaf: _Leaf, raw: Int64) raises -> Int64:
    """A plain value of the leaf's physical type as omxcore stores it (timestamps scaled to nanoseconds; unsigned
    integers keep their value: UINT_32 is zero-extended, UINT_64 past the int64 range is refused)."""
    if _is_timestamp(leaf):
        if leaf.ts_unit == 3:
            return raw
        if leaf.ts_unit == 1 or leaf.converted == CT_TIMESTAMP_MILLIS:
            if raw < -9_223_372_036_854 or raw > 9_223_372_036_854:
                raise Error("column `" + leaf.name + "` holds timestamp " + String(raw) + " ms, past the int64 nanosecond range (1677-09-21 .. 2262-04-11)")
            return raw * 1_000_000
        if raw < -9_223_372_036_854_775 or raw > 9_223_372_036_854_775:
            raise Error("column `" + leaf.name + "` holds timestamp " + String(raw) + " us, past the int64 nanosecond range (1677-09-21 .. 2262-04-11)")
        return raw * 1_000
    if _is_unsigned(leaf) and leaf.logical != 5 and leaf.converted != CT_DECIMAL:
        if leaf.ptype == PT_INT32:
            return raw & 0xFFFFFFFF
        if raw < 0:
            raise Error("column `" + leaf.name + "` is UINT_64 and holds " + String(UInt64(raw)) +
                        ", past the int64 range omxcore stores")
    return raw


def read_parquet(path: String, job: JobCtl = JobCtl(), compact: Bool = True) raises -> ParquetResult:
    """Reads a Parquet file (written by omxcore, pyarrow, DuckDB, ...) into a Table, plus its "omx" metadata. `job` (F-175): the
    background job it runs for; a cancel is seen between row groups. `compact` (W6.3b): store narrow integer/date/bool/text
    columns in UInt8/Int32 host buffers (pass `compact=False` when raw 8-byte Int64 zero-copy buffers are required)."""
    return _read_parquet(path, List[String](), False, job, False, compact)


def read_parquet(path: String, columns: List[String], job: JobCtl = JobCtl(), compact: Bool = True) raises -> ParquetResult:
    """F-228: reads only the top-level `columns` named (in the file's order, whatever the order given); the others are skipped
    unread, so a file with a column the engine has no kind for (a list of lists, a struct) still gives the rest. A name the file
    does not have raises."""
    return _read_parquet(path, columns, True, job, False, compact)


def read_parquet_named(path: String, names: Optional[List[String]], job: JobCtl = JobCtl()) raises -> ParquetResult:
    """F-293: the file as a table of all its columns, of which only those in `names` (lower case, `filecols.names_in`) are decoded; the
    others have the rows the footer states and no values (`Column.undecoded`), and SQL refuses to read one. None: every column."""
    return _read_parquet(path, List[String](), False, job, False, True, names)


def read_parquet_exact(path: String, columns: List[String]) raises -> ParquetResult:
    """F-229 review: `read_parquet(path, columns)`, except that a list column of numbers is held exactly (VECTOR with scale VEC_F64 for
    float leaves, VEC_I64 for integer leaves: `vecs64` beside the float32 `vecs`) and may be a list of lists (each row flattened in order:
    lerobot's (C, 1, 1) image stats read as C values). A NULL or empty inner list raises."""
    return _read_parquet(path, columns, True, JobCtl(), True, False)


def _mapped_file(path: String) raises -> Tuple[_Mapped, Int]:
    """The whole file mapped, and its size."""
    var file = _open_file(path)
    var n = _file_size(file, path)
    if n < 12:
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var map = _Mapped(fd_of(file), 0, n, path)
    file^.close()
    return (map^, n)


def _footer_of(map: _Mapped, n: Int, path: String) raises -> _Footer:
    """The footer of a file mapped whole."""
    var data = ptr_at[Pointer[UInt8, MutAnyOrigin]](map.data)
    if data[n - 4] != 0x50 or data[n - 3] != 0x41 or data[n - 2] != 0x52 or data[n - 1] != 0x31:
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var flen = Int(data[n - 8]) | (Int(data[n - 7]) << 8) | (Int(data[n - 6]) << 16) | (Int(data[n - 5]) << 24)
    if flen <= 0 or flen > n - 12:
        raise Error("`" + path + "`: the Parquet footer length is wrong (corrupt file)")
    var r = ThriftReader(map.data + n - 8 - flen, flen)
    return _read_footer(r)


def parquet_columns(path: String) raises -> List[String]:
    """F-227: the top-level column names of a Parquet file, in order, from its footer (no page is read; nested columns included)."""
    var file = _mapped_file(path)
    var footer = _footer_of(file[0], file[1], path)
    file[0].release()
    var names = List[String]()
    var i = 1
    while i < len(footer.leaves):
        names.append(footer.leaves[i].name)
        i = _subtree_end(path, footer.leaves, i, 0)
    return names^


def read_parquet_text(path: String, column: String) raises -> Table:
    """F-312: one column of lists of strings as a TEXT column, for files where some rows have no string: a row whose list is NULL, empty or holds
    one NULL string is NULL. `read_parquet` refuses such a column. A list of two strings or more is refused here too."""
    var file = _mapped_file(path)
    var footer = _footer_of(file[0], file[1], path)
    var plan = _plan_columns(path, footer.leaves, List[String](), List[Int](), [column], True)
    if len(plan.nested) != 1 or plan.nested[0].vtype != LV_TEXT:
        raise Error("column `" + column + "` is not a list of strings")
    var nd = plan.nested[0].copy()
    nd.gaps = True
    var state = _VecState()
    var t = Table.empty()
    _ = t.add_column(column, TEXT)
    var claim = 0                                            # over all row groups: many of them may name one small page
    for g in range(len(footer.groups)):
        if len(footer.groups[g]) != plan.n_leaves:
            raise Error("`" + path + "`: row group " + String(g) + " has " + String(len(footer.groups[g])) + " column chunks, the schema " +
                        String(plan.n_leaves) + " (corrupt file)")
        ref chunk = footer.groups[g][nd.chunk]
        for n in [chunk.value_count(), chunk.rows_stated()]:
            _check_claim("column `" + column + "`", n, 1)
        claim += max(chunk.value_count(), chunk.rows_stated())
        _check_claim("column `" + column + "`", claim, 1)
    for g in range(len(footer.groups)):
        ref chunk = footer.groups[g][nd.chunk]
        var got = _read_vector_chunk(file[0].data, file[1], chunk, nd, t.cols[0], state)
        if chunk.group_rows >= 0 and got != chunk.group_rows:
            raise Error("column `" + column + "` has " + String(got) + " rows in row group " + String(g) + ", the footer says " +
                        String(chunk.group_rows) + " (corrupt file)")
    _finish_vector(t.cols[0], nd, state)
    file[0].release()
    t.check()
    return t^


struct ParquetRanges(Movable):
    """Where some columns of a Parquet file are (`parquet_column_ranges`): bytes [starts[i], ends[i]) of the file, one range a column chunk."""
    var row_groups: Int              # the file's row groups
    var starts: List[Int]
    var ends: List[Int]

    def __init__(out self):
        self.row_groups = 0
        self.starts = List[Int]()
        self.ends = List[Int]()


def parquet_column_ranges(footer: List[UInt8], footer_at: Int, columns: List[String], path: String) raises -> ParquetRanges:
    """F-312: the bytes `read_parquet(path, columns)` needs, for a file that is not on this machine yet. `footer` is the file's footer (the bytes
    before its last 8), `footer_at` where in the file it starts, `path` a name for the messages. With these ranges, the footer and the file's
    first and last bytes in place, the columns read as from the whole file. A name the file does not have is passed over."""
    if footer_at < 4:
        raise Error("`" + path + "`: a Parquet footer starts after the file's first 4 bytes, not at " + String(footer_at))
    var r = ThriftReader(Int(footer.unsafe_ptr()), len(footer))
    var f = _read_footer(r)
    _ = len(footer)                                          # (read by address above)
    if len(f.leaves) == 0:
        raise Error("`" + path + "`: the Parquet schema is empty")
    var wanted = List[Bool]()                                # one a leaf, as a row group lists its chunks
    var i = 1
    while i < len(f.leaves):
        var end = _subtree_end(path, f.leaves, i, 0)
        var yes = f.leaves[i].name in columns
        for k in range(i, end):
            if f.leaves[k].children == 0:
                wanted.append(yes)
        i = end
    var out = ParquetRanges()
    out.row_groups = len(f.groups)
    for g in range(len(f.groups)):
        ref group = f.groups[g]
        if len(group) != len(wanted):
            raise Error("`" + path + "`: row group " + String(g) + " has " + String(len(group)) + " column chunks, the schema " +
                        String(len(wanted)) + " (corrupt file)")
        for c in range(len(group)):
            ref m = group[c]
            if not wanted[c] or (m.size == 0 and m.value_count() == 0):
                continue
            var lo = m.dict_off if 0 < m.dict_off < m.data_off else m.data_off
            if m.value_count() < 0 or m.size <= 0 or lo < 4 or lo > footer_at or m.size > footer_at - lo:
                raise Error("`" + path + "`: a column chunk of row group " + String(g) + " is outside the file (corrupt file)")
            out.starts.append(lo)
            out.ends.append(lo + m.size)
    return out^


def parquet_schema(path: String, mut into: Table, hint_names: List[String] = List[String](),
                   hint_dims: List[Int] = List[Int]()) raises -> Tuple[Int, Bool]:
    """F-244: writes the 0-row Table schema into `into` and returns `(total_rows, dims_known)`, read from the Parquet header and
    footer only (no column page is mapped or decoded)."""
    var file = _open_file(path)
    var size = _file_size(file, path)
    if size < 12:
        file^.close()
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var head = _Mapped(fd_of(file), 0, 4, path)
    var tail = _Mapped(fd_of(file), size - 8, 8, path)
    var hp = ptr_at[Pointer[UInt8, MutAnyOrigin]](head.data)
    var tp = ptr_at[Pointer[UInt8, MutAnyOrigin]](tail.data)
    if hp[0] != 0x50 or hp[1] != 0x41 or hp[2] != 0x52 or hp[3] != 0x31 or \
       tp[4] != 0x50 or tp[5] != 0x41 or tp[6] != 0x52 or tp[7] != 0x31:
        head.release()
        tail.release()
        file^.close()
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var flen = Int(tp[0]) | (Int(tp[1]) << 8) | (Int(tp[2]) << 16) | (Int(tp[3]) << 24)
    head.release()
    tail.release()
    if flen <= 0 or flen > size - 12:
        file^.close()
        raise Error("`" + path + "`: the Parquet footer length is wrong (corrupt file)")
    var fm = _Mapped(fd_of(file), size - 8 - flen, flen, path)
    var r = ThriftReader(fm.data, flen)
    var footer = _read_footer(r)
    fm.release()
    file^.close()
    var fixed_names = List[String]()
    var fixed_sizes = List[Int]()
    if footer.arrow.byte_length() > 0:
        try:
            var fx = arrow_fixed_sizes(footer.arrow)
            fixed_names = fx[0].copy()
            fixed_sizes = fx[1].copy()
        except:
            pass
    for h in range(min(len(hint_names), len(hint_dims))):
        if hint_dims[h] <= 0:
            continue
        var have = False
        for f in range(len(fixed_names)):
            if fixed_names[f] == hint_names[h] and fixed_sizes[f] > 0:
                have = True
        if not have:
            fixed_names.append(hint_names[h])
            fixed_sizes.append(hint_dims[h])
    var plan = _plan_columns(path, footer.leaves, fixed_names, fixed_sizes, List[String](), False, False)
    var total = 0
    for g in range(len(footer.groups)):
        if len(footer.groups[g]) != plan.n_leaves:
            raise Error("`" + path + "`: row group " + String(g) + " has " + String(len(footer.groups[g])) +
                        " columns, the schema " + String(plan.n_leaves))
        if plan.n_leaves > 0:
            var n_g = footer.groups[g][0].rows_stated()
            if len(plan.flat) > 0:
                n_g = footer.groups[g][plan.flat_chunk[0]].values
            _check_claim("`" + path + "` row group " + String(g), n_g, plan.table.columns())
            total += n_g
            _check_claim("`" + path + "`", total, plan.table.columns())
    var dims_known = True
    if total > 0:
        for v in range(len(plan.nested)):
            if plan.nested[v].vtype != LV_TEXT and plan.nested[v].dim <= 0:
                dims_known = False
    swap(into, plan.table)
    return (total, dims_known)


def _plan_compact_dtype(kind: ColumnKind, leaf: _Leaf, groups: List[List[_ChunkMeta]], ch_idx: Int,
                        total_rows: Int, text_words: Int = -1) -> Int32:
    """W6.2 / W6.3b: upfront compact column width (no widen-on-overflow on normal files, never reads min_be/max_be)."""
    if kind == FLOAT:
        return COL_DT_F64
    if kind == VECTOR:
        return COL_DT_I64
    if kind == BOOL:
        return COL_DT_U8
    if kind == TEXT:
        var nw = text_words if text_words >= 0 else total_rows
        if nw <= 256:
            return COL_DT_U8
        if nw <= 2_147_483_647:
            return COL_DT_I32
        return COL_DT_I64
    var is_dec = leaf.converted == CT_DECIMAL or leaf.logical == 5
    var is_signed_i32 = leaf.ptype == PT_INT32 and (is_dec or not _is_unsigned(leaf))
    var is_signed_i64 = leaf.ptype == PT_INT64 and not _is_timestamp(leaf) and (is_dec or not _is_unsigned(leaf))
    if not is_signed_i32 and not is_signed_i64:
        return COL_DT_I64
    var want_stat = 4 if is_signed_i32 else 8
    var all_stats = len(groups) > 0
    var have_any = False
    var lo = Int64.MAX
    var hi = Int64.MIN
    for g in range(len(groups)):
        if ch_idx >= len(groups[g]):
            all_stats = False
            break
        ref ch = groups[g][ch_idx]
        var nr = ch.rows_stated()
        if nr == 0 or (ch.nulls >= 0 and ch.nulls == nr):
            continue
        if ch.stat_n != want_stat:
            all_stats = False
            break
        lo = min(lo, ch.min_le)
        hi = max(hi, ch.max_le)
        have_any = True
    if all_stats and have_any:
        if lo >= 0 and hi <= 255:
            return COL_DT_U8
        if lo >= -2147483648 and hi <= 2147483647:
            return COL_DT_I32
        return COL_DT_I64
    return COL_DT_I32 if is_signed_i32 else COL_DT_I64


def _pack_host_u8(src_addr: Int, dst_addr: Int, n: Int) -> Bool:
    """W6.3b: packs `n` Int64s -> UInt8 in parallel; returns False if any value is outside [0, 255]."""
    if n <= 0:
        return True
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        for i in range(n):
            var v = s[i]
            if v < 0 or v > 255:
                return False
            d[i] = UInt8(v)
        return True
    var chunk = (n + nw - 1) // nw
    var bads = List[Int64](length=nw, fill=0)
    var bads_a = Int(bads.unsafe_ptr())

    def work(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        var bad = Int64(0)
        for i in range(i0, i1):
            var v = s[i]
            if v < 0 or v > 255:
                bad = 1
            d[i] = UInt8(v)
        ptr_at[Pointer[Int64, MutAnyOrigin]](bads_a)[w] = bad

    par_n(work, nw, nw)
    var ok = True
    for w in range(nw):
        if bads[w] != 0:
            ok = False
    _ = bads^
    return ok


def _pack_host_i32(src_addr: Int, dst_addr: Int, n: Int) -> Bool:
    """W6.3b: packs `n` Int64s -> Int32 in parallel; returns False if any value is outside [-2^31, 2^31-1]."""
    if n <= 0:
        return True
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[Int32, MutAnyOrigin]](dst_addr)
        for i in range(n):
            var v = s[i]
            if v < -2147483648 or v > 2147483647:
                return False
            d[i] = Int32(v)
        return True
    var chunk = (n + nw - 1) // nw
    var bads = List[Int64](length=nw, fill=0)
    var bads_a = Int(bads.unsafe_ptr())

    def work(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int64, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[Int32, MutAnyOrigin]](dst_addr)
        var bad = Int64(0)
        for i in range(i0, i1):
            var v = s[i]
            if v < -2147483648 or v > 2147483647:
                bad = 1
            d[i] = Int32(v)
        ptr_at[Pointer[Int64, MutAnyOrigin]](bads_a)[w] = bad

    par_n(work, nw, nw)
    var ok = True
    for w in range(nw):
        if bads[w] != 0:
            ok = False
    _ = bads^
    return ok


def _shrink_i32_to_u8(src_addr: Int, dst_addr: Int, n: Int):
    """W6.3b: shrinks `n` validated [0..255] Int32 codes -> UInt8 in parallel."""
    if n <= 0:
        return
    var nw = min(max(core_count(), 1), 32)
    if n < 262_144 or nw <= 1:
        var s = ptr_at[Pointer[Int32, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        for i in range(n):
            d[i] = UInt8(s[i])
        return
    var chunk = (n + nw - 1) // nw

    def work(w: Int) {imm}:
        var i0 = w * chunk
        var i1 = min(n, i0 + chunk)
        var s = ptr_at[Pointer[Int32, ImmutAnyOrigin]](src_addr)
        var d = ptr_at[Pointer[UInt8, MutAnyOrigin]](dst_addr)
        for i in range(i0, i1):
            d[i] = UInt8(s[i])

    par_n(work, nw, nw)


def _read_parquet(path: String, columns: List[String], projected: Bool, job: JobCtl, exact: Bool = False, compact: Bool = True,
                  names: Optional[List[String]] = None) raises -> ParquetResult:
    var file = _open_file(path)
    var n = _file_size(file, path)
    if n < 12:
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var map = _Mapped(fd_of(file), 0, n, path)
    file^.close()
    var data = ptr_at[Pointer[UInt8, MutAnyOrigin]](map.data)
    if data[0] != 0x50 or data[1] != 0x41 or data[2] != 0x52 or data[3] != 0x31 or \
       data[n - 4] != 0x50 or data[n - 3] != 0x41 or data[n - 2] != 0x52 or data[n - 1] != 0x31:
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var flen = Int(data[n - 8]) | (Int(data[n - 7]) << 8) | (Int(data[n - 6]) << 16) | (Int(data[n - 5]) << 24)
    if flen <= 0 or flen > n - 12:
        raise Error("`" + path + "`: the Parquet footer length is wrong (corrupt file)")
    var base = map.data
    var r = ThriftReader(base + n - 8 - flen, flen)

    var footer = _read_footer(r)
    ref leaves = footer.leaves
    ref groups = footer.groups

    var fixed_names = List[String]()                            # F-224: fixed-size lists' sizes from Arrow's schema
    var fixed_sizes = List[Int]()
    if footer.arrow.byte_length() > 0:
        try:
            var fx = arrow_fixed_sizes(footer.arrow)
            fixed_names = fx[0].copy()
            fixed_sizes = fx[1].copy()
        except:
            pass                                                # (a schema we cannot read only loses the stated sizes)
    var plan = _plan_columns(path, leaves, fixed_names, fixed_sizes, columns, projected, exact)
    var undecoded = _leave_undecoded(plan, groups, names.value()) if names else List[Int]()
    var n_decoded = plan.table.columns() - len(undecoded)
    var t = Table.empty()
    swap(t, plan.table)
    ref cols = plan.flat
    var ids = List[Int]()                                       # flat leaf k -> leaves list index k
    var outs = plan.flat_out.copy()
    var bases = List[Int]()
    var ns = List[Int]()
    var widx = List[_WordIndex]()
    var widxs = List[Int]()
    var total = 0
    for c in range(len(cols)):
        ids.append(c)
        bases.append(base)
        ns.append(n)
        widx.append(_WordIndex())
        widx[c].col = Int(t.cols.unsafe_ptr() + outs[c])
    for c in range(len(cols)):
        widxs.append(Int(widx.unsafe_ptr() + c))
    var max_rg_rows = 0
    for g in range(len(groups)):
        if plan.n_leaves > 0 and len(groups[g]) == plan.n_leaves:
            var n_g = groups[g][0].rows_stated()
            if len(cols) > 0:
                n_g = groups[g][plan.flat_chunk[0]].values
            _check_claim("`" + path + "` row group " + String(g), n_g, n_decoded)
            if n_g > max_rg_rows:
                max_rg_rows = n_g
            total += n_g                                        # each part checked, so the sum cannot wrap
            _check_claim("`" + path + "`", total, n_decoded)
    job.stage(STAGE_READ)
    job.add_total(total)
    # W6.3b: choose compact physical column widths up front and allocate compact host storage directly
    var col_dts = List[Int32]()
    var scratch = List[List[Int64]]()
    for c in range(len(cols)):
        ref col = t.cols[outs[c]]
        var dt = _plan_compact_dtype(col.kind, cols[c], groups, plan.flat_chunk[c], total) if (compact and total > 0) else col.data_dtype()
        col_dts.append(dt)
        if dt == COL_DT_U8:
            col.storage_dt = COL_DT_U8
            col.values_u8 = List[UInt8](unsafe_uninit_length=total)
            scratch.append(List[Int64](unsafe_uninit_length=max(max_rg_rows, 1)))
        elif dt == COL_DT_I32:
            col.storage_dt = COL_DT_I32
            col.values_i32 = List[Int32](unsafe_uninit_length=total)
            scratch.append(List[Int64](unsafe_uninit_length=max(max_rg_rows, 1)))
        else:
            col.values = List[Int64](unsafe_uninit_length=total)
            scratch.append(List[Int64]())
    var vstate = List[_VecState]()
    for _ in range(len(plan.nested)):
        vstate.append(_VecState())
    var g_starts = List[Int]()
    var g_counts = List[Int]()
    var row0 = 0
    for g in range(len(groups)):
        job.check()                                             # F-175: between row groups
        if len(groups[g]) != plan.n_leaves:
            raise Error("`" + path + "`: row group " + String(g) + " has " + String(len(groups[g])) +
                        " columns, the schema " + String(plan.n_leaves))
        var metas = List[_ChunkMeta]()
        var ext_addrs = List[Int]()
        for k in range(len(cols)):
            metas.append(groups[g][plan.flat_chunk[k]].copy())
            var dt = col_dts[k]
            if dt == COL_DT_U8 or dt == COL_DT_I32:
                ext_addrs.append(Int(scratch[k].unsafe_ptr()))
            else:
                ext_addrs.append(t.cols[outs[k]].view().addr + row0 * 8)
        var ext_p = Int(Pointer(to=ext_addrs)) if len(cols) > 0 else 0
        _decode_group(bases, ns, metas, ids, outs, widxs, True, cols, row0, t, ext=ext_p, ext_rel=True)
        _ = ext_addrs^
        var g_rows = metas[0].values if len(metas) > 0 else -1
        if g_rows > 0:
            for k in range(len(cols)):
                var dt = col_dts[k]
                if dt == COL_DT_U8 or dt == COL_DT_I32:
                    ref col = t.cols[outs[k]]
                    var sa = Int(scratch[k].unsafe_ptr())
                    var ok: Bool
                    if dt == COL_DT_U8:
                        ok = _pack_host_u8(sa, Int(col.values_u8.unsafe_ptr()) + row0, g_rows)
                    else:
                        ok = _pack_host_i32(sa, Int(col.values_i32.unsafe_ptr()) + row0 * 4, g_rows)
                    if not ok:
                        # Lying footer statistics on a third-party file: gracefully widen this column to Int64
                        col.widen_to_i64()
                        _ = external_call["memcpy", Int](col.view().addr + row0 * 8, sa, g_rows * 8)
                        _ = len(scratch[k])
                        col_dts[k] = col.data_dtype()
                        scratch[k] = List[Int64]()
        for v in range(len(plan.nested)):
            ref nd = plan.nested[v]
            var got = _read_vector_chunk(base, n, groups[g][nd.chunk], nd, t.cols[nd.out], vstate[v])
            if g_rows < 0:
                g_rows = got
            elif got != g_rows:
                raise Error("column `" + nd.name + "` has " + String(got) + " rows in row group " + String(g) + ", the others " + String(g_rows) + " (corrupt file)")
        if g_rows < 0 and len(undecoded) > 0:                   # (no column decoded: the row group's own count)
            g_rows = groups[g][0].group_rows
        g_starts.append(row0)
        g_counts.append(max(g_rows, 0))
        if g_rows > 0:
            row0 += g_rows
            job.advance(g_rows)
    _ = scratch^
    for c in range(len(cols)):                                  # (a presized column holds exactly the rows read)
        ref col = t.cols[outs[c]]
        col.shrink_values(row0)
        if len(col.validity) > (row0 + 7) // 8:
            col.validity.shrink((row0 + 7) // 8)
        # W6.3b: low-cardinality TEXT columns (<= 256 words) shrink from Int32 -> UInt8 (4x smaller)
        if col.kind == TEXT and col.storage_dt == COL_DT_I32 and row0 > 0 and len(col.dict[].words) <= 256:
            var u8 = List[UInt8](unsafe_uninit_length=row0)
            _shrink_i32_to_u8(Int(col.values_i32.unsafe_ptr()), Int(u8.unsafe_ptr()), row0)
            _ = len(col.values_i32)
            col.values_u8 = u8^
            col.values_i32 = List[Int32]()
            col.storage_dt = COL_DT_U8
    for v in range(len(plan.nested)):
        _finish_vector(t.cols[plan.nested[v].out], plan.nested[v], vstate[v])
    for c in undecoded:
        t.cols[c].undecoded = row0
    t.check()
    for c in range(len(cols)):                                  # F-249: preserve footer sorting_columns sortedness without rescanning
        var out_c = outs[c]
        var ch_idx = plan.flat_chunk[c]
        ref col = t.cols[out_c]
        if col.nulls == 0 and (col.kind == INT or col.kind == DECIMAL or col.kind == DATE or col.kind == TIMESTAMP):
            var ok = len(groups) > 0
            for g in range(len(groups)):
                if g_counts[g] == 0:
                    continue
                if g >= len(footer.sorting) or len(footer.sorting[g]) == 0 or footer.sorting[g][0] != ch_idx:
                    ok = False
                    break
                if g_starts[g] > 0 and col.get(g_starts[g]) < col.get(g_starts[g] - 1):
                    ok = False
                    break
            if ok:
                t.mark_ordered(out_c, True)
    map.release()
    _ = widx^                                                   # the word indexes are read by address above
    return ParquetResult(t^, footer.omx.copy(), footer.extra.copy())


# ── F-224 / F-228: nested columns (one-level lists of numbers read as VECTOR, lists of one string as TEXT) ──────────

comptime LV_F32 = 0                  # a list's leaf: how its values become a VECTOR's float32 (or TEXT)
comptime LV_F64 = 1
comptime LV_I32 = 2
comptime LV_I64 = 3
comptime LV_TEXT = 4


@fieldwise_init
struct _Nested(Copyable, Movable):
    var name: String
    var out: Int                     # the table column
    var chunk: Int                   # its leaf's column chunk in a row group
    var max_def: Int
    var max_rep: Int
    var def_at_rep: Int              # the definition level once the repeated node is there: below it minus one, the row is NULL; at it minus one, an empty list
    var leaf: _Leaf
    var dim: Int                     # from Arrow's schema, 0 when the file does not state it
    var vtype: Int                   # LV_*: the leaf's values
    var exact: Bool                  # F-229 review (read_parquet_exact): the values also kept exactly, in `vecs64`
    var gaps: Bool                   # F-312 (read_parquet_text): a row whose list is empty or holds one NULL string is NULL, not refused


struct _Plan(Movable):
    var table: Table
    var flat: List[_Leaf]            # the flat columns' leaves ...
    var flat_out: List[Int]          # ... their table columns ...
    var flat_chunk: List[Int]        # ... and their column chunks
    var nested: List[_Nested]
    var n_leaves: Int                # column chunks in a row group

    def __init__(out self):
        self.table = Table.empty()
        self.flat = List[_Leaf]()
        self.flat_out = List[Int]()
        self.flat_chunk = List[Int]()
        self.nested = List[_Nested]()
        self.n_leaves = 0


def _subtree_end(path: String, leaves: List[_Leaf], i: Int, depth: Int) raises -> Int:
    """The index after element i's subtree (the schema is its elements depth first, each with its number of children)."""
    if depth > 32:
        raise Error("`" + path + "`: the Parquet schema nests deeper than 32 levels (corrupt file)")
    if i >= len(leaves):
        raise Error("`" + path + "`: the Parquet schema ends inside a group (corrupt file)")
    var end = i + 1
    if leaves[i].children < 0 or leaves[i].children > len(leaves):
        raise Error("`" + path + "`: a schema element has " + String(leaves[i].children) + " children (corrupt file)")
    for _ in range(leaves[i].children):
        end = _subtree_end(path, leaves, end, depth + 1)
    return end


def _list_leaf_type(name: String, leaf: _Leaf) raises -> Int:
    """F-228: what a list's leaf becomes: float32 / float64 / int32 / int64 values (a VECTOR), or strings (TEXT); anything else raises."""
    try:
        var k = _kind_of(leaf)
        if k[0] == TEXT:
            return LV_TEXT
        if k[0] == FLOAT:
            return LV_F32 if leaf.ptype == PT_FLOAT else LV_F64
        if k[0] == INT and not _is_timestamp(leaf):
            return LV_I32 if leaf.ptype == PT_INT32 else LV_I64
    except:
        pass
    raise Error("column `" + name + "` is a list of " + _leaf_type_name(leaf) + " values: lists of float32, float64, int32 and int64 are read " +
                "(as VECTOR), and lists of one string a row (as TEXT)")


def _leaf_type_name(leaf: _Leaf) -> String:
    """The leaf's type as a reader of the schema calls it (BOOLEAN, DATE, TIMESTAMP, TIME, DECIMAL, FLOAT16, BINARY, or the physical type)."""
    if leaf.logical == 7 or leaf.converted == CT_TIME_MILLIS or leaf.converted == CT_TIME_MICROS:
        return "TIME"
    if leaf.converted == CT_DECIMAL or leaf.logical == 5:
        return "DECIMAL"
    if leaf.logical == 15:
        return "FLOAT16"
    if leaf.ptype == PT_BOOLEAN:
        return "BOOLEAN"
    if leaf.ptype == PT_BYTE_ARRAY:
        return "BINARY (BYTE_ARRAY without a string type)"
    if leaf.converted == CT_DATE or leaf.logical == 6:
        return "DATE"
    if _is_timestamp(leaf):
        return "TIMESTAMP"
    return _ptype_name(leaf.ptype)


def _plan_columns(path: String, leaves: List[_Leaf], fixed_names: List[String], fixed_sizes: List[Int],
                  keep: List[String] = List[String](), projected: Bool = False, exact: Bool = False) raises -> _Plan:
    """The table's columns from the schema: flat columns, one-level lists of numbers as VECTOR columns and lists of strings as TEXT.
    `projected` (F-228): only the top-level columns named in `keep` (in the file's order); the others are skipped unread, whatever their type."""
    if len(leaves) == 0:
        raise Error("`" + path + "`: the Parquet schema is empty")
    var p = _Plan()
    var found = List[Bool](length=len(keep), fill=False)
    var i = 1
    var chunk = 0
    while i < len(leaves):
        var end = _subtree_end(path, leaves, i, 0)
        var name = leaves[i].name
        if projected:
            var wanted = False
            for k in range(len(keep)):
                if keep[k] == name:
                    wanted = True
                    found[k] = True
            if not wanted:
                for e in range(i, end):                       # (a skipped column takes one chunk a leaf)
                    if leaves[e].children == 0:
                        chunk += 1
                i = end
                continue
        if leaves[i].children == 0 and leaves[i].repetition != REPEATED:
            var k = _kind_of(leaves[i])
            p.flat_out.append(p.table.add_column(name, k[0], scale=k[1]))
            p.flat.append(leaves[i].copy())
            p.flat_chunk.append(chunk)
            chunk += 1
            i = end
            continue
        # nested: one path down to one leaf. A list is [the column's group,] one REPEATED node[, its element leaf]: no node
        # between the group and the repeated node, at most the leaf after it (a struct, a map or a list of lists is more)
        var def_ = 0
        var rep_ = 0
        var def_at_rep = -1
        var j = i
        var linear = True
        var after_rep = 0                                    # nodes after the first repeated one
        var before_rep = 0                                   # nodes before it
        while True:
            if rep_ > 0 and leaves[j].repetition != REPEATED:
                after_rep += 1
            if leaves[j].repetition == OPTIONAL:
                def_ += 1
            elif leaves[j].repetition == REPEATED:
                def_ += 1
                rep_ += 1
                if def_at_rep < 0:
                    def_at_rep = def_
            if rep_ == 0:
                before_rep += 1
            if leaves[j].children == 0:
                break
            if leaves[j].children != 1:
                linear = False
                break
            j += 1
        var deep = exact and linear and rep_ > 1 and leaves[j].ptype != PT_BYTE_ARRAY    # (read_parquet_exact: lists of lists of numbers, flattened)
        if rep_ > 1 and not deep:
            raise Error("column `" + name + "` is a list of lists: one level of nesting is read (lists of numbers as VECTOR, of one string as TEXT)")
        if not linear or rep_ == 0 or before_rep > 1 or (after_rep > 1 and not deep):
            raise Error("column `" + name + "` is nested (a struct, a map or a list of structs): not supported yet")
        var vtype = _list_leaf_type(name, leaves[j])
        var dim = 0
        for f in range(len(fixed_names)):
            if fixed_names[f] == name:
                dim = fixed_sizes[f]
        var out: Int
        if vtype == LV_TEXT:
            out = p.table.add_column(name, TEXT)
        elif exact:
            out = p.table.add_vector_column(name, max(dim, 1), VEC_I64 if vtype == LV_I32 or vtype == LV_I64 else VEC_F64)
        else:
            out = p.table.add_vector_column(name, max(dim, 1))
        p.nested.append(_Nested(name, out, chunk, def_, rep_, def_at_rep, leaves[j].copy(), dim, vtype, exact and vtype != LV_TEXT, False))
        chunk += 1                                           # (one leaf in the subtree)
        i = end
    for k in range(len(keep)):
        if not found[k]:
            raise Error("column `" + keep[k] + "` not found in `" + path + "`")
    p.n_leaves = chunk
    return p^


def _leave_undecoded(mut p: _Plan, groups: List[List[_ChunkMeta]], names: List[String]) -> List[Int]:
    """F-293: takes the columns whose names are not in `names` out of what the plan decodes, and returns them. None are taken out when the footer
    contradicts itself about the rows (a flat column states one value a row), so a wrong count is found by decoding, as before."""
    var out = List[Int]()
    for group in groups:
        if len(group) != p.n_leaves:
            return out^
        for k in p.flat_chunk:
            if group[k].values != group[k].group_rows:
                return out^
        if len(group) > 0 and group[0].group_rows < 0:
            return out^
    var flat = List[_Leaf]()
    var flat_out = List[Int]()
    var flat_chunk = List[Int]()
    for k in range(len(p.flat)):
        if lower_ascii(p.table.name(p.flat_out[k])) in names:
            flat.append(p.flat[k].copy())
            flat_out.append(p.flat_out[k])
            flat_chunk.append(p.flat_chunk[k])
        else:
            out.append(p.flat_out[k])
    var nested = List[_Nested]()
    for nd in p.nested:
        if lower_ascii(nd.name) in names:
            nested.append(nd.copy())
        else:
            out.append(nd.out)
    p.flat = flat^
    p.flat_out = flat_out^
    p.flat_chunk = flat_chunk^
    p.nested = nested^
    return out^


struct _VecState(Movable):
    """A list column being read, across pages and row groups."""
    var dim: Int                     # 0 until known
    var pending_nulls: Int           # NULL rows read before the dimension was known (their zeros come first)
    var cur: List[Float32]           # the values of the row being read
    var cur64: List[Float64]         # ... exactly (read_parquet_exact)
    var words: List[String]          # (a list of strings: the row's strings)
    var missing: Int                 # ... and its NULL ones (`_Nested.gaps`)
    var open: Bool
    var cur_null: Bool
    var bare: Bool                   # the open row began as NULL or an empty list: no entry may follow
    var row: Int                     # the open row's number in the file (rows started so far, minus one)

    def __init__(out self):
        self.dim = 0
        self.pending_nulls = 0
        self.cur = List[Float32]()
        self.cur64 = List[Float64]()
        self.words = List[String]()
        self.missing = 0
        self.open = False
        self.cur_null = False
        self.bare = False
        self.row = -1


def _close_text_row(mut col: Column, nd: _Nested, mut st: _VecState) raises:
    """F-228: a list of strings is TEXT when every row holds exactly one string (LeRobot's episodes `tasks`)."""
    if st.cur_null:
        col.push(0, False)
        return
    var n = len(st.words) + st.missing
    if nd.gaps and n < 2 and len(st.words) == 0:
        st.missing = 0
        col.push(0, False)
        return
    if n != 1:
        if n == 0:
            raise Error("column `" + nd.name + "`: row " + String(st.row) + " holds an empty list: a list of strings is read as TEXT only when every row holds exactly one")
        raise Error("column `" + nd.name + "`: row " + String(st.row) + " holds " + String(n) +
                    " strings: a list of strings is read as TEXT only when every row holds exactly one")
    var code = col.dict[].codes.get(st.words[0], -1)
    if code < 0:
        code = len(col.dict[].words)                         # (the reader's own column: its dictionary is not shared)
        col.dict[].words.append(st.words[0])
        col.dict[].codes[st.words[0]] = code
    st.words.clear()
    col.push(Int64(code), True)


def _close_row(mut col: Column, nd: _Nested, mut st: _VecState) raises:
    if not st.open:
        return
    st.open = False
    if nd.vtype == LV_TEXT:
        _close_text_row(col, nd, st)
        return
    if st.cur_null:
        if st.dim == 0:
            st.pending_nulls += 1
            col.push(0, False)
            return
        for _ in range(st.dim):
            col.vecs.append(0)
            if nd.exact:
                col.vecs64.append(0)
        col.push(0, False)
        return
    var n = len(st.cur)
    var at = "column `" + nd.name + "`: row " + String(st.row)
    if n > VECTOR_MAX_DIM:                                   # (a fixed_size_list this wide is refused when the schema is read: so is a list)
        raise Error(at + " holds " + String(n) + " values, more than a VECTOR takes (" + String(VECTOR_MAX_DIM) + ")")
    if n == 0:
        raise Error(at + " holds an empty list: a VECTOR's rows hold 1 .. " + String(VECTOR_MAX_DIM) + " values, every row the same number")
    if st.dim == 0:
        if nd.dim > 0 and n != nd.dim:
            raise Error(at + " holds " + String(n) + " values, its Arrow schema says " + String(nd.dim) + " (corrupt file)")
        st.dim = n
        for _ in range(st.pending_nulls * n):               # the NULL rows before the first value come first
            col.vecs.append(0)
            if nd.exact:
                col.vecs64.append(0)
    elif n != st.dim:
        raise Error(at + " holds " + String(n) + " values, the rows before it " + String(st.dim) +
                    ": lists of varying length are not read (a VECTOR's rows all hold the same number of values)")
    col.vecs.extend(st.cur.copy())
    st.cur.clear()
    if nd.exact:
        col.vecs64.extend(st.cur64.copy())
        st.cur64.clear()
    col.push(0, True)


def _finish_vector(mut col: Column, nd: _Nested, mut st: _VecState) raises:
    _close_row(col, nd, st)
    if nd.vtype == LV_TEXT:
        return
    var dim = st.dim if st.dim > 0 else nd.dim
    if dim == 0:
        if len(col.values) == 0 and nd.dim == 0:
            dim = 1                                          # no row and no stated size: a VECTOR of 1 (nothing to read)
        else:
            raise Error("column `" + nd.name + "` holds only NULL rows and the file does not state its size: cannot tell its dimension")
    if st.dim == 0:
        for _ in range(st.pending_nulls * dim):
            col.vecs.append(0)
            if nd.exact:
                col.vecs64.append(0)
    col.dim = dim


def _list_value(nd: _Nested, raw: Int64, row: Int) raises -> Float32:
    """F-228: one list value as a VECTOR holds it. float32 keeps its bits; float64 rounds to the nearest float32 (NaN and infinities
    stay, a finite value past float32's range raises); integers round to the nearest float32 (exact up to 2^24 in magnitude)."""
    if nd.vtype == LV_F32:
        return Float32(from_bits=UInt32(Int(raw) & 0xFFFFFFFF))
    if nd.vtype == LV_F64:
        var x = Float64(from_bits=UInt64(raw))
        var f = x.cast[DType.float32]()
        if f - f != 0.0 and x - x == 0.0:                    # finite in, infinite out
            raise Error("column `" + nd.name + "`: row " + String(row) + " holds " + String(x) +
                        ", past float32's range (a VECTOR holds float32 values)")
        return f
    if nd.vtype == LV_I32:
        if _is_unsigned(nd.leaf):
            return (raw & 0xFFFFFFFF).cast[DType.float32]()
        return _wrap32(raw).cast[DType.float32]()
    if _is_unsigned(nd.leaf):
        return UInt64(raw).cast[DType.float32]()
    return raw.cast[DType.float32]()


def _exact_value(nd: _Nested, raw: Int64, row: Int) raises -> Float64:
    """F-229 review (read_parquet_exact): one list value exactly, as float64 (float32 and float64 keep their value; integers past 2^53
    in magnitude raise: float64 would round them)."""
    if nd.vtype == LV_F32:
        return Float64(Float32(from_bits=UInt32(Int(raw) & 0xFFFFFFFF)))
    if nd.vtype == LV_F64:
        return Float64(from_bits=UInt64(raw))
    var v: Int64
    if nd.vtype == LV_I32:
        v = (raw & 0xFFFFFFFF) if _is_unsigned(nd.leaf) else _wrap32(raw)
    else:
        v = raw
        if _is_unsigned(nd.leaf) and raw < 0:
            raise Error("column `" + nd.name + "`: row " + String(row) + " holds an unsigned value past 2^63")
    if v > 9007199254740992 or v < -9007199254740992:
        raise Error("column `" + nd.name + "`: row " + String(row) + " holds " + String(v) + ", past 2^53 (not exact as float64)")
    return Float64(v)


def _all_levels(mut c: _Bytes, width: Int, count: Int, want: Int) raises -> Bool:
    """Whether the next `count` levels are all `want`."""
    var seen = 0
    while seen < count:
        var h = c.small()
        var left = count - seen
        if h & 1 == 1:
            var take = left if (h >> 1) >= (left + 7) // 8 else (h >> 1) * 8
            var got = List[Int64]()
            _unpack(c, width, take, got)
            for i in range(take):
                if Int(got[i]) != want:
                    return False
            seen += take
        else:
            if Int(c.le((width + 7) // 8)) != want:
                return False
            seen += min(h >> 1, left)
    return True


def _dense_rows(var reps: _Bytes, var defs: _Bytes, dw: Int, nvals: Int, nd: _Nested, known: Int) -> Int:
    """The rows' length when a page's levels say: whole rows, all as long (`known` values, 0: as the first), no NULL. 0: anything else."""
    try:
        if not _all_levels(defs, dw, nvals, nd.max_def):
            return 0
        var bits = List[UInt8](length=(nvals + 7) // 8, fill=0)         # bit i: value i goes on with its row
        var b = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(bits.unsafe_ptr()))
        _levels_to_bits(reps, nvals, b)
        var dim = known
        if dim == 0:
            dim = 1
            while dim < nvals and _get_bit(b, dim):
                dim += 1
        var ok = dim <= VECTOR_MAX_DIM and nvals % dim == 0 and nvals - _count_bits(b, nvals) == nvals // dim
        for r in range(nvals // dim if ok else 0):
            ok = ok and not _get_bit(b, r * dim)
        _ = bits^
        return dim if ok else 0
    except:
        return 0


def _dense_values(var c: _Bytes, nvals: Int, encoding: Int, dict: List[Int64], nd: _Nested, dst: Pointer[Float32, MutAnyOrigin]) -> Bool:
    """A page's `nvals` floats into `dst`. False: one of them is wrong (`dst` holds anything)."""
    try:
        if nd.vtype == LV_F32 and encoding == ENC_PLAIN:
            c.need(4 * nvals)
            _ = external_call["memcpy", Int](Int(dst), c.base + c.pos, 4 * nvals)
            return True
        var raw = List[Int64](unsafe_uninit_length=nvals)
        var rp = ptr_at[Pointer[Int64, MutAnyOrigin]](Int(raw.unsafe_ptr()))
        if encoding == ENC_PLAIN:
            c.need(8 * nvals)
            _ = external_call["memcpy", Int](Int(rp), c.base + c.pos, 8 * nvals)
        else:
            _dict_into(c, nd.leaf, dict, nvals, rp)
        var ok = True
        if nd.vtype == LV_F32:
            var out = ptr_at[Pointer[Int32, MutAnyOrigin]](Int(dst))
            for i in range(nvals):
                out[i] = rp[i].cast[DType.int32]()
        else:
            for i in range(nvals):
                var x = Float64(from_bits=UInt64(rp[i]))
                var f = x.cast[DType.float32]()
                ok = ok and not (f - f != 0.0 and x - x == 0.0)      # (`_list_value`: finite in, infinite out)
                dst[i] = f
        _ = raw^
        return ok
    except:
        return False


def _dense_page(reps: _Bytes, defs: _Bytes, c: _Bytes, dw: Int, nvals: Int, encoding: Int, dict: List[Int64], nd: _Nested,
                mut col: Column, mut st: _VecState) raises -> Int:
    """The common page of a VECTOR column of floats in one go (F-284): whole rows, all as long, no NULL. Returns the rows it read, or -1 with
    nothing changed but the row before them closed: the page is something else, or wrong, and is read value by value, which names what is wrong."""
    if nd.max_rep != 1 or nd.max_def < 1 or nd.exact or nvals < 1 or (nd.vtype != LV_F32 and nd.vtype != LV_F64):
        return -1
    if encoding != ENC_PLAIN and encoding != ENC_RLE_DICTIONARY and encoding != ENC_PLAIN_DICTIONARY:
        return -1
    if encoding == ENC_PLAIN and nvals > (c.n - c.pos) // (4 if nd.vtype == LV_F32 else 8):
        return -1                                            # fewer bytes than the levels claim: before any room is made for them
    var dim = _dense_rows(reps.copy(), defs.copy(), dw, nvals, nd, st.dim if st.dim > 0 else nd.dim)
    if dim == 0:
        return -1
    _close_row(col, nd, st)
    if st.dim != dim and (st.dim != 0 or st.pending_nulls > 0):
        return -1
    var at = len(col.vecs)
    if at + nvals > col.vecs.capacity():
        col.vecs.reserve(max(at + nvals, 2 * col.vecs.capacity()))
    col.vecs.resize(unsafe_uninit_length=at + nvals)
    if not _dense_values(c.copy(), nvals, encoding, dict, nd, ptr_at[Pointer[Float32, MutAnyOrigin]](Int(col.vecs.unsafe_ptr() + at))):
        col.vecs.resize(at, 0)
        return -1
    st.cur.clear()                                           # the last row stays open: the next page may go on with it
    for i in range(at + nvals - dim, at + nvals):
        st.cur.append(col.vecs[i])
    col.vecs.resize(at + nvals - dim, 0)
    var n = nvals // dim
    if n > 1:
        st.dim = dim
        var first = col.row_count()
        var slots = ptr_at[Pointer[Int64, MutAnyOrigin]](col.begin_dense_i64(n - 1))
        for i in range(n - 1):
            slots[i] = 0
        col.finish_dense_i64(first, n - 1)
    st.open = True
    st.cur_null = False
    st.bare = False
    st.row += n
    return n


def _read_vector_chunk(base: Int, n: Int, meta: _ChunkMeta, nd: _Nested, mut col: Column, mut st: _VecState) raises -> Int:
    """Decodes one column chunk of a list column (VECTOR, or TEXT for strings) into `col` (rows appended); returns the rows it held."""
    var pos = meta.dict_off if meta.dict_off > 0 and meta.dict_off < meta.data_off else meta.data_off
    var done = 0
    var rows = 0
    var dict = List[Int64]()                                 # the dictionary's raw values (numbers) ...
    var dict_words = List[String]()                          # ... or its strings
    var text = nd.vtype == LV_TEXT
    var width = 4 if nd.vtype == LV_F32 or nd.vtype == LV_I32 else 8
    var rw = _bit_width(nd.max_rep)
    var dw = _bit_width(nd.max_def)
    if meta.values < 0:
        raise Error("column `" + nd.name + "`: a column chunk has a negative value count (corrupt file)")
    _check_claim("column `" + nd.name + "`", meta.values, 2)     # (its levels are decoded a page at a time, sized by the page's count)
    while done < meta.values:
        if pos <= 0 or pos >= n:
            raise Error("column `" + nd.name + "`: a page offset is outside the file (corrupt file)")
        var h = ThriftReader(base + pos, n - pos)
        var ptype = -1
        var usize = 0
        var csize = 0
        var nvals = 0
        var encoding = 0
        var def_enc = ENC_RLE
        var rep_enc = ENC_RLE
        var def_len = 0
        var rep_len = 0
        var v2 = False
        var v2_compressed = True
        while True:
            var f = h.field()
            if f[1] == T_STOP:
                break
            if f[0] == 1 and f[1] == T_I32:
                ptype = Int(h.zigzag())
            elif f[0] == 2 and f[1] == T_I32:
                usize = Int(h.zigzag())
            elif f[0] == 3 and f[1] == T_I32:
                csize = Int(h.zigzag())
            elif (f[0] == 5 or f[0] == 7 or f[0] == 8) and f[1] == T_STRUCT:
                v2 = f[0] == 8
                h.enter()
                while True:
                    var g = h.field()
                    if g[1] == T_STOP:
                        break
                    if g[0] == 1 and g[1] == T_I32:
                        nvals = Int(h.zigzag())
                    elif f[0] != 8 and g[0] == 2 and g[1] == T_I32:
                        encoding = Int(h.zigzag())
                    elif f[0] == 5 and g[0] == 3 and g[1] == T_I32:
                        def_enc = Int(h.zigzag())
                    elif f[0] == 5 and g[0] == 4 and g[1] == T_I32:
                        rep_enc = Int(h.zigzag())
                    elif f[0] == 8 and g[0] == 4 and g[1] == T_I32:
                        encoding = Int(h.zigzag())
                    elif f[0] == 8 and g[0] == 5 and g[1] == T_I32:
                        def_len = Int(h.zigzag())
                    elif f[0] == 8 and g[0] == 6 and g[1] == T_I32:
                        rep_len = Int(h.zigzag())
                    elif f[0] == 8 and (g[1] == T_TRUE or g[1] == T_FALSE) and g[0] == 7:
                        v2_compressed = g[1] == T_TRUE
                    else:
                        h.skip(g[1])
                h.leave()
            else:
                h.skip(f[1])
        var body_at = pos + h.pos
        if csize < 0 or usize < 0 or nvals < 0 or nvals > INT32_MAX:
            raise Error("column `" + nd.name + "`: a page header has a negative size or count (corrupt file)")
        if csize > n - body_at:
            raise Error("column `" + nd.name + "`: a page runs past the end of the file (corrupt file)")
        pos = body_at + csize
        if ptype == PAGE_DICTIONARY:
            if nvals > usize // (4 if text else width):
                raise Error("column `" + nd.name + "`: a dictionary page holds more values than its bytes can (corrupt file)")
            var page = List[UInt8]()
            var c = _Bytes(_page_bytes(meta.codec, base + body_at, csize, usize, page), usize)
            if text:
                dict_words = List[String](capacity=nvals)
                for _ in range(nvals):
                    dict_words.append(_plain_word(c, nd))
            else:
                c.need(width * nvals)
                dict = List[Int64](length=nvals, fill=0)
                for i in range(nvals):
                    dict[i] = c.le(width)
            _ = page^
            continue
        if ptype != PAGE_DATA and ptype != PAGE_DATA_V2:
            continue
        if nvals > meta.values - done:
            raise Error("column `" + nd.name + "`: a page holds more values than its column chunk (corrupt file)")
        var owner = List[UInt8]()
        var reps = List[Int64]()
        var defs = List[Int64]()
        var c: _Bytes
        var rc = _Bytes(0, 0)                                # where the levels are
        var dc = _Bytes(0, 0)
        if v2:
            if rep_len < 0 or def_len < 0 or rep_len > csize - def_len or rep_len + def_len > usize:
                raise Error("column `" + nd.name + "`: the levels are longer than their page (corrupt file)")
            rc = _Bytes(base + body_at, rep_len)
            dc = _Bytes(base + body_at + rep_len, def_len)
            var lv = rep_len + def_len
            var at = _page_bytes(meta.codec if v2_compressed else UNCOMPRESSED, base + body_at + lv, csize - lv, usize - lv, owner)
            c = _Bytes(at, usize - lv)
        else:
            var at = _page_bytes(meta.codec, base + body_at, csize, usize, owner)
            c = _Bytes(at, usize)
            if nd.max_rep > 0:
                if rep_enc != ENC_RLE:
                    raise Error("column `" + nd.name + "`: repetition levels use encoding " + String(rep_enc) + ", not supported")
                var ln = Int(c.le(4)) & 0xFFFFFFFF
                c.need(ln)
                rc = _Bytes(c.base + c.pos, ln)
                c.pos += ln
            if nd.max_def > 0:
                if def_enc != ENC_RLE:
                    raise Error("column `" + nd.name + "`: definition levels use encoding " + String(def_enc) + ", not supported")
                var ln = Int(c.le(4)) & 0xFFFFFFFF
                c.need(ln)
                dc = _Bytes(c.base + c.pos, ln)
                c.pos += ln
        if not text:
            var whole = _dense_page(rc, dc, c, dw, nvals, encoding, dict, nd, col, st)
            if whole >= 0:
                rows += whole
                done += nvals
                _ = owner^
                continue
        if nd.max_rep > 0:
            _rle_hybrid(rc, rw, nvals, reps)
        if nd.max_def > 0:
            _rle_hybrid(dc, dw, nvals, defs)
        var present = 0
        for i in range(nvals):
            if nd.max_def == 0 or Int(defs[i]) == nd.max_def:
                present += 1
        var vals = List[Int64]()                             # the present values, raw (numbers) ...
        var words = List[String]()                           # ... or as strings
        if text:
            if encoding == ENC_PLAIN:
                words = List[String](capacity=present)
                for _ in range(present):
                    words.append(_plain_word(c, nd))
            elif encoding == ENC_RLE_DICTIONARY or encoding == ENC_PLAIN_DICTIONARY:
                if present > 0:
                    var w = c.byte()
                    var idx = List[Int64]()
                    _rle_hybrid(c, w, present, idx)
                    words = List[String](capacity=present)
                    for i in range(present):
                        var k = Int(idx[i])
                        if k < 0 or k >= len(dict_words):
                            raise Error("column `" + nd.name + "`: a dictionary index past its dictionary (corrupt file)")
                        words.append(dict_words[k])
            else:
                raise Error("column `" + nd.name + "`: strings use encoding " + String(encoding) + ", not supported")
        elif encoding == ENC_PLAIN:
            c.need(width * present)
            vals = List[Int64](length=present, fill=0)
            for i in range(present):
                vals[i] = c.le(width)
        elif encoding == ENC_RLE_DICTIONARY or encoding == ENC_PLAIN_DICTIONARY:
            if present > 0:
                var w = c.byte()
                var idx = List[Int64]()
                _rle_hybrid(c, w, present, idx)
                vals = List[Int64](length=present, fill=0)
                for i in range(present):
                    var k = Int(idx[i])
                    if k < 0 or k >= len(dict):
                        raise Error("column `" + nd.name + "`: a dictionary index past its dictionary (corrupt file)")
                    vals[i] = dict[k]
        elif encoding == ENC_BYTE_STREAM_SPLIT:
            c.need(width * present)
            vals = List[Int64](length=present, fill=0)
            for i in range(present):
                var u = UInt64(0)
                for b in range(width):
                    u |= UInt64(c.at(c.pos + b * present + i)) << UInt64(8 * b)
                vals[i] = Int64(u)
            c.pos += width * present
        elif encoding == ENC_DELTA_BINARY_PACKED and (nd.vtype == LV_I32 or nd.vtype == LV_I64):
            if present > 0:
                var got = _delta_binary_packed(c, nd.vtype == LV_I32, present, vals)
                if got != present:
                    raise Error("column `" + nd.name + "`: a page holds " + String(got) + " delta values, its levels say " + String(present) + " (corrupt file)")
        else:
            raise Error("column `" + nd.name + "`: values use encoding " + String(encoding) + ", not supported")
        var vi = 0
        for i in range(nvals):
            var r = Int(reps[i]) if nd.max_rep > 0 else 0
            var d = Int(defs[i]) if nd.max_def > 0 else nd.max_def
            if r < 0 or r > nd.max_rep or d < 0 or d > nd.max_def:
                raise Error("column `" + nd.name + "`: a level past the schema's (corrupt file)")
            if r == 0:                                       # a new row
                _close_row(col, nd, st)
                st.open = True
                st.row += 1
                st.cur_null = d < nd.def_at_rep - 1
                st.bare = d < nd.def_at_rep
                rows += 1
            elif not st.open:
                raise Error("column `" + nd.name + "`: a page starts inside a row (corrupt file)")
            elif st.bare or d < nd.def_at_rep:
                raise Error("column `" + nd.name + "`: a NULL or empty list goes on past its first entry (corrupt file)")
            if d == nd.max_def:
                if text:
                    st.words.append(words[vi])
                else:
                    if len(st.cur) == VECTOR_MAX_DIM:        # (stop before holding a row no VECTOR takes)
                        raise Error("column `" + nd.name + "`: row " + String(st.row) + " holds more than " + String(VECTOR_MAX_DIM) +
                                    " values, more than a VECTOR takes (" + String(VECTOR_MAX_DIM) + ")")
                    if nd.exact:
                        var x = _exact_value(nd, vals[vi], st.row)
                        st.cur64.append(x)
                        st.cur.append(Float32(x))
                    else:
                        st.cur.append(_list_value(nd, vals[vi], st.row))
                vi += 1
            elif d >= nd.def_at_rep:
                if text and nd.gaps:
                    st.missing += 1
                    continue
                if text:
                    raise Error("column `" + nd.name + "`: row " + String(st.row) + " holds a NULL string inside its list")
                raise Error("column `" + nd.name + "`: row " + String(st.row) + " holds a NULL value inside a vector: a VECTOR's values are never NULL")
        _ = owner^
        done += nvals
    _close_row(col, nd, st)                                  # a row never goes on in the next row group
    return rows


def _plain_word(mut c: _Bytes, nd: _Nested) raises -> String:
    """One PLAIN BYTE_ARRAY value (a 4-byte length, then the bytes) as a string; it must be UTF-8."""
    var ln = Int(c.le(4)) & 0xFFFFFFFF
    c.need(ln)
    if not _valid_utf8(c.base + c.pos, ln):
        raise Error("column `" + nd.name + "` holds a string that is not UTF-8")
    var b = List[UInt8](capacity=ln)
    for k in range(ln):
        b.append(UInt8(c.at(c.pos + k)))
    c.pos += ln
    return String(unsafe_from_utf8=Span(b))


def _schema_table(path: String, leaves: List[_Leaf], mut cols: List[_Leaf]) raises -> Table:
    """An empty table with the file's columns (a flat schema: a root, then one element per column); `cols` gets
    their leaves."""
    if len(leaves) == 0:
        raise Error("`" + path + "`: the Parquet schema is empty")
    var t = Table.empty()
    for i in range(1, len(leaves)):
        if leaves[i].children > 0 or leaves[i].repetition == REPEATED:
            var plan = _plan_columns(path, leaves, List[String](), List[Int]())       # (raises for what read_parquet refuses too)
            raise Error("column `" + leaves[i].name + "` is a list (read as VECTOR, or TEXT for one string a row): scan_parquet does not stream VECTOR columns or lists yet; read the file with read_parquet")
        var k = _kind_of(leaves[i])
        _ = t.add_column(leaves[i].name, k[0], scale=k[1])
        cols.append(leaves[i].copy())
    return t^


@fieldwise_init
struct _Footer(Movable):
    var leaves: List[_Leaf]
    var groups: List[List[_ChunkMeta]]
    var sorting: List[List[Int]]     # F-249: per row group, ascending sorting_columns prefix (chunk indices)
    var omx: String
    var extra: List[String]          # the other key-value metadata, key then value (not "omx", not Arrow's schema)
    var arrow: String                # F-224: the `ARROW:schema` value ("" when the file has none): it states fixed-size lists' sizes


def _read_footer(mut r: ThriftReader) raises -> _Footer:
    """The schema, the row groups' chunk metadata and the "omx" metadata from a Parquet footer."""
    var leaves = List[_Leaf]()
    var groups = List[List[_ChunkMeta]]()
    var sorting = List[List[Int]]()
    var omx = String("")
    var extra = List[String]()
    var arrow = String("")
    while True:
        var f = r.field()
        if f[1] == T_STOP:
            break
        if f[0] == 2 and f[1] == T_LIST:                # schema
            var h = r.list_header()
            for _ in range(h[1]):
                leaves.append(_read_schema_element(r))
        elif f[0] == 4 and f[1] == T_LIST:              # row groups
            var h = r.list_header()
            for _ in range(h[1]):
                var sc = List[Int]()
                groups.append(_read_row_group(r, sc))
                sorting.append(sc^)
        elif f[0] == 5 and f[1] == T_LIST:              # key-value metadata
            var h = r.list_header()
            for _ in range(h[1]):
                r.enter()
                var key = String("")
                var value = String("")
                while True:
                    var g = r.field()
                    if g[1] == T_STOP:
                        break
                    if g[0] == 1 and g[1] == T_BINARY:
                        key = r.binary()
                    elif g[0] == 2 and g[1] == T_BINARY:
                        value = r.binary()
                    else:
                        r.skip(g[1])
                r.leave()
                if key == "omx":
                    omx = value
                elif key == "ARROW:schema":
                    arrow = value
                else:              # it describes the source's types, which a saved file does not keep
                    extra.append(key)
                    extra.append(value)
        else:
            r.skip(f[1])

    return _Footer(leaves^, groups^, sorting^, omx^, extra^, arrow^)


def _read_schema_element(mut r: ThriftReader) raises -> _Leaf:
    var leaf = _Leaf("", -1, 0, REQUIRED, -1, 0, 0, -1, 0, 0, False, False)
    r.enter()
    while True:
        var f = r.field()
        if f[1] == T_STOP:
            break
        if f[0] == 1 and f[1] == T_I32:
            leaf.ptype = Int(r.zigzag())
        elif f[0] == 2 and f[1] == T_I32:
            leaf.type_length = Int(r.zigzag())
        elif f[0] == 3 and f[1] == T_I32:
            leaf.repetition = Int(r.zigzag())
        elif f[0] == 4 and f[1] == T_BINARY:
            leaf.name = r.binary()
        elif f[0] == 5 and f[1] == T_I32:
            leaf.children = Int(r.zigzag())
        elif f[0] == 6 and f[1] == T_I32:
            leaf.converted = Int(r.zigzag())
        elif f[0] == 7 and f[1] == T_I32:
            leaf.scale = Int(r.zigzag())
        elif f[0] == 8 and f[1] == T_I32:
            leaf.precision = Int(r.zigzag())
        elif f[0] == 10 and f[1] == T_STRUCT:            # LogicalType: a union, one field set
            r.enter()
            while True:
                var u = r.field()
                if u[1] == T_STOP:
                    break
                leaf.logical = u[0]
                if u[0] == 5 and u[1] == T_STRUCT:       # DECIMAL(scale, precision)
                    r.enter()
                    while True:
                        var d = r.field()
                        if d[1] == T_STOP:
                            break
                        if d[0] == 1 and d[1] == T_I32:
                            leaf.scale = Int(r.zigzag())
                        elif d[0] == 2 and d[1] == T_I32:
                            leaf.precision = Int(r.zigzag())
                        else:
                            r.skip(d[1])
                    r.leave()
                elif u[0] == 10 and u[1] == T_STRUCT:    # INTEGER(bitWidth, isSigned)
                    r.enter()
                    while True:
                        var d = r.field()
                        if d[1] == T_STOP:
                            break
                        if d[0] == 2 and (d[1] == T_TRUE or d[1] == T_FALSE):
                            leaf.unsigned = d[1] == T_FALSE
                        else:
                            r.skip(d[1])
                    r.leave()
                elif u[0] == 8 and u[1] == T_STRUCT:     # TIMESTAMP(isAdjustedToUTC, unit)
                    r.enter()
                    while True:
                        var d = r.field()
                        if d[1] == T_STOP:
                            break
                        if d[0] == 1 and (d[1] == T_TRUE or d[1] == T_FALSE):
                            leaf.ts_utc = d[1] == T_TRUE
                        elif d[0] == 2 and d[1] == T_STRUCT:   # TimeUnit: MILLIS 1, MICROS 2, NANOS 3
                            r.enter()
                            while True:
                                var tu = r.field()
                                if tu[1] == T_STOP:
                                    break
                                leaf.ts_unit = tu[0]
                                r.skip(tu[1])
                            r.leave()
                        else:
                            r.skip(d[1])
                    r.leave()
                else:
                    r.skip(u[1])
            r.leave()
        else:
            r.skip(f[1])
    r.leave()
    if leaf.logical != 8 and (leaf.converted == CT_TIMESTAMP_MILLIS or leaf.converted == CT_TIMESTAMP_MICROS):
        leaf.ts_utc = True
    return leaf^


def _read_row_group(mut r: ThriftReader, mut sorting: List[Int]) raises -> List[_ChunkMeta]:
    var chunks = List[_ChunkMeta]()
    var group_rows = -1
    var keep_sorting = True
    r.enter()
    while True:
        var f = r.field()
        if f[1] == T_STOP:
            break
        if f[0] == 1 and f[1] == T_LIST:
            var h = r.list_header()
            for _ in range(h[1]):
                var meta = _ChunkMeta(-1, 0, 0, -1, -1, 0, -1, -1, 0, 0, 0, 0, 0)
                r.enter()
                while True:
                    var g = r.field()
                    if g[1] == T_STOP:
                        break
                    if g[0] == 1 and g[1] == T_BINARY:
                        raise Error("a Parquet column chunk lives in another file: not supported")
                    if g[0] == 3 and g[1] == T_STRUCT:   # ColumnMetaData
                        r.enter()
                        while True:
                            var m = r.field()
                            if m[1] == T_STOP:
                                break
                            if m[0] == 1 and m[1] == T_I32:
                                meta.ptype = Int(r.zigzag())
                            elif m[0] == 4 and m[1] == T_I32:
                                meta.codec = Int(r.zigzag())
                            elif m[0] == 5 and m[1] == T_I64:
                                meta.values = Int(r.zigzag())
                            elif m[0] == 7 and m[1] == T_I64:
                                meta.size = Int(r.zigzag())
                            elif m[0] == 9 and m[1] == T_I64:
                                meta.data_off = Int(r.zigzag())
                            elif m[0] == 11 and m[1] == T_I64:
                                meta.dict_off = Int(r.zigzag())
                            elif m[0] == 12 and m[1] == T_STRUCT:      # Statistics (F-150: ranges and null counts for the planner)
                                r.enter()
                                var lo5 = (0, Int64(0), Int64(0))
                                var hi5 = (0, Int64(0), Int64(0))
                                while True:
                                    var st = r.field()
                                    if st[1] == T_STOP:
                                        break
                                    if st[0] == 3 and st[1] == T_I64:
                                        meta.nulls = Int(r.zigzag())
                                    elif st[0] == 5 and st[1] == T_BINARY:
                                        hi5 = r.raw_value()
                                    elif st[0] == 6 and st[1] == T_BINARY:
                                        lo5 = r.raw_value()
                                    else:
                                        r.skip(st[1])
                                r.leave()
                                if lo5[0] == hi5[0] and lo5[0] > 0 and lo5[0] <= 8:
                                    meta.stat_n = lo5[0]
                                    meta.min_le = lo5[1]
                                    meta.max_le = hi5[1]
                                    meta.min_be = lo5[2]
                                    meta.max_be = hi5[2]
                            else:
                                r.skip(m[1])
                        r.leave()
                    else:
                        r.skip(g[1])
                r.leave()
                chunks.append(meta^)
        elif f[0] == 3 and f[1] == T_I64:
            group_rows = Int(r.zigzag())
        elif f[0] == 4 and f[1] == T_LIST:               # sorting_columns (F-249)
            var h = r.list_header()
            for _ in range(h[1]):
                r.enter()
                var col_idx = -1
                var desc = False
                while True:
                    var sc = r.field()
                    if sc[1] == T_STOP:
                        break
                    if sc[0] == 1 and sc[1] == T_I32:
                        col_idx = Int(r.zigzag())
                    elif sc[0] == 2 and (sc[1] == T_TRUE or sc[1] == T_FALSE):
                        desc = sc[1] == T_TRUE
                    else:
                        r.skip(sc[1])
                r.leave()
                if keep_sorting and col_idx >= 0 and not desc:
                    sorting.append(col_idx)
                else:
                    keep_sorting = False
        else:
            r.skip(f[1])
    for i in range(len(chunks)):
        chunks[i].group_rows = group_rows
    r.leave()
    return chunks^


# ── decoding a row group: pages in bulk, in parallel (F-141) ─────────────────────────────────────────
#
# A row group's chunks (one per column read) are decoded in three steps:
#   1. walk: the page headers of every chunk, serially (cheap). A dictionary page is decoded here (its words become
#      the file-wide codes, or are added to the table's own dictionary for `read_parquet`), a data page becomes a
#      `_Page` job that knows its first row. The columns are then sized once, from the rows the pages add up to.
#   2. TEXT pages that must ADD words to a table (PLAIN text under `read_parquet`) are decoded now, in file order,
#      because adding words mutates the table.
#   3. every other page is decoded in parallel straight into its slice of the column: decompress, unpack the
#      definition levels into the page's validity bits, write the values (a PLAIN int64 is a copy, an int32 one
#      widening loop, dictionary indices are gathered into codes in the same loop that unpacks them), spread the
#      values over the null rows. The pages' validity bits are then merged into the column's bitmap in page order.
# Nothing in the parallel step mutates shared state: a page only writes its own rows and its own `_Page` record.

struct _Misses(Copyable, Movable):
    """A text page decoded in parallel against a frozen word index: the words it missed (F-142)."""
    var at: List[Int]                # address, length and hash of each distinct missed word, in page order
    var n: List[Int]
    var h: List[UInt64]
    var code: List[Int]              # their codes, given in file order by the serial phase
    var slots: List[Int32]           # a table over them (one entry per distinct word of the page)
    var canon: List[Int]             # (big columns) per miss: page << 32 | miss number of the first page that missed the word

    def __init__(out self):
        self.at = List[Int]()
        self.n = List[Int]()
        self.h = List[UInt64]()
        self.code = List[Int]()
        self.slots = List[Int32]()
        self.canon = List[Int]()


struct _Slices(Copyable, Movable):
    """A big page decoded in slices by row range (F-145): the value stream, and per slice its first non-null value, its
    row, its offset in the stream and, in a bit-packed run entered mid-way, the groups of 8 still to read."""
    var base: Int                    # the value stream: base address, size, bit width or value width
    var end: Int
    var width: Int
    var v: List[Int]
    var row: List[Int]
    var pos: List[Int]
    var pend: List[Int]
    var skip: List[Int]              # values to drop from the start of the entry point (a cut inside a run)
    var next: Int                    # the slice a block reader decodes next
    var err: List[String]

    def __init__(out self):
        self.base = 0
        self.end = 0
        self.width = 0
        self.v = List[Int]()
        self.row = List[Int]()
        self.pos = List[Int]()
        self.pend = List[Int]()
        self.skip = List[Int]()
        self.next = 0
        self.err = List[String]()


struct _Page(Copyable, Movable):
    var addr: Int                    # the page body (compressed) in the file or its mapping
    var foff: Int                    # and its offset in the file
    var csize: Int
    var usize: Int
    var nvals: Int
    var encoding: Int
    var v2: Bool
    var def_len: Int
    var def_enc: Int
    var v2_compressed: Bool
    var ctx: Int                     # its chunk's `_Ctx`
    var row: Int                     # its first row in the output column
    var is_dict: Bool                # a dictionary page: decoded into its chunk's `_Ctx.dict` in the first parallel round
    var defer: Bool                  # PLAIN text that may add words: misses are recorded, and coded in file order afterwards
    var split: Bool                  # a big page decoded in slices by row range (prepared, then one job per slice)
    var whole: Bool                  # a block reader decodes the whole page at once (an encoding it cannot cut)
    var values: List[Int64]          # ... into this, from which its blocks are copied
    var present: Int                 # non-null values (set when the page is opened)
    var nulls: Int
    var bits: List[UInt8]            # validity bits of its rows (an OPTIONAL column with nulls on this page)
    var err: String
    var keep: List[UInt8]            # the decompressed page, kept while its missed words / slices are read
    var miss: _Misses
    var sl: _Slices

    def __init__(out self, addr: Int, csize: Int, usize: Int, nvals: Int, encoding: Int, v2: Bool, def_len: Int,
                 def_enc: Int, v2_compressed: Bool, ctx: Int, row: Int, is_dict: Bool = False, defer: Bool = False,
                 foff: Int = 0):
        self.addr = addr
        self.foff = foff
        self.csize = csize
        self.usize = usize
        self.nvals = nvals
        self.encoding = encoding
        self.v2 = v2
        self.def_len = def_len
        self.def_enc = def_enc
        self.v2_compressed = v2_compressed
        self.ctx = ctx
        self.row = row
        self.is_dict = is_dict
        self.defer = defer
        self.split = False
        self.whole = False
        self.values = List[Int64]()
        self.present = 0
        self.nulls = 0
        self.bits = List[UInt8]()
        self.err = String()
        self.keep = List[UInt8]()
        self.miss = _Misses()
        self.sl = _Slices()


@fieldwise_init
struct _Ctx(Copyable, Movable):
    var leaf: Int                    # index into the leaves
    var col: Int                     # the output column
    var codec: Int
    var optional: Bool
    var widx: Int                    # address of the TEXT column's `_WordIndex` (0 for other kinds)
    var add: Bool                    # new words are added to the table (else a word that is missing is a corrupt file)
    var dict: List[Int64]            # the chunk's dictionary page as stored values (file-wide codes for TEXT)
    var row0: Int                    # the chunk's first row in the output column
    var dict_seen: Bool              # its dictionary page was read (a second one is a corrupt file)


struct _WordIndex(Movable):
    """A TEXT column's words by their bytes: an open-addressing table over the words of the table's `Column` (found by
    its address), so a value that is already a word is found without making a String. Reads are safe from many
    threads; `insert` runs on the calling thread only."""
    var col: Int                     # address of the table's TEXT Column (its `words` hold the bytes)
    var slots: List[Int32]           # -1 empty, else a code
    var hashes: List[UInt64]         # by code
    var mask: Int

    def __init__(out self):
        self.col = 0
        self.slots = List[Int32](length=1024, fill=-1)
        self.hashes = List[UInt64]()
        self.mask = 1023

    def find(self, p: Pointer[UInt8, MutAnyOrigin], n: Int, h: UInt64) -> Int:
        var words = ptr_at[Pointer[Column, MutAnyOrigin]](self.col)[].dict[].words.unsafe_ptr()
        var i = Int(h) & self.mask
        while True:
            var code = Int(self.slots[i])
            if code < 0:
                return -1
            if self.hashes[code] == h and words[code].byte_length() == n:
                var q = words[code].unsafe_ptr()    # lifetime: ok (`words` points into the column, which the table owns)
                var same = True
                for k in range(n):
                    if q[k] != p[k]:
                        same = False
                        break
                if same:
                    return code
            i = (i + 1) & self.mask

    def insert(mut self, h: UInt64, code: Int):
        if code >= len(self.hashes):
            self.hashes.append(h)
        if (len(self.hashes) + 1) * 2 > len(self.slots):         # load factor 1/2: double and re-place every code
            var size = len(self.slots) * 2
            self.slots = List[Int32](length=size, fill=-1)
            self.mask = size - 1
            for c in range(len(self.hashes)):
                var j = Int(self.hashes[c]) & self.mask
                while self.slots[j] >= 0:
                    j = (j + 1) & self.mask
                self.slots[j] = Int32(c)
            return
        var j = Int(h) & self.mask
        while self.slots[j] >= 0:
            j = (j + 1) & self.mask
        self.slots[j] = Int32(code)


def _hash_bytes(p: Pointer[UInt8, MutAnyOrigin], n: Int) -> UInt64:
    var h = UInt64(0x9E3779B97F4A7C15) ^ UInt64(n)
    var i = 0
    while i + 8 <= n:
        h = (h ^ (p + i).unsafe_bitcast[UInt64]().unsafe_load[alignment=1]()) * UInt64(0xFF51AFD7ED558CCD)
        h ^= h >> 32
        i += 8
    var tail: UInt64 = 0
    var k = 0
    while i < n:
        tail |= UInt64(p[i]) << UInt64(8 * k)
        i += 1
        k += 1
    h = (h ^ tail) * UInt64(0xC4CEB9FE1A85EC53)
    h ^= h >> 29
    return h


def _get_bit(p: Pointer[UInt8, MutAnyOrigin], i: Int) -> Bool:
    return (p[i >> 3] >> UInt8(i & 7)) & 1 == 1


def _assign_bits(dst: Pointer[UInt8, MutAnyOrigin], pos: Int, src: Pointer[UInt8, MutAnyOrigin], nbits: Int):
    """dst bits [pos, pos + nbits) = src bits [0, nbits) (least significant bit first, both)."""
    var i = 0
    while i < nbits and (pos + i) & 7 != 0:
        var m = UInt8(1) << UInt8((pos + i) & 7)
        if _get_bit(src, i):
            dst[(pos + i) >> 3] |= m
        else:
            dst[(pos + i) >> 3] &= ~m
        i += 1
    while i + 8 <= nbits:
        var sb = i >> 3
        var sh = i & 7
        var v = src[sb]
        if sh != 0:
            v = UInt8(((UInt16(src[sb]) | (UInt16(src[sb + 1]) << 8)) >> UInt16(sh)) & 0xFF)
        dst[(pos + i) >> 3] = v
        i += 8
    while i < nbits:
        var m = UInt8(1) << UInt8((pos + i) & 7)
        if _get_bit(src, i):
            dst[(pos + i) >> 3] |= m
        else:
            dst[(pos + i) >> 3] &= ~m
        i += 1


def _copy_bits(dst: Pointer[UInt8, MutAnyOrigin], dpos: Int, src: Pointer[UInt8, MutAnyOrigin], spos: Int, n: Int):
    """dst bits [dpos, dpos + n) = src bits [spos, spos + n)."""
    var i = 0
    while i < n and (spos + i) & 7 != 0:
        var m = UInt8(1) << UInt8((dpos + i) & 7)
        if _get_bit(src, spos + i):
            dst[(dpos + i) >> 3] |= m
        else:
            dst[(dpos + i) >> 3] &= ~m
        i += 1
    if i < n:
        _assign_bits(dst, dpos + i, src + ((spos + i) >> 3), n - i)


def _set_ones(dst: Pointer[UInt8, MutAnyOrigin], pos: Int, count: Int):
    var i = 0
    while i < count and (pos + i) & 7 != 0:
        dst[(pos + i) >> 3] |= UInt8(1) << UInt8((pos + i) & 7)
        i += 1
    while i + 8 <= count:
        dst[(pos + i) >> 3] = 0xFF
        i += 8
    while i < count:
        dst[(pos + i) >> 3] |= UInt8(1) << UInt8((pos + i) & 7)
        i += 1


def _count_bits(p: Pointer[UInt8, MutAnyOrigin], nbits: Int) -> Int:
    var n = 0
    var full = nbits >> 3
    for i in range(full):
        n += Int(pop_count(p[i]))
    if nbits & 7 != 0:
        n += Int(pop_count(p[full] & ((UInt8(1) << UInt8(nbits & 7)) - 1)))
    return n


def _levels_to_bits(mut c: _Bytes, count: Int, bits: Pointer[UInt8, MutAnyOrigin]) raises:
    """`count` definition levels (RLE / bit-packed hybrid, width 1) into `bits`, already zero: bit i set = value i is
    present. A bit-packed run of 1-bit values is a run of bitmap bits; a repeated 1 sets a range."""
    var pos = 0
    while pos < count:
        var h = c.small()
        var left = count - pos
        if h & 1 == 1:
            var groups = h >> 1
            var take = left if groups >= (left + 7) // 8 else groups * 8
            var nbytes = (take + 7) // 8
            c.need(nbytes)
            _assign_bits(bits, pos, ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos), take)
            c.pos += nbytes
            pos += take
        else:
            var v = c.le(1) & 1
            var run = min(h >> 1, left)
            if v == 1:
                _set_ones(bits, pos, run)
            pos += run


def _page_bytes(codec: Int, src: Int, n: Int, size: Int, mut owner: List[UInt8]) raises -> Int:
    """The address of `size` uncompressed bytes: the page itself when it is not compressed, else a decompressed copy
    held in `owner`."""
    if codec == UNCOMPRESSED:
        if n != size or n < 0:
            raise Error("an uncompressed Parquet page has two different sizes (corrupt file)")
        return src
    owner = _decompress(codec, src, n, size)
    return Int(owner.unsafe_ptr())


def _identity(leaf: _Leaf) -> Bool:
    """A plain integer of this leaf is stored as it is (no timestamp unit scaling, no unsigned handling)."""
    return not (_is_timestamp(leaf) and leaf.ts_unit != 3) and not (_is_unsigned(leaf) and leaf.logical != 5 and leaf.converted != CT_DECIMAL)


def _note_miss(mut page: _Page, wp: Pointer[UInt8, MutAnyOrigin], n: Int, h: UInt64) -> Int:
    """A word the frozen index lacks, seen by a page decoded in parallel: one entry per distinct word of the page, in
    first-seen order. Returns the placeholder -1 - (its miss number) for the value."""
    if len(page.miss.slots) == 0:
        page.miss.slots = List[Int32](length=1024, fill=-1)
    var mask = len(page.miss.slots) - 1
    var j = Int(h) & mask
    while True:
        var m = Int(page.miss.slots[j])
        if m < 0:
            break
        if page.miss.h[m] == h and page.miss.n[m] == n:
            var q = ptr_at[Pointer[UInt8, MutAnyOrigin]](page.miss.at[m])
            var same = True
            for k in range(n):
                if q[k] != wp[k]:
                    same = False
                    break
            if same:
                return -1 - m
        j = (j + 1) & mask
    var m = len(page.miss.at)
    page.miss.at.append(Int(wp))
    page.miss.n.append(n)
    page.miss.h.append(h)
    if (m + 1) * 2 > len(page.miss.slots):               # grow at half full and re-place every miss
        var size = len(page.miss.slots) * 2
        page.miss.slots = List[Int32](length=size, fill=-1)
        mask = size - 1
        for i in range(m + 1):
            var k = Int(page.miss.h[i]) & mask
            while page.miss.slots[k] >= 0:
                k = (k + 1) & mask
            page.miss.slots[k] = Int32(i)
    else:
        page.miss.slots[j] = Int32(m)
    return -1 - m


def _plain_into(mut c: _Bytes, leaf: _Leaf, ctx: _Ctx, count: Int, dout: Pointer[Int64, MutAnyOrigin], tbl: Int,
                store: Bool, pg: Int = 0) raises:
    """`count` PLAIN values to dout[0..count). `store` False (a dictionary build): TEXT words are added, nothing written."""
    if count < 0:
        raise Error("column `" + leaf.name + "`: a page has a negative value count (corrupt file)")
    if leaf.ptype == PT_BOOLEAN:
        c.need((count + 7) // 8)
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos)
        for i in range(count):
            dout[i] = Int64((p[i >> 3] >> UInt8(i & 7)) & 1)
        c.pos += (count + 7) // 8
    elif leaf.ptype == PT_INT32:
        if count > (c.n - c.pos) // 4:
            raise Error("a Parquet page ends early (corrupt file)")
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos).unsafe_bitcast[Int32]()
        if _identity(leaf):
            var i = 0
            while i + 4 <= count:
                dout.unsafe_store[width=4, alignment=1](i, (p + i).unsafe_load[width=4, alignment=1]().cast[DType.int64]())
                i += 4
            while i < count:
                dout[i] = Int64((p + i).unsafe_load[alignment=1]())
                i += 1
        else:
            for i in range(count):
                dout[i] = _to_stored(leaf, Int64((p + i).unsafe_load[alignment=1]()))
        c.pos += count * 4
    elif leaf.ptype == PT_INT64:
        if count > (c.n - c.pos) // 8:
            raise Error("a Parquet page ends early (corrupt file)")
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos).unsafe_bitcast[Int64]()
        if _identity(leaf):
            var i = 0
            while i + 4 <= count:
                dout.unsafe_store[width=4, alignment=1](i, (p + i).unsafe_load[width=4, alignment=1]())
                i += 4
            while i < count:
                dout[i] = (p + i).unsafe_load[alignment=1]()
                i += 1
        else:
            for i in range(count):
                dout[i] = _to_stored(leaf, (p + i).unsafe_load[alignment=1]())
        c.pos += count * 8
    elif leaf.ptype == PT_DOUBLE:                         # float64 bits, stored as they are
        if count > (c.n - c.pos) // 8:
            raise Error("a Parquet page ends early (corrupt file)")
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos).unsafe_bitcast[Int64]()
        var i = 0
        while i + 4 <= count:
            dout.unsafe_store[width=4, alignment=1](i, (p + i).unsafe_load[width=4, alignment=1]())
            i += 4
        while i < count:
            dout[i] = (p + i).unsafe_load[alignment=1]()
            i += 1
        c.pos += count * 8
    elif leaf.ptype == PT_FLOAT:                          # widened to float64 (exact), stored as its bits
        if count > (c.n - c.pos) // 4:
            raise Error("a Parquet page ends early (corrupt file)")
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos).unsafe_bitcast[Float32]()
        var q = ptr_at[Pointer[Float64, MutAnyOrigin]](Int(dout))
        for i in range(count):
            q[i] = Float64((p + i).unsafe_load[alignment=1]())
        c.pos += count * 4
    elif leaf.ptype == PT_BYTE_ARRAY:
        for i in range(count):
            var n = Int(c.le(4)) & 0xFFFFFFFF
            c.need(n)
            if not _valid_utf8(c.base + c.pos, n):
                raise Error("column `" + leaf.name + "`: a text value is not valid UTF-8")
            var wp = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos)
            c.pos += n
            var h = _hash_bytes(wp, n)
            var wi = ptr_at[Pointer[_WordIndex, MutAnyOrigin]](ctx.widx)
            var code = wi[].find(wp, n, h)
            if code < 0:
                if not ctx.add:
                    raise Error("column `" + leaf.name + "`: a word is missing from the file's dictionary (corrupt file)")
                if pg != 0:                              # a page decoded in parallel: the index is frozen, note the miss;
                    ref page = ptr_at[Pointer[_Page, MutAnyOrigin]](pg)[]
                    code = _note_miss(page, wp, n, h)    # its code comes later, in file order (-1 - miss number now)
                else:
                    var s = String(unsafe_from_utf8=Span[UInt8, MutAnyOrigin](unsafe_ptr=wp, length=n))
                    code = ptr_at[Pointer[Table, MutAnyOrigin]](tbl)[].add_word(ctx.col, s)
                    wi[].insert(h, code)
            if store:
                dout[i] = Int64(code)
    elif leaf.ptype == PT_FIXED:                        # a big-endian two's-complement decimal
        var w = leaf.type_length
        if w < 1 or w > 16:
            raise Error("column `" + leaf.name + "` has a fixed length of " + String(w) + " bytes (corrupt file)")
        if count > (c.n - c.pos) // w:
            raise Error("a Parquet page ends early (corrupt file)")
        if w >= 8:                                       # only the last 8 bytes survive an int64: one byte swap each
            var q = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos + (w - 8))
            for i in range(count):
                dout[i] = byte_swap((q + i * w).unsafe_bitcast[Int64]().unsafe_load[alignment=1]())
            c.pos += count * w
        else:
            for i in range(count):
                var v: Int64 = -1 if c.at(c.pos) >= 0x80 else 0
                for k in range(w):
                    v = (v << 8) | Int64(c.at(c.pos + k))
                c.pos += w
                dout[i] = v
    else:
        raise Error("column `" + leaf.name + "`: its physical type cannot be read yet")


def _dict_into(mut c: _Bytes, leaf: _Leaf, dict: List[Int64], count: Int, dout: Pointer[Int64, MutAnyOrigin]) raises:
    """`count` dictionary indices (a bit width, then the RLE / bit-packed hybrid) gathered through `dict` into dout."""
    var w = c.byte()
    if w > 64:
        raise Error("a Parquet page has a bit width of " + String(w) + " (corrupt file)")
    _dict_runs(c, leaf, w, dict, count, dout, 0)


def _bitpacked_run(mut c: _Bytes, leaf: _Leaf, w: Int, take: Int, d: Pointer[Int64, MutAnyOrigin], dn: Int,
                   dout: Pointer[Int64, MutAnyOrigin]) raises:
    """`take` bit-packed dictionary indices (width w) gathered through the dictionary d into dout."""
    if w == 0:
        if dn < 1:
            raise Error("column `" + leaf.name + "`: a dictionary index is out of range (corrupt file)")
        for i in range(take):
            dout[i] = d[0]
    elif w <= 32:
        if take > ((c.n - c.pos) * 8) // w:
            raise Error("a Parquet page ends early (corrupt file)")
        var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos)
        var mask = (UInt64(1) << UInt64(w)) - 1
        var acc: UInt64 = 0
        var have = 0
        var at = 0
        for i in range(take):
            while have < w:
                acc |= UInt64(p[at]) << UInt64(have)
                at += 1
                have += 8
            var ix = Int(acc & mask)
            acc >>= UInt64(w)
            have -= w
            if ix >= dn:
                raise Error("column `" + leaf.name + "`: a dictionary index is out of range (corrupt file)")
            dout[i] = d[ix]
        c.pos += (take * w + 7) // 8
    else:
        var idx = List[Int64]()
        _unpack(c, w, take, idx)
        for i in range(take):
            if idx[i] < 0 or Int(idx[i]) >= dn:
                raise Error("column `" + leaf.name + "`: a dictionary index is out of range (corrupt file)")
            dout[i] = d[Int(idx[i])]


def _dict_runs(mut c: _Bytes, leaf: _Leaf, w: Int, dict: List[Int64], count: Int, dout: Pointer[Int64, MutAnyOrigin],
               pending: Int, skip: Int = 0) raises:
    """`count` values of a dictionary-index page from the cursor, which is at a run header, or (`pending` > 0) inside a
    bit-packed run with `pending` groups of 8 values still to read (a slice that starts mid-run); the first `skip` values
    from there are read and dropped (a cut inside a run)."""
    var d = ptr_at[Pointer[Int64, MutAnyOrigin]](Int(dict.unsafe_ptr()))
    var dn = len(dict)
    var got = -skip                                      # negative while values are still being dropped
    var pend = pending
    while got < count:
        var h = (pend << 1) | 1 if pend > 0 else c.small()
        pend = 0
        var left = count - got
        if h & 1 == 1:
            var groups = h >> 1
            var take = left if groups >= (left + 7) // 8 else groups * 8
            if got < 0:                                  # decode, then keep only what follows the dropped values
                var tmp = List[Int64](unsafe_uninit_length=take)
                _bitpacked_run(c, leaf, w, take, d, dn, ptr_at[Pointer[Int64, MutAnyOrigin]](Int(tmp.unsafe_ptr())))
                for i in range(-got, min(take, count - got)):
                    dout[got + i] = tmp[i]
                _ = tmp^
            else:
                _bitpacked_run(c, leaf, w, take, d, dn, dout + got)
            got += take
        else:
            var v = c.le((w + 7) // 8) if w > 0 else 0
            if w > 0 and w < 64:
                v &= Int64((UInt64(1) << UInt64(w)) - 1)
            if v < 0 or Int(v) >= dn:
                raise Error("column `" + leaf.name + "`: a dictionary index is out of range (corrupt file)")
            var run = min(h >> 1, left)
            var x = d[Int(v)]
            for i in range(max(0, -got), run):
                dout[got + i] = x
            got += run


def _decode_dict_page(p: _Page, mut ctx: _Ctx, leaf: _Leaf, tbl: Int) raises:
    """A dictionary page as stored values (file-wide codes for TEXT looked up in the finished dictionary), put into its
    chunk's context. The only job of its round that writes a context; the others take theirs as plain (read) parameters."""
    var owner = List[UInt8]()
    var c = _Bytes(_page_bytes(ctx.codec, p.addr, p.csize, p.usize, owner), p.usize)
    var d = List[Int64](unsafe_uninit_length=p.nvals)
    _plain_into(c, leaf, ctx, p.nvals, ptr_at[Pointer[Int64, MutAnyOrigin]](Int(d.unsafe_ptr())), tbl, True)
    ctx.dict = d^
    _ = owner^


def _open_page(mut p: _Page, ctx: _Ctx, leaf: _Leaf, mut owner: List[UInt8]) raises -> _Bytes:
    """Decompresses a data page (into `owner` when it is compressed), unpacks its definition levels into `p.bits` and
    returns a cursor on its values; `p.present` is the number of non-null values."""
    var c: _Bytes
    var present = p.nvals
    var nobits = List[UInt8](length=8, fill=0)
    var bits_p = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(nobits.unsafe_ptr()))
    if ctx.optional:
        p.bits = List[UInt8](length=(p.nvals + 7) // 8 + 1, fill=0)
        bits_p = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr()))
    if p.v2:
        var lv = p.def_len
        if lv < 0 or lv > p.csize or lv > p.usize:
            raise Error("column `" + leaf.name + "`: the definition levels are longer than their page (corrupt file)")
        if ctx.optional:
            var lc = _Bytes(p.addr, lv)
            _levels_to_bits(lc, p.nvals, bits_p)
        var at = _page_bytes(ctx.codec if p.v2_compressed else UNCOMPRESSED, p.addr + lv, p.csize - lv, p.usize - lv, owner)
        c = _Bytes(at, p.usize - lv)
    else:
        var at = _page_bytes(ctx.codec, p.addr, p.csize, p.usize, owner)
        c = _Bytes(at, p.usize)
        if ctx.optional:
            if p.def_enc == ENC_BIT_PACKED:                      # deprecated: most significant bit first, no length
                var nb = (p.nvals + 7) // 8
                c.need(nb)
                for i in range(p.nvals):
                    if (c.at(c.pos + i // 8) >> (7 - i % 8)) & 1 == 1:
                        bits_p[i >> 3] |= UInt8(1) << UInt8(i & 7)
                c.pos += nb
            elif p.def_enc == ENC_RLE:
                var ln = Int(c.le(4)) & 0xFFFFFFFF
                c.need(ln)
                var lc = _Bytes(c.base + c.pos, ln)
                _levels_to_bits(lc, p.nvals, bits_p)
                c.pos += ln
            else:
                raise Error("column `" + leaf.name + "`: definition levels use encoding " + String(p.def_enc) + ", not supported")
    if ctx.optional:
        present = _count_bits(bits_p, p.nvals)
    p.present = present
    _ = nobits^
    return c^


def _decode_page(mut p: _Page, ctx: _Ctx, leaf: _Leaf, dst: Int, tbl: Int) raises:
    """Decodes one data page into the column slice at `dst` (0: only add the words of a TEXT page, store nothing)."""
    var owner = List[UInt8]()
    var c = _open_page(p, ctx, leaf, owner)
    var present = p.present
    var nobits = List[UInt8](length=8, fill=0)
    var bits_p = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr() if ctx.optional else nobits.unsafe_ptr()))
    var store = dst != 0
    if not store and not (p.encoding == ENC_PLAIN and leaf.ptype == PT_BYTE_ARRAY):
        # a words-only build (dst 0) only adds the words of PLAIN text; any other page would write through a null
        # pointer, so it is refused here, before a decoder can reach one
        raise Error("column `" + leaf.name + "`: only PLAIN text pages are read for their words (internal error)")
    var dout = ptr_at[Pointer[Int64, MutAnyOrigin]](dst)
    if p.encoding == ENC_PLAIN:
        _plain_into(c, leaf, ctx, present, dout, tbl, store, Int(Pointer(to=p)) if p.defer else 0)
    elif p.encoding == ENC_RLE_DICTIONARY or p.encoding == ENC_PLAIN_DICTIONARY:
        _dict_into(c, leaf, ctx.dict, present, dout)
    elif p.encoding == ENC_DELTA_BINARY_PACKED and (leaf.ptype == PT_INT32 or leaf.ptype == PT_INT64):
        var raw = List[Int64]()
        _ = _delta_binary_packed(c, leaf.ptype == PT_INT32, present, raw)
        if len(raw) < present:
            raise Error("column `" + leaf.name + "`: a page holds fewer values than its levels say (corrupt file)")
        for i in range(present):
            dout[i] = _to_stored(leaf, raw[i])
    elif p.encoding == ENC_BYTE_STREAM_SPLIT and leaf.ptype == PT_FIXED:
        # a big-endian two's-complement decimal of type_length bytes, byte k of value i at k * count + i
        var w = leaf.type_length
        if w < 1 or w > 16:
            raise Error("column `" + leaf.name + "` has a fixed length of " + String(w) + " bytes (corrupt file)")
        if present > (c.n - c.pos) // w:
            raise Error("a Parquet page ends early (corrupt file)")
        var src = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos)
        for i in range(present):
            var v: Int64 = -1 if src[i] >= 0x80 else 0
            for k in range(max(0, w - 8), w):                 # only the last 8 bytes survive an int64
                v = (v << 8) | Int64(src[k * present + i])
            dout[i] = v
        c.pos += present * w
    elif p.encoding == ENC_BYTE_STREAM_SPLIT and (leaf.ptype == PT_FLOAT or leaf.ptype == PT_DOUBLE or leaf.ptype == PT_INT32 or leaf.ptype == PT_INT64):
        # byte k of value i is stored at k * count + i (the page's non-null values): gather the bytes back; a FLOAT is widened to
        # float64, an INT32 sign-extended (then converted as a PLAIN value is: timestamps, unsigned, decimals)
        var w = 4 if (leaf.ptype == PT_FLOAT or leaf.ptype == PT_INT32) else 8
        if present > (c.n - c.pos) // w:
            raise Error("a Parquet page ends early (corrupt file)")
        var src = ptr_at[Pointer[UInt8, MutAnyOrigin]](c.base + c.pos)
        for i in range(present):
            var v: UInt64 = 0
            for k in range(w):
                v |= UInt64(src[k * present + i]) << UInt64(8 * k)
            if leaf.ptype == PT_FLOAT:
                dout[i] = Int64(Float64(Float32(from_bits=UInt32(v))).to_bits())
            else:
                var x = Int64(v)
                if leaf.ptype == PT_INT32 and v >= 0x80000000:
                    x -= 0x100000000
                dout[i] = _to_stored(leaf, x)
        c.pos += present * w
    elif p.encoding == ENC_RLE and leaf.ptype == PT_BOOLEAN:
        _ = c.le(4)                                       # a length prefix
        var vals = List[Int64]()
        _rle_hybrid(c, 1, present, vals)
        if len(vals) < present:
            raise Error("column `" + leaf.name + "`: a page holds fewer values than its levels say (corrupt file)")
        for i in range(present):
            dout[i] = vals[i]
    else:
        raise Error("column `" + leaf.name + "`: Parquet encoding " + String(p.encoding) + " is not supported yet")
    p.nulls = p.nvals - present
    if p.nulls > 0 and store:                             # spread the values over the rows, backwards
        var k = present - 1
        for row in range(p.nvals - 1, -1, -1):
            if _get_bit(bits_p, row):
                dout[row] = dout[k]
                k -= 1
            else:
                dout[row] = 0
    _ = len(p.bits)                                       # F-231h: read through bits_p up to here (replaced below: else freed first)
    if p.nulls == 0:
        p.bits = List[UInt8]()
    if len(p.miss.at) > 0:
        p.keep = owner^                               # the missed words are read from it by the serial phase
    else:
        _ = owner^
    _ = nobits^


comptime SPLIT_MIN = 262_144        # a page with at least this many rows is decoded in slices by row range
comptime SLICE_MIN = 65_536         # and no slice is smaller than this many values


def _plan_dict_cuts(mut c: _Bytes, w: Int, present: Int, vts: List[Int], mut p: _Page) raises:
    """One serial pass over a dictionary-index page's run headers (the cursor is after the bit width): an entry point for
    each target value index in `vts` (ascending): inside a bit-packed run at the group of 8 holding it, inside a repeated
    run at the run's header, each with the number of values to drop to reach the target exactly."""
    var v = 0
    var idx = 0
    while idx < len(vts):
        if vts[idx] >= present:                          # nothing left to read from there
            p.sl.pos.append(c.pos)
            p.sl.pend.append(0)
            p.sl.skip.append(0)
            idx += 1
            continue
        var start = c.pos
        var h = c.small()
        if h & 1 == 1:
            var groups = h >> 1
            if w > 0 and groups > (c.n - c.pos) // w:
                raise Error("a Parquet page ends early (corrupt file)")
            var data = c.pos
            var span = groups * 8
            while idx < len(vts) and vts[idx] < v + span and vts[idx] < present:
                var off = vts[idx] - v
                var g = off // 8
                p.sl.pos.append(data + g * w)
                p.sl.pend.append(groups - g)
                p.sl.skip.append(off - 8 * g)
                idx += 1
            v += span
            c.pos = data + groups * w
        else:
            var run = h >> 1
            while idx < len(vts) and vts[idx] < v + run and vts[idx] < present:
                p.sl.pos.append(start)
                p.sl.pend.append(0)
                p.sl.skip.append(vts[idx] - v)
                idx += 1
            c.need((w + 7) // 8)
            c.pos += (w + 7) // 8
            v += run


def _step_cuts(nvals: Int) -> List[Int]:
    """The rows at which a big page is cut into slices for the workers of a row group (F-145)."""
    var step = max(SLICE_MIN, (nvals + 2 * core_count() - 1) // (2 * core_count()))
    var cuts = List[Int]()
    var r = step
    while r < nvals:
        cuts.append(r)
        r += step
    return cuts^


def _prep_page(mut p: _Page, ctx: _Ctx, leaf: _Leaf, cut_rows: List[Int]) raises:
    """The serial part of a page decoded in slices: decompress, definition levels, and the entry point of a slice at each
    of `cut_rows` (ascending rows of the page, each below its row count) besides the one at the start; the values are
    decoded by `_decode_slice` jobs. The decompressed page stays in `p.keep` until they are done."""
    var owner = List[UInt8]()
    var c = _open_page(p, ctx, leaf, owner)
    var present = p.present
    var vts = List[Int]()                                # the number of non-null values before each cut row
    if present == p.nvals:
        for r in cut_rows:
            vts.append(r)
    else:
        var bits = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr()))
        var seen = 0
        var done_rows = 0
        for r in cut_rows:
            while done_rows + 8 <= r:
                seen += Int(pop_count(bits[done_rows >> 3]))
                done_rows += 8
            var extra = 0
            for row in range(done_rows, r):
                if _get_bit(bits, row):
                    extra += 1
            vts.append(seen + extra)
    p.sl.v.append(0)
    p.sl.row.append(0)
    p.sl.skip.append(0)
    for i in range(len(cut_rows)):
        p.sl.v.append(vts[i])
        p.sl.row.append(cut_rows[i])
    if p.encoding == ENC_RLE_DICTIONARY or p.encoding == ENC_PLAIN_DICTIONARY:
        var w = c.byte()
        if w > 64:
            raise Error("a Parquet page has a bit width of " + String(w) + " (corrupt file)")
        p.sl.width = w
        p.sl.pos.append(c.pos)
        p.sl.pend.append(0)
        _plan_dict_cuts(c, w, present, vts, p)
    else:
        var width = 4 if (leaf.ptype == PT_INT32 or leaf.ptype == PT_FLOAT) else 8 if (leaf.ptype == PT_INT64 or leaf.ptype == PT_DOUBLE) else leaf.type_length
        if width < 1 or width > 16:
            raise Error("column `" + leaf.name + "` has a fixed length of " + String(width) + " bytes (corrupt file)")
        if present > (c.n - c.pos) // width:
            raise Error("a Parquet page ends early (corrupt file)")
        p.sl.width = width
        p.sl.pos.append(c.pos)
        p.sl.pend.append(0)
        for v in vts:
            p.sl.pos.append(c.pos + v * width)
            p.sl.pend.append(0)
            p.sl.skip.append(0)
    p.sl.err = List[String](length=len(p.sl.v), fill=String())
    p.sl.base = c.base
    p.sl.end = c.n
    p.keep = owner^


def _decode_slice(p: _Page, k: Int, ctx: _Ctx, leaf: _Leaf, dst: Int) raises:
    """Slice k of a prepared page: its values, then spread over its rows (a slice holds exactly the rows from its first
    value's row to the next slice's first value's row, so the spread never leaves it)."""
    var v1 = p.sl.v[k + 1] if k + 1 < len(p.sl.v) else p.present
    var r1 = p.sl.row[k + 1] if k + 1 < len(p.sl.row) else p.nvals
    var cnt = v1 - p.sl.v[k]
    var r0 = p.sl.row[k]
    var dout = ptr_at[Pointer[Int64, MutAnyOrigin]](dst + r0 * 8)
    var c = _Bytes(p.sl.base, p.sl.end)
    c.pos = p.sl.pos[k]
    if p.encoding == ENC_RLE_DICTIONARY or p.encoding == ENC_PLAIN_DICTIONARY:
        _dict_runs(c, leaf, p.sl.width, ctx.dict, cnt, dout, p.sl.pend[k], p.sl.skip[k])
    else:
        _plain_into(c, leaf, ctx, cnt, dout, 0, True, 0)
    if r1 - r0 > cnt:
        var bits = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr()))
        var j = cnt - 1
        for row in range(r1 - r0 - 1, -1, -1):
            if _get_bit(bits, r0 + row):
                dout[row] = dout[j]
                j -= 1
            else:
                dout[row] = 0


def _walk_chunk(base: Int, n: Int, meta: _ChunkMeta, leaf: _Leaf, mut ctx: _Ctx, ctx_at: Int, tbl: Int,
                mut pages: List[_Page], words_only: Bool) raises:
    """Reads a chunk's page headers (`base` + file offset = the page's address; `n` bounds the offsets). A dictionary
    page is decoded now; each data page is appended to `pages`."""
    var pos = meta.dict_off if meta.dict_off > 0 and meta.dict_off < meta.data_off else meta.data_off
    var done = 0
    if meta.values < 0:
        raise Error("column `" + leaf.name + "`: a column chunk has a negative value count (corrupt file)")
    while done < meta.values:
        if pos <= 0 or pos >= n:
            raise Error("column `" + leaf.name + "`: a page offset is outside the file (corrupt file)")
        var h = ThriftReader(base + pos, n - pos)
        var ptype = -1
        var usize = 0
        var csize = 0
        var nvals = 0
        var encoding = 0
        var def_len = 0                  # v2: definition levels' byte length
        var def_enc = ENC_RLE            # v1: how the definition levels are encoded
        var v2_compressed = True
        while True:
            var f = h.field()
            if f[1] == T_STOP:
                break
            if f[0] == 1 and f[1] == T_I32:
                ptype = Int(h.zigzag())
            elif f[0] == 2 and f[1] == T_I32:
                usize = Int(h.zigzag())
            elif f[0] == 3 and f[1] == T_I32:
                csize = Int(h.zigzag())
            elif (f[0] == 5 or f[0] == 7 or f[0] == 8) and f[1] == T_STRUCT:
                h.enter()
                while True:
                    var g = h.field()
                    if g[1] == T_STOP:
                        break
                    if g[0] == 1 and g[1] == T_I32:
                        nvals = Int(h.zigzag())
                    elif f[0] != 8 and g[0] == 2 and g[1] == T_I32:
                        encoding = Int(h.zigzag())
                    elif f[0] == 5 and g[0] == 3 and g[1] == T_I32:
                        def_enc = Int(h.zigzag())
                    elif f[0] == 8 and g[0] == 4 and g[1] == T_I32:
                        encoding = Int(h.zigzag())
                    elif f[0] == 8 and g[0] == 5 and g[1] == T_I32:
                        def_len = Int(h.zigzag())
                    elif f[0] == 8 and g[0] == 6 and g[1] == T_I32:
                        if Int(h.zigzag()) != 0:
                            raise Error("column `" + leaf.name + "` has repetition levels: not supported")
                    elif f[0] == 8 and (g[1] == T_TRUE or g[1] == T_FALSE) and g[0] == 7:
                        v2_compressed = g[1] == T_TRUE
                    else:
                        h.skip(g[1])
                h.leave()
            else:
                h.skip(f[1])
        var body_at = pos + h.pos
        if csize < 0 or usize < 0 or nvals < 0 or nvals > INT32_MAX:
            raise Error("column `" + leaf.name + "`: a page header has a negative size or count (corrupt file)")
        if csize > n - body_at:
            raise Error("column `" + leaf.name + "`: a page runs past the end of the file (corrupt file)")
        pos = body_at + csize
        if ptype == PAGE_DICTIONARY:
            if ctx.dict_seen:
                raise Error("column `" + leaf.name + "`: a chunk has two dictionary pages (corrupt file)")
            ctx.dict_seen = True
            if nvals > 8 * usize + 8:
                raise Error("column `" + leaf.name + "`: a dictionary page holds more values than its bytes can (corrupt file)")
            if ctx.add and leaf.ptype == PT_BYTE_ARRAY:  # text words are added to the table here, in file order
                var page = List[UInt8]()
                var c = _Bytes(_page_bytes(meta.codec, base + body_at, csize, usize, page), usize)
                ctx.dict = List[Int64](unsafe_uninit_length=nvals)
                _plain_into(c, leaf, ctx, nvals, ptr_at[Pointer[Int64, MutAnyOrigin]](Int(ctx.dict.unsafe_ptr())),
                            tbl, True)
                _ = page^
            else:                                        # a job of the first parallel round
                pages.append(_Page(base + body_at, csize, usize, nvals, ENC_PLAIN, False, 0, ENC_RLE, True, ctx_at, 0, is_dict=True, foff=body_at))
            continue
        if ptype != PAGE_DATA and ptype != PAGE_DATA_V2:
            continue                                     # an index page: not needed
        if nvals > meta.values - done:
            raise Error("column `" + leaf.name + "`: a page holds more values than its column chunk (corrupt file)")
        var dict_coded = encoding == ENC_RLE_DICTIONARY or encoding == ENC_PLAIN_DICTIONARY
        if words_only and dict_coded:
            done += nvals
            continue
        var defer = leaf.ptype == PT_BYTE_ARRAY and ctx.add and encoding == ENC_PLAIN
        pages.append(_Page(base + body_at, csize, usize, nvals, encoding, ptype == PAGE_DATA_V2, def_len, def_enc,
                           v2_compressed, ctx_at, ctx.row0 + done, defer=defer, foff=body_at))
        done += nvals


def physical_memory() -> Int:
    """The machine's physical memory in bytes (sysconf), 0 when it cannot be told."""
    comptime if CompilationTarget.is_linux():
        var pages = external_call["sysconf", Int](Int32(85))         # _SC_PHYS_PAGES
        var size = external_call["sysconf", Int](Int32(30))          # _SC_PAGESIZE
        return pages * size if pages > 0 and size > 0 else 0
    else:
        var pages = external_call["sysconf", Int](Int32(200))        # Darwin's _SC_PHYS_PAGES
        var size = external_call["sysconf", Int](Int32(29))          # Darwin's _SC_PAGESIZE
        return pages * size if pages > 0 and size > 0 else 0


def _check_claim(what: String, rows: Int, ncols: Int) raises:
    """Refuses a row count whose decoded columns (8 bytes a value) could not fit in the machine's memory. The columns
    are sized from the counts a file states, so this is what stops a file of a few KB from asking for terabytes.
    Limits: a claim below the machine's memory (or an address-space cap lower than it) is still sized, untouched until
    its pages decode, and a corrupt page raises when it does."""
    if rows < 0:
        raise Error(what + " claims a negative row count (" + String(rows) + ") (corrupt file)")
    var ram = physical_memory()
    if ram > 0 and rows > ram // (8 * max(ncols, 1)):
        var need = Float64(rows) * 8.0 * Float64(max(ncols, 1))
        raise Error(what + " claims " + String(rows) + " rows: " + String(need / 1e9) + " GB for " + String(ncols) +
                    (" column" if ncols == 1 else " columns") + ", more than this machine's memory (" + String(Float64(ram) / 1e9) +
                    " GB); a corrupt file, or too big to read whole (stream it with scan_parquet)")


comptime DEDUPE_MIN = 50_000        # misses of a column in a row group from which the cross-page dedupe runs in parallel


def _dedupe_misses(mut pages: List[_Page], ctx: Int, total: Int):
    """For the misses of column chunk `ctx` (all absent from the frozen index), find for each the FIRST miss, in page
    and miss order, of the same word: the words are split into hash partitions and each partition is walked by one
    task, so the serial phase only has to name the first occurrences (in order) and copy their codes."""
    var parts = 64
    for i in range(len(pages)):
        if pages[i].ctx == ctx:
            pages[i].miss.canon = List[Int](length=len(pages[i].miss.at), fill=0)
    var pa = Int(pages.unsafe_ptr())
    var np = len(pages)
    def part(w: Int) {imm}:
        var pg = ptr_at[Pointer[_Page, MutUntrackedOrigin]](pa)
        var size = 1024
        while size < 4 * (total // parts + 1):
            size *= 2
        var slots = List[Int](length=size, fill=-1)
        var count = 0
        for i in range(np):
            ref p = (pg + i)[]
            if p.ctx != ctx:
                continue
            for m in range(len(p.miss.at)):
                if Int((p.miss.h[m] >> 32) & UInt64(parts - 1)) != w:
                    continue
                var mask = size - 1
                var j = Int(p.miss.h[m]) & mask
                var found = -1
                while slots[j] >= 0:
                    var r = slots[j]
                    ref q = (pg + (r >> 32))[]
                    var qm = r & 0xFFFFFFFF
                    if q.miss.h[qm] == p.miss.h[m] and q.miss.n[qm] == p.miss.n[m]:
                        var a = ptr_at[Pointer[UInt8, MutAnyOrigin]](q.miss.at[qm])
                        var b = ptr_at[Pointer[UInt8, MutAnyOrigin]](p.miss.at[m])
                        var same = True
                        for k in range(p.miss.n[m]):
                            if a[k] != b[k]:
                                same = False
                                break
                        if same:
                            found = r
                            break
                    j = (j + 1) & mask
                if found >= 0:
                    p.miss.canon[m] = found
                else:
                    p.miss.canon[m] = (i << 32) | m
                    slots[j] = (i << 32) | m
                    count += 1
                    if count * 2 > size:                 # a skewed partition: double the table and re-place its words
                        var bigger = List[Int](length=size * 2, fill=-1)
                        for e in range(size):
                            if slots[e] >= 0:
                                ref q = (pg + (slots[e] >> 32))[]
                                var k = Int(q.miss.h[slots[e] & 0xFFFFFFFF]) & (size * 2 - 1)
                                while bigger[k] >= 0:
                                    k = (k + 1) & (size * 2 - 1)
                                bigger[k] = slots[e]
                        slots = bigger^
                        size *= 2
    par_n(part, parts, min(parts, core_count()))


comptime SMALL_GROUP_VALUES = 32_768     # F-277: a row group of fewer values is decoded on the calling thread: waking others (twice) costs more


def _decode_group(bases: List[Int], ns: List[Int], metas: List[_ChunkMeta], leaf_ids: List[Int], out_cols: List[Int],
                  widxs: List[Int], add_words: Bool, leaves: List[_Leaf], row0: Int, mut t: Table, words_only: Bool = False,
                  ext: Int = 0, ext_rel: Bool = False) raises:
    """Decodes one row group: chunk k (`metas[k]`, at `bases[k]` / `ns[k]`, leaf `leaf_ids[k]`) becomes rows
    row0.. of table column `out_cols[k]`, whose TEXT words are found in `widxs[k]` (a `_WordIndex` over the table's
    column) and, when `add_words`, added to it. `words_only`: only the TEXT words are added to the table (a dictionary build).
    `ext` (F-146): the address of a List[Int] of one destination address per out column; the values are written there (host
    memory of the caller's, e.g. pinned for the GPU) and the table's columns keep no values, only their validity bitmaps and
    null counts."""
    if len(metas) == 0:
        return
    var tbl = Int(Pointer(to=t))
    var ctxs = List[_Ctx]()
    var pages = List[_Page]()
    var rows = -1
    for k in range(len(metas)):
        ctxs.append(_Ctx(leaf_ids[k], out_cols[k], metas[k].codec, leaves[leaf_ids[k]].repetition == OPTIONAL, widxs[k],
                         add_words, List[Int64](), row0, False))
        if rows < 0:
            rows = metas[k].values
        elif metas[k].values != rows:
            raise Error("column `" + leaves[leaf_ids[k]].name + "` has " + String(metas[k].values) + " rows in this row group, column `" +
                        leaves[leaf_ids[0]].name + "` has " + String(rows) + " (corrupt file)")
        _walk_chunk(bases[k], ns[k], metas[k], leaves[leaf_ids[k]], ctxs[k], k, tbl, pages, words_only)
    if not words_only:
        for k in range(len(metas)):                     # the pages add up to the chunk (the walk); the chunk to the group
            if metas[k].group_rows >= 0 and metas[k].values != metas[k].group_rows:
                raise Error("column `" + leaves[leaf_ids[k]].name + "` has " + String(metas[k].values) + " values in a row group of " +
                            String(metas[k].group_rows) + " rows (corrupt file)")
        _check_claim("row group", rows, len(out_cols))
        for k in range(len(out_cols)):                  # size the columns once: the pages add up to the rows
            ref col = t.cols[out_cols[k]]
            if ext != 0:
                continue
            if len(col.values) < row0:
                raise Error("column `" + col.name + "`: rows do not line up (corrupt file)")
            if len(col.values) < row0 + rows:            # (read_parquet sizes the whole column up front)
                if row0 == 0:                            # every row is written below, values or a zero for a null
                    col.values = List[Int64](unsafe_uninit_length=rows)
                else:
                    col.values.resize(row0 + rows, 0)
            if 0 < len(col.validity) < (len(col.values) + 7) // 8:      # a bitmap that exists covers every row
                col.validity.resize((len(col.values) + 7) // 8, 0xFF)
    var ob = List[Int](length=len(t.cols), fill=0)      # where each out column's values are written
    if not words_only:
        for k in range(len(out_cols)):
            if ext != 0:
                ob[out_cols[k]] = ptr_at[Pointer[List[Int], MutAnyOrigin]](ext)[][k]
            else:
                ob[out_cols[k]] = Int(t.cols[out_cols[k]].values.unsafe_ptr())
    var oba = Int(ob.unsafe_ptr())
    if core_count() > 1 and not words_only:             # big pages are decoded in slices (prepared by one job, then a job per slice)
        for i in range(len(pages)):
            ref p = pages[i]
            if p.is_dict or p.defer or p.nvals < SPLIT_MIN:
                continue
            var pt = leaves[ctxs[p.ctx].leaf].ptype
            if p.encoding == ENC_RLE_DICTIONARY or p.encoding == ENC_PLAIN_DICTIONARY or \
               (p.encoding == ENC_PLAIN and (pt == PT_INT32 or pt == PT_INT64 or pt == PT_FIXED or pt == PT_FLOAT or pt == PT_DOUBLE)):
                p.split = True
    # Two parallel rounds. A: the dictionary pages, the pages that need no dictionary (PLAIN, text that adds words) and
    # the preparation of every big page (decompress, levels, where the slices start). B: what needs a finished
    # dictionary or a prepared page: the small dictionary-indexed pages and one job per slice of the big ones.
    var ja = List[Int]()
    var jb = List[Int]()
    var kb = List[Int]()
    var dict_job = List[Bool](length=len(ctxs), fill=False)     # chunks whose dictionary is a job of round A
    for i in range(len(pages)):
        if pages[i].is_dict:
            ja.append(i)
            dict_job[pages[i].ctx] = True
    for i in range(len(pages)):
        ref p = pages[i]
        if p.is_dict:
            continue
        # (a dictionary decoded while the headers were walked, as a text dictionary under read_parquet is, is already
        # there: such a page needs no second round)
        if p.split or not (p.encoding == ENC_RLE_DICTIONARY or p.encoding == ENC_PLAIN_DICTIONARY) or not dict_job[p.ctx]:
            ja.append(i)
        else:
            jb.append(i)
            kb.append(-1)
    var values = 0
    for p in pages:
        values += p.nvals
    var workers = core_count() if values >= SMALL_GROUP_VALUES else 1
    var pa = Int(pages.unsafe_ptr())
    var ca = Int(ctxs.unsafe_ptr())
    var la = Int(leaves.unsafe_ptr())
    var cola = Int(t.cols.unsafe_ptr())
    if len(ja) > 0:
        var jaa = Int(ja.unsafe_ptr())
        def job_a(j: Int) {imm}:
            ref p = (ptr_at[Pointer[_Page, MutUntrackedOrigin]](pa) + ptr_at[Pointer[Int, MutUntrackedOrigin]](jaa)[j])[]
            try:
                if p.is_dict:
                    # (the dictionary is written into the chunk's `_Ctx`; the other jobs of this round take it as a plain
                    # parameter. With `ref ctx` parameters the write was lost: see docs/lessons.md)
                    ref wctx = (ptr_at[Pointer[_Ctx, MutUntrackedOrigin]](ca) + p.ctx)[]
                    ref wleaf = (ptr_at[Pointer[_Leaf, MutUntrackedOrigin]](la) + wctx.leaf)[]
                    _decode_dict_page(p, wctx, wleaf, tbl)
                else:
                    ref ctx = (ptr_at[Pointer[_Ctx, MutUntrackedOrigin]](ca) + p.ctx)[]
                    ref leaf = (ptr_at[Pointer[_Leaf, MutUntrackedOrigin]](la) + ctx.leaf)[]
                    ref col = (ptr_at[Pointer[Column, MutUntrackedOrigin]](cola) + ctx.col)[]
                    if p.split:
                        _prep_page(p, ctx, leaf, _step_cuts(p.nvals))
                    else:
                        var p_off = (p.row - ctx.row0) if ext_rel else p.row
                        _decode_page(p, ctx, leaf, 0 if words_only else ptr_at[Pointer[Int, MutUntrackedOrigin]](oba)[ctx.col] + p_off * 8, tbl)
            except e:
                p.err = String(e)
        if len(ja) == 1 or workers == 1:
            for j in range(len(ja)):
                job_a(j)
        else:
            par_n(job_a, len(ja), min(len(ja), workers))
    _ = ja^
    for i in range(len(pages)):                         # a job per slice of every prepared page
        if pages[i].split and pages[i].err.byte_length() == 0:
            for k in range(len(pages[i].sl.v)):
                jb.append(i)
                kb.append(k)
    if len(jb) > 0:
        var jba = Int(jb.unsafe_ptr())
        var kba = Int(kb.unsafe_ptr())
        def job_b(j: Int) {imm}:
            ref p = (ptr_at[Pointer[_Page, MutUntrackedOrigin]](pa) + ptr_at[Pointer[Int, MutUntrackedOrigin]](jba)[j])[]
            var k = ptr_at[Pointer[Int, MutUntrackedOrigin]](kba)[j]
            ref ctx = (ptr_at[Pointer[_Ctx, MutUntrackedOrigin]](ca) + p.ctx)[]
            ref leaf = (ptr_at[Pointer[_Leaf, MutUntrackedOrigin]](la) + ctx.leaf)[]
            ref col = (ptr_at[Pointer[Column, MutUntrackedOrigin]](cola) + ctx.col)[]
            try:
                var p_off = (p.row - ctx.row0) if ext_rel else p.row
                if k < 0:
                    _decode_page(p, ctx, leaf, ptr_at[Pointer[Int, MutUntrackedOrigin]](oba)[ctx.col] + p_off * 8, tbl)
                else:
                    _decode_slice(p, k, ctx, leaf, ptr_at[Pointer[Int, MutUntrackedOrigin]](oba)[ctx.col] + p_off * 8)
            except e:
                if k < 0:
                    p.err = String(e)
                else:
                    p.sl.err[k] = String(e)
        if len(jb) == 1 or workers == 1:
            for j in range(len(jb)):
                job_b(j)
        else:
            par_n(job_b, len(jb), min(len(jb), workers))
    _ = jb^
    _ = kb^
    for i in range(len(pages)):
        if pages[i].split and pages[i].err.byte_length() == 0:
            for k in range(len(pages[i].sl.err)):
                if pages[i].sl.err[k].byte_length() > 0:
                    pages[i].err = pages[i].sl.err[k]
                    break
            pages[i].nulls = pages[i].nvals - pages[i].present
            if pages[i].nulls == 0:
                pages[i].bits = List[UInt8]()
            pages[i].keep = List[UInt8]()
    for i in range(len(pages)):
        if pages[i].err.byte_length() > 0:
            raise Error(pages[i].err)
    # the serial phase: the words the frozen index missed get their codes in file order (first seen first, as one
    # serial pass would give them), then the parallel phase writes those codes over the placeholders
    var fixes = List[Int]()
    for k in range(len(ctxs)):
        var total = 0
        for i in range(len(pages)):
            if pages[i].ctx == k:
                total += len(pages[i].miss.at)
        if total >= DEDUPE_MIN:
            _dedupe_misses(pages, k, total)
    for i in range(len(pages)):
        if len(pages[i].miss.at) > 0:
            ref ctx = ctxs[pages[i].ctx]
            var wi = ptr_at[Pointer[_WordIndex, MutAnyOrigin]](ctx.widx)
            var deduped = len(pages[i].miss.canon) > 0
            for m in range(len(pages[i].miss.at)):
                var code = -1
                if deduped:
                    var r = pages[i].miss.canon[m]
                    if r != (i << 32) | m:               # the same word was missed first elsewhere: its code is ready
                        pages[i].miss.code.append(pages[r >> 32].miss.code[r & 0xFFFFFFFF])
                        continue
                else:
                    code = wi[].find(ptr_at[Pointer[UInt8, MutAnyOrigin]](pages[i].miss.at[m]),
                                     pages[i].miss.n[m], pages[i].miss.h[m])
                if code < 0:
                    var wp = ptr_at[Pointer[UInt8, MutAnyOrigin]](pages[i].miss.at[m])
                    var w = String(unsafe_from_utf8=Span[UInt8, MutAnyOrigin](unsafe_ptr=wp, length=pages[i].miss.n[m]))
                    code = t.add_word(ctx.col, w)
                    wi[].insert(pages[i].miss.h[m], code)
                pages[i].miss.code.append(code)
            fixes.append(i)
    if words_only:
        return
    if len(fixes) > 0:
        var fa = Int(fixes.unsafe_ptr())
        def fill(j: Int) {imm}:
            var page = ptr_at[Pointer[_Page, MutUntrackedOrigin]](pa)
            ref p = (page + ptr_at[Pointer[Int, MutUntrackedOrigin]](fa)[j])[]
            ref ctx = (ptr_at[Pointer[_Ctx, MutUntrackedOrigin]](ca) + p.ctx)[]
            ref col = (ptr_at[Pointer[Column, MutUntrackedOrigin]](cola) + ctx.col)[]
            var p_off = (p.row - ctx.row0) if ext_rel else p.row
            var dst = ptr_at[Pointer[Int64, MutAnyOrigin]](ptr_at[Pointer[Int, MutUntrackedOrigin]](oba)[ctx.col] + p_off * 8)
            var codes = ptr_at[Pointer[Int, MutAnyOrigin]](Int(p.miss.code.unsafe_ptr()))
            for r in range(p.nvals):
                var v = dst[r]
                if v < 0:
                    dst[r] = Int64(codes[Int(-1 - v)])
        if len(fixes) == 1:
            fill(0)
        else:
            par_n(fill, len(fixes), min(len(fixes), core_count()))
        for i in fixes:
            pages[i].keep = List[UInt8]()
    _ = fixes^
    for i in range(len(pages)):                         # nulls and validity bitmaps, in page order
        ref p = pages[i]
        ref col = t.cols[ctxs[p.ctx].col]
        col.nulls += p.nulls
        if p.nulls > 0:
            var need_rows = max(col.row_count(), row0 + rows)
            var need_bytes = (need_rows + 7) // 8
            if len(col.validity) == 0:
                col.validity = List[UInt8](length=need_bytes, fill=0xFF)
            elif len(col.validity) < need_bytes:
                col.validity.resize(need_bytes, 0xFF)
            _assign_bits(ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(col.validity.unsafe_ptr())), p.row,
                         ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr())), p.nvals)
    if ext != 0:
        for k in range(len(out_cols)):                  # keep existing validity bitmaps extended over null-free row groups
            ref col = t.cols[out_cols[k]]
            var need_bytes = (max(col.row_count(), row0 + rows) + 7) // 8
            if 0 < len(col.validity) < need_bytes:
                col.validity.resize(need_bytes, 0xFF)
    _ = pages^
    _ = ctxs^
    _ = ob^


# ── scanning: a file bigger than memory, one row group at a time (F-140) ─────────────────────────────

def _open_file(path: String) raises -> FileHandle:
    var file: FileHandle
    try:
        file = open(path, "r")
    except:
        raise Error("couldn't open `" + path + "`: no such file, or no permission to read it")
    return file^


def _file_size(file: FileHandle, path: String) raises -> Int:
    var size = external_call["lseek", Int](fd_of(file), Int(0), Int32(2))
    if size < 0:
        raise Error("couldn't read `" + path + "`: not a regular file")
    return size


def _chunk_source(fd: Int, size: Int, path: String, meta: _ChunkMeta, leaf: _Leaf, mut maps: List[_Mapped]) raises -> Tuple[Int, Int]:
    """Fallback per-column-chunk mapping (used when `_ScanInfo.file_map` is not mapped); returns (base, bound) for `_walk_chunk`."""
    if meta.values == 0:
        return (0, 0)
    var lo = meta.dict_off if meta.dict_off > 0 and meta.dict_off < meta.data_off else meta.data_off
    if lo <= 0 or meta.size <= 0 or meta.size > size - lo:
        raise Error("column `" + leaf.name + "`: a column chunk lies outside the file (corrupt file)")
    var m = _Mapped(fd, lo, meta.size, path)
    var base = m.data - lo
    maps.append(m^)
    return (base, lo + meta.size)


struct _ScanInfo(Movable):
    var path: String
    var file: FileHandle             # kept open: a file replaced by rename is still the one that was opened
    var size: Int
    var leaves: List[_Leaf]
    var groups: List[List[_ChunkMeta]]
    var sorting: List[List[Int]]     # F-249: per row group, ascending sorting_columns prefix
    var tz_names: List[String]       # F-249: Arrow schema timestamp field names with non-empty timezone
    var tz_zones: List[String]       # F-249: and their timezone names
    var rows_of: List[Int]
    var metadata: String
    var dicts: Table                 # TEXT columns' file-wide words, each built on first use
    var widx: List[_WordIndex]       # and their indexes by bytes
    var loaded: List[Int64]          # 1 once the dictionary is built: written with a release store, read with an acquire load (F-175: a job's thread and its caller)
    var extra: List[String]          # the file's other key-value metadata (key, value, ...)
    var build_lock: List[Int64]      # F-175: one word, 1 while a thread builds a dictionary (a job and its caller share a scan)
    var is_csv: Bool                 # F-178: the rows are a CSV file's (`scan_csv`): `csv` holds its row groups, and `leaves` / `groups` are made from it
    var gpu_oom_free: Int            # F-189: the free GPU bytes when a query over this file last ran out of GPU memory (0: none did)
    var csv: CsvSource
    var file_map: _Mapped            # W6.0b: persistent read-only whole-file mmap for Parquet scans (avoids per-chunk mmap/munmap TLB shootdowns)
    var compact_dt_cache: List[Int32] # W6.3b: cached upfront compact_dtype per column (-1: uncomputed; atomic load/store for parallel read_group)

    def __init__(out self, path: String, var file: FileHandle, size: Int, var leaves: List[_Leaf],
                 var groups: List[List[_ChunkMeta]], var rows_of: List[Int], var metadata: String, var dicts: Table):
        self.path = path
        self.file = file^
        self.size = size
        self.loaded = List[Int64](length=len(leaves), fill=0)
        self.build_lock = List[Int64](length=1, fill=0)
        self.is_csv = False
        self.gpu_oom_free = 0
        self.csv = CsvSource()
        self.file_map = _Mapped()
        self.compact_dt_cache = List[Int32](length=len(leaves), fill=-1)
        self.extra = List[String]()
        self.sorting = List[List[Int]]()
        self.tz_names = List[String]()
        self.tz_zones = List[String]()
        self.widx = List[_WordIndex]()
        for _ in range(len(leaves)):
            self.widx.append(_WordIndex())
        self.leaves = leaves^
        self.groups = groups^
        self.rows_of = rows_of^
        self.metadata = metadata^
        self.dicts = dicts^

    def check_unchanged(self) raises:
        """A truncated or resized file: refuse before mapping pages that may be gone (a same-size rewrite is not seen)."""
        if external_call["lseek", Int](fd_of(self.file), Int(0), Int32(2)) != self.size:
            raise Error("the file changed since it was opened (`" + self.path + "`)")


struct ParquetScan(Copyable, Movable):
    """A Parquet file opened for streaming: its footer, schema, and a read-only whole-file mapping (demand-paged by the OS
    page cache so clean file pages stay reclaimable without per-chunk mmap/munmap churn). `Query(scan)` decodes one row group
    or batch at a time; copies share everything, including the open file and mapping.

    A TEXT code is the code `read_parquet` gives the word (first seen, in file order), so a filter literal or a
    group count taken here is right for the query. A TEXT column's file-wide dictionary is built the first time it is
    asked for (`word_count`, `code_of`, `text_of`) or a query reads the column, from its dictionary pages (a PLAIN
    text page, as after a writer's dictionary fallback, is decoded for its words); a column nobody reads costs
    nothing. Limit: a high-cardinality text column that IS read keeps all its distinct words in memory.

    The file is held open (a file replaced by rename keeps reading the one opened). If it is truncated or resized, the
    next row group raises "the file changed since it was opened". Known limits: a rewrite in place that keeps the size
    is not detected (only the size is compared), and a truncation during the decoding of one column chunk is a bus
    error. No reader is safe against a concurrent writer; `write_parquet` replaces files by rename."""
    var _info: ArcPointer[_ScanInfo]
    var schema: SharedTable          # the columns (kinds and scales), no rows and no words

    def __init__(out self, var info: _ScanInfo, var schema: SharedTable):
        self._info = ArcPointer(info^)
        self.schema = schema^

    def rows(self) -> Int:
        var n = 0
        for r in self._info[].rows_of:
            n += r
        return n

    def row_groups(self) -> Int:
        return len(self._info[].groups)

    def is_csv(self) -> Bool:
        """The rows are a CSV file's (`scan_csv`, F-178), not a Parquet file's."""
        return self._info[].is_csv

    def gpu_oom_free(self) -> Int:
        """F-189: the free GPU bytes when a query over this file last ran out of GPU memory, 0 if none did (copies of the scan
        share it): AUTO keeps the file on the CPU until 1.5x that is free."""
        return self._info[].gpu_oom_free

    def remember_gpu_oom(self, free: Int):
        self._info[].gpu_oom_free = max(free, 1)

    def forget_gpu_oom(self):
        self._info[].gpu_oom_free = 0

    def csv_report(self) raises -> CsvReport:
        """A CSV scan's import report (F-178): the columns' kinds, empty and failed cells, the failed cells themselves (`failures()`: row,
        column, the text, why), the ragged rows. Raises for a Parquet scan. A failed cell is a null in the data and only this report says it failed. The
        kinds come from a sample cut at `block_bytes`, so with long rows they can rest on fewer rows than `read_csv`'s `infer_rows` and differ from it."""
        if not self._info[].is_csv:
            raise Error("not a scan of a CSV file")
        return self._info[].csv.report.copy()

    def group_rows(self, g: Int) -> Int:
        return self._info[].rows_of[g]

    def states_rows(self) -> Bool:
        """F-293: whether COUNT(*) can take the footer's word: every row group states its rows, and its first column as many values."""
        if self._info[].is_csv or self.columns() == 0:
            return False
        for g in range(self.row_groups()):
            if self._info[].groups[g][0].group_rows != self._info[].rows_of[g]:
                return False
        return True

    def metadata(self) -> String:
        """The file's "omx" key-value metadata, "" when there is none."""
        return self._info[].metadata

    def extra_metadata(self) -> List[String]:
        """The file's key-value metadata other than "omx" and Arrow's schema, key then value, key then value...
        (`ParquetWriter.finish(.., extra)` writes it back)."""
        return self._info[].extra.copy()

    def narrowing(self, c: Int) -> String:
        """The VALUES or zone metadata reading column `c` lost that saving would not restore, "" when none: a TIMESTAMP
        with a non-UTC Arrow time zone keeps its exact UTC instant, while saving writes `UTC` (losing the zone name).
        `save` refuses this unless asked. A change of type that keeps every value is `type_change(c)` instead."""
        ref leaf = self._info[].leaves[c]
        if _is_timestamp(leaf):
            for i in range(len(self._info[].tz_names)):
                if self._info[].tz_names[i] == leaf.name:
                    var tz = self._info[].tz_zones[i]
                    if tz.byte_length() > 0 and tz != "UTC":
                        return "TIMESTAMP with time zone `" + tz + "` in the file: saving writes UTC (the instant is kept, the zone name is lost)"
        return ""

    def type_change(self, c: Int) -> String:
        """How saving column `c` would change its type while keeping every value, "" when it would not: a DECIMAL(p, s)
        is written as DECIMAL(18, s), a millisecond or microsecond TIMESTAMP as nanosecond TIMESTAMP, an ENUM or JSON
        string as plain text, a narrower or unsigned integer as a signed 64-bit one (values past int64 are refused when
        read). `save` writes these without asking."""
        ref leaf = self._info[].leaves[c]
        if _is_timestamp(leaf) and leaf.ts_unit != 3:
            var u = "milliseconds" if (leaf.ts_unit == 1 or leaf.converted == CT_TIMESTAMP_MILLIS) else "microseconds"
            return "TIMESTAMP(" + u + ") in the file: saving writes TIMESTAMP(nanoseconds) (every value is kept)"
        var is_decimal = (leaf.converted == CT_DECIMAL or leaf.logical == 5)
        var is_date = (leaf.converted == CT_DATE or leaf.logical == 6)
        if leaf.ptype == PT_INT32 and not is_decimal and not is_date:
            return ("an unsigned " if _is_unsigned(leaf) else "a ") + "32-bit or narrower integer in the file: saving writes a signed 64-bit one"
        if leaf.ptype == PT_INT64 and _is_unsigned(leaf):
            return "an unsigned 64-bit integer in the file: saving writes a signed one"
        if leaf.ptype == PT_FLOAT:
            return "a 32-bit float in the file: saving writes a 64-bit DOUBLE (every value is kept exactly)"
        if (leaf.converted == CT_DECIMAL or leaf.logical == 5) and leaf.precision > 0 and leaf.precision != 18:
            return "DECIMAL(" + String(leaf.precision) + ", " + String(leaf.scale) + ") in the file: saving would write DECIMAL(18, " + \
                   String(leaf.scale) + ")"
        if leaf.converted == CT_ENUM or leaf.logical == 4:
            return "an ENUM in the file: saving would write plain text"
        if leaf.converted == CT_JSON or leaf.logical == 12:
            return "JSON in the file: saving would write plain text"
        return ""

    def null_count(self, c: Int) -> Int:
        """The nulls column `c` holds according to the file's statistics, -1 when a row group states none (or the column is
        REQUIRED, which holds none: 0)."""
        if self._info[].leaves[c].repetition != OPTIONAL:
            return 0
        var total = 0
        for g in range(len(self._info[].groups)):
            ref ch = self._info[].groups[g][c]
            if ch.nulls < 0:
                return -1
            total += ch.nulls
        return total

    def file_bytes(self) -> Int:
        """The size of the file in bytes."""
        return self._info[].size

    def path(self) -> String:
        """The file path this scan was opened from."""
        return self._info[].path

    def scan_identity(self) -> Int:
        """Stable identity of this scan's shared `_ScanInfo` while any handle lives."""
        return Int(Pointer(to=self._info[]))

    def check_unchanged(self) raises:
        """Verifies the underlying file size has not changed since open."""
        self._info[].check_unchanged()

    def might_have_nulls(self, c: Int) -> Bool:
        """W6.2: False when the Parquet schema or footer guarantees column `c` has zero nulls."""
        if self._info[].is_csv:
            return True
        if self._info[].leaves[c].repetition != OPTIONAL:
            return False
        return self.null_count(c) != 0

    def compact_dtype(self, c: Int) raises -> Int32:
        """W6.2 / W6.3b: upfront compact column width (cached per column; no widen-on-overflow, never reads big-endian decimal stats)."""
        var k = self.schema.kind(c)
        if k == FLOAT:
            return COL_DT_F64
        if k == VECTOR or self._info[].is_csv:
            return COL_DT_I64
        var cp = ptr_at[Pointer[Int32, MutUntrackedOrigin]](Int(self._info[].compact_dt_cache.unsafe_ptr()) + 4 * c)
        var cached = Atomic[Scalar[DType.int32]].load(cp)
        if cached >= 0:
            return cached
        var nw = self.word_count(c) if k == TEXT else -1
        var dt = _plan_compact_dtype(k, self._info[].leaves[c], self._info[].groups, c, self.rows(), nw)
        Atomic[Scalar[DType.int32]].store(cp, dt)
        return dt

    def group_null_count(self, g: Int, c: Int) -> Int:
        """The nulls row group `g` states for column `c` in its Statistics, -1 when it states none."""
        return self._info[].groups[g][c].nulls

    def group_sorting_columns(self, g: Int) -> List[Int]:
        """F-249: the ascending `sorting_columns` prefix row group `g` declares in its Parquet footer (empty if none)."""
        if g < 0 or g >= len(self._info[].sorting):
            return List[Int]()
        return self._info[].sorting[g].copy()

    def column_ordered(self, c: Int) -> Bool:
        """F-249: True when column `c` is non-null, declared ascending (`sorting_columns[0] == c`) in every non-empty
        row group, and non-decreasing across row-group boundaries according to chunk statistics."""
        var k = self.schema.kind(c)
        if k != INT and k != DECIMAL and k != DATE and k != TIMESTAMP:
            return False
        if self.null_count(c) != 0:
            return False
        ref leaf = self._info[].leaves[c]
        var fixed = leaf.ptype == PT_FIXED and k == DECIMAL and leaf.type_length >= 1 and leaf.type_length <= 8
        if (leaf.ptype != PT_INT32 and leaf.ptype != PT_INT64 and not fixed) or (_is_unsigned(leaf) and leaf.ptype == PT_INT64):
            return False
        var want = 4 if leaf.ptype == PT_INT32 else 8 if leaf.ptype == PT_INT64 else leaf.type_length
        var have_prev = False
        var prev_hi = Int64.MIN
        for g in range(len(self._info[].groups)):
            ref ch = self._info[].groups[g][c]
            if ch.values == 0:
                continue
            if g >= len(self._info[].sorting) or len(self._info[].sorting[g]) == 0 or self._info[].sorting[g][0] != c:
                return False
            if len(self._info[].groups) > 1:
                if ch.stat_n != want:
                    return False
                try:
                    var lo = _to_stored(leaf, ch.min_be if fixed else ch.min_le)
                    var hi = _to_stored(leaf, ch.max_be if fixed else ch.max_le)
                    if have_prev and lo < prev_hi:
                        return False
                    prev_hi = hi
                    have_prev = True
                except:
                    return False
        return True

    def column_range(self, c: Int) -> Tuple[Bool, Int64, Int64]:
        """(known, lowest, highest) stored value of column `c` from the row groups' statistics, for INT, DECIMAL, DATE and TIMESTAMP columns on
        INT32, INT64 or a short FIXED_LEN_BYTE_ARRAY decimal: `known` is False when a row group states none or the column is of another
        kind (and when there is no value at all, known is True with lowest > highest)."""
        var k = self.schema.kind(c)
        if k != INT and k != DECIMAL and k != DATE and k != TIMESTAMP:
            return (False, 0, 0)
        ref leaf = self._info[].leaves[c]
        var fixed = leaf.ptype == PT_FIXED and k == DECIMAL and leaf.type_length >= 1 and leaf.type_length <= 8
        if (leaf.ptype != PT_INT32 and leaf.ptype != PT_INT64 and not fixed) or (_is_unsigned(leaf) and leaf.ptype == PT_INT64):
            return (False, 0, 0)
        var want = 4 if leaf.ptype == PT_INT32 else 8 if leaf.ptype == PT_INT64 else leaf.type_length
        var lo = Int64.MAX
        var hi = Int64.MIN
        for g in range(len(self._info[].groups)):
            ref ch = self._info[].groups[g][c]
            if ch.values == 0 or (ch.nulls >= 0 and ch.nulls == ch.values):          # no value in the chunk
                continue
            if ch.stat_n != want:
                return (False, 0, 0)
            try:
                lo = min(lo, _to_stored(leaf, ch.min_be if fixed else ch.min_le))
                hi = max(hi, _to_stored(leaf, ch.max_be if fixed else ch.max_le))
            except:
                return (False, 0, 0)
        return (True, lo, hi)

    def nullable(self, c: Int) -> Bool:
        """Column `c` is declared OPTIONAL in the file (it may hold nulls; a REQUIRED column holds none)."""
        return self._info[].leaves[c].repetition == OPTIONAL

    def columns(self) -> Int:
        return self.schema.columns()

    def name(self, c: Int) -> String:
        return self.schema.name(c)

    def kind(self, c: Int) -> ColumnKind:
        return self.schema.kind(c)

    def scale(self, c: Int) -> Int:
        return self.schema.scale(c)

    def index(self, name: String) -> Int:
        return self.schema.index(name)

    def column(self, name: String) raises -> Int:
        return self.schema.column(name)

    def dictionary_loaded(self, c: Int) -> Bool:
        """Whether column `c`'s file-wide dictionary has been built (it is built on first use)."""
        return Atomic[Scalar[DType.int64]].load(ptr_at[Pointer[Int64, MutUntrackedOrigin]](Int(self._info[].loaded.unsafe_ptr())) + c) != 0

    def ensure_words(self, c: Int) raises:
        """Builds TEXT column `c`'s file-wide dictionary (once)."""
        if self.schema.kind(c) != TEXT or self.dictionary_loaded(c):
            return
        # F-175: a background job and its caller may ask for the same dictionary at once: one builds it, the other waits for it
        var lock = ptr_at[Pointer[Int64, MutUntrackedOrigin]](Int(self._info[].build_lock.unsafe_ptr()))
        while True:
            var free = Int64(0)
            if Atomic[Scalar[DType.int64]].compare_exchange(lock, free, 1):
                break
            comptime if THREADS:
                _ = external_call["sched_yield", Int32]()      # the other thread is building: give it the core
        try:
            # F-200: the state the lock guards (`dicts`, `widx`) is reached through a pointer made after the lock is taken, not through a
            # `ref` the compiler may treat as nobody else's (the F-199 lesson, as in viewcache.mojo / job.mojo)
            ref info = ptr_at[Pointer[_ScanInfo, MutAnyOrigin]](Int(Pointer(to=self._info[])))[]
            if Atomic[Scalar[DType.int64]].load(ptr_at[Pointer[Int64, MutUntrackedOrigin]](Int(info.loaded.unsafe_ptr())) + c) == 0:
                info.check_unchanged()
                info.widx[c].col = Int(info.dicts.cols.unsafe_ptr() + c)
                if info.is_csv:
                    var want = List[Bool](length=len(info.leaves), fill=False)
                    want[c] = True
                    for g in range(len(info.groups)):
                        var sink = csv_parse_group(info.csv, fd_of(info.file), info.path, g, want, True)
                        for w in range(len(sink.cols[c].words.starts)):
                            _ = info.dicts.add_word(c, sink.cols[c].words.word(w))
                else:
                    for g in range(len(info.groups)):
                        var maps = List[_Mapped]()
                        var src = _chunk_source(fd_of(info.file), info.size, info.path, info.groups[g][c], info.leaves[c], maps)
                        _decode_group([src[0]], [src[1]], [info.groups[g][c].copy()], [c], [c], [Int(info.widx.unsafe_ptr() + c)], True,
                                      info.leaves, 0, info.dicts, words_only=True)
                        _ = maps^
                Atomic[Scalar[DType.int64]].store(ptr_at[Pointer[Int64, MutUntrackedOrigin]](Int(info.loaded.unsafe_ptr())) + c, 1)
        except e:
            Atomic[Scalar[DType.int64]].store(lock, 0)
            raise e^
        Atomic[Scalar[DType.int64]].store(lock, 0)

    def dictionary_into(self, mut t: Table, col: Int, c: Int) raises:
        """Column `col` of `t` takes TEXT column `c`'s file-wide dictionary (shared, no word is copied)."""
        self.ensure_words(c)
        t.cols[col].dict = self._info[].dicts.cols[c].dict

    def word_count(self, c: Int) raises -> Int:
        """A TEXT column's number of words in the whole file: the `groups=` of a query keyed by it."""
        self.ensure_words(c)
        return len(self._info[].dicts.dictionary(c))

    def text_of(self, c: Int, code: Int) raises -> String:
        self.ensure_words(c)
        return self._info[].dicts.text_of(c, code)

    def words_address(self, c: Int) raises -> Int:
        """The address of TEXT column `c`'s file-wide words (an array of `word_count(c)` Strings), for a reader that goes through them in parallel."""
        self.ensure_words(c)
        return Int(self._info[].dicts.dictionary(c).unsafe_ptr())

    def code_of(self, c: Int, word: String) raises -> Int:
        """The word's code, -1 when the file never holds it."""
        self.ensure_words(c)
        return self._info[].dicts.code_of(c, word)

    def read_group(self, g: Int, cols: List[Int]) raises -> Table:
        """Row group `g` as a table of just the columns `cols` (in that order), decoded: a TEXT value is the code the
        whole-file read gives its word (looked up in the file-wide dictionary while the pages are decoded)."""
        return self._read(g, cols, 0)

    def read_group_into(self, g: Int, cols: List[Int], dest: List[Int]) raises -> Table:
        """`read_group`, the values written to the addresses in `dest` (one buffer of `group_rows(g)` Int64 per column
        read, the caller's, e.g. pinned memory) instead of into the table, which keeps only validity and null counts."""
        return self._read(g, cols, Int(Pointer(to=dest)))

    def _read(self, g: Int, cols: List[Int], ext: Int) raises -> Table:
        for c in cols:
            self.ensure_words(c)
        ref info = self._info[]
        info.check_unchanged()
        if info.is_csv:
            var want = List[Bool](length=len(info.leaves), fill=False)
            for c in cols:
                want[c] = True
            var sink = csv_parse_group(info.csv, fd_of(info.file), info.path, g, want, True)
            return csv_table(sink, cols, self.schema, info.dicts, ext)
        var t = Table.empty()
        if len(cols) == 0:                               # F-293: only the row count is asked for: one column of it, undecoded
            _ = t.add_column(self.schema.name(0), self.schema.kind(0), scale=self.schema.scale(0))
            t.cols[0].undecoded = info.rows_of[g]
            return t^
        var maps = List[_Mapped]()
        var bases = List[Int]()
        var ns = List[Int]()
        var metas = List[_ChunkMeta]()
        var outs = List[Int]()
        var widxs = List[Int]()
        for k in range(len(cols)):
            var c = cols[k]
            _ = t.add_column(self.schema.name(c), self.schema.kind(c), scale=self.schema.scale(c))
            if info.file_map.data != 0:
                ref cm = info.groups[g][c]
                if cm.values == 0:
                    bases.append(0)
                    ns.append(0)
                else:
                    var lo = cm.dict_off if cm.dict_off > 0 and cm.dict_off < cm.data_off else cm.data_off
                    if lo <= 0 or cm.size <= 0 or cm.size > info.size - lo:
                        raise Error("column `" + info.leaves[c].name + "`: a column chunk lies outside the file (corrupt file)")
                    bases.append(info.file_map.data)
                    ns.append(lo + cm.size)
            else:
                var src = _chunk_source(fd_of(info.file), info.size, info.path, info.groups[g][c], info.leaves[c], maps)
                bases.append(src[0])
                ns.append(src[1])
            metas.append(info.groups[g][c].copy())
            outs.append(k)
            widxs.append(Int(info.widx.unsafe_ptr() + c) if self.schema.kind(c) == TEXT else 0)
        _decode_group(bases, ns, metas, cols, outs, widxs, False, info.leaves, 0, t, ext=ext)
        _ = maps^
        if info.file_map.data != 0:                      # the group is decoded: its file pages leave the process (F-268)
            for k in range(len(cols)):
                if ns[k] > 0:
                    info.file_map.give_back(ns[k] - metas[k].size, metas[k].size)
        if ext == 0 and t.rows() > 0:
            var nr = t.rows()
            for k in range(len(cols)):
                var dt = self.compact_dtype(cols[k])
                if dt == COL_DT_U8:
                    ref col = t.cols[k]
                    var u8 = List[UInt8](unsafe_uninit_length=nr)
                    var ok = _pack_host_u8(col.view().addr, Int(u8.unsafe_ptr()), nr)
                    _ = col.row_count()
                    if ok:
                        col.values_u8 = u8^
                        col.values = List[Int64]()
                        col.storage_dt = COL_DT_U8
                elif dt == COL_DT_I32:
                    ref col = t.cols[k]
                    var i32 = List[Int32](unsafe_uninit_length=nr)
                    var ok = _pack_host_i32(col.view().addr, Int(i32.unsafe_ptr()), nr)
                    _ = col.row_count()
                    if ok:
                        col.values_i32 = i32^
                        col.values = List[Int64]()
                        col.storage_dt = COL_DT_I32
        t.check()
        return t^


# ── a row group read block by block (F-149) ──────────────────────────────────────────────────────────

struct _GroupPlan(Movable):
    """One row group of a scan, opened: the page headers of the columns read are walked and the dictionaries decoded.
    Read only from then on, so any number of `_GroupReader`s (the row-range morsels of the group) can share it."""
    var scan: ParquetScan
    var cols: List[Int]
    var ctxs: List[_Ctx]
    var pages: List[_Page]
    var of_col: List[List[Int]]      # per column read: its data pages, in row order
    var rows: Int
    var decoded: Table               # a CSV scan (F-178): the group's columns, parsed whole when it is opened; the readers copy blocks of it

    def __init__(out self, var scan: ParquetScan, cols: List[Int]):
        self.decoded = Table.empty()
        self.scan = scan^
        self.cols = cols.copy()
        self.ctxs = List[_Ctx]()
        self.pages = List[_Page]()
        self.of_col = List[List[Int]]()
        self.rows = 0


def _open_plan(scan: ParquetScan, g: Int, cols: List[Int]) raises -> _GroupPlan:
    """Opens row group `g`: its headers are walked and its dictionaries decoded here. The dictionaries of the TEXT
    columns in `cols` must have been built (`ParquetScan.ensure_words`)."""
    var plan = _GroupPlan(scan.copy(), cols)
    ref info = scan._info[]
    info.check_unchanged()
    if info.is_csv:
        plan.decoded = scan._read(g, cols, 0)
        plan.rows = plan.decoded.rows()
        return plan^
    var maps = List[_Mapped]()                           # the chunks, while the headers are walked and the dictionaries decoded
    var rows = -1
    for k in range(len(cols)):
        var c = cols[k]
        ref meta = info.groups[g][c]
        var src = _chunk_source(fd_of(info.file), info.size, info.path, meta, info.leaves[c], maps)
        plan.ctxs.append(_Ctx(c, k, meta.codec, info.leaves[c].repetition == OPTIONAL,
                              Int(info.widx.unsafe_ptr() + c) if scan.schema.kind(c) == TEXT else 0, False, List[Int64](), 0, False))
        if rows < 0:
            rows = meta.values
        elif meta.values != rows:
            raise Error("column `" + info.leaves[c].name + "` has " + String(meta.values) + " rows in this row group, column `" +
                        info.leaves[cols[0]].name + "` has " + String(rows) + " (corrupt file)")
        if meta.group_rows >= 0 and meta.values != meta.group_rows:
            raise Error("column `" + info.leaves[c].name + "` has " + String(meta.values) + " values in a row group of " +
                        String(meta.group_rows) + " rows (corrupt file)")
        _walk_chunk(src[0], src[1], meta, info.leaves[c], plan.ctxs[k], k, 0, plan.pages, False)
        plan.of_col.append(List[Int]())
    plan.rows = max(rows, 0)
    for i in range(len(plan.pages)):
        if plan.pages[i].is_dict:
            var k = plan.pages[i].ctx
            _decode_dict_page(plan.pages[i], plan.ctxs[k], info.leaves[cols[k]], 0)
    _ = maps^                                            # the chunks are let go: pages are mapped one at a time from here
    for i in range(len(plan.pages)):
        ref p = plan.pages[i]
        if p.is_dict:
            continue
        var pt = info.leaves[cols[p.ctx]].ptype
        var dict_coded = p.encoding == ENC_RLE_DICTIONARY or p.encoding == ENC_PLAIN_DICTIONARY
        if not (dict_coded or (p.encoding == ENC_PLAIN and (pt == PT_INT32 or pt == PT_INT64 or pt == PT_FIXED or pt == PT_FLOAT or pt == PT_DOUBLE))):
            p.whole = True                               # text, booleans, delta: decoded whole, copied block by block
        plan.of_col[p.ctx].append(i)
    return plan^


struct _GroupReader(Movable):
    """Rows [r0, r1) of a row group (a row-range morsel), decoded a block of `block` rows at a time by the thread that
    owns it: `next_block` decodes the next rows of each column read into the caller's table, pages one after the other
    (a page is mapped, decompressed and its levels unpacked when its first block is wanted, and dropped when its last
    block has been), so the working set is a block and the page being read per column. Only dictionary-indexed and
    PLAIN fixed-width pages are cut into blocks; a page of another encoding (text, booleans, delta) is decoded whole when
    its first block is wanted and copied block by block. The reader has its own copy of the page descriptors and shares
    the plan's dictionaries (read only); nothing here uses the thread pool. The plan must outlive the reader: that is why the plan and the reader are internal (underscore), used by the scan loops of
    query.mojo, which keep the plan alive across every reader."""
    var plan: Int                    # the address of the `_GroupPlan`
    var scan: ParquetScan
    var cols: List[Int]
    var pages: List[_Page]
    var of_col: List[List[Int]]
    var page_maps: List[_Mapped]     # per page: its bytes, mapped while its blocks are read (the resident set is a page)
    var cur: List[Int]               # per column read: the page of `of_col` being read
    var block: Int
    var at: Int                      # the first row of the next block
    var stop: Int                    # and the end of the range

    def __init__(out self, plan: _GroupPlan, r0: Int, r1: Int, block: Int):
        self.plan = Int(Pointer(to=plan))
        self.scan = plan.scan.copy()
        self.cols = plan.cols.copy()
        self.pages = plan.pages.copy()
        self.of_col = plan.of_col.copy()
        self.page_maps = List[_Mapped]()
        for _ in range(len(plan.pages)):
            self.page_maps.append(_Mapped())
        self.cur = List[Int](length=len(plan.cols), fill=0)
        self.block = block
        self.at = r0
        self.stop = min(r1, plan.rows)

    def next_block(mut self, mut t: Table) raises -> Int:
        """Decodes the next block into rows 0.. of `t`'s columns (in the order of `cols`; each holds at least `block`
        values), sets their validity bitmaps and null counts, and returns the number of rows (0 at the end)."""
        if self.at >= self.stop:
            return 0
        var b0 = self.at
        var b1 = min(self.stop, b0 + self.block)
        ref info = self.scan._info[]
        ref plan = ptr_at[Pointer[_GroupPlan, MutAnyOrigin]](self.plan)[]
        if info.is_csv:
            for k in range(len(self.cols)):
                ref col = t.cols[k]
                ref src = plan.decoded.cols[k]
                for j in range(b0, b1):
                    col.values[j - b0] = src.values[j]
                var nulls = 0
                if len(src.validity) > 0:
                    col.validity.clear()
                    col.validity.resize((self.block + 7) // 8, 0xFF)
                    var vptr = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(col.validity.unsafe_ptr()))
                    _copy_bits(vptr, 0, ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(src.validity.unsafe_ptr())), b0, b1 - b0)
                    for j in range(b0, b1):
                        if src.is_null(j):
                            nulls += 1
                if nulls == 0:
                    col.validity.clear()
                col.nulls = nulls
            self.at = b1
            return b1 - b0
        for k in range(len(self.cols)):
            ref col = t.cols[k]
            ref ctx = plan.ctxs[k]
            ref leaf = info.leaves[self.cols[k]]
            if ctx.optional:
                col.validity.clear()
                col.validity.resize((self.block + 7) // 8, 0xFF)
            var vptr = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(col.validity.unsafe_ptr()))
            var base = Int(col.values.unsafe_ptr())
            var nulls = 0
            var ci = self.cur[k]
            while ci < len(self.of_col[k]):
                ref p = self.pages[self.of_col[k][ci]]
                if p.row >= b1:
                    break
                if p.nvals == 0 or p.row + p.nvals <= b0:
                    ci += 1
                    continue
                if p.csize > 0 and self.page_maps[self.of_col[k][ci]].span == 0:      # first block of the page: map its bytes
                    self.page_maps[self.of_col[k][ci]] = _Mapped(fd_of(info.file), p.foff, p.csize, info.path)
                    p.addr = self.page_maps[self.of_col[k][ci]].data
                if p.whole:
                    if len(p.values) == 0:               # first block of this page: decode all of it
                        p.values = List[Int64](unsafe_uninit_length=p.nvals)
                        _decode_page(p, ctx, leaf, Int(p.values.unsafe_ptr()), 0)
                    var a0 = max(b0, p.row) - p.row
                    var a1 = min(b1, p.row + p.nvals) - p.row
                    for j in range(a0, a1):
                        col.values[p.row + j - b0] = p.values[j]
                    if p.nulls > 0:
                        var bp = ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr()))
                        _copy_bits(vptr, p.row + a0 - b0, bp, a0, a1 - a0)
                        for j in range(a0, a1):
                            if not _get_bit(bp, j):
                                nulls += 1
                        _ = len(p.bits)                  # F-231g: p.bits read through bp up to here (replaced below: else freed first)
                    if p.row + p.nvals <= b1:            # the page's last block
                        p.values = List[Int64]()
                        p.bits = List[UInt8]()
                        self.page_maps[self.of_col[k][ci]] = _Mapped()
                        ci += 1
                        continue
                    break
                if len(p.sl.v) == 0:                     # first block of this page: open it and plan a slice per block
                    var cuts = List[Int]()
                    var g = (p.row // self.block + 1) * self.block
                    while g < p.row + p.nvals:
                        cuts.append(g - p.row)
                        g += self.block
                    _prep_page(p, ctx, leaf, cuts)
                var sidx = p.sl.next
                while sidx < len(p.sl.row) and p.row + p.sl.row[sidx] < max(b0, p.row):      # (a range that starts mid-page)
                    sidx += 1
                if sidx >= len(p.sl.row) or p.row + p.sl.row[sidx] != max(b0, p.row):
                    raise Error("internal error: a block does not start at a slice")
                _decode_slice(p, sidx, ctx, leaf, base + (p.row - b0) * 8)
                var r0 = p.sl.row[sidx]
                var r1 = p.sl.row[sidx + 1] if sidx + 1 < len(p.sl.row) else p.nvals
                var cnt = (p.sl.v[sidx + 1] if sidx + 1 < len(p.sl.v) else p.present) - p.sl.v[sidx]
                if r1 - r0 > cnt:
                    nulls += r1 - r0 - cnt
                    _copy_bits(vptr, p.row + r0 - b0, ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(p.bits.unsafe_ptr())),
                               r0, r1 - r0)
                    _ = len(p.bits)                      # F-231g: alive through the copy (replaced below: else freed first)
                p.sl.next = sidx + 1
                if p.sl.next >= len(p.sl.v):             # the page's last block: let go of it
                    p.keep = List[UInt8]()
                    p.bits = List[UInt8]()
                    self.page_maps[self.of_col[k][ci]] = _Mapped()
                    ci += 1
                else:
                    break
            self.cur[k] = ci
            if ctx.optional and nulls == 0:
                col.validity.clear()
            col.nulls = nulls
        self.at = b1
        return b1 - b0


def scan_parquet(path: String) raises -> ParquetScan:
    """Opens a Parquet file for streaming (`Query(scan)`): reads the footer, no column data and no dictionary. Peak
    memory of a query over it is one row group's columns (plus the dictionaries of the TEXT columns it reads)."""
    var file = _open_file(path)
    var size = _file_size(file, path)
    var fd = fd_of(file)
    if size < 12:
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var head = _Mapped(fd, 0, 4, path)
    var tail = _Mapped(fd, size - 8, 8, path)
    var hp = ptr_at[Pointer[UInt8, MutAnyOrigin]](head.data)
    var tp = ptr_at[Pointer[UInt8, MutAnyOrigin]](tail.data)
    if hp[0] != 0x50 or hp[1] != 0x41 or hp[2] != 0x52 or hp[3] != 0x31 or \
       tp[4] != 0x50 or tp[5] != 0x41 or tp[6] != 0x52 or tp[7] != 0x31:
        raise Error("`" + path + "` is not a Parquet file (no PAR1 magic)")
    var flen = Int(tp[0]) | (Int(tp[1]) << 8) | (Int(tp[2]) << 16) | (Int(tp[3]) << 24)
    head.release()
    tail.release()
    if flen <= 0 or flen > size - 12:
        raise Error("`" + path + "`: the Parquet footer length is wrong (corrupt file)")
    var fm = _Mapped(fd, size - 8 - flen, flen, path)
    var r = ThriftReader(fm.data, flen)
    var footer = _read_footer(r)
    fm.release()
    var cols = List[_Leaf]()
    var dicts = _schema_table(path, footer.leaves, cols)
    var unused = List[_Leaf]()
    var schema = _schema_table(path, footer.leaves, unused)
    var n_cols = len(cols)
    var groups = List[List[_ChunkMeta]]()
    var rows_of = List[Int]()
    for g in range(len(footer.groups)):
        if len(footer.groups[g]) != n_cols:
            raise Error("`" + path + "`: row group " + String(g) + " has " + String(len(footer.groups[g])) +
                        " columns, the schema " + String(n_cols))
        rows_of.append(footer.groups[g][0].values if n_cols > 0 else 0)
        groups.append(footer.groups[g].copy())
    var info = _ScanInfo(path, file^, size, cols^, groups^, rows_of^, footer.omx.copy(), dicts^)
    if size > 0:
        try:
            info.file_map = _Mapped(fd_of(info.file), 0, size, path)
        except:
            pass
    info.extra = footer.extra.copy()
    info.sorting = footer.sorting.copy()
    if footer.arrow.byte_length() > 0:
        try:
            var tzs = arrow_timestamp_zones(footer.arrow)
            info.tz_names = tzs[0].copy()
            info.tz_zones = tzs[1].copy()
        except:
            pass
    return ParquetScan(info^, schema^.share())


comptime CsvScan = ParquetScan           # F-178: `scan_csv` gives the same type: every ParquetScan call and every Query / SQL / Frame source works


def scan_csv(path: String, options: CsvOptions = CsvOptions(), job: JobCtl = JobCtl()) raises -> ParquetScan:
    """Opens a CSV or TSV file for streaming (csvscan.mojo): the header and the kinds from its first rows (the rules of `read_csv`), one pass
    over the file that finds its row groups and fills `scan.csv_report()`, no column data kept. A query, `Catalog.add_scan`, `Frame(scan)`
    and `save` then work as on a Parquet scan, one row group (`options.group_rows` rows) at a time. `job` (F-175): see `scan_csv_job`."""
    var file = _open_file(path)
    var fd = fd_of(file)
    var one = List[UInt8](length=1, fill=0)
    var got = _libc_read(Int(fd), Int(one.unsafe_ptr()), 1)
    _ = one^
    if got < 0:                                                       # a directory opens, but cannot be read
        raise Error("couldn't read `" + path + "`: not a regular file")
    var size = _file_size(file, path)
    var src = csv_open(fd, size, path, options, job)
    var leaves = List[_Leaf]()
    var schema = Table.empty()
    var dicts = Table.empty()
    for c in range(len(src.names)):
        var k = ColumnKind(src.kinds[c])
        var total = 0
        for g in range(len(src.rows)):
            total += src.nulls[g][c]
        var ptype = PT_BYTE_ARRAY if k == TEXT else PT_DOUBLE if k == FLOAT else PT_INT64
        leaves.append(_Leaf(src.names[c], ptype, 0, OPTIONAL if total > 0 else REQUIRED, -1, src.scales[c], 0, -1, 0, 0, False, False))
        _ = schema.add_column(src.names[c], k, scale=src.scales[c])
        _ = dicts.add_column(src.names[c], k, scale=src.scales[c])
    var groups = List[List[_ChunkMeta]]()
    var rows_of = List[Int]()
    for g in range(len(src.rows)):
        var metas = List[_ChunkMeta]()
        for c in range(len(src.names)):
            metas.append(_ChunkMeta(leaves[c].ptype, UNCOMPRESSED, src.rows[g], 0, 0, 0, src.rows[g], src.nulls[g][c], 0, 0, 0, 0, 0))
        groups.append(metas^)
        rows_of.append(src.rows[g])
    var info = _ScanInfo(path, file^, size, leaves^, groups^, rows_of^, String(), dicts^)
    info.is_csv = True
    info.csv = src^
    return ParquetScan(info^, schema^.share())

