# F-189: data bigger than GPU memory never fails. `MXFRAME_GPU_MEM_BUDGET` fakes a small GPU (docs/omxcore-mojo-api.md, GPU
# section), so a few MB of table stand in for a table bigger than the card, and `MXFRAME_GPU_FAIL_PIECE=n` makes the nth
# piece's device allocation fail as an out-of-memory would. The oracle is the CPU answer of the same query (every slot, count
# and presence flag equal, not close). Skips cleanly with no GPU. Every test that sets a variable puts it back (`Env`
# restores it when it goes out of scope, a failed test included). Modest allocations: GPU 0 is shared.
from omxcore import (Table, SharedTable, Frame, Query, QueryResult, col, sum, count, mean, min_of, max_of, INT, DECIMAL, TEXT, write_parquet,
                     scan_parquet, scan_csv, count_distinct, CsvOptions, ZSTD, CPU, GPU, AUTO, DeviceTable, gpu_available)
from omxcore.gpu import gpu_budget_override, parse_size, GPU_BUDGET_ENV, GPU_FAIL_ENV
from std.os import getenv, setenv, unsetenv


struct Rng(Movable):
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed * 0x9E3779B97F4A7C15 + 1

    def next(mut self) -> UInt64:
        self.s ^= self.s << 13
        self.s ^= self.s >> 7
        self.s ^= self.s << 17
        return self.s

    def int(mut self, lo: Int, hi: Int) -> Int:       # [lo, hi]
        return lo + Int(self.next() % UInt64(hi - lo + 1))


struct Env(Movable):
    """Sets an environment variable for as long as it lives and puts it back as it was."""
    var name: String
    var had: Bool
    var saved: String

    def __init__(out self, name: String, value: String):
        self.name = name
        self.had = getenv(name, "").byte_length() > 0
        self.saved = getenv(name, "")
        _ = setenv(name, value)

    def set(mut self, value: String):
        _ = setenv(self.name, value)

    def clear(mut self):
        _ = unsetenv(self.name)

    def __del__(deinit self):
        if self.had:
            _ = setenv(self.name, self.saved)
        else:
            _ = unsetenv(self.name)


def budget(text: String) -> Env:
    return Env(GPU_BUDGET_ENV, text)


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def same(a: QueryResult, b: QueryResult, label: String) raises:
    """Every slot, count and presence flag equal (the GPU is not allowed to be merely close)."""
    expect(len(a.slots) == len(b.slots), label + ": same number of slots")
    for s in range(len(a.slots)):
        for g in range(len(a.counts)):
            expect(a.slots[s][g] == b.slots[s][g], label + ": slot " + String(s) + " group " + String(g) + ": " +
                   String(a.slots[s][g]) + " vs cpu " + String(b.slots[s][g]))
    for g in range(len(a.counts)):
        expect(a.counts[g] == b.counts[g], label + ": count group " + String(g))
    for i in range(len(a.kinds)):
        for g in range(len(a.counts)):
            expect(a.present(i, g) == b.present(i, g), label + ": present " + String(i) + "/" + String(g))
    expect(len(a.sums) == len(b.sums), label + ": sums")
    for g in range(len(a.sums)):
        expect(a.sums[g] == b.sums[g], label + ": sum of group " + String(g))


def make_table(n: Int, seed: UInt64) raises -> SharedTable:
    """k INT 0..7 (every 29th null), v INT (every 13th null, some past int32), w INT -5000..5000: 3 columns, 24 bytes a row
    on the device plus the bitmaps."""
    var t = Table.empty()
    var k = t.add_column("k", INT)
    var v = t.add_column("v", INT)
    var w = t.add_column("w", INT)
    var rng = Rng(seed)
    for i in range(n):
        if i % 29 == 3:
            t.append_null(k)
        else:
            t.append(k, Int64(rng.int(0, 7)))
        if i % 13 == 1:
            t.append_null(v)
        else:
            t.append(v, Int64(rng.int(-3_000_000_000, 3_000_000_000)))
        t.append(w, Int64(rng.int(-5000, 5000)))
    return t^.share()


comptime ROWS = 300_000          # 7.2 MB of columns: over a 1 MB fake GPU several times


def grouped(var q: Query) raises -> Query:
    return q^.where(col("w") > -4000).group_by(col("k"), groups=8).agg(sum(col("v")), count(), min_of(col("w")), max_of(col("w")))


def test_the_budget_is_read_from_the_environment() raises:
    expect(parse_size("512M") == 512 * 1024 * 1024 and parse_size("64KB") == 64 * 1024 and parse_size("1.5G") == 1536 * 1024 * 1024
           and parse_size("4096") == 4096, "sizes")
    var none = Env(GPU_BUDGET_ENV, "")
    none.clear()
    expect(gpu_budget_override(0) == -1, "unset: no override")
    none.set("2M")
    expect(gpu_budget_override(0) == 2 * 1024 * 1024 and gpu_budget_override(1) == 2 * 1024 * 1024, "every GPU")
    none.set("0:512M,1:2G")
    expect(gpu_budget_override(0) == 512 * 1024 * 1024 and gpu_budget_override(1) == 2048 * 1024 * 1024 and gpu_budget_override(2) == -1,
           "per GPU")
    _ = none^                                                 # (a value is destroyed at its last use: this keeps the variable set to here)


def test_a_table_over_the_budget_runs_in_pieces() raises:
    """compute(GPU) on a table 7x the GPU: row ranges are uploaded in turn, each fits, the merged answer is the CPU's."""
    var b = budget("1M")
    var t = make_table(ROWS, 1)
    var dt = DeviceTable(t)
    expect(not dt.is_resident() and dt.bytes() == 0 and dt.needed_bytes() >= 3 * 8 * ROWS, "no device copy: " + String(dt.bytes()))
    var g = grouped(Query(t).on_device(dt)).compute(GPU)
    expect(g.device == GPU and g.fallback_reason == "", "ran on the GPU: `" + g.fallback_reason + "`")
    expect(g.pieces >= 8 and g.gpu_pieces == g.pieces, "pieces that fit 0.9 MB: " + String(g.pieces) + " (" + String(g.gpu_pieces) + " on the GPU)")
    same(g, grouped(Query(t)).compute(CPU), "pieces")
    same(Query(t).on_device(dt).agg(count()).compute(GPU), Query(t).agg(count()).compute(CPU), "count() reads no column")
    same(Query(t).on_device(dt).where(col("v") > 0).agg(sum(col("v")), min_of(col("w"))).compute(GPU),
         Query(t).where(col("v") > 0).agg(sum(col("v")), min_of(col("w"))).compute(CPU), "no group by")
    dt.release()
    _ = b^


def test_a_table_under_the_budget_stays_resident_in_one_launch() raises:
    var b = budget("64M")
    var t = make_table(ROWS, 2)
    var dt = DeviceTable(t)
    expect(dt.is_resident() and dt.bytes() >= 3 * 8 * ROWS, "uploaded")
    var g = grouped(Query(t).on_device(dt)).compute(GPU)
    expect(g.device == GPU and g.pieces == 1 and g.gpu_pieces == 1, "one launch")
    same(g, grouped(Query(t)).compute(CPU), "resident")
    dt.release()
    _ = b^


def test_auto_streams_a_too_big_table_and_keeps_what_fits_resident() raises:
    """F-196: AUTO runs a table over the budget on the GPU in pieces (the rule is rows and a program the kernel takes), and the
    pieces that fit stay on the device: the second query uploads only what the first one's pieces left no room for."""
    var t = make_table(1_100_000, 3)
    var r = Env(GPU_BUDGET_ENV, "64M")
    var fits = DeviceTable(t)
    var small = grouped(Query(t).on_device(fits)).compute(AUTO)
    expect(small.device == GPU and small.fallback_reason == "", "a table that fits: AUTO takes the GPU")
    fits.release()
    r.set("2M")
    var dt = DeviceTable(t)
    var want = grouped(Query(t)).compute(CPU)
    var a = grouped(Query(t).on_device(dt)).compute(AUTO)
    expect(a.device == GPU and a.fallback_reason == "" and a.pieces > 10 and a.gpu_pieces == a.pieces,
           "AUTO: the GPU, in pieces: " + String(a.pieces) + " `" + a.fallback_reason + "`")
    same(a, want, "AUTO over budget")
    var up1 = dt.piece_uploads()
    var held1 = dt.piece_buffers()
    expect(up1 > 0 and up1 % a.pieces == 0, "every piece went up once: " + String(up1) + " buffers for " + String(a.pieces) + " pieces")
    expect(held1 > 0 and held1 < up1, "some pieces stayed, not all: " + String(held1) + " of " + String(up1))
    expect(dt.piece_bytes() <= 2 * 1024 * 1024 // 100 * 90, "and they fit the budget: " + String(dt.piece_bytes()))
    var again = grouped(Query(t).on_device(dt)).compute(AUTO)
    same(again, want, "second query")
    expect(dt.piece_uploads() - up1 == up1 - held1,
           "the second query uploads only what was evicted: " + String(dt.piece_uploads() - up1) + " of " + String(up1))
    var held2 = dt.piece_buffers()
    var third = grouped(Query(t).on_device(dt)).compute(GPU)
    same(third, want, "third query, compute(GPU)")
    expect(dt.piece_uploads() - up1 - (up1 - held1) == up1 - held2, "and so does the third: " + String(dt.piece_uploads()))
    dt.release()
    expect(dt.piece_buffers() == 0 and dt.piece_bytes() == 0, "release gives the pieces back")
    _ = r^


def test_auto_keeps_a_too_big_table_on_the_cpu_when_the_gpu_is_the_wrong_call() raises:
    var t = make_table(1_100_000, 3)
    var r = Env(GPU_BUDGET_ENV, "2M")
    var dt = DeviceTable(t)
    var h = Query(t).on_device(dt).group_by(col("k"), groups=8).agg(count_distinct(col("w"))).compute(AUTO)
    expect(h.device == CPU and h.pieces == 0 and "count_distinct" in h.fallback_reason, "holistic: the CPU, and why: `" + h.fallback_reason + "`")
    same(h, Query(t).group_by(col("k"), groups=8).agg(count_distinct(col("w"))).compute(CPU), "holistic over budget")
    var tiny = make_table(5000, 3)
    var small = DeviceTable(tiny)
    var s = grouped(Query(tiny).on_device(small)).compute(AUTO)
    same(s, grouped(Query(tiny)).compute(CPU), "a small table")
    dt.release()
    _ = r^


def test_a_frames_edits_ride_along_with_every_piece() raises:
    var b = budget("1M")
    var t = make_table(ROWS, 4)
    var dt = DeviceTable(t)
    var f = Frame(t)
    var rng = Rng(7)
    for _ in range(3000):
        f.set(f.column("w"), rng.int(0, ROWS - 1), Int64(rng.int(-9000, 9000)))
    for _ in range(500):
        f.set_null(f.column("v"), rng.int(0, ROWS - 1))
    for _ in range(800):
        var row = rng.int(0, ROWS - 1)
        if f.alive(row):
            f.remove(row)
    for _ in range(20):
        _ = f.append(["3", "123456", "77"])
    var g = grouped(Query(f).on_device(dt)).compute(GPU)
    expect(g.device == GPU and g.pieces >= 8, "pieces: " + String(g.pieces))
    same(g, grouped(Query(f)).compute(CPU), "frame over pieces")
    dt.release()
    _ = b^


def other(var q: Query) raises -> Query:
    return q^.group_by(col("k"), groups=8).agg(sum(col("w")), count(), max_of(col("v")))


def test_auto_on_a_frame_with_edits_appends_and_removes() raises:
    """F-196: AUTO streams a frame over the budget; its edits, appends and removes ride along, with pieces resident from the
    earlier queries and the frame changing between them."""
    var b = budget("1M")
    var t = make_table(1_100_000, 11)
    var dt = DeviceTable(t)
    var f = Frame(t)
    var rng = Rng(5)
    for round in range(3):
        for _ in range(2000):
            var r0 = rng.int(0, 1_099_999)
            if f.alive(r0):
                f.set(f.column("w"), r0, Int64(rng.int(-9000, 9000)))
        for _ in range(300):
            var row = rng.int(0, 1_099_999)
            if f.alive(row):
                f.remove(row)
        for _ in range(10):
            _ = f.append(["3", "123456", "77"])
        var a = grouped(Query(f).on_device(dt)).compute(AUTO)
        expect(a.device == GPU and a.fallback_reason == "" and a.pieces > 10, "round " + String(round) + ": `" + a.fallback_reason + "`")
        same(a, grouped(Query(f)).compute(CPU), "frame round " + String(round))
        same(other(Query(f).on_device(dt)).compute(AUTO), other(Query(f)).compute(CPU), "frame other, round " + String(round))
    dt.release()
    _ = b^


def test_the_budget_shrinks_and_grows_between_queries() raises:
    """The pieces the last query left are no longer in use when the next one starts: a smaller budget evicts them instead of
    sending a piece to the CPU, and a bigger one cuts bigger pieces."""
    var t = make_table(1_100_000, 12)
    var want = grouped(Query(t)).compute(CPU)
    var b = budget("2M")
    var dt = DeviceTable(t)
    same(grouped(Query(t).on_device(dt)).compute(AUTO), want, "2M")
    for size in [String("400K"), String("300K"), String("3M")]:
        b.set(size)
        var a = grouped(Query(t).on_device(dt)).compute(AUTO)
        expect(a.device == GPU and a.fallback_reason == "", size + ": all on the GPU: `" + a.fallback_reason + "`")
        same(a, want, size)
        expect(dt.piece_bytes() <= parse_size(size) // 100 * 90, size + ": held " + String(dt.piece_bytes()))
    dt.release()
    _ = b^


def test_a_different_query_between_two_identical_ones() raises:
    var t = make_table(1_100_000, 13)
    var b = budget("2M")
    var dt = DeviceTable(t)
    var wg = grouped(Query(t)).compute(CPU)
    var wo = other(Query(t)).compute(CPU)
    same(grouped(Query(t).on_device(dt)).compute(AUTO), wg, "first")
    var up1 = dt.piece_uploads()
    var o = other(Query(t).on_device(dt)).compute(AUTO)
    expect(o.device == GPU and o.fallback_reason == "", "the other shape: `" + o.fallback_reason + "`")
    same(o, wo, "other")
    var third = grouped(Query(t).on_device(dt)).compute(AUTO)
    expect(third.device == GPU and third.fallback_reason == "", "third: `" + third.fallback_reason + "`")
    same(third, wg, "third")
    expect(dt.piece_bytes() <= 2 * 1024 * 1024 // 100 * 90, "held " + String(dt.piece_bytes()))
    expect(up1 > 0, "the first query uploaded")
    dt.release()
    _ = b^


def test_the_gpu_scan_cuts_a_group_over_the_budget_into_ranges() raises:
    var b = budget("1M")
    var t = make_table(ROWS, 5)
    var want = grouped(Query(t)).compute(CPU)
    write_parquet("f189_small_groups.parquet", t, "", ZSTD, 10_000)                # 30 groups of 240 KB: each fits
    var fits = grouped(Query(scan_parquet("f189_small_groups.parquet"))).compute(GPU)
    expect(fits.device == GPU and fits.pieces == 30 and fits.gpu_pieces == 30, "a group at a time: " + String(fits.pieces))
    same(fits, want, "groups that fit")
    write_parquet("f189_big_groups.parquet", t, "", ZSTD, 150_000)                  # 2 groups of 3.6 MB: each over the budget
    var big = scan_parquet("f189_big_groups.parquet")
    var g = grouped(Query(big)).compute(GPU)
    expect(g.device == GPU and g.fallback_reason == "", "GPU: each group in row ranges, on the GPU: `" + g.fallback_reason + "`")
    same(g, want, "groups over the budget")
    var a = grouped(Query(big).auto_gpu_ops(0)).compute(AUTO)
    expect(a.device == GPU and a.fallback_reason == "", "AUTO: each group in row ranges too, on the GPU: `" + a.fallback_reason + "`")
    same(a, want, "AUTO scan over budget")
    _ = b^


def test_a_csv_scan_over_the_budget() raises:
    var b = budget("1M")
    var t = make_table(60_000, 6)
    var text = String("k,v,w\n")
    for i in range(t.rows()):
        for c in range(3):
            if c > 0:
                text += ","
            if not t.is_null(c, i):
                text += String(t.get(c, i))
        text += "\n"
    var f = open("f189_scan.csv", "w")
    f.write(text)
    f^.close()
    var scan = scan_csv("f189_scan.csv", CsvOptions(group_rows=40_000))             # groups of 960 KB and 480 KB: the first is over the budget (Apple's plan keeps 254 KB of it for buffers)
    var g = grouped(Query(scan)).compute(GPU)
    expect(g.device == GPU, "a CSV file's groups cut into ranges: `" + g.fallback_reason + "`")
    same(g, grouped(Query(t)).compute(CPU), "csv scan over budget")
    var auto = grouped(Query(scan).auto_gpu_ops(0)).compute(AUTO)
    expect(auto.device == GPU and auto.fallback_reason == "", "AUTO: the GPU in ranges: `" + auto.fallback_reason + "`")
    same(auto, g, "csv AUTO")
    _ = b^


def test_a_failed_piece_reruns_on_the_cpu_with_the_same_answer() raises:
    var b = budget("1M")
    var t = make_table(ROWS, 8)
    var dt = DeviceTable(t)
    var want = grouped(Query(t)).compute(CPU)
    var fail = Env(GPU_FAIL_ENV, "3")
    var g = grouped(Query(t).on_device(dt)).compute(GPU)
    expect(g.device == CPU and g.pieces >= 8 and g.gpu_pieces == g.pieces - 1, "one piece left the GPU: " + String(g.gpu_pieces) + " of " + String(g.pieces))
    expect("could not hold a piece of" in g.fallback_reason and "out of memory" in g.fallback_reason, "and says why: `" + g.fallback_reason + "`")
    same(g, want, "piece 3 on the CPU")
    fail.set("1")
    same(grouped(Query(t).on_device(dt)).compute(GPU), want, "the first piece on the CPU")
    b.set("64M")                                              # (a budget the table fits, so the upload is tried)
    fail.set("0")
    var up = DeviceTable(t)
    expect(not up.is_resident() and up.bytes() == 0 and up.oom_free() > 0, "an upload that fails is undone and remembered")
    fail.clear()
    var after = grouped(Query(t).on_device(up)).compute(GPU)
    expect(after.device == GPU and after.pieces == 1, "the handle still answers on the GPU, uploading for the query")
    same(after, want, "after a failed upload")
    up.release()
    dt.release()
    _ = fail^
    _ = b^


def test_a_failure_on_a_resident_table_falls_back_and_auto_remembers_it() raises:
    var t = make_table(1_100_000, 9)
    var b = budget("64M")
    var dt = DeviceTable(t)
    expect(dt.is_resident(), "resident under 64M")
    var want = grouped(Query(t)).compute(CPU)
    var fail = Env(GPU_FAIL_ENV, "1")
    var g = grouped(Query(t).on_device(dt)).compute(GPU)
    expect(g.device == CPU and "could not allocate" in g.fallback_reason, "GPU: the CPU answered: `" + g.fallback_reason + "`")
    same(g, want, "GPU after a failed allocation")
    fail.clear()
    expect(dt.oom_free() == 64 * 1024 * 1024, "the free memory at the failure is remembered: " + String(dt.oom_free()))
    var a = grouped(Query(t).on_device(dt)).compute(AUTO)
    expect(a.device == CPU and "earlier query ran out of GPU memory" in a.fallback_reason, "AUTO remembers: `" + a.fallback_reason + "`")
    same(a, want, "AUTO while remembered")
    b.set("128M")                                              # twice the free memory it failed at: worth another try
    var again = grouped(Query(t).on_device(dt)).compute(AUTO)
    expect(again.device == GPU and again.fallback_reason == "", "AUTO tries the GPU again: `" + again.fallback_reason + "`")
    same(again, want, "AUTO retried")
    expect(dt.oom_free() == 0, "and forgets")
    dt.release()
    _ = fail^
    _ = b^


def test_a_failed_group_runs_on_the_cpu_and_the_scan_remembers() raises:
    var b = budget("64M")
    var t = make_table(ROWS, 10)
    write_parquet("f189_fail.parquet", t, "", ZSTD, 20_000)                          # 15 groups
    var scan = scan_parquet("f189_fail.parquet")
    var want = grouped(Query(t)).compute(CPU)
    var fail = Env(GPU_FAIL_ENV, "4")
    var g = grouped(Query(scan)).compute(GPU)
    expect(g.device == CPU and g.pieces == 15 and g.gpu_pieces == 3, "groups 1-3 on the GPU, the rest after the failure on the CPU: " + String(g.gpu_pieces))
    expect("could not hold a row group" in g.fallback_reason, "`" + g.fallback_reason + "`")
    same(g, want, "scan with a failed group")
    fail.clear()
    var a = grouped(Query(scan).auto_gpu_ops(0)).compute(AUTO)
    expect(a.device == CPU and "earlier query ran out of GPU memory" in a.fallback_reason, "AUTO remembers on the file: `" + a.fallback_reason + "`")
    same(a, want, "AUTO scan while remembered")
    b.set("128M")
    var again = grouped(Query(scan).auto_gpu_ops(0)).compute(AUTO)
    expect(again.device == GPU and again.pieces == 15 and again.gpu_pieces == 15, "AUTO tries again: `" + again.fallback_reason + "`")
    same(again, want, "AUTO scan retried")
    _ = fail^
    _ = b^


def test_buffers_that_cannot_fit_say_so() raises:
    """3M groups need slots x 3M x 8 bytes of output: more than a 32 MB GPU has, however the rows are cut."""
    var t = Table.empty()
    var k = t.add_column("k", INT)
    var v = t.add_column("v", INT)
    for i in range(1_100_000):
        t.append(k, Int64(i % 3_000_000))
        t.append(v, Int64(i % 7))
    var s = t^.share()
    var b = budget("32M")
    var dt = DeviceTable(s)
    expect(dt.is_resident(), "the 17.6 MB table fits: " + String(dt.needed_bytes()))
    var a = Query(s).on_device(dt).group_by(col("k"), groups=3_000_000).agg(sum(col("v")), count()).compute(AUTO)
    expect(a.device == CPU and "buffers need" in a.fallback_reason and "budget of" in a.fallback_reason, "AUTO: `" + a.fallback_reason + "`")
    var msg = String("")
    try:
        _ = Query(s).on_device(dt).group_by(col("k"), groups=3_000_000).agg(sum(col("v")), count()).compute(GPU)
    except e:
        msg = String(e)
    expect("buffers need" in msg and "budget of" in msg, "GPU raises a readable error: `" + msg + "`")
    dt.release()
    _ = b^


def test_a_partial_total_past_int64_is_settled_by_the_whole() raises:
    """+2^62 for 30000 rows, then -2^62 for 30000: the running total passes int64 half way, the whole sums to 0. Whatever the CPU
    answers (a total, or its overflow error) the pieces answer too."""
    var t = Table.empty()
    var k = t.add_column("k", INT)
    var v = t.add_column("v", INT)
    for i in range(60_000):
        t.append(k, Int64(i % 2))
        t.append(v, Int64(1 << 62) if i < 30_000 else -Int64(1 << 62))
    var s = t^.share()
    var b = budget("1M")
    var dt = DeviceTable(s)
    expect(not dt.is_resident(), "60000 rows x 16 bytes (960 KB) do not fit 0.9 MB: " + String(dt.needed_bytes()))
    var cpu_msg = String("")
    var cpu = QueryResult()
    try:
        cpu = Query(s).agg(sum(col("v")), count()).compute(CPU)
    except e:
        cpu_msg = String(e)
    var gpu_msg = String("")
    var g = QueryResult()
    try:
        g = Query(s).on_device(dt).agg(sum(col("v")), count()).compute(GPU)
    except e:
        gpu_msg = String(e)
    expect(gpu_msg == cpu_msg, "same outcome: gpu `" + gpu_msg + "`, cpu `" + cpu_msg + "`")
    if cpu_msg == "":
        same(g, cpu, "int64 partials")
    dt.release()
    _ = b^


def test_a_bad_budget_is_refused() raises:
    var bad: List[String] = ["-5M", "inf", "nan", "9999999999999G", "0", "1e3", "M", "", "0:512M,1:junk", "0:512M,x:1M", "2M,junk", "1..5G", "1.2.3", "."]
    var e = Env(GPU_BUDGET_ENV, "")
    for text in bad:
        if text == "":
            continue
        e.set(text)
        var msg = String("")
        try:
            _ = gpu_budget_override(0)
        except err:
            msg = String(err)
        expect("MXFRAME_GPU_MEM_BUDGET" in msg and "not" in msg, "`" + text + "` is refused: `" + msg + "`")
    _ = e^


def test_a_nullable_column_and_a_smaller_group_after_a_bigger_one() raises:
    """The device buffers only grow: a smaller group after a bigger one must copy its own n values and bitmap bytes, not the
    buffer's length (a copy moves the whole buffer it is given)."""
    var b = budget("64M")
    for n in [2037, 1100, 2100]:
        var t = make_table(n, UInt64(n))
        write_parquet("f189_odd.parquet", t, "", ZSTD, 1000)           # groups of 1000, then what is left
        var scan = scan_parquet("f189_odd.parquet")
        var g = grouped(Query(scan)).compute(GPU)
        expect(g.device == GPU and g.pieces == (n + 999) // 1000 and g.gpu_pieces == g.pieces, "rows " + String(n) + ": " + g.fallback_reason)
        same(g, grouped(Query(t)).compute(CPU), "groups of 1000 then " + String(n % 1000))
    _ = b^


def make_wide(n: Int, seed: UInt64) raises -> SharedTable:
    """region TEXT (5 words), carrier INT 0..3 (some null), revenue DECIMAL(2) (some null, some past int32)."""
    var t = Table.empty()
    var g = t.add_column("region", TEXT)
    var c = t.add_column("carrier", INT)
    var r = t.add_column("revenue", DECIMAL, scale=2)
    var words: List[String] = ["West", "East", "North", "South", "Central"]
    for w in words:
        _ = t.add_word(g, w)
    var rng = Rng(seed)
    for i in range(n):
        t.append(g, Int64(rng.int(0, 4)))
        if i % 17 == 4:
            t.append_null(c)
        else:
            t.append(c, Int64(rng.int(0, 3)))
        if i % 11 == 2:
            t.append_null(r)
        else:
            t.append(r, Int64(rng.int(-5_000_000_000, 5_000_000_000)))
    return t^.share()


def wide(var q: Query) raises -> Query:
    return q^.group_by(col("region"), groups=5).agg(sum(col("revenue")), mean(col("revenue")), count(col("revenue")),
                                                    min_of(col("region")), max_of(col("region")), max_of(col("carrier")))


def test_decimal_and_text_columns_in_pieces() raises:
    var b = budget("1M")
    var t = make_wide(200_000, 11)
    var dt = DeviceTable(t)
    expect(not dt.is_resident(), "not resident")
    var g = wide(Query(t).on_device(dt)).compute(GPU)
    expect(g.device == GPU and g.pieces >= 5 and g.gpu_pieces == g.pieces, "pieces: " + String(g.pieces) + " `" + g.fallback_reason + "`")
    same(g, wide(Query(t)).compute(CPU), "decimal / text pieces")
    write_parquet("f189_wide.parquet", t, "", ZSTD, 100_000)           # 2 groups of 2.4 MB: each over the budget
    var s = wide(Query(scan_parquet("f189_wide.parquet"))).compute(GPU)
    expect(s.device == GPU, "scan: `" + s.fallback_reason + "`")
    same(s, wide(Query(t)).compute(CPU), "decimal / text scan ranges")
    dt.release()
    _ = b^


def test_a_csv_scan_with_empty_cells_in_pieces() raises:
    var b = budget("1M")
    var t = make_wide(60_000, 12)
    var text = String("region,carrier,revenue\n")
    for i in range(t.rows()):
        text += t.text_of(0, Int(t.get(0, i))) + ","
        if not t.is_null(1, i):
            text += String(t.get(1, i))
        text += ","
        if not t.is_null(2, i):
            var v = t.get(2, i)
            var a = v if v >= 0 else -v
            text += ("-" if v < 0 else "") + String(a // 100) + "." + ("0" if a % 100 < 10 else "") + String(a % 100)
        text += "\n"
    var f = open("f189_wide.csv", "w")
    f.write(text)
    f^.close()
    var scan = scan_csv("f189_wide.csv", CsvOptions(group_rows=40_000))
    var g = wide(Query(scan)).compute(GPU)
    expect(g.device == GPU, "csv: `" + g.fallback_reason + "`")
    var cpu = wide(Query(scan)).compute(CPU)
    same(g, cpu, "csv with empty cells")
    _ = b^


def main() raises:
    test_the_budget_is_read_from_the_environment()
    if not gpu_available():
        print("no GPU: skipped")
        return
    test_a_bad_budget_is_refused()
    test_a_nullable_column_and_a_smaller_group_after_a_bigger_one()
    test_decimal_and_text_columns_in_pieces()
    test_a_csv_scan_with_empty_cells_in_pieces()
    test_a_table_over_the_budget_runs_in_pieces()
    test_a_table_under_the_budget_stays_resident_in_one_launch()
    test_auto_streams_a_too_big_table_and_keeps_what_fits_resident()
    test_auto_on_a_frame_with_edits_appends_and_removes()
    test_the_budget_shrinks_and_grows_between_queries()
    test_a_different_query_between_two_identical_ones()
    test_auto_keeps_a_too_big_table_on_the_cpu_when_the_gpu_is_the_wrong_call()
    test_a_frames_edits_ride_along_with_every_piece()
    test_the_gpu_scan_cuts_a_group_over_the_budget_into_ranges()
    test_a_csv_scan_over_the_budget()
    test_a_failed_piece_reruns_on_the_cpu_with_the_same_answer()
    test_a_failure_on_a_resident_table_falls_back_and_auto_remembers_it()
    test_a_failed_group_runs_on_the_cpu_and_the_scan_remembers()
    test_buffers_that_cannot_fit_say_so()
    test_a_partial_total_past_int64_is_settled_by_the_whole()
    print("all gpu oom tests passed")
