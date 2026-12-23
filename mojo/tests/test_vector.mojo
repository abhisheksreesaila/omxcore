# F-224 / F-225: VectorIndex.search on the CPU and the GPU equals a brute force exactly. Vectors are small integers,
# so every dot product is exact in float32 whatever the order of the sum, and ties (equal scores) go to the lower id
# everywhere. Skips the GPU half when there is no GPU.
from omxcore import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, gpu_available
from omxcore.vector import _top_hits
from omxcore.gpu import HAS_GPU
from max.gpu.host import DeviceContext
from std.math import sqrt


struct Rng(Movable):
    var s: UInt64

    def __init__(out self, seed: UInt64):
        self.s = seed * 0x9E3779B97F4A7C15 + 1

    def next(mut self) -> UInt64:
        self.s ^= self.s << 13
        self.s ^= self.s >> 7
        self.s ^= self.s << 17
        return self.s

    def int(mut self, lo: Int, hi: Int) -> Int:
        return lo + Int(self.next() % UInt64(hi - lo + 1))


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def before(sa: Float64, ia: Int, sb: Float64, ib: Int) -> Bool:
    return sa > sb or (sa == sb and ia < ib)


def brute(scores: List[Float64], ok: List[Bool], k: Int) -> List[Int]:
    """Ids of the k best (score desc, id asc) among ok, by selection: the plainest possible oracle."""
    var taken = List[Bool](length=len(scores), fill=False)
    var out = List[Int]()
    for _ in range(k):
        var best = -1
        for i in range(len(scores)):
            if ok[i] and not taken[i] and (best < 0 or before(scores[i], i, scores[best], best)):
                best = i
        if best < 0:
            break
        taken[best] = True
        out.append(best)
    return out^


def ids(h: List[Hit]) -> List[Int]:
    var o = List[Int]()
    for x in h:
        o.append(x.id)
    return o^


def same(a: List[Int], b: List[Int], label: String) raises:
    var ok = len(a) == len(b)
    if ok:
        for i in range(len(a)):
            if a[i] != b[i]:
                ok = False
    if not ok:
        var sa = String()
        var sb = String()
        for x in a:
            sa += String(x) + " "
        for x in b:
            sb += String(x) + " "
        raise Error("FAILED: " + label + "\n  got  " + sa + "\n  want " + sb)


def bitmap(ok: List[Bool]) -> List[UInt8]:
    var m = List[UInt8](length=(len(ok) + 7) // 8, fill=0)
    for i in range(len(ok)):
        if ok[i]:
            m[i >> 3] |= UInt8(1) << UInt8(i & 7)
    return m^


def run(n_groups: Int, per: Int, dim: Int, seed: UInt64) raises:
    var rng = Rng(seed)
    var n = n_groups * per
    var data = List[Float32]()
    var groups = List[Int]()
    for r in range(n):
        for _ in range(dim):
            data.append(Float32(rng.int(-3, 3)))
        groups.append((r * 7 + 3) % n_groups)        # groups interleaved, not contiguous
    for d in range(dim):                               # row 5 duplicates row 3: an exact tie
        data[5 * dim + d] = data[3 * dim + d]
    var idx = VectorIndex(dim)
    idx.add_rows(data, groups)
    idx.build(use_gpu=True)
    var q = List[Float32]()
    for _ in range(dim):
        q.append(Float32(rng.int(-2, 2)))
    for d in range(dim):
        q[d] = data[3 * dim + d]
    var dot = List[Float64]()
    for r in range(n):
        var s = Float64(0)
        for d in range(dim):
            s += Float64(data[r * dim + d]) * Float64(q[d])
        dot.append(s)
    var keep_ok = List[Bool]()
    for r in range(n):
        keep_ok.append(r % 5 != 1)
    var all_ok = List[Bool](length=n, fill=True)
    var devices = List[Int]()
    devices.append(0)
    if idx.on_gpu():
        devices.append(1)
    var tag = "n=" + String(n) + " dim=" + String(dim)
    for dev in devices:
        var where = (" gpu " if dev == 1 else " cpu ") + tag
        for k in [1, 10, 100, 512]:
            same(ids(idx.search(q, k, VEC_ROWS, device=dev)), brute(dot, all_ok, k), "rows k=" + String(k) + where)
            same(ids(idx.search(q, k, VEC_ROWS, keep=bitmap(keep_ok), device=dev)), brute(dot, keep_ok, k), "rows filtered k=" + String(k) + where)
        # rows of excluded groups leave the answer (VEC_ROWS + exclude)
        var rok = keep_ok.copy()
        for r in range(n):
            if groups[r] == groups[3] or groups[r] == 0:
                rok[r] = False
        same(ids(idx.search(q, 30, VEC_ROWS, keep=bitmap(keep_ok), exclude=[groups[3], 0], device=dev)), brute(dot, rok, 30), "rows excluded" + where)
        var top2 = ids(idx.search(q, 2, VEC_ROWS, device=dev))
        expect(top2[0] == 3 and top2[1] == 5, "the tie goes to the lower row id" + where)
        # group max over kept rows, two groups excluded
        var gbest = List[Float64](length=n_groups, fill=-1e300)
        var gany = List[Bool](length=n_groups, fill=False)
        for r in range(n):
            if keep_ok[r]:
                gany[groups[r]] = True
                gbest[groups[r]] = max(gbest[groups[r]], dot[r])
        var gok = gany.copy()
        gok[groups[3]] = False
        gok[0] = False
        var excl: List[Int] = [groups[3], 0]
        for k in [1, 7, 50]:
            same(ids(idx.search(q, k, VEC_GROUP_MAX, keep=bitmap(keep_ok), exclude=excl, device=dev)), brute(gbest, gok, k), "group max k=" + String(k) + where)
        # group mean: the reference recomputes the normalised means in float64 and ranks; integer data does not make
        # these exact, so compare against the index's own float32 means scored in float64 (the ranking rule is what's tested)
        var gm = List[Float64](length=n_groups, fill=0)
        for g in range(n_groups):
            var s = Float64(0)
            for d in range(dim):
                s += Float64(idx.gmean[g * dim + d]) * Float64(q[d])
            gm[g] = s
        var gall = List[Bool](length=n_groups, fill=True)
        gall[1] = False
        var got = idx.search(q, 20, VEC_GROUP_MEAN, exclude=[1], device=dev)
        var want = brute(gm, gall, 20)
        for i in range(len(got)):           # equal scores within float32 rounding may swap; the score sequence must match
            expect(abs(Float64(got[i].score) - gm[want[i]]) < 1e-4, "group mean rank " + String(i) + where)
        expect(len(got) == len(want), "group mean count" + where)
    # by example: the query for groups {2, 4} is the mean of their means, normalised
    var qe = idx.group_vector([2, 4])
    var norm = Float64(0)
    for d in range(dim):
        norm += Float64(qe[d]) * Float64(qe[d])
    expect(abs(sqrt(norm) - 1) < 1e-5, "group_vector is a unit vector")
    print("ok", tag, "groups", n_groups, "gpu" if idx.on_gpu() else "cpu only")


def edge_cases() raises:
    """From the review: a group id with no rows is never an answer; a NaN score is never an answer (CPU and GPU agree);
    an exclusion that names no group raises."""
    var data: List[Float32] = [1, 0,  0, 1,  -1, 0,  0.5, 0]
    var nan = Float32(from_bits=UInt32(0x7FC00000))
    data[2] = nan                                     # row 1's vector is NaN
    var idx = VectorIndex(2)
    idx.add_rows(data, [0, 1, 3, 3])                  # group 2 has no rows
    idx.build(use_gpu=True)
    var q: List[Float32] = [1, 0]
    var devices = List[Int]()
    devices.append(0)
    if idx.on_gpu():
        devices.append(1)
    for dev in devices:
        var where = " gpu" if dev == 1 else " cpu"
        same(ids(idx.search(q, 10, VEC_ROWS, device=dev)), [0, 3, 2], "NaN row left out" + where)
        same(ids(idx.search(q, 10, VEC_GROUP_MEAN, device=dev)), [0, 3], "empty group 2 and the NaN group 1 left out" + where)
        same(ids(idx.search(q, 10, VEC_GROUP_MAX, device=dev)), [0, 3], "group max: no empty group, no NaN group" + where)
        try:
            _ = idx.search(q, 3, VEC_GROUP_MEAN, exclude=[9], device=dev)
            raise Error("FAILED: exclude of a missing group must raise")
        except e:
            expect("no group 9" in String(e), "clear error: " + String(e))
    # F-274: one broken row takes away its group's mean, not the group's good rows; NaN and -inf scores never answer, +inf ranks first (as in SQL)
    for bad in [UInt32(0x7FC00000), UInt32(0x7F800000), UInt32(0xFF800000)]:
        var d2: List[Float32] = [1, 1,  3, 1,  0, 0,  2, 1,  -1, 1]
        d2[4] = Float32(from_bits=bad)                # row 2, in group 1 beside rows 1 and 3
        for grouped in [True, False]:
            var ix = VectorIndex(2)
            ix.add_rows(d2, [0, 1, 1, 1, 2] if grouped else List[Int]())
            ix.build(use_gpu=True)
            var q2: List[Float32] = [1, 1]
            for dev in devices:
                var where = (" gpu" if dev == 1 else " cpu") + String(" bits ") + String(bad)
                var rows: List[Int] = [2, 1, 3, 0, 4] if bad == 0x7F800000 else [1, 3, 0, 4]
                same(ids(ix.search(q2, 10, VEC_ROWS, device=dev)), rows, "only the broken row left out" + where)
                if grouped:
                    same(ids(ix.search(q2, 10, VEC_GROUP_MAX, device=dev)), [1, 0, 2], "the group answers with its best good row" + where)
                    same(ids(ix.search(q2, 10, VEC_GROUP_MEAN, device=dev)), [0, 2], "no mean to rank by" + where)
                    same(ids(ix.search(q2, 10, VEC_ROWS, exclude=[1], device=dev)), [0, 4], "an excluded group's rows stay out" + where)
                    var only: List[UInt8] = [0b01100]
                    same(ids(ix.search(q2, 10, VEC_GROUP_MAX, keep=only, device=dev)), [1], "kept: the broken row and a good one" + where)
    print("ok edge cases")


def means() raises:
    """F-270: the group means are computed on every core; they equal the plain one-thread sum bit for bit, uneven groups, a group with a
    NaN and one with no rows included."""
    var rng = Rng(5)
    var dim = 37
    var n = 60_000
    var G = 700
    var data = List[Float32](capacity=n * dim)
    var groups = List[Int](capacity=n)
    for _ in range(n):
        for _ in range(dim):
            data.append(Float32(rng.int(-1000000, 1000000)) / 777777)
        var g = rng.int(0, G - 1)
        groups.append(0 if rng.int(0, 3) == 0 or g == 13 else g)      # group 0 holds a quarter, group 13 nothing
    var bad_row = 0
    while groups[bad_row] != 21:
        bad_row += 1
    data[bad_row * dim + 2] = Float32(from_bits=UInt32(0x7FC00000))
    var idx = VectorIndex(dim)
    idx.add_rows_from(UnsafePointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(data.unsafe_ptr())), n, groups)
    for i in range(n * dim):
        expect(idx.data[i] == data[i] or data[i] != data[i], "value " + String(i) + " copied")
    idx.build(use_gpu=False)
    var acc = List[Float64](length=G * dim, fill=0)
    for r in range(n):
        for d in range(dim):
            acc[groups[r] * dim + d] += Float64(data[r * dim + d])
    for g in range(G):
        var s = Float64(0)
        for d in range(dim):
            s += acc[g * dim + d] * acc[g * dim + d]
        s = sqrt(s)
        for d in range(dim):
            var want = Float32(acc[g * dim + d] / s) if s > 0 else Float32(0)
            expect(idx.gmean[g * dim + d] == want or g == 21, "group " + String(g) + " mean " + String(d))
    for h in idx.search(List[Float32](length=dim, fill=1), 512, VEC_GROUP_MEAN, device=0):
        expect(h.id != 13 and h.id != 21, "no answer from an empty or a NaN group")
    _ = data^
    print("ok means")


def floor_same(idx: VectorIndex, q: List[Float32], what: String, keep: List[UInt8] = List[UInt8]()) raises:
    """The sampled floor, forced on whatever the size (a search takes it from 524,288 scores): the rows' scores on the card, filtered ones
    -inf, against the CPU search."""
    comptime if HAS_GPU:
        var n = idx.rows()
        var s = List[Float32](length=n, fill=Float32(from_bits=UInt32(0xFF800000)))
        for r in range(n):
            if len(keep) == 0 or (keep[r >> 3] >> UInt8(r & 7)) & 1 == 1:
                var v = Float32(0)
                for d in range(idx.dim):
                    v += idx.data[r * idx.dim + d] * q[d]
                if v == v:
                    s[r] = v
        var ctx = DeviceContext()
        var b = ctx.enqueue_create_buffer[DType.float32](n)
        ctx.enqueue_copy(dst_buf=b, src_ptr=s.unsafe_ptr())
        ctx.synchronize()
        var plain = VectorIndex(idx.dim)         # no groups: a group without a usable mean would take its rows out
        plain.add_rows(idx.data, List[Int]())
        plain.build(use_gpu=False)
        for k in [1, 10, 100, 512]:
            var a = _top_hits(ctx, Int(b.unsafe_ptr()), n, k, floor_min=1)
            var c = plain.search(q, k, VEC_ROWS, keep=keep, device=0)
            same(ids(a), ids(c), "floor, " + what + " k=" + String(k))
            for i in range(len(a)):
                expect(a[i].score == c[i].score, "floor score, " + what)
        _ = b^
        _ = s^


def agree(idx: VectorIndex, q: List[Float32], what: String, keep: List[UInt8] = List[UInt8](), exclude: List[Int] = List[Int]()) raises:
    """GPU and CPU give the same ids and scores in every unit."""
    for k in [1, 10, 100, 512]:
        for unit in [VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN]:
            var a = idx.search(q, k, unit, keep=keep, exclude=exclude, device=1)
            var b = idx.search(q, k, unit, keep=keep, exclude=exclude, device=0)
            var w = what + " k=" + String(k) + " unit " + String(unit)
            same(ids(a), ids(b), w)
            for i in range(len(a)):
                expect(a[i].score == b[i].score, "the score, " + w)


def many_edges() raises:
    """F-270 review: 130,000 scores, rows and groups alike (a group a row): nothing passes, groups excluded, NaN and infinite
    values, ties at the floor below a few better rows, and survivors exactly at, and one past, the room for them (half of all)."""
    var n = 130_000
    var q: List[Float32] = [1, 0]
    var groups = List[Int](capacity=n)
    for r in range(n):
        groups.append(r)
    for kind in range(4):
        var data = List[Float32](length=n * 2, fill=1)
        for r in range(n):
            var v = Float32((r * 7919) % n)                   # kind 0: a permutation with NaN and infinite values in it
            if kind == 0 and r % 1000 == 7:
                v = Float32(from_bits=UInt32([0x7FC00000, 0x7F800000, 0xFF800000][(r // 1000) % 3]))
            elif kind == 1:
                v = Float32(9 if r % 5000 == 3 else (5 if r % 7 == 0 else 1))      # a few better rows, then ties on and off the sample
            elif kind >= 2:
                v = 1 if r < n // 2 + kind - 2 else 0         # n / 2 and n / 2 + 1 rows tie at the floor
            data[2 * r] = v
        var idx = VectorIndex(2)
        idx.add_rows(data, groups)
        idx.build(use_gpu=True)
        if not idx.on_gpu():
            return
        var what = "edges " + String(kind)
        agree(idx, q, what)
        floor_same(idx, q, what)
        agree(idx, q, what + " excluded", exclude=[0, 3, 64, 5003, n - 1])
        var none = List[UInt8](length=(n + 7) // 8, fill=0)
        for unit in [VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN]:
            expect(len(idx.search(q, 10, unit, keep=none, device=1)) == 0, "nothing passes: no answer")
        floor_same(idx, q, what + " nothing passes", none)
    print("ok edges")


def small_builds() raises:
    """F-270 review: the index build's small shapes: no rows, no groups, one group, vectors under 8 wide, two appends."""
    var e = VectorIndex(3)
    e.build(use_gpu=True)
    expect(len(e.search([1, 0, 0], 5)) == 0, "no rows: no answer")
    var rng = Rng(9)
    for dim in [1, 3, 8, 19]:
        for grouped in [False, True]:
            var a = List[Float32]()
            for _ in range(500 * dim):
                a.append(Float32(rng.int(-50, 50)))
            var idx = VectorIndex(dim)
            var p = UnsafePointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(a.unsafe_ptr()))
            idx.add_rows_from(p, 200, List[Int](length=200 if grouped else 0, fill=0))
            idx.add_rows_from(p + 200 * dim, 300, List[Int](length=300 if grouped else 0, fill=0))
            for i in range(500 * dim):
                expect(idx.data[i] == a[i], "two appends keep every value")
            _ = a^
            idx.build(use_gpu=True)
            var q = List[Float32](length=dim, fill=1)
            if idx.on_gpu():
                same(ids(idx.search(q, 20, device=1)), ids(idx.search(q, 20, device=0)), "small build dim " + String(dim))
            if grouped:
                expect(idx.n_groups == 1 and len(idx.search(q, 5, VEC_GROUP_MEAN, device=0)) == 1, "one group")
    print("ok small builds")


def many(kind: String, n: Int) raises:
    """F-270: over many scores the GPU sorts only those at or above the k-th best of every 64th: the shapes that could go wrong
    are all scores equal, scores that rise or fall with the row, the best rows all off or all on the sample, and few rows passing.
    The CPU path (checked by brute force above) and the plain expected ids are the reference."""
    var rng = Rng(11)
    var dim = 2
    var data = List[Float32](capacity=n * dim)
    var groups = List[Int](capacity=n)
    for r in range(n):
        var v = 0
        if kind == "random":
            v = rng.int(-4000000, 4000000)
        elif kind == "few values":
            v = rng.int(0, 3)
        elif kind == "rising":
            v = r
        elif kind == "falling":
            v = n - r
        elif kind == "best off the sample":
            v = 1000 + r % 64 if r % 64 != 0 else -r
        elif kind == "best on the sample":
            v = 1000 + r if r % 64 == 0 else -r
        data.append(Float32(v))                      # "equal": all 0
        data.append(1)
        groups.append(r // 3)
    var idx = VectorIndex(dim)
    idx.add_rows(data, groups)
    idx.build(use_gpu=True)
    if not idx.on_gpu():
        return
    var q: List[Float32] = [1, 0]
    for every in [1, 2, 10, 1000, n]:                # which rows pass: all, half, a tenth, a thousandth, only row 0
        var ok = List[Bool](length=n, fill=False)
        for r in range(n):
            ok[r] = r % every == 0 if every == 1 or every == n else (r * 2654435761 >> 7) % every == 0
        var bm = bitmap(ok) if every > 1 else List[UInt8]()
        floor_same(idx, q, kind + " 1 in " + String(every), bm)
        for k in [1, 10, 100, 512]:
            for unit in [VEC_ROWS, VEC_GROUP_MAX]:
                var a = idx.search(q, k, unit, keep=bm, device=1)
                var b = idx.search(q, k, unit, keep=bm, device=0)
                var what = kind + " n=" + String(n) + " 1 in " + String(every) + " k=" + String(k) + " unit " + String(unit)
                same(ids(a), ids(b), what)
                for i in range(len(a)):
                    expect(a[i].score == b[i].score, "the score, " + what)
    if kind == "equal":
        same(ids(idx.search(q, 3, VEC_ROWS, device=1)), [0, 1, 2], "all equal: the lowest ids")
    print("ok many", kind, n)


def main() raises:
    edge_cases()
    run(12, 9, 48, 1)              # small: one tile
    run(400, 13, 768, 2)           # 5,200 rows of 768: three tiles, two passes
    run(3000, 10, 64, 3)           # 30,000 rows: 15 tiles, k 512 -> two merge passes
    means()
    small_builds()
    many_edges()
    for kind in ["random", "few values", "equal", "rising", "falling", "best off the sample", "best on the sample"]:
        many(kind, 200_003)
    many("random", 600_003)           # past the size where a search takes the floor by itself
    many("few values", 600_003)
    var empty = VectorIndex(8)
    try:
        _ = empty.search(List[Float32](length=8, fill=0), 3)
        raise Error("FAILED: search before build must raise")
    except e:
        expect("build()" in String(e), "a clear error before build: " + String(e))
    print("test_vector ok")
