# vector_probe <dir> <dim>: loads <dir>/vecs.f32 (n * dim float32), <dir>/groups.i64 (n int64) and <dir>/queries.json-free
# <dir>/jobs.txt (one search a line: "unit k device mask_file|- exclude,ids|- query_file|g:<ids>") with <dir>/q<i>.f32
# query vectors, builds a VectorIndex, runs every job warm (best of 20), and prints one JSON line a job:
# {"ids": [...], "scores": [...], "ms": best}. tests/test_robot_search_native.py drives it against the Python reference.
from std.sys import argv
from std.time import perf_counter_ns
from omxcore import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN


def read_f32(path: String) raises -> List[Float32]:
    var b = open(path, "r").read_bytes()
    var n = len(b) // 4
    var out = List[Float32](length=n, fill=0)
    var src = b.unsafe_ptr().unsafe_bitcast[Float32]()
    for i in range(n):
        out[i] = src[i]
    _ = b^
    return out^


def read_i64(path: String) raises -> List[Int]:
    var b = open(path, "r").read_bytes()
    var n = len(b) // 8
    var out = List[Int](length=n, fill=0)
    var src = b.unsafe_ptr().unsafe_bitcast[Int64]()
    for i in range(n):
        out[i] = Int(src[i])
    _ = b^
    return out^


def main() raises:
    var args = argv()
    var dir = String(args[1])
    var dim = Int(String(args[2]))
    var t0 = perf_counter_ns()
    var idx = VectorIndex(dim)
    idx.add_rows(read_f32(dir + "/vecs.f32"), read_i64(dir + "/groups.i64"))
    idx.build(use_gpu=True)
    var t1 = perf_counter_ns()
    print('{"build_ms": ' + String(Float64(t1 - t0) / 1e6) + ', "gpu": ' + ("true" if idx.on_gpu() else "false") + ', "rows": ' + String(idx.rows()) + ', "groups": ' + String(idx.n_groups) + "}")
    var lines = open(dir + "/jobs.txt", "r").read().split("\n")
    for line in lines:
        if line.byte_length() == 0:
            continue
        var f = line.split(" ")
        var unit = Int(String(f[0]))
        var k = Int(String(f[1]))
        var device = Int(String(f[2]))
        var keep = List[UInt8]()
        if String(f[3]) != "-":
            keep = open(dir + "/" + String(f[3]), "r").read_bytes()
        var excl = List[Int]()
        if String(f[4]) != "-":
            for s in String(f[4]).split(","):
                excl.append(Int(String(s)))
        var q: List[Float32]
        if String(f[5]).startswith("g:"):
            var gs = List[Int]()
            for s in String(f[5])[byte=2:].split(","):
                gs.append(Int(String(s)))
            q = idx.group_vector(gs)
        else:
            q = read_f32(dir + "/" + String(f[5]))
        var best = Int.MAX
        var hits = List[Hit]()
        for _ in range(20):
            var a = perf_counter_ns()
            hits = idx.search(q, k, unit, keep, excl, device)
            best = min(best, Int(perf_counter_ns() - a))
        var s = String('{"ids": [')
        for i in range(len(hits)):
            s += ("" if i == 0 else ", ") + String(hits[i].id)
        s += '], "scores": ['
        for i in range(len(hits)):
            s += ("" if i == 0 else ", ") + String(hits[i].score)
        s += '], "ms": ' + String(Float64(best) / 1e6) + "}"
        print(s)
