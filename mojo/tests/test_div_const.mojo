# F-304: OP_IDIV / OP_IMOD by one constant is a multiplication (`_div_const`). Every quotient and remainder is the machine's own division's, for divisors next to
# every power of two up to 2^63 - 1 and values next to every multiple that could round wrongly, next to zero and at both ends of int64.
from std.random import random_ui64, seed
from omxcore.kernels.pipeline_cpu import _int_op2, FP, LP, OP_IDIV, OP_IMOD


def check(xs: List[Int64], y: Int64) raises:
    var n = len(xs)
    var a = List[Float64](length=n, fill=0.0)
    var b = List[Float64](length=n, fill=0.0)
    var q = List[Float64](length=n, fill=0.0)
    var r = List[Float64](length=n, fill=0.0)
    var ovf: List[Int64] = [0]
    for i in range(n):
        a[i] = Float64(from_bits=UInt64(xs[i]))
        b[i] = Float64(from_bits=UInt64(y))
    _int_op2[OP_IDIV](FP(unsafe_from_address=Int(q.unsafe_ptr())), FP(unsafe_from_address=Int(a.unsafe_ptr())), FP(unsafe_from_address=Int(b.unsafe_ptr())), 0, n,
                      LP(unsafe_from_address=Int(ovf.unsafe_ptr())))
    _int_op2[OP_IMOD](FP(unsafe_from_address=Int(r.unsafe_ptr())), FP(unsafe_from_address=Int(a.unsafe_ptr())), FP(unsafe_from_address=Int(b.unsafe_ptr())), 0, n,
                      LP(unsafe_from_address=Int(ovf.unsafe_ptr())))
    for i in range(n):
        var gq = Int64(q[i].to_bits())
        var gr = Int64(r[i].to_bits())
        if gq != xs[i] // y or gr != xs[i] % y:
            raise Error(String(xs[i]) + " by " + String(y) + ": got " + String(gq) + " rest " + String(gr) + ", want " + String(xs[i] // y) + " rest " + String(xs[i] % y))
    _ = a^
    _ = b^
    _ = q^
    _ = r^
    if ovf[0] != 0:
        raise Error("overflow flag set for " + String(y))


def main() raises:
    seed(7)
    var ys: List[Int64] = [2, 3, 5, 7, 10, 60, 1000, 86_400, 146_097, 60_000_000_000, 3_600_000_000_000, 86_400_000_000_000, Int64.MAX, Int64.MAX - 1]
    for p in range(2, 63):
        for d in range(-2, 3):
            var y = (Int64(1) << Int64(p)) + Int64(d)
            if y > 1:
                ys.append(y)
    for _ in range(3000):
        var y = Int64(random_ui64(0, UInt64(Int64.MAX))) >> Int64(random_ui64(0, 61))
        if y > 1:
            ys.append(y)
    var done = 0
    for y in ys:
        var xs: List[Int64] = [0, 1, -1, Int64.MAX, Int64.MAX - 1, Int64.MIN, Int64.MIN + 1, y, -y, y - 1, 1 - y]
        for _ in range(60):
            var x = Int64(random_ui64(0, UInt64(Int64.MAX))) >> Int64(random_ui64(0, 62))
            var m = x - x % y                                        # a multiple of y, and its two neighbours: where a quotient one off would show
            for v in [x, -x, m, -m, max(m, 1) - 1, 1 - max(m, 1), m if m == Int64.MAX else m + 1]:
                xs.append(v)
        check(xs, y)
        done += len(xs)
    # one lane that differs: not a constant
    var a: List[Float64] = []
    var b: List[Float64] = []
    var q = List[Float64](length=40, fill=0.0)
    for i in range(40):
        a.append(Float64(from_bits=UInt64(i * 1001)))
        b.append(Float64(from_bits=UInt64(7 if i != 38 else 11)))
    var ovf: List[Int64] = [0]
    _int_op2[OP_IDIV](FP(unsafe_from_address=Int(q.unsafe_ptr())), FP(unsafe_from_address=Int(a.unsafe_ptr())), FP(unsafe_from_address=Int(b.unsafe_ptr())), 0, 40,
                      LP(unsafe_from_address=Int(ovf.unsafe_ptr())))
    if Int(q[38].to_bits()) != 38 * 1001 // 11 or Int(q[37].to_bits()) != 37 * 1001 // 7:
        raise Error("a register with two divisors was read as one")
    _ = a^
    _ = b^
    _ = ovf^
    print("division by a constant:", done, "divisions by", len(ys), "divisors are exact")
