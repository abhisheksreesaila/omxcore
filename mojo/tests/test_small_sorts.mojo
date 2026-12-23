from omxcore.sql import lower_ascii, upper_ascii
from omxcore.frame import _radix_order
from std.random import random_si64

def main() raises:
    if lower_ascii("ÀbC_é9Z[@`{") != "Àbc_é9z[@`{" or upper_ascii("Àbc_é9z[@`{") != "ÀBC_é9Z[@`{" or lower_ascii("") != "":
        raise Error("case")
    var lit = "ABCdefghijklmnopqrstuvwxyzABCdefghijklmnopqrstuvwxyz"
    var keep = String(lit)
    var low = lower_ascii(keep)
    if keep != lit or low != "abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyz":
        raise Error("the input changed")
    for n in [0, 1, 2, 20, 1000, 32_767, 32_768, 40_000]:
        for wide in [3, 300, 1 << 40, Int.MAX]:
            for desc in [False, True]:
                var k = List[Int64](); var r = List[Int]()
                for i in range(n):
                    k.append(random_si64(-Int64(wide), Int64(wide))); r.append(i)
                if n > 2 and wide == Int.MAX:            # both ends of the range, twice each: no overflow, ties in order
                    k[0] = Int64.MIN; k[n - 1] = Int64.MIN; k[1] = Int64.MAX; k[n // 2] = Int64.MAX
                var o = _radix_order(k, r, desc)
                if len(o) != n: raise Error("length")
                for i in range(1, n):
                    var a = k[o[i - 1]]; var b = k[o[i]]
                    if (a < b if desc else a > b) or (a == b and o[i - 1] >= o[i]):
                        raise Error("order " + String(n) + " " + String(wide))
    print("ok")
