from omxcore.robot.readers.lerobot import _wave_end, _file_bytes

def ends(sizes: List[Int], most: Int, budget: Int) raises -> String:
    var s = String()
    var at = 0
    while at < len(sizes):
        at = _wave_end(sizes, at, most, budget)
        s += String(at) + " "
    return s

def main() raises:
    # files read side by side: bounded by count and by their bytes, always at least one, every file once
    if ends([1, 1, 1, 1, 1], 2, 100) != "2 4 5 ": raise Error("count")
    if ends([60, 40, 1, 200, 5, 5], 8, 100) != "2 3 4 6 ": raise Error("bytes")
    if ends([0, 0, 0], 8, 0) != "3 ": raise Error("empty files")
    if ends([500], 8, 100) != "1 " or ends(List[Int](), 8, 100) != "": raise Error("ends")
    if _file_bytes("/no/such/file") != 0 or _file_bytes("/proc/self/exe") <= 0: raise Error("size")
    print("ok")
