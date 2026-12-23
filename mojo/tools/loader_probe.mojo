# F-276: a loader's epoch (batches of 32, the first camera, 3 batches ahead) with a given number of decoders kept.
# Usage: loader_probe <dataset folder> <episodes, evenly spread> <shuffle 0|1> <decoders kept> ...
# Prints per setting the epochs' ms (six after one warm-up), and how long a batch takes in the last one: median, 90th percentile.
from std.sys import argv
from std.time import perf_counter_ns
from omxcore.robot.readers.lerobot import open_lerobot
from omxcore.robot.loader import Loader, LoaderOptions


def main() raises:
    var ds = open_lerobot(String(argv()[1]))
    var n = atol(argv()[2])
    var eps = ds.episodes_table()
    var c = eps.index("episode_index")
    var o = LoaderOptions()
    o.has_cameras = True
    o.cameras = [ds.cameras[0]]
    o.has_state = False
    o.has_action = False
    o.prefetch = 3
    o.shuffle = atol(argv()[3]) != 0
    o.has_episodes = True
    for i in range(n):
        o.episodes.append(Int(eps.get(c, i * (eps.rows() // n))))
    for a in range(4, len(argv())):
        ds.max_decoders = atol(argv()[a])
        var ldr = Loader(ds, o)
        var line = "kept " + String(ds.max_decoders) + " batches " + String(ldr.batch_count()) + " epoch ms"
        var each = List[Int]()
        for epoch in range(7):
            ldr.set_epoch(0)
            each.clear()
            var t0 = perf_counter_ns()
            var t = t0
            while True:
                var b = ldr.next()
                if not b:
                    break
                var now = perf_counter_ns()
                each.append(Int(now - t))
                t = now
            if epoch > 0:
                line += " " + String(Int(perf_counter_ns() - t0) // 1000000)
        sort(each)
        print(line, "| a batch us: median", each[len(each) // 2] // 1000, "p90", each[len(each) * 9 // 10] // 1000)
