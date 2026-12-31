"""The engine's decode plan, the same for every decoder (F-240, docs/design/robot-api.md 4.4, D-W08).

    var want = want_frames(video, times)     # each time's sample, the output slots sorted by the pts they need
    var plan = seek_plan(video, want.need)   # the samples to send, in decode order, and where decoding (re)starts at a keyframe

A decoder (the built-in NVDEC session, or a decoder plugin's send / receive) runs the plan: at each `seek` step it starts a new
run at that keyframe, at the other steps it sends the next sample. Every picture that comes out is matched to the wanted slots by
its pts alone, so a picture a decoder still holds from before a seek cannot land in another frame's slot.

Seeking is GOP-aware: decoding starts at the keyframe at or before a wanted sample and carries on forward, without a new seek,
while the next wanted sample is reachable from the samples already sent (docs/lessons.md 2026-11-13: a rule that seeks on every
keyframe sent dense decoding back 671 times for 1,342 frames).
"""
from .mp4 import Mp4Video


struct Wanted(Movable):
    """What one call asks of a file: `pts[k]` the presentation time slot `slot[k]` needs (sorted by pts; equal frames keep the
    caller's order), and `need` the samples those are, sorted (with repeats)."""
    var pts: List[Int]
    var slot: List[Int]
    var need: List[Int]

    def __init__(out self):
        self.pts = List[Int]()
        self.slot = List[Int]()
        self.need = List[Int]()


def want_frames(video: Mp4Video, times: List[Float64]) raises -> Wanted:
    """The sample played at each time (raises for NaN or a time past the end before anything is decoded), sorted for a decoder."""
    var n = len(times)
    var target = List[Int](capacity=n)
    for i in range(n):
        target.append(video.played_at(times[i]))
    var order = List[Int](capacity=n)
    for i in range(n):
        order.append(i)
    _sort_slots(order, target, video.pts)
    var w = Wanted()
    w.pts = List[Int](capacity=n)
    w.slot = List[Int](capacity=n)
    w.need = List[Int](capacity=n)
    for i in range(n):
        w.pts.append(video.pts[target[order[i]]])
        w.slot.append(order[i])
        w.need.append(target[order[i]])
    sort_ints(w.need)
    return w^


def first_wanted(pts: List[Int], ts: Int) -> Int:
    """The first k with pts[k] == ts (binary search over the sorted list), or -1."""
    var lo = 0
    var hi = len(pts)
    while lo < hi:
        var mid = (lo + hi) // 2
        if pts[mid] < ts:
            lo = mid + 1
        else:
            hi = mid
    if lo >= len(pts) or pts[lo] != ts:
        return -1
    return lo


struct SeekPlan(Movable):
    """The samples to send in order; `seek[k]` when sample[k] is a keyframe a new run starts at."""
    var sample: List[Int]
    var seek: List[Bool]
    var seeks: Int

    def __init__(out self):
        self.sample = List[Int]()
        self.seek = List[Bool]()
        self.seeks = 0


def seek_plan(video: Mp4Video, need: List[Int]) -> SeekPlan:
    """The plan for the sorted samples `need` (repeats allowed), from a decoder that holds no stream (a run starts with a seek)."""
    var p = SeekPlan()
    var next = -1                       # the next sample (decode order) the decoder expects; -1: the next send must seek
    var run_key = -1                    # the sync sample the current run started at
    for j in range(len(need)):
        var s = need[j]
        if j > 0 and s == need[j - 1]:
            continue
        var key = video.key_before(s)
        # carry on from where the decoder is when the current run started at or before `key` and the samples between reach `s`
        if next < 0 or run_key > key or next < key or next > s:
            p.sample.append(key)
            p.seek.append(True)
            p.seeks += 1
            run_key = key
            next = key + 1
        while next <= s:
            p.sample.append(next)
            p.seek.append(False)
            next += 1
    return p^


# ---- sorting (stable, indexes by key) ---------------------------------------------------------------------------------

def sort_ints(mut xs: List[Int]):
    """Sort in place (a merge sort through `_merge_sort`)."""
    var idx = List[Int](capacity=len(xs))
    for i in range(len(xs)):
        idx.append(i)
    var key = xs.copy()
    _merge_sort(idx, key)
    for i in range(len(xs)):
        xs[i] = key[idx[i]]


def _sort_slots(mut order: List[Int], target: List[Int], pts: List[Int]):
    """Sort output slots by the pts of the frame each needs (stable: equal frames keep the caller's order)."""
    var key = List[Int](capacity=len(order))
    for i in range(len(order)):
        key.append(pts[target[i]])
    _merge_sort(order, key)


def _merge_sort(mut idx: List[Int], key: List[Int]):
    var n = len(idx)
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var c = mid
            var o = lo
            while a < mid and c < hi:
                if key[idx[c]] < key[idx[a]]:
                    tmp[o] = idx[c]
                    c += 1
                else:
                    tmp[o] = idx[a]
                    a += 1
                o += 1
            while a < mid:
                tmp[o] = idx[a]
                a += 1
                o += 1
            while c < hi:
                tmp[o] = idx[c]
                c += 1
                o += 1
            lo += 2 * width
        for i in range(n):
            idx[i] = tmp[i]
        width *= 2
