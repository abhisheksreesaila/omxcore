"""A bit reader for video headers, and what the engine takes from them (F-240, F-253): AV1 in av1.mojo, H.264 / HEVC in h26x.mojo."""
from ...addr import ptr_at
from ..errors import fail, OMX_E_FORMAT


struct Bits:
    """A big-endian bit reader over `n` bytes at `p`; `what` starts its messages."""
    var p: Int
    var n: Int
    var pos: Int        # bit position
    var what: String

    def __init__(out self, p: Int, n: Int, what: String):
        self.p = p
        self.n = n
        self.pos = 0
        self.what = what

    def f(mut self, bits: Int) raises -> Int:
        var v = 0
        for _ in range(bits):
            var byte = self.pos >> 3
            if byte >= self.n:
                raise fail(OMX_E_FORMAT, self.what + " is cut short (corrupt stream)")
            var b = Int(ptr_at[Pointer[UInt8, MutAnyOrigin]](self.p + byte)[])
            v = (v << 1) | ((b >> (7 - (self.pos & 7))) & 1)
            self.pos += 1
        return v

    def ue(mut self) raises -> Int:
        """AV1's uvlc() and H.264 / HEVC's ue(v): the same Exp-Golomb code."""
        var zeros = 0
        while self.f(1) == 0:
            zeros += 1
            if zeros >= 32:
                raise fail(OMX_E_FORMAT, self.what + " has a malformed number (corrupt stream)")
        return self.f(zeros) + (1 << zeros) - 1

    def se(mut self) raises -> Int:
        var k = self.ue()
        return (k + 1) >> 1 if k & 1 else -(k >> 1)


@fieldwise_init
struct StreamColour(Copyable, Movable):
    var found: Bool         # a header was read
    var bt709: Int          # 1 when matrix_coefficients is BT.709 (1)
    var full: Int           # full range
    var bit_depth: Int
    var mono: Bool
    var subsampled: Bool    # 4:2:0
    var max_w: Int          # the largest picture the stream holds (AV1 states it; 0 when not known)
    var max_h: Int


def no_colour() -> StreamColour:
    return StreamColour(False, 0, 0, 8, False, True, 0, 0)
