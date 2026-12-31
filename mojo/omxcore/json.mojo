"""A small JSON reader (F-227: LeRobot's meta/info.json): the whole text parsed into one flat store of nodes, depth first.

    var doc = parse_json(text)
    var fps = doc.number(doc.get(doc.root(), "fps"))
    for k in doc.keys(doc.get(doc.root(), "features")): ...       # an object's keys in the file's order

A node is an index: `kind(n)` (J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ), `string(n)`, `number(n)`, `boolean(n)`; an array's or object's
children are `child(n, i)` for i < `size(n)`, an object member's name `key(c)`. `get(obj, name)` is -1 when the member is absent (the first
member of that name when the text repeats one). `raw(n)` is node n's text exactly as the source holds it (F-229: export copies parts of
info.json and stats.json unchanged); `json_string(s)` writes a string as a JSON literal. The text is untrusted: depth is capped at 64, every escape and number is checked, and a
malformed text raises naming the byte offset; so does a NUL character (`\\u0000`; a raw NUL is a control character, refused too). A struct cannot hold a list of itself in Mojo, so the tree is flat (docs/lessons.md).
"""
from std.collections.string import atof
from .errors import fail, coded, OMX_E_FORMAT

comptime J_NULL = 0
comptime J_BOOL = 1
comptime J_NUM = 2
comptime J_STR = 3
comptime J_ARR = 4
comptime J_OBJ = 5
comptime JSON_MAX_DEPTH = 64


struct JsonDoc(Movable):
    var kinds: List[Int]
    var nums: List[Float64]          # J_NUM: the value; J_BOOL: 1 or 0
    var texts: List[String]          # J_STR: the value
    var keys_: List[String]          # a member of an object: its name ("" otherwise)
    var kids: List[List[Int]]        # J_ARR / J_OBJ: the children in order
    var starts: List[Int]            # each node's first byte in `source` ...
    var ends: List[Int]              # ... and the byte after its last
    var source: List[UInt8]          # the text parsed

    def __init__(out self):
        self.starts = List[Int]()
        self.ends = List[Int]()
        self.source = List[UInt8]()
        self.kinds = List[Int]()
        self.nums = List[Float64]()
        self.texts = List[String]()
        self.keys_ = List[String]()
        self.kids = List[List[Int]]()

    def root(self) -> Int:
        return 0

    def kind(self, n: Int) -> Int:
        return self.kinds[n]

    def size(self, n: Int) -> Int:
        return len(self.kids[n])

    def child(self, n: Int, i: Int) -> Int:
        return self.kids[n][i]

    def key(self, n: Int) -> String:
        return self.keys_[n]

    def get(self, n: Int, name: String) -> Int:
        if n < 0 or self.kinds[n] != J_OBJ:
            return -1
        for c in self.kids[n]:
            if self.keys_[c] == name:
                return c
        return -1

    def keys(self, n: Int) -> List[String]:
        var out = List[String]()
        if n >= 0 and self.kinds[n] == J_OBJ:
            for c in self.kids[n]:
                out.append(self.keys_[c])
        return out^

    def raw(self, n: Int) -> String:
        """Node n's text as the source holds it (a number keeps its digits, an object its spacing)."""
        return String(unsafe_from_utf8=Span(self.source)[self.starts[n]:self.ends[n]])

    def string(self, n: Int) raises -> String:
        if n < 0 or self.kinds[n] != J_STR:
            raise fail(OMX_E_FORMAT, "JSON: expected a string")
        return self.texts[n]

    def number(self, n: Int) raises -> Float64:
        if n < 0 or self.kinds[n] != J_NUM:
            raise fail(OMX_E_FORMAT, "JSON: expected a number")
        return self.nums[n]

    def boolean(self, n: Int) raises -> Bool:
        if n < 0 or self.kinds[n] != J_BOOL:
            raise fail(OMX_E_FORMAT, "JSON: expected true or false")
        return self.nums[n] != 0.0

    def _add(mut self, kind: Int, key: String) -> Int:
        self.kinds.append(kind)
        self.nums.append(0.0)
        self.texts.append(String())
        self.keys_.append(key)
        self.kids.append(List[Int]())
        self.starts.append(0)
        self.ends.append(0)
        return len(self.kinds) - 1


struct _JP:
    var b: List[UInt8]
    var i: Int

    def __init__(out self, text: String):
        self.b = List[UInt8](text.as_bytes())
        self.i = 0

    def fail(self, what: String) -> Error:
        return Error(coded(OMX_E_FORMAT, "JSON: " + what + " at byte " + String(self.i)))

    def ws(mut self):
        while self.i < len(self.b):
            var c = self.b[self.i]
            if c == 32 or c == 9 or c == 10 or c == 13:
                self.i += 1
            else:
                break

    def peek(self) -> Int:
        return Int(self.b[self.i]) if self.i < len(self.b) else -1

    def word(mut self, w: String) raises:
        var wb = w.as_bytes()
        for k in range(len(wb)):
            if self.i + k >= len(self.b) or self.b[self.i + k] != wb[k]:
                raise self.fail("expected `" + w + "`")
        self.i += len(wb)

    def hex4(mut self) raises -> Int:
        if self.i + 4 > len(self.b):
            raise self.fail("a \\u escape ends early")
        var v = 0
        for _ in range(4):
            var c = Int(self.b[self.i])
            var d: Int
            if 48 <= c <= 57:
                d = c - 48
            elif 97 <= c <= 102:
                d = c - 87
            elif 65 <= c <= 70:
                d = c - 55
            else:
                raise self.fail("a \\u escape has a non-hex digit")
            v = v * 16 + d
            self.i += 1
        return v

    def string(mut self) raises -> String:
        self.i += 1                                     # the opening quote
        var out = List[UInt8]()
        while True:
            if self.i >= len(self.b):
                raise self.fail("a string is never closed")
            var c = self.b[self.i]
            if c == 34:
                self.i += 1
                break
            if c < 32:
                raise self.fail("a control character inside a string")
            if c != 92:
                out.append(c)
                self.i += 1
                continue
            self.i += 1
            if self.i >= len(self.b):
                raise self.fail("an escape ends early")
            var e = self.b[self.i]
            self.i += 1
            if e == 34 or e == 92 or e == 47:
                out.append(e)
            elif e == 98:
                out.append(8)
            elif e == 102:
                out.append(12)
            elif e == 110:
                out.append(10)
            elif e == 114:
                out.append(13)
            elif e == 116:
                out.append(9)
            elif e == 117:
                var cp = self.hex4()
                if 0xD800 <= cp <= 0xDBFF:                  # a surrogate pair
                    if self.i + 2 > len(self.b) or self.b[self.i] != 92 or self.b[self.i + 1] != 117:
                        raise self.fail("a lone surrogate in a \\u escape")
                    self.i += 2
                    var lo = self.hex4()
                    if lo < 0xDC00 or lo > 0xDFFF:
                        raise self.fail("a lone surrogate in a \\u escape")
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)
                elif 0xDC00 <= cp <= 0xDFFF:
                    raise self.fail("a lone surrogate in a \\u escape")
                elif cp == 0:                               # a C string (the C interface hands strings out) would end there
                    raise self.fail("a \\u0000 escape (a NUL character) inside a string: refused")
                if cp < 0x80:
                    out.append(UInt8(cp))
                elif cp < 0x800:
                    out.append(UInt8(0xC0 | (cp >> 6)))
                    out.append(UInt8(0x80 | (cp & 0x3F)))
                elif cp < 0x10000:
                    out.append(UInt8(0xE0 | (cp >> 12)))
                    out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
                    out.append(UInt8(0x80 | (cp & 0x3F)))
                else:
                    out.append(UInt8(0xF0 | (cp >> 18)))
                    out.append(UInt8(0x80 | ((cp >> 12) & 0x3F)))
                    out.append(UInt8(0x80 | ((cp >> 6) & 0x3F)))
                    out.append(UInt8(0x80 | (cp & 0x3F)))
            else:
                raise self.fail("an unknown escape")
        return String(unsafe_from_utf8=Span(out))

    def number(mut self) raises -> Float64:
        var start = self.i
        if self.peek() == 45:
            self.i += 1
        var digits = 0
        while self.i < len(self.b) and 48 <= Int(self.b[self.i]) <= 57:
            self.i += 1
            digits += 1
        if digits == 0:
            raise self.fail("a number has no digits")
        if self.peek() == 46:
            self.i += 1
            var frac = 0
            while self.i < len(self.b) and 48 <= Int(self.b[self.i]) <= 57:
                self.i += 1
                frac += 1
            if frac == 0:
                raise self.fail("a number has no digits after its point")
        if self.peek() == 101 or self.peek() == 69:
            self.i += 1
            if self.peek() == 43 or self.peek() == 45:
                self.i += 1
            var ex = 0
            while self.i < len(self.b) and 48 <= Int(self.b[self.i]) <= 57:
                self.i += 1
                ex += 1
            if ex == 0:
                raise self.fail("a number has no exponent digits")
        var tb = List[UInt8]()
        for k in range(start, self.i):
            tb.append(self.b[k])
        return atof(String(unsafe_from_utf8=Span(tb)))


def _value(mut p: _JP, mut doc: JsonDoc, key: String, depth: Int) raises -> Int:
    if depth > JSON_MAX_DEPTH:
        raise p.fail("nesting deeper than " + String(JSON_MAX_DEPTH))
    p.ws()
    var start = p.i
    var n = _value_at(p, doc, key, depth)
    doc.starts[n] = start
    doc.ends[n] = p.i
    return n


def _value_at(mut p: _JP, mut doc: JsonDoc, key: String, depth: Int) raises -> Int:
    var c = p.peek()
    if c == 123:                                         # {
        var n = doc._add(J_OBJ, key)
        p.i += 1
        p.ws()
        if p.peek() == 125:
            p.i += 1
            return n
        while True:
            p.ws()
            if p.peek() != 34:
                raise p.fail("expected a member name")
            var name = p.string()
            p.ws()
            if p.peek() != 58:
                raise p.fail("expected `:`")
            p.i += 1
            var kid = _value(p, doc, name, depth + 1)
            doc.kids[n].append(kid)
            p.ws()
            if p.peek() == 44:
                p.i += 1
                continue
            if p.peek() == 125:
                p.i += 1
                return n
            raise p.fail("expected `,` or `}`")
    if c == 91:                                          # [
        var n = doc._add(J_ARR, key)
        p.i += 1
        p.ws()
        if p.peek() == 93:
            p.i += 1
            return n
        while True:
            var kid = _value(p, doc, String(), depth + 1)
            doc.kids[n].append(kid)
            p.ws()
            if p.peek() == 44:
                p.i += 1
                continue
            if p.peek() == 93:
                p.i += 1
                return n
            raise p.fail("expected `,` or `]`")
    if c == 34:
        var n = doc._add(J_STR, key)
        doc.texts[n] = p.string()
        return n
    if c == 116:
        p.word("true")
        var n = doc._add(J_BOOL, key)
        doc.nums[n] = 1.0
        return n
    if c == 102:
        p.word("false")
        return doc._add(J_BOOL, key)
    if c == 110:
        p.word("null")
        return doc._add(J_NULL, key)
    if c == 45 or (48 <= c <= 57):
        var n = doc._add(J_NUM, key)
        doc.nums[n] = p.number()
        return n
    if c < 0:
        raise p.fail("the text ends where a value should be")
    raise p.fail("unexpected character")


def parse_json(text: String) raises -> JsonDoc:
    """The whole text as one JSON value (anything after it but white space raises)."""
    var p = _JP(text)
    var doc = JsonDoc()
    _ = _value(p, doc, String(), 0)
    p.ws()
    if p.i != len(p.b):
        raise p.fail("text after the value")
    doc.source = p.b.copy()
    return doc^


def json_string(s: String) -> String:
    """`s` as a JSON string literal: quotes, `\\` and `\"` escaped, control characters as \\uXXXX (UTF-8 kept as it is)."""
    var out = List[UInt8]()
    out.append(34)
    comptime HEX = "0123456789abcdef"
    for c in s.as_bytes():
        if c == 34 or c == 92:
            out.append(92)
            out.append(c)
        elif c == 10:
            out.append(92)
            out.append(110)
        elif c == 9:
            out.append(92)
            out.append(116)
        elif c == 13:
            out.append(92)
            out.append(114)
        elif c < 32:
            for b in "\\u00".as_bytes():
                out.append(b)
            out.append(HEX.as_bytes()[Int(c) >> 4])
            out.append(HEX.as_bytes()[Int(c) & 15])
        else:
            out.append(c)
    out.append(34)
    return String(unsafe_from_utf8=Span(out))
