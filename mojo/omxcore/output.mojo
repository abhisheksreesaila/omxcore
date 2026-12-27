"""Tables as text: JSON, JSON lines and CSV (F-151, used by the `mx` command).

Values are written exactly: an INT as its digits, a DECIMAL as its digits with the point in place (`12.50`, a JSON number whose text is
exact: read it with a decimal parser, not a float one), a DATE as "yyyy-mm-dd", TEXT as the word, BOOL as true / false, NULL as null
(CSV: an empty cell). A FLOAT is its shortest round-trip text; inf, -inf and NaN, which JSON cannot hold, are the strings "Infinity",
"-Infinity" and "NaN". A VECTOR row (F-224) is a JSON array of its float32 values, each its shortest float32 text (CSV: the array in
quotes, `"[1.0, 2.5]"`, as DuckDB writes a FLOAT[n]).
"""
from .utf8 import utf8_seq_len
from .table import Table, INT, DECIMAL, TEXT, DATE, BOOL, FLOAT, VECTOR, TIMESTAMP, TS_UTC
from .wide import wide_text, wide_make
from .floatfmt import float_text


def civil_date(days: Int) -> String:
    """'yyyy-mm-dd' of a day count since 1970-01-01."""
    var z = days + 719468
    var era = (z if z >= 0 else z - 146096) // 146097
    var doe = z - era * 146097
    var yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    var y = yoe + era * 400
    var doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    var mp = (5 * doy + 2) // 153
    var d = doy - (153 * mp + 2) // 5 + 1
    var m = mp + 3 if mp < 10 else mp - 9
    return _pad(y + (1 if m <= 2 else 0), 4) + "-" + _pad(m, 2) + "-" + _pad(d, 2)


def timestamp_text(ns: Int64, utc: Bool = False) -> String:
    """'yyyy-mm-dd hh:mm:ss[.fffffffff][Z]' of nanoseconds since 1970-01-01 00:00:00."""
    var sec: Int64
    var sub_ns: Int
    if ns >= 0:
        sec = ns // 1_000_000_000
        sub_ns = Int(ns - sec * 1_000_000_000)
    else:
        var mag = UInt64(0) - UInt64(ns)
        var q = mag // 1_000_000_000
        var r = mag - q * 1_000_000_000
        if r == 0:
            sec = -Int64(q)
            sub_ns = 0
        else:
            sec = -Int64(q) - 1
            sub_ns = Int(1_000_000_000 - r)
    var days: Int
    var sod: Int
    if sec >= 0:
        days = Int(sec // 86400)
        sod = Int(sec - Int64(days) * 86400)
    else:
        var m = -sec
        var dq = m // 86400
        var dr = m - dq * 86400
        if dr == 0:
            days = -Int(dq)
            sod = 0
        else:
            days = -Int(dq) - 1
            sod = Int(86400 - dr)
    var hh = sod // 3600
    var mm = (sod % 3600) // 60
    var ss = sod % 60
    var out = civil_date(days) + " " + _pad(hh, 2) + ":" + _pad(mm, 2) + ":" + _pad(ss, 2)
    if sub_ns > 0:
        var frac = _pad(sub_ns, 9)
        var fb = frac.as_bytes()
        var end = len(fb)
        while end > 1 and fb[end - 1] == UInt8(48):
            end -= 1
        out += "." + String(frac[byte=0:end])
    if utc:
        out += "Z"
    return out


def _pad(v: Int, w: Int) -> String:
    var s = String(v)
    while s.byte_length() < w:
        var padded = "0" + s
        s = padded^
    return s


def decimal_text(v: Int64, scale: Int) -> String:
    """A stored decimal as written: 123456 at scale 2 is 1234.56."""
    var neg = v < 0
    var digits = String(UInt64(v) if not neg else UInt64(0) - UInt64(v))
    if scale == 0:
        return ("-" if neg else "") + digits
    while digits.byte_length() <= scale:
        var padded = "0" + digits
        digits = padded^
    var cut = digits.byte_length() - scale
    return ("-" if neg else "") + String(digits[byte=:cut]) + "." + String(digits[byte=cut:])


def _hex(d: Int) -> String:
    var digits = "0123456789abcdef"
    return String(digits[byte=d:d + 1])


def _utf8_cleaned(s: String) -> String:
    """`s`, with each byte that is not well-formed UTF-8 replaced by U+FFFD (a valid string comes back unchanged)."""
    var b = s.as_bytes()
    var n = len(b)
    var bad = False
    var i = 0
    while i < n:
        if b[i] < UInt8(0x80):
            i += 1
            continue
        var k = utf8_seq_len(b[i], b[i + 1] if i + 1 < n else UInt8(0), b[i + 2] if i + 2 < n else UInt8(0), b[i + 3] if i + 3 < n else UInt8(0), n - i)
        if k == 0:
            bad = True
            break
        i += k
    if not bad:
        return s
    var out = List[UInt8]()
    i = 0
    while i < n:
        var k = 1
        if b[i] >= UInt8(0x80):
            k = utf8_seq_len(b[i], b[i + 1] if i + 1 < n else UInt8(0), b[i + 2] if i + 2 < n else UInt8(0), b[i + 3] if i + 3 < n else UInt8(0), n - i)
        if k == 0:
            out.append(UInt8(0xEF))
            out.append(UInt8(0xBF))
            out.append(UInt8(0xBD))
            i += 1
        else:
            for j in range(k):
                out.append(b[i + j])
            i += k
    return String(unsafe_from_utf8=out)


def json_string(text: String) -> String:
    """`text` as a JSON string (UTF-8 kept, quotes, backslashes and control characters escaped; a byte that is not UTF-8, which
    the readers refuse, would still come out as U+FFFD, so the output is always valid JSON)."""
    var s = _utf8_cleaned(text)
    var b = s.as_bytes()
    var out = String('"')
    var start = 0
    for i in range(len(b)):
        var c = b[i]
        if c == UInt8(34) or c == UInt8(92) or c < UInt8(32):
            out += String(unsafe_from_utf8=b[start:i])
            if c == UInt8(34):
                out += '\\"'
            elif c == UInt8(92):
                out += "\\\\"
            elif c == UInt8(10):
                out += "\\n"
            elif c == UInt8(9):
                out += "\\t"
            elif c == UInt8(13):
                out += "\\r"
            else:
                out += "\\u00" + _hex(Int(c) // 16) + _hex(Int(c) % 16)
            start = i + 1
    out += String(unsafe_from_utf8=b[start:len(b)])
    return out + '"'


def _float_text(v: Int64, quote_special: Bool) -> String:
    var x = Float64(from_bits=UInt64(v))
    if x != x:
        return '"NaN"' if quote_special else "NaN"
    if x - x != 0.0:                       # inf (Float64.MAX is not a bound: it is inf itself)
        if x > 0.0:
            return '"Infinity"' if quote_special else "inf"
        return '"-Infinity"' if quote_special else "-inf"
    return float_text(x)


def _f32_text(x: Float32, quote_special: Bool) -> String:
    if x != x:
        return '"NaN"' if quote_special else "NaN"
    if x - x != 0.0:
        if x > 0.0:
            return '"Infinity"' if quote_special else "inf"
        return '"-Infinity"' if quote_special else "-inf"
    return String(x)


def vector_text(t: Table, c: Int, r: Int, quote_special: Bool, sep: String = ",") -> String:
    """F-224: a VECTOR row as `[v0,v1,...]`, each value its shortest float32 text."""
    var out = String("[")
    var row = t.vector(c, r)
    for d in range(len(row)):
        out += (sep if d > 0 else "") + _f32_text(row[d], quote_special)
    return out + "]"


def cell_json(t: Table, c: Int, r: Int) -> String:
    if t.is_null(c, r):
        return "null"
    var k = t.kind(c).value
    if k == VECTOR.value:
        return vector_text(t, c, r, True)
    var v = t.get(c, r)
    if t.is_wide(c):                                            # F-192: a total past int64
        return wide_text(wide_make(v, t.get_high(c, r)), t.scale(c))
    if k == INT.value:
        return String(v)
    if k == DECIMAL.value:
        return decimal_text(v, t.scale(c))
    if k == TEXT.value:
        return json_string(t.text_of(c, Int(v)))
    if k == DATE.value:
        return '"' + civil_date(Int(v)) + '"'
    if k == TIMESTAMP.value:
        return '"' + timestamp_text(v, t.scale(c) == TS_UTC) + '"'
    if k == BOOL.value:
        return "true" if v != 0 else "false"
    return _float_text(v, True)


def cell_csv(t: Table, c: Int, r: Int) -> String:
    if t.is_null(c, r):
        return String()
    var k = t.kind(c).value
    if k == VECTOR.value:
        return '"' + vector_text(t, c, r, False, ", ") + '"'
    var v = t.get(c, r)
    if t.is_wide(c):
        return wide_text(wide_make(v, t.get_high(c, r)), t.scale(c))
    if k == INT.value:
        return String(v)
    if k == DECIMAL.value:
        return decimal_text(v, t.scale(c))
    if k == DATE.value:
        return civil_date(Int(v))
    if k == TIMESTAMP.value:
        return timestamp_text(v, t.scale(c) == TS_UTC)
    if k == BOOL.value:
        return "true" if v != 0 else "false"
    if k == FLOAT.value:
        return _float_text(v, False)
    return csv_quote(t.text_of(c, Int(v)))


def csv_quote(text: String) -> String:
    """A CSV cell as DuckDB writes it: quoted when it holds a comma, a quote or a line break, and the empty string as two quotes (a
    NULL is an empty cell, so the two stay apart)."""
    var s = _utf8_cleaned(text)
    if s.byte_length() == 0:
        return '""'
    var plain = True
    for x in s.as_bytes():
        if x == UInt8(44) or x == UInt8(34) or x == UInt8(10) or x == UInt8(13):
            plain = False
    if plain:
        return s
    return '"' + s.replace('"', '""') + '"'


def kind_text(k: Int) -> String:
    var names: List[String] = ["INT", "DECIMAL", "TEXT", "DATE", "BOOL", "FLOAT", "VECTOR", "TIMESTAMP"]
    return names[k]


def columns_json(t: Table) -> String:
    var out = String("[")
    for c in range(t.columns()):
        out += ("" if c == 0 else ",") + '{"name":' + json_string(t.name(c)) + ',"kind":"' + kind_text(t.kind(c).value) + '","scale":' + String(t.scale(c)) + "}"
    return out + "]"


def rows_json_one(t: Table, r: Int) -> String:
    """One row as a JSON array."""
    var out = String("[")
    for c in range(t.columns()):
        out += ("," if c > 0 else "") + cell_json(t, c, r)
    return out + "]"


def rows_json(t: Table, rows: Int) -> String:
    """The first `rows` rows as a JSON array of arrays."""
    var out = String("[")
    for r in range(rows):
        out += ("," if r > 0 else "") + rows_json_one(t, r)
    return out + "]"


def row_jsonl(t: Table, r: Int) -> String:
    """One row as a JSON object keyed by column name (JSON lines)."""
    var out = String("{")
    for c in range(t.columns()):
        out += ("," if c > 0 else "") + json_string(t.name(c)) + ":" + cell_json(t, c, r)
    return out + "}"


def csv_header(t: Table) -> String:
    var out = String()
    for c in range(t.columns()):
        out += ("," if c > 0 else "") + csv_quote(t.name(c))
    return out


def csv_row(t: Table, r: Int) -> String:
    var out = String()
    for c in range(t.columns()):
        out += ("," if c > 0 else "") + cell_csv(t, c, r)
    return out
