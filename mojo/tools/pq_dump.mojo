# Reads the Parquet file named on the command line and prints its table as JSON lines (used by tests/test_mojo_parquet.py):
# a first line {"columns": [[name, kind, scale], ...], "metadata": "..."}, then one line per row with the stored
# Int64 values (TEXT as the word), null as null. F-224: a VECTOR column's kind is "VECTOR(d)" and its cell the list of its float32
# values (each exact as a float64 number).
from std.sys import argv
from omxcore import read_parquet, TEXT, VECTOR


def main() raises:
    var r = read_parquet(String(argv()[1]))
    ref t = r.table
    var head = String('{"columns": [')
    for c in range(t.columns()):
        if c > 0:
            head += ", "
        var kind = String(t.kind(c)) + ("(" + String(t.dim(c)) + ")" if t.kind(c) == VECTOR else "")
        head += '["' + t.name(c) + '", "' + kind + '", ' + String(t.scale(c)) + "]"
    print(head + '], "metadata_bytes": ' + String(r.metadata.byte_length()) + "}")
    for row in range(t.rows()):
        var line = String("[")
        for c in range(t.columns()):
            if c > 0:
                line += ", "
            if t.is_null(c, row):
                line += "null"
            elif t.kind(c) == TEXT:
                line += "{\"word\": " + String(Int(t.get(c, row))) + "}"
            elif t.kind(c) == VECTOR:
                var v = t.vector(c, row)
                line += "["
                for d in range(len(v)):
                    var x = Float64(v[d])
                    line += (", " if d > 0 else "") + (String(x) if x == x and x - x == 0.0 else '"' + String(x) + '"')
                line += "]"
            else:
                line += String(t.get(c, row))
        print(line + "]")
    for c in range(t.columns()):
        if t.kind(c) == TEXT:
            var words = String("")
            for k in range(len(t.dictionary(c))):
                words += t.dictionary(c)[k] + "\x1f"
            print("WORDS " + String(c) + " " + words)
