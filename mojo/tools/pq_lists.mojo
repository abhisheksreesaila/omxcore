# F-228: reads each Parquet file named on the command line and prints it as JSON lines, for tests/test_mojo_list_parquet.py
# (the engine against pyarrow on synthetic files and on every LeRobot file in the cache).
#
#   pq_lists [--columns a,b,c] file...    (--columns: read only those top-level columns, in the file's order; F-228 projection)
#   pq_lists --text c file...             (`read_parquet_text`: one column of string lists, F-312)
#   pq_lists --ranges a,b file...         (`parquet_column_ranges`: one line {"file", "row_groups", "ranges": [[start, end], ...]}, F-312)
#
# Per file, a first line {"file": ..., "columns": [[name, kind, scale, dim], ...], "rows": n} then n lines, one a row: a cell is
# null, the stored Int64 (INT, DECIMAL, DATE, BOOL; FLOAT as its float64 bits), the word (TEXT, a JSON string), or a VECTOR
# row as the list of its float32 values' bits (uint32), so every comparison is exact. A file the engine refuses prints
# {"file": ..., "error": message} and the tool goes on with the next one; the exit code is 1 when any file was refused.
from std.sys import argv
from omxcore import Table, read_parquet, read_parquet_text, parquet_column_ranges, TEXT, VECTOR, FLOAT
from omxcore.output import json_string


def split(s: String, sep: String) -> List[String]:
    var out = List[String]()
    for part in s.split(sep):
        out.append(String(part))
    return out^


def ranges_of(path: String, cols: List[String]) raises -> String:
    """The ranges, from the file's last bytes alone."""
    var data: List[UInt8]
    with open(path, "r") as f:
        data = f.read_bytes()
    var n = len(data)
    var length = Int(data[n - 8]) | (Int(data[n - 7]) << 8) | (Int(data[n - 6]) << 16) | (Int(data[n - 5]) << 24)
    var footer = List[UInt8](capacity=length)
    for i in range(n - 8 - length, n - 8):
        footer.append(data[i])
    var r = parquet_column_ranges(footer, n - 8 - length, cols, path)
    var out = String('{"file": ') + json_string(path) + ', "row_groups": ' + String(r.row_groups) + ', "ranges": ['
    for i in range(len(r.starts)):
        out += (", [" if i > 0 else "[") + String(r.starts[i]) + ", " + String(r.ends[i]) + "]"
    return out + "]}"


def main() raises:
    var args = argv()
    var cols = List[String]()
    var projected = False
    var mode = String()
    var failed = False
    var i = 1
    while i < len(args):
        var a = String(args[i])
        if a == "--columns":
            cols = split(String(args[i + 1]), ",")
            projected = True
            i += 2
            continue
        if a == "--text" or a == "--ranges":
            mode = a
            cols = split(String(args[i + 1]), ",")
            i += 2
            continue
        try:
            if mode == "--ranges":
                print(ranges_of(a, cols))
                i += 1
                continue
            var t: Table
            if mode == "--text":
                t = read_parquet_text(a, cols[0])
            else:
                var r = read_parquet(a, cols) if projected else read_parquet(a)
                t = r.take_table()
            var head = String('{"file": ') + json_string(a) + ', "columns": ['
            for c in range(t.columns()):
                if c > 0:
                    head += ", "
                head += "[" + json_string(t.name(c)) + ', "' + String(t.kind(c)) + '", ' + String(t.scale(c)) + ", " + String(t.dim(c)) + "]"
            print(head + '], "rows": ' + String(t.rows()) + "}")
            for row in range(t.rows()):
                var line = String("[")
                for c in range(t.columns()):
                    if c > 0:
                        line += ","
                    if t.is_null(c, row):
                        line += "null"
                    elif t.kind(c) == TEXT:
                        line += json_string(t.text_of(c, Int(t.get(c, row))))
                    elif t.kind(c) == VECTOR:
                        var v = t.vector(c, row)
                        line += "["
                        for d in range(len(v)):
                            line += ("," if d > 0 else "") + String(v[d].to_bits())
                        line += "]"
                    else:
                        line += String(t.get(c, row))
                print(line + "]")
        except e:
            failed = True
            print('{"file": ' + json_string(a) + ', "error": ' + json_string(String(e)) + "}")
        i += 1
    if failed:
        raise Error("a file was refused")
