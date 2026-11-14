# F-151: `mx`, the command line for agents (and people): SQL in, JSON / CSV / Parquet out, EXPLAIN, schema.
#
#   mx sql "<SQL>" [-t name=path ...] [--format json|jsonl|csv|parquet] [--out file] [--max-rows N] [--device cpu|gpu|auto]
#   mx explain [--analyze] "<SQL>" [-t name=path ...] [--format text|json]
#   mx schema <file> [--rows N]
#   mx robot describe | sql | decode | search | export | embed | plugins ...   (F-231: robot datasets; `mx robot help`)
#
# Files are read where the SQL names them (FROM 'orders.parquet', FROM 'sales.csv') or where `-t name=path` registers them (FROM name).
# Every answer is a JSON object on stdout (an error too: {"error": {...}}); the exit status is 0, 1 for a query error and 2 for a usage error.
# `--vector q.f32` / `--param v1,v2,...` (F-231) bind the query's `?`s in order, a float32 query vector each (`dot(vector, ?)`, sql_params).
from std.sys import argv, exit, stderr
from std.os import getenv, listdir
from std.time import perf_counter_ns
from std.os.path import dirname, isdir, isfile
from omxcore import (Catalog, PlannerOptions, CPU, GPU, GROUP_AUTO, GROUP_DENSE, GROUP_HASHED, GROUP_RUNS, BUILD_LEFT, BUILD_RIGHT, sql, SqlResult, Table, SharedTable, read_csv, CsvOptions,
                     read_parquet, scan_parquet, ParquetScan, write_parquet, sql_to_parquet, ZSTD, parse_query, query_files, TEXT, INT, DECIMAL, DATE, BOOL, FLOAT)
from omxcore.output import (json_string, columns_json, rows_json, rows_json_one, row_jsonl, csv_header, csv_row, cell_json, kind_text)
from omxcore.parquet import physical_memory, DEFAULT_ROW_GROUP
from omxcore import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, gpu_available, float_text, VECTOR
from omxcore.robot import Dataset, open_lerobot, frames_at, export, export_moments, nvdec_available, parse_json, JsonDoc
from omxcore.robot.readers import open_dataset as read_dataset      # F-241: --reader auto | lerobot | a native reader plugin
from omxcore.robot.json import J_ARR, J_OBJ, J_STR, J_NUM
from omxcore.robot.embed import embed_into, EmbedOptions, embedder_info
from omxcore.robot.plugins import plugin_find, plugin_entry, KIND_EMBEDDER
from omxcore.robot.index import MomentIndex, DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU
from omxcore.robot.video.nvdec import NO_NVDEC_MESSAGE
from omxcore.robot.video.decoder import engine_context, on_gpu, decoder_possible
from omxcore.robot.errors import (fail, failure, sql_failure, code_name, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_STATE, OMX_E_NO_GPU,
                                  OMX_E_MISMATCH, OMX_E_PLUGIN, OMX_E_FAILED, OMX_E_UNSUPPORTED)
from std.collections.string import atof
from max.gpu.host import DeviceContext

comptime USAGE = ("usage: mx sql \"<SQL>\" [-t name=path ...] [-f query.sql] [--vector q.f32 | --param v1,v2,...]... [--format json|jsonl|csv|parquet] [--out file] [--max-rows N] [--device cpu|gpu|auto]\n"
                  "       mx explain [--analyze] \"<SQL>\" [-t name=path ...] [--format text|json]\n"
                  "       mx schema <file> [--rows N]\n"
                  "       mx robot describe | sql | decode | search | export | embed | plugins ... (`mx robot help`)\n"
                  "advanced: --group auto|dense|hashed|runs (runs: groups as runs of equal keys, for rows in key order; checked, hashed when not)  --dense-limit N  --threads N  --stream auto|always|never (Parquet: stream row groups; auto streams a file over a quarter of memory)  --memory BYTES (the memory auto compares with)  --join auto|materialize (a join with unique build keys is fused into the pipeline; materialize writes its rows first)  --order written|P,P,P (the order to join three or more tables in: the written one, or the tables' positions in FROM, 0 first; default: the planner's)  --build left|right (the side of each hash join the table is built on; default: the smaller)  --join-budget BYTES (the bytes of joined values a materialized join may take)  --sort-budget BYTES (the bytes of rows a sort holds in memory: past it ORDER BY sorts runs on disk and merges them; with --format parquet --out the merged rows go straight into the file)  --spill-dir DIR (where the runs go; default TMPDIR or /tmp)  --gpu-min-rows N (the rows AUTO needs to use the GPU, with a table resident on the device; mx has none, so --device auto answers on the CPU; default 1000000)  --row-group-rows N (rows of each Parquet row group written)")


# ── errors ───────────────────────────────────────────────────────────────────────────────────────────

def error_json(message: String, line: Int, col: Int, hint: String) -> String:
    return ('{"error":{"message":' + json_string(message) + ',"line":' + (String(line) if line > 0 else "null") + ',"column":' +
            (String(col) if col > 0 else "null") + ',"hint":' + (json_string(hint) if hint.byte_length() > 0 else "null") + "}}")


def usage_error(message: String) -> Int:
    print(error_json(message, 0, 0, USAGE))
    exit(2)
    return 2


def query_error(text: String) raises -> Int:
    """Prints a failed query as JSON and exits 1; an SQL error is split into its position, message and hint."""
    var message = text
    var line = 0
    var col = 0
    var hint = String()
    if text.startswith("OMX_E_"):                   # F-231: a coded refusal (a --vector file): its message and hint, without the code
        var f = failure(Error(text), OMX_E_FAILED)
        print(error_json(f.message, 0, 0, f.hint))
        exit(1)
    if text.startswith("SQL error at line "):
        var c_at = text.find(", column ")
        var colon = text.find(": ", c_at if c_at >= 0 else 0)
        if c_at >= 0 and colon > c_at:
            line = Int(String(text[byte=18:c_at]))
            col = Int(String(text[byte=c_at + 9:colon]))
            message = String(text[byte=colon + 2:])
    var dym = message.find(" (did you mean ")
    if dym >= 0 and message.endswith("?)"):
        var h = String(message[byte=dym + 2:message.byte_length() - 1])
        var m = String(message[byte=:dym])
        hint = h^
        message = m^
    elif "(the catalog is empty)" in message or "(the catalog has " in message or "is not open" in message:
        hint = "name the file in the query (FROM 'orders.parquet') or register it with -t name=path"
    elif "joined by `OR`" in message or "joined by `AND`" in message:
        hint = "a chain of about 255 OR terms hits the depth limit: write x IN (a, b, c) instead (a list of numbers takes up to 40 values; text lists are longer)"
    elif "levels deep" in message:
        hint = "flatten the parentheses or NOT chain"
    elif "not valid UTF-8" in message or "is UTF-16" in message:
        hint = "mx reads UTF-8 only: re-save the file as UTF-8 (for example iconv -f LATIN1 -t UTF-8 in.csv > out.csv)"
    print(error_json(message, line, col, hint))
    exit(1)
    return 1


# ── arguments ────────────────────────────────────────────────────────────────────────────────────────

struct Args(Movable):
    var positional: List[String]
    var tables: List[String]         # name=path
    var format: String
    var out: String
    var max_rows: Int
    var device: String
    var group: String
    var dense_limit: Int
    var threads: Int
    var stream: String
    var memory: Int
    var join: String
    var order: String
    var build: String
    var join_budget: Int
    var sort_budget: Int
    var gpu_min_rows: Int
    var sort_run_rows: Int
    var spill_dir: String
    var row_group_rows: Int
    var analyze: Bool
    var rows: Int
    var query_file: String
    var params: List[String]         # F-231: the `?` vectors in order: "file:<path>" (--vector) or "list:<v1,v2,...>" (--param)

    def __init__(out self):
        self.positional = List[String]()
        self.tables = List[String]()
        self.format = String()
        self.out = String()
        self.max_rows = 1000
        self.device = "auto"
        self.group = "auto"
        self.dense_limit = 0
        self.threads = 0
        self.stream = "auto"
        self.memory = 0
        self.join = "auto"
        self.order = String()
        self.build = "auto"
        self.join_budget = 0
        self.sort_budget = 0
        self.gpu_min_rows = -1
        self.sort_run_rows = 0
        self.spill_dir = String()
        self.row_group_rows = 0
        self.analyze = False
        self.rows = 5
        self.query_file = String()
        self.params = List[String]()


def parse_int(what: String, text: String) raises -> Int:
    var b = text.as_bytes()
    if len(b) == 0 or len(b) > 12:
        _ = usage_error(what + " needs a whole number, found `" + text + "`")
    var v = 0
    for x in b:
        if x < UInt8(48) or x > UInt8(57):
            _ = usage_error(what + " needs a whole number, found `" + text + "`")
        v = v * 10 + Int(x - 48)
    return v


def parse_args(first: Int) raises -> Args:
    var a = Args()
    var all = argv()
    var i = first
    while i < len(all):
        var arg = String(all[i])
        var takes = arg == "-t" or arg == "--table" or arg == "--format" or arg == "--out" or arg == "--max-rows" or arg == "--device" or \
                    arg == "--group" or arg == "--dense-limit" or arg == "--threads" or arg == "--stream" or arg == "--join" or arg == "--order" or arg == "--build" or arg == "--join-budget" or arg == "--sort-budget" or arg == "--gpu-min-rows" or arg == "--sort-run-rows" or arg == "--spill-dir" or arg == "--row-group-rows" or arg == "--memory" or arg == "--rows" or arg == "-f" or arg == "--file" or arg == "--vector" or arg == "--param"
        if takes:
            if i + 1 >= len(all):
                _ = usage_error(arg + " needs a value")
            var v = String(all[i + 1])
            i += 2
            if arg == "-t" or arg == "--table":
                if v.find("=") <= 0:
                    _ = usage_error("-t needs name=path, found `" + v + "`")
                a.tables.append(v)
            elif arg == "--format":
                a.format = v
            elif arg == "--out":
                a.out = v
            elif arg == "--max-rows":
                a.max_rows = parse_int("--max-rows", v)
            elif arg == "--device":
                a.device = v
            elif arg == "--group":
                if v != "auto" and v != "dense" and v != "hashed" and v != "runs":
                    _ = usage_error("--group is auto, dense, hashed or runs, found `" + v + "`")
                a.group = v
            elif arg == "--dense-limit":
                a.dense_limit = parse_int("--dense-limit", v)
            elif arg == "--threads":
                a.threads = parse_int("--threads", v)
            elif arg == "--join":
                if v != "auto" and v != "materialize":
                    _ = usage_error("--join is auto or materialize, found `" + v + "`")
                a.join = v
            elif arg == "--order":
                a.order = v
            elif arg == "--build":
                if v != "auto" and v != "left" and v != "right":
                    _ = usage_error("--build is auto, left or right, found `" + v + "`")
                a.build = v
            elif arg == "--sort-budget":
                a.sort_budget = parse_int("--sort-budget", v)
            elif arg == "--gpu-min-rows":
                a.gpu_min_rows = parse_int("--gpu-min-rows", v)
            elif arg == "--sort-run-rows":
                a.sort_run_rows = parse_int("--sort-run-rows", v)
            elif arg == "--spill-dir":
                a.spill_dir = v
            elif arg == "--row-group-rows":
                a.row_group_rows = parse_int("--row-group-rows", v)
            elif arg == "--join-budget":
                a.join_budget = parse_int("--join-budget", v)
            elif arg == "--stream":
                if v != "auto" and v != "always" and v != "never":
                    _ = usage_error("--stream is auto, always or never, found `" + v + "`")
                a.stream = v
            elif arg == "--rows":
                a.rows = parse_int("--rows", v)
            elif arg == "--memory":
                a.memory = parse_int("--memory", v)
            elif arg == "--vector":
                a.params.append("file:" + v)
            elif arg == "--param":
                a.params.append("list:" + v)
            else:
                a.query_file = v
            continue
        if arg == "--analyze":
            a.analyze = True
        elif arg.startswith("-") and arg.byte_length() > 1:
            _ = usage_error("unknown option `" + arg + "`")
        else:
            a.positional.append(arg)
        i += 1
    return a^


# ── files ────────────────────────────────────────────────────────────────────────────────────────────

def extension(path: String) -> String:
    var dot = path.rfind(".")
    if dot < 0:
        return String()
    var e = String()
    for b in String(path[byte=dot + 1:]).as_bytes():
        e += chr(Int(b + 32)) if UInt8(65) <= b <= UInt8(90) else chr(Int(b))
    return e^


def load_file(mut cat: Catalog, name: String, path: String, stream: String, memory_bytes: Int, mut notes: List[String]) raises:
    var t0 = perf_counter_ns()
    var ext = extension(path)
    if ext == "parquet" or ext == "pq":
        var scan_or: Optional[ParquetScan] = None
        try:
            scan_or = scan_parquet(path)
        except e:                                   # F-231: a file with a VECTOR column (an index) is read whole (no streamed VECTORs yet)
            if stream == "always" or "does not stream VECTOR" not in String(e):
                raise e^
        if not scan_or:
            var rv = read_parquet(path)
            var vt = rv.take_table().share()
            notes.append("file " + path + ": read into memory (" + String(vt.rows()) + " rows, " + String(Int(Float64(perf_counter_ns() - t0) / 1e6)) + " ms; it holds a VECTOR column)")
            cat.add_table(name, vt)
            return
        var scan = scan_or.take()
        var memory = memory_bytes if memory_bytes > 0 else physical_memory()
        var streamed = stream == "always" or (stream == "auto" and memory > 0 and scan.file_bytes() * 4 > memory)
        if streamed:
            cat.add_scan(name, scan)
            notes.append("file " + path + ": streamed a row group at a time (" + String(scan.row_groups()) + " row groups, " + String(scan.rows()) + " rows)")
        else:
            var rp = read_parquet(path)
            var table = rp.take_table().share()
            notes.append("file " + path + ": read into memory (" + String(table.rows()) + " rows, " + String(Int(Float64(perf_counter_ns() - t0) / 1e6)) + " ms)")
            cat.add_table(name, table)
    elif ext == "csv" or ext == "tsv" or ext == "tab" or ext == "txt":
        var r = read_csv(path, CsvOptions())
        var table = r.take_table().share()
        notes.append("file " + path + ": read into memory (" + String(table.rows()) + " rows, " + String(Int(Float64(perf_counter_ns() - t0) / 1e6)) + " ms)")
        cat.add_table(name, table)
    else:
        raise Error("cannot tell the format of `" + path + "`: use a .parquet, .csv or .tsv file")


def open_tables(mut cat: Catalog, args: Args, text: String, mut notes: List[String]) raises:
    for spec in args.tables:
        var eq = spec.find("=")
        load_file(cat, String(spec[byte=:eq]), String(spec[byte=eq + 1:]), args.stream, args.memory, notes)
    try:
        for f in query_files(parse_query(text)):
            if cat.find(f) < 0:
                load_file(cat, f, f, args.stream, args.memory, notes)
    except e:
        _ = query_error(String(e))


def options_of(args: Args) raises -> PlannerOptions:
    var o = PlannerOptions()
    if args.group == "dense":
        o.group = GROUP_DENSE
    elif args.group == "hashed":
        o.group = GROUP_HASHED
    elif args.group == "runs":
        o.group = GROUP_RUNS
    elif args.group != "auto":
        _ = usage_error("--group is auto, dense, hashed or runs, found `" + args.group + "`")
    if args.dense_limit > 0:
        o.dense_limit = args.dense_limit
    o.threads = args.threads
    o.fuse = args.join != "materialize"
    if args.order == "written":
        o.written_order = True
    elif args.order.byte_length() > 0:
        for part in args.order.split(","):
            o.join_order.append(parse_int("--order", String(part)))
    if args.build == "left":
        o.build_side = BUILD_LEFT
    elif args.build == "right":
        o.build_side = BUILD_RIGHT
    o.join_budget = args.join_budget
    o.sort_budget = args.sort_budget
    if args.device == "cpu":
        o.device = CPU
    elif args.device == "gpu":
        o.device = GPU
    if args.gpu_min_rows >= 0:
        o.gpu_min_rows = args.gpu_min_rows
    o.sort_run_rows = args.sort_run_rows
    o.spill_dir = args.spill_dir
    o.params = load_params(args.params)
    return o^


def load_params(specs: List[String]) raises -> List[List[Float32]]:
    """The `?` vectors: each "file:<path>" (raw little-endian float32, or a 1-d float32 .npy) or "list:<v1,v2,...>"."""
    var out = List[List[Float32]]()
    for s in specs:
        if s.startswith("list:"):
            var v = List[Float32]()
            for part in String(s[byte=5:]).split(","):
                var t = String(part).strip()
                if t.byte_length() == 0:
                    continue
                try:
                    v.append(Float32(atof(String(t))))
                except:
                    raise fail(OMX_E_ARG, "--param needs numbers separated by commas, found `" + String(t) + "`")
            if len(v) == 0:
                raise fail(OMX_E_ARG, "--param needs at least one number")
            out.append(v^)
        else:
            out.append(read_vector_file(String(s[byte=5:])))
    return out^


def read_vector_file(path: String) raises -> List[Float32]:
    """A query vector from a file: raw little-endian float32 values (`q.astype('<f4').tofile(path)`), or a 1-d .npy of float32."""
    if not isfile(path):
        raise fail(OMX_E_IO, "--vector: `" + path + "` is not a file this process can read")
    var b: List[UInt8]
    try:
        with open(path, "r") as fh:
            b = fh.read_bytes()
    except:
        raise fail(OMX_E_IO, "--vector: couldn't read `" + path + "`")
    var start = 0
    if len(b) >= 10 and b[0] == UInt8(0x93) and b[1] == UInt8(78) and b[2] == UInt8(85):      # \x93NUMPY
        var hl = Int(b[8]) | (Int(b[9]) << 8)
        start = 10
        if b[6] >= UInt8(2):
            if len(b) < 12:                        # (F-231 review: a 10-byte v2 header crashed mx reading bytes 10..11)
                raise fail(OMX_E_FORMAT, "--vector: `" + path + "` is a truncated .npy file")
            hl = Int(b[8]) | (Int(b[9]) << 8) | (Int(b[10]) << 16) | (Int(b[11]) << 24)
            start = 12
        if hl < 0 or hl > len(b) or start + hl > len(b):
            raise fail(OMX_E_FORMAT, "--vector: `" + path + "` is a truncated .npy file")
        for i in range(start, start + hl):         # the header is ASCII text (a Python dict literal): refuse anything else
            if b[i] >= UInt8(128):
                raise fail(OMX_E_FORMAT, "--vector: `" + path + "` is a .npy file with a header that is not ASCII")
        var header = String(unsafe_from_utf8=Span(b)[start:start + hl])
        start += hl
        if "'<f4'" not in header or "True" in header:
            raise fail(OMX_E_FORMAT, "--vector: `" + path + "` is a .npy file but not of float32 (little-endian, C order): " + String(header.strip()))
        var sh = header.find("'shape': (")
        var close = header.find(")", sh) if sh >= 0 else -1
        if sh < 0 or close < 0:
            raise fail(OMX_E_FORMAT, "--vector: `" + path + "` is a .npy file without a shape")
        var dims = String(String(header[byte=sh + 10:close]).strip())
        if dims.endswith(","):
            dims = String(String(dims[byte=:dims.byte_length() - 1]).strip())
        if dims.byte_length() == 0 or "," in dims:   # (F-231 review: a (1, 768) or (2, 4) file was read as one flat vector)
            raise fail(OMX_E_FORMAT, "--vector: `" + path + "` holds an array of shape (" + dims + "): a query vector is one-dimensional")
    var n = (len(b) - start) // 4
    if n < 1 or (len(b) - start) % 4 != 0:
        raise fail(OMX_E_FORMAT, "--vector: `" + path + "` holds " + String(len(b) - start) + " bytes: not a whole number of float32 values (at least one)")
    var v = List[Float32](capacity=n)
    var p = (b.unsafe_ptr() + start).bitcast[Float32]()
    for i in range(n):
        v.append(p[i])
    _ = b^                                         # (p points into b: keep it alive past the copy)
    return v^


def query_text(args: Args, what: String) raises -> String:
    if args.query_file.byte_length() > 0:
        try:
            with open(args.query_file, "r") as fh:
                return fh.read()
        except e:
            _ = usage_error("cannot read the query file `" + args.query_file + "`")
    if len(args.positional) != 1:
        _ = usage_error(what + " takes one SQL string, found " + String(len(args.positional)) + " arguments")
    return args.positional[0]


def check_device(args: Args):
    if args.device != "cpu" and args.device != "auto" and args.device != "gpu":
        _ = usage_error("--device is cpu, gpu or auto, found `" + args.device + "`")


def notes_json(notes: List[String]) -> String:
    var out = String("[")
    for i in range(len(notes)):
        out += ("," if i > 0 else "") + json_string(notes[i])
    return out + "]"


comptime FLUSH_AT = 1 << 20


def check_out_directory(path: String) raises:
    """`path`'s directory must exist: mx never creates directories (Mojo's open would)."""
    var dir = dirname(path)
    if dir.byte_length() > 0 and not isdir(dir):
        raise Error("couldn't write `" + path + "`: the directory `" + dir + "` does not exist")


def open_for_write(path: String) raises -> FileHandle:
    """Opens `path` for writing."""
    check_out_directory(path)
    try:
        return open(path, "w")
    except:
        raise Error("couldn't write `" + path + "`: no such directory, or no permission to write there")


def put(mut fh: FileHandle, mut buf: String, piece: String) raises:
    """Adds to the buffer and writes it out in chunks of about a megabyte, so a big result never sits in one String."""
    buf += piece
    if buf.byte_length() >= FLUSH_AT:
        fh.write(buf)
        buf = String()


def write_rows(path: String, t: Table, fmt: String) raises:
    """All rows of `t` to `path` as json, jsonl or csv."""
    var fh = open_for_write(path)
    var buf = String()
    var n = t.rows()
    if fmt == "csv":
        put(fh, buf, csv_header(t) + "\n")
        for i in range(n):
            put(fh, buf, csv_row(t, i) + "\n")
    elif fmt == "jsonl":
        for i in range(n):
            put(fh, buf, row_jsonl(t, i) + "\n")
    else:
        put(fh, buf, '{"columns":' + columns_json(t) + ',"rows":[')
        for i in range(n):
            put(fh, buf, ("," if i > 0 else "") + rows_json_one(t, i))
        put(fh, buf, "]}\n")
    fh.write(buf)
    fh.close()


# ── commands ─────────────────────────────────────────────────────────────────────────────────────────

def cmd_sql(args: Args) raises:
    check_device(args)
    _ = sql_format(args)
    var text = query_text(args, "mx sql")
    var cat = Catalog()
    var notes = List[String]()
    try:
        open_tables(cat, args, text, notes)
    except e:
        _ = query_error(String(e))
    run_and_print(args, cat, text, notes, False, False)


def sql_format(args: Args) -> String:
    var fmt = args.format if args.format.byte_length() > 0 else "json"
    if fmt != "json" and fmt != "jsonl" and fmt != "csv" and fmt != "parquet":
        _ = usage_error("--format is json, jsonl, csv or parquet, found `" + fmt + "`")
    if fmt == "parquet" and args.out.byte_length() == 0:
        _ = usage_error("--format parquet needs --out file.parquet")
    return fmt


def sql_fails(e: Error, robot: Bool, as_json: Bool) raises:
    """A failed query: `mx sql`'s error object (line, column, hint), or for `mx robot sql` the robot error (code, message, hint)."""
    if robot:
        robot_raise(sql_failure(e), OMX_E_FAILED, as_json)
    _ = query_error(String(e))


def run_and_print(args: Args, mut cat: Catalog, text: String, mut notes: List[String], robot: Bool, as_json: Bool) raises:
    """Runs `text` over `cat` (the `?`s bound from --vector / --param) and prints the answer as `mx sql` does (json, jsonl, csv, or a file)."""
    check_device(args)
    var fmt = sql_format(args)
    var r = SqlResult()
    try:
        if fmt == "parquet":                    # F-167: an ORDER BY bigger than the sort budget is merged straight into the file
            check_out_directory(args.out)
            r = sql_to_parquet(cat, text, args.out, options_of(args), "", ZSTD, args.row_group_rows if args.row_group_rows > 0 else DEFAULT_ROW_GROUP)
        else:
            r = sql(cat, text, options_of(args))
    except e:
        sql_fails(e, robot, as_json)
    for n in r.notes:
        notes.append(n)
    var total = r.rows_written if r.rows_written >= 0 else r.table.rows()
    var to_file = args.out.byte_length() > 0
    var shown = total if (to_file or args.max_rows == 0) else min(total, args.max_rows)
    if to_file:
        try:
            if fmt != "parquet":                    # (a Parquet file was written by sql_to_parquet above)
                write_rows(args.out, r.table, fmt)
        except e:
            var why = String(e)
            var msg = why if args.out in why else "couldn't write `" + args.out + "`: " + why
            if robot:
                robot_exit(OMX_E_IO, msg, "", as_json, 1)
            _ = query_error(msg)
        notes.append("wrote " + String(total) + " rows to " + args.out + " as " + fmt)
    if fmt == "jsonl" and not to_file:
        for i in range(shown):
            print(row_jsonl(r.table, i))
        return
    if fmt == "csv" and not to_file:
        print(csv_header(r.table))
        for i in range(shown):
            print(csv_row(r.table, i))
        return
    var rows = rows_json(r.table, 0 if to_file else shown)
    print('{"columns":' + columns_json(r.table) + ',"rows":' + rows + ',"row_count":' + String(total) + ',"truncated":' +
          ("true" if shown < total else "false") + ',"ms":' + String(r.ms) + ',"device":"' + ("gpu" if r.device == GPU else "cpu") + '","notes":' + notes_json(notes) +
          (',"out":' + json_string(args.out) if to_file else "") + "}")


def without_explain(text: String) -> String:
    """`text` without a leading EXPLAIN [ANALYZE] (any case), so the SELECT itself can be opened and run."""
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    for word in ["explain", "analyze"]:
        var j = i
        while j < n and (b[j] == UInt8(32) or b[j] == UInt8(9) or b[j] == UInt8(10) or b[j] == UInt8(13)):
            j += 1
        var k = 0
        var w = word.as_bytes()
        while k < len(w) and j + k < n and (b[j + k] | UInt8(32)) == w[k]:
            k += 1
        var ends = j + k >= n or b[j + k] == UInt8(32) or b[j + k] == UInt8(9) or b[j + k] == UInt8(10) or b[j + k] == UInt8(13)
        if k == len(w) and ends:
            i = j + k
        elif word == "explain":
            return text
    return String(text[byte=i:])


def cmd_explain(args: Args) raises:
    check_device(args)
    var fmt = args.format if args.format.byte_length() > 0 else "text"
    if fmt != "text" and fmt != "json":
        _ = usage_error("mx explain: --format is text or json, found `" + fmt + "`")
    var text = query_text(args, "mx explain")
    var body = without_explain(text)              # EXPLAIN [ANALYZE] SELECT ... is accepted: the SELECT is what is opened and run
    var cat = Catalog()
    var notes = List[String]()
    var r = SqlResult()
    try:
        open_tables(cat, args, body, notes)
        r = sql(cat, ("EXPLAIN ANALYZE " if args.analyze else "EXPLAIN ") + body, options_of(args))
    except e:
        _ = query_error(String(e))
    for n in r.notes:
        notes.append(n)
    if fmt == "text":
        print(r.explain.rstrip("\n"))
        return
    var lines = String("[")
    var first = True
    for line in r.explain.split("\n"):
        if line.byte_length() > 0:
            lines += ("" if first else ",") + json_string(String(line))
            first = False
    print('{"plan":' + lines + '],"analyzed":' + ("true" if args.analyze else "false") + ',"ms":' + String(r.ms) + ',"notes":' + notes_json(notes) + "}")


def cmd_schema(args: Args) raises:
    if len(args.positional) != 1:
        _ = usage_error("mx schema takes one file, found " + String(len(args.positional)) + " arguments")
    var path = args.positional[0]
    var ext = extension(path)
    var out = String()
    try:
        if ext == "parquet" or ext == "pq":
            var scan = scan_parquet(path)
            var cols = List[Int]()
            for c in range(scan.columns()):
                cols.append(c)
            var first = scan.read_group(0, cols) if scan.row_groups() > 0 and scan.group_rows(0) > 0 else Table.empty()
            out = ('{"file":' + json_string(path) + ',"format":"parquet","bytes":' + String(scan.file_bytes()) + ',"rows":' + String(scan.rows()) +
                   ',"row_groups":' + String(scan.row_groups()) + ',"columns":[')
            for c in range(scan.columns()):
                var nulls = scan.null_count(c)
                if nulls < 0:                                          # the footer states none: count them
                    nulls = 0
                    for g in range(scan.row_groups()):
                        if scan.group_rows(g) > 0:
                            nulls += scan.read_group(g, [c]).null_count(0)
                var k = scan.kind(c).value
                var words = String("null")
                if k == TEXT.value:
                    words = String(scan.word_count(c))
                var vals = String("[")
                for r in range(min(args.rows, first.rows())):
                    var cell: String
                    if first.is_null(c, r):
                        cell = "null"
                    elif k == TEXT.value:
                        cell = json_string(scan.text_of(c, Int(first.get(c, r))))
                    else:
                        cell = cell_json(first, c, r)
                    vals += ("," if r > 0 else "") + cell
                out += (("," if c > 0 else "") + '{"name":' + json_string(scan.name(c)) + ',"kind":"' + kind_text(k) + '","scale":' + String(scan.scale(c)) +
                        ',"nulls":' + String(nulls) + ',"distinct_words":' + words + ',"first_values":' + vals + "]}")
            out += "]}"
        elif ext == "csv" or ext == "tsv" or ext == "tab" or ext == "txt":
            var r = read_csv(path, CsvOptions())
            var t = r.take_table()
            out = ('{"file":' + json_string(path) + ',"format":"csv","rows":' + String(t.rows()) + ',"row_groups":null,"columns":[')
            for c in range(t.columns()):
                var k = t.kind(c).value
                var vals = String("[")
                for row in range(min(args.rows, t.rows())):
                    vals += ("," if row > 0 else "") + cell_json(t, c, row)
                out += (("," if c > 0 else "") + '{"name":' + json_string(t.name(c)) + ',"kind":"' + kind_text(k) + '","scale":' + String(t.scale(c)) +
                        ',"nulls":' + String(t.null_count(c)) + ',"distinct_words":' + (String(len(t.dictionary(c))) if k == TEXT.value else "null") +
                        ',"first_values":' + vals + "]}")
            out += "]}"
        else:
            _ = usage_error("cannot tell the format of `" + path + "`: use a .parquet, .csv or .tsv file")
    except e:
        _ = query_error(String(e))
    print(out)


# ── mx robot (F-231): robot datasets on the command line (docs/design/robot-api.md 2.2) ─────────────────────────────────
#
# The verbs of `python -m omxcore.robot` with the same JSON, natively (no Python linked). `<dataset>` is a folder or a Hugging Face repo id
# already in the HF cache (HF_HUB_CACHE, HF_HOME/hub or ~/.cache/huggingface/hub): mx never downloads (D-W11). Errors: with --json,
# {"error": {"code", "message", "hint"}} on stdout and nothing on stderr; otherwise one line on stderr, `mx robot: error: <message>
# (hint: ...)`. Exit status 0; 1 an error; 2 a usage error (the command line, and a --vector of another width than the index, OMX_E_MISMATCH,
# as the Python CLI). Answers are JSON on stdout whatever --json says (`sql --csv` / `--format` excepted).

comptime ROBOT_USAGE = ("usage: mx robot describe <dataset> [--json]\n"
                        "       mx robot sql <dataset> \"<SQL>\" [--vector q.f32 | --param v1,v2,...]... [--json | --csv | --format json|jsonl|csv|parquet] [--out f] [--max-rows N] [--device cpu|gpu|auto]\n"
                        "       mx robot decode <dataset> --episode E --times t1,t2,... [--camera C] --out frames.npy|frames.raw [--gpu-budget 4G] [--json]\n"
                        "       mx robot search <index.parquet | dataset --index index.parquet> (--like ds:ep[,ds:ep...] | --vector q.f32 | --param v1,v2,...) [--where SQL] [-k 10] [--unit episode|moment] [--device cpu|gpu|auto] [--json]\n"
                        "       mx robot export <dataset> (--episodes 1,2,3 | --from-search hits.json | --ranges ep:t0:t1,...) --out DIR [--repo-id ID] [--json]\n"
                        "       mx robot embed <dataset>... --embedder NAME --out idx.parquet [--fps 1] [--camera C] [--episodes 1,2 | --per-task N] [--batch 256] [--device auto|cpu|gpu] [--gpu-budget 4G] [--json]   (native embedder plugins: meancolor)\n"
                        "       mx robot plugins [--json]\n"
                        "<dataset>: a LeRobot v3 folder, or a Hugging Face repo id already in the HF cache (mx never downloads).\n"
                        "--reader NAME (describe, sql, decode, export): auto (default: the reader that claims the folder), lerobot, or a native reader plugin.\n"
                        "Errors: {\"error\": {\"code\", \"message\", \"hint\"}} on stdout with --json, one line on stderr otherwise; exit 0 ok, 1 error, 2 usage.")

comptime ROBOT_HELP_HINT = "`mx robot help`"
comptime ROBOT_SEARCH_GPU_ROWS = 1000000    # `--device auto` searches on the GPU from this many moments (below, one CLI call is faster on the CPU)


def robot_takes(arg: String) -> Bool:
    """The options of `mx robot` that take a value."""
    return (arg == "--vector" or arg == "--param" or arg == "--format" or arg == "--out" or arg == "--max-rows" or arg == "--device" or
            arg == "--episode" or arg == "--times" or arg == "--camera" or arg == "--like" or arg == "--where" or arg == "-k" or arg == "--unit" or
            arg == "--index" or arg == "--episodes" or arg == "--from-search" or arg == "--ranges" or arg == "--gpu-budget" or arg == "--embedder" or
            arg == "--fps" or arg == "--phrase" or arg == "--repo-id" or arg == "--per-task" or arg == "--decoder" or arg == "--reader" or arg == "--kind" or arg == "--batch")


def robot_wants_json() -> Bool:
    """Whether --json is on the line as the option (before a `--`, not the value of an option that takes one): decided before parsing, so
    a usage error is JSON too (the Python CLI's `_wants_json`)."""
    var all = argv()
    var i = 2
    while i < len(all):
        var arg = String(all[i])
        if arg == "--":
            return False
        if arg == "--json":
            return True
        i += 2 if robot_takes(arg) else 1
    return False


def robot_exit(code: Int32, message: String, hint: String, as_json: Bool, status: Int):
    """Prints a robot error the CLI's way and exits with `status`."""
    if as_json:
        print('{"error":{"code":' + json_string(code_name(code)) + ',"message":' + json_string(message) + ',"hint":' + json_string(hint) + "}}")
    else:
        print("mx robot: error: " + message + ((" (hint: " + hint + ")") if hint.byte_length() > 0 else ""), file=stderr)
    exit(status)


def robot_usage(message: String, as_json: Bool):
    robot_exit(OMX_E_ARG, message, ROBOT_HELP_HINT, as_json, 2)


def robot_raise(e: Error, default: Int32, as_json: Bool):
    """An engine error as the robot error: its code from its prefix (`default` when it has none), exit 2 for OMX_E_MISMATCH, else 1."""
    var f = failure(e, default)
    robot_exit(f.code, f.message, f.hint, as_json, 2 if f.code == OMX_E_MISMATCH else 1)


struct RobotArgs(Movable):
    var verb: String
    var positional: List[String]
    var names: List[String]          # the options given, in order (repeats kept) ...
    var values: List[String]         # ... and their values
    var json: Bool
    var csv: Bool

    def __init__(out self, verb: String, as_json: Bool):
        self.verb = verb
        self.positional = List[String]()
        self.names = List[String]()
        self.values = List[String]()
        self.json = as_json
        self.csv = False

    def has(self, name: String) -> Bool:
        for n in self.names:
            if n == name:
                return True
        return False

    def get(self, name: String) -> String:
        """The option's last value, "" when it is not given."""
        var v = String()
        for i in range(len(self.names)):
            if self.names[i] == name:
                v = self.values[i]
        return v^

    def all(self, name: String) -> List[String]:
        var out = List[String]()
        for i in range(len(self.names)):
            if self.names[i] == name:
                out.append(self.values[i])
        return out^


def parse_robot(verb: String, allowed: String, as_json: Bool) -> RobotArgs:
    """`mx robot <verb> ...`'s arguments; `allowed` lists the verb's options (space-separated)."""
    var a = RobotArgs(verb, as_json)
    var all = argv()
    var ok = " " + allowed + " "
    var i = 3
    var rest = False
    while i < len(all):
        var arg = String(all[i])
        i += 1
        if rest:
            a.positional.append(arg)
            continue
        if arg == "--":
            rest = True
            continue
        if arg.startswith("-") and arg.byte_length() > 1:
            if (" " + arg + " ") not in ok:
                robot_usage("mx robot " + verb + ": unknown option `" + arg + "`", as_json)
            if arg == "--json":
                a.json = True
            elif arg == "--csv":
                a.csv = True
            else:
                if i >= len(all):
                    robot_usage("mx robot " + verb + ": " + arg + " needs a value", as_json)
                a.names.append(arg)
                a.values.append(String(all[i]))
                i += 1
            continue
        a.positional.append(arg)
    return a^


def robot_int(what: String, text: String, as_json: Bool) -> Int:
    var t = String(text.strip())
    var b = t.as_bytes()
    var neg = len(b) > 0 and b[0] == UInt8(45)
    var start = 1 if neg else 0
    if len(b) - start < 1 or len(b) - start > 15:
        robot_usage(what + " needs a whole number, found `" + text + "`", as_json)
    var v = 0
    for j in range(start, len(b)):
        if b[j] < UInt8(48) or b[j] > UInt8(57):
            robot_usage(what + " needs a whole number, found `" + text + "`", as_json)
        v = v * 10 + Int(b[j] - 48)
    return -v if neg else v


def robot_float(what: String, text: String, as_json: Bool) -> Float64:
    var t = String(text.strip())
    try:
        var x = atof(t)
        if x != x:
            robot_usage(what + " needs a number, found `" + text + "`", as_json)
        return x
    except:
        robot_usage(what + " needs a number, found `" + text + "`", as_json)
    return 0.0


def robot_ints(what: String, text: String, as_json: Bool) -> List[Int]:
    var out = List[Int]()
    for part in text.split(","):
        var p = String(String(part).strip())
        if p.byte_length() > 0:
            out.append(robot_int(what, p, as_json))
    if len(out) == 0:
        robot_usage(what + " needs at least one number (comma-separated), found `" + text + "`", as_json)
    return out^


def robot_bytes(what: String, text: String, as_json: Bool) -> Int:
    """`4G`, `512M`, `64KB`, `1000` (K / M / G / T 1024-based, as MXFRAME_GPU_MEM_BUDGET)."""
    var t = String(text.strip()).upper()
    if t.endswith("B") and t.byte_length() > 1:
        var cut = String(t[byte=:t.byte_length() - 1])
        t = cut^
    var mult = 1
    if t.endswith("K"):
        mult = 1 << 10
    elif t.endswith("M"):
        mult = 1 << 20
    elif t.endswith("G"):
        mult = 1 << 30
    elif t.endswith("T"):
        mult = 1 << 40
    if mult > 1:
        var cut = String(t[byte=:t.byte_length() - 1])
        t = cut^
    var n = robot_int(what, t, as_json)
    if n < 0:
        robot_usage(what + " needs a size in bytes (4G, 512M, 1000), found `" + text + "`", as_json)
    return n * mult


def jfloat(x: Float64) -> String:
    """A float as Python's json.dumps writes it (NaN, Infinity, -Infinity for the special values)."""
    if x != x:
        return "NaN"
    if x - x != 0.0:
        return "Infinity" if x > 0.0 else "-Infinity"
    return float_text(x)


def rounded(x: Float64, digits: Int) -> Float64:
    """Python's round(x, digits) (half away from zero at an exact tie, where Python rounds the binary value: the same but at ties)."""
    if x != x or x - x != 0.0:
        return x
    var m = Float64(1)
    for _ in range(digits):
        m *= 10.0
    var y = x * m
    var r = Float64(Int(y + 0.5)) if y >= 0.0 else -Float64(Int(-y + 0.5))
    return r / m


def json_strings(xs: List[String]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        out += ("," if i > 0 else "") + json_string(xs[i])
    return out + "]"


# ---- datasets: a folder, or a repo id in the Hugging Face cache -----------------------------------------------------

def hub_dir() -> String:
    """Where huggingface_hub keeps its cache: HF_HUB_CACHE, else HF_HOME/hub, else ~/.cache/huggingface/hub."""
    var h = getenv("HF_HUB_CACHE")
    if h.byte_length() > 0:
        return h
    var home = getenv("HF_HOME")
    if home.byte_length() > 0:
        return home + "/hub"
    return getenv("HOME") + "/.cache/huggingface/hub"


def is_repo_id(s: String) -> Bool:
    """`org/name`: one slash, both parts non-empty, no `..`, not a path that starts with `/`, `.` or `~`."""
    if s.startswith("/") or s.startswith(".") or s.startswith("~") or ".." in s or "\\" in s:
        return False
    var parts = s.split("/")
    return len(parts) == 2 and String(parts[0]).byte_length() > 0 and String(parts[1]).byte_length() > 0


def download_hint(repo: String) -> String:
    return ("download it first: `huggingface-cli download --repo-type dataset " + repo + "` (or `python -c 'import omxcore.robot as r; r.open_lerobot(\"" +
            repo + "\")'`), then run mx again")


def resolve_dataset(arg: String) raises -> Tuple[String, String]:
    """The dataset's folder and its name: a folder as given (named after its last part, as the Python CLI names it), or a repo id's snapshot
    in the Hugging Face cache (refs/main's, else the last by name), named by the repo id. Raises OMX_E_IO with the download hint otherwise."""
    if isdir(arg):
        var root = arg
        while root.byte_length() > 1 and root.endswith("/"):
            var cut = String(root[byte=:root.byte_length() - 1])
            root = cut^
        var slash = root.rfind("/")
        return (root, String(root[byte=slash + 1:]) if slash >= 0 else root)
    if not is_repo_id(arg):
        raise fail(OMX_E_IO, "`" + arg + "` is not a folder (a LeRobot v3 dataset is a folder with meta/ and data/, or a Hugging Face repo id such as lerobot/svla_so100_pickplace)")
    var parts = arg.split("/")
    var hub = hub_dir()
    var repo_dir = hub + "/datasets--" + String(parts[0]) + "--" + String(parts[1])
    var snaps = repo_dir + "/snapshots"
    if isdir(snaps):
        var rev = String()
        try:
            with open(repo_dir + "/refs/main", "r") as fh:
                rev = String(fh.read().strip())
        except:
            rev = String()
        if rev.byte_length() > 0 and "/" not in rev and ".." not in rev and isdir(snaps + "/" + rev):
            return (snaps + "/" + rev, arg)
        var last = String()
        try:
            for name in listdir(snaps):
                if isdir(snaps + "/" + name) and (last.byte_length() == 0 or name > last):
                    last = name
        except:
            pass
        if last.byte_length() > 0:
            return (snaps + "/" + last, arg)
    raise fail(OMX_E_IO, "`" + arg + "` is not a folder, and the Hugging Face cache (" + hub + ") does not hold that dataset: mx never downloads",
               download_hint(arg))


def open_dataset(arg: String, as_json: Bool, reader: String = "auto") raises -> Dataset:
    """The dataset `arg` names, read by `reader` (--reader: "auto", "lerobot" or a native reader plugin's name; mx links no Python,
    so Python readers such as plugins/aloha_hdf5 are not seen)."""
    try:
        var rr = resolve_dataset(arg)
        var ds = read_dataset(rr[0], reader if reader.byte_length() > 0 else String("auto"))
        if ds.reader == "lerobot":
            ds.repo = rr[1]
        return ds^
    except e:
        robot_raise(e, OMX_E_FORMAT, as_json)
    raise Error("unreachable")


def one_dataset(a: RobotArgs, what: String) -> String:
    if len(a.positional) != 1:
        robot_usage("mx robot " + what + " takes one dataset (a folder or a cached Hugging Face repo id), found " + String(len(a.positional)) + " arguments", a.json)
    return a.positional[0]


# ---- describe -----------------------------------------------------------------------------------------------------

def describe_json(ds: Dataset) raises -> String:
    """The Python CLI's describe object (repo, robot, fps, episodes, frames, hours, cameras, tasks, license), then root and reader."""
    var tc = ds.episodes.index("task")
    var sc = ds.episodes.index("seconds")
    var names = List[String]()
    var counts = Dict[String, Int]()
    var secs = Float64(0)
    for r in range(ds.episodes.rows()):
        if tc >= 0 and not ds.episodes.is_null(tc, r):
            var w = ds.episodes.text_of(tc, Int(ds.episodes.get(tc, r)))
            if w not in counts:
                names.append(w)
                counts[w] = 0
            counts[w] = counts[w] + 1
        if sc >= 0 and not ds.episodes.is_null(sc, r):
            secs += ds.episodes.get_float(sc, r)
    var tasks = String("{")
    for i in range(len(names)):
        tasks += ("," if i > 0 else "") + json_string(names[i]) + ":" + String(counts[names[i]])
    tasks += "}"
    var lic = String("null")
    try:
        var doc = parse_json(ds.info_json)               # the reader's info (LeRobot: meta/info.json as read at open)
        var n = doc.get(doc.root(), "license")
        if n >= 0:
            lic = doc.raw(n)
    except:
        pass
    return ('{"repo":' + json_string(ds.repo) + ',"robot":' + json_string(ds.robot) + ',"fps":' + jfloat(ds.fps) + ',"episodes":' + String(ds.episodes.rows()) +
            ',"frames":' + String(ds.total_frames) + ',"hours":' + jfloat(rounded(secs / 3600.0, 3)) + ',"cameras":' + json_strings(ds.cameras) +
            ',"tasks":' + tasks + ',"license":' + lic + ',"root":' + json_string(ds.root) + ',"reader":' + json_string(ds.reader) + '}')


def cmd_robot_describe() raises:
    var a = parse_robot("describe", "--json --reader", robot_wants_json())
    var ds = open_dataset(one_dataset(a, "describe"), a.json, a.get("--reader"))
    try:
        print(describe_json(ds))
    except e:
        robot_raise(e, OMX_E_FORMAT, a.json)


# ---- sql ----------------------------------------------------------------------------------------------------------

def cmd_robot_sql() raises:
    var a = parse_robot("sql", "--json --csv --vector --param --format --out --max-rows --device --reader", robot_wants_json())
    if len(a.positional) != 2:
        robot_usage("mx robot sql takes a dataset and one SQL string, found " + String(len(a.positional)) + " arguments", a.json)
    var args = Args()
    args.format = a.get("--format")
    if a.csv:
        if args.format.byte_length() > 0 and args.format != "csv":
            robot_usage("--csv and --format " + args.format + " ask for two formats", a.json)
        args.format = "csv"
    var fmt = args.format if args.format.byte_length() > 0 else "json"
    if fmt != "json" and fmt != "jsonl" and fmt != "csv" and fmt != "parquet":
        robot_usage("--format is json, jsonl, csv or parquet, found `" + fmt + "`", a.json)
    if a.json and fmt != "json":
        robot_usage("--json and --format " + fmt + " ask for two formats", a.json)
    args.out = a.get("--out")
    if fmt == "parquet" and args.out.byte_length() == 0:
        robot_usage("--format parquet needs --out file.parquet", a.json)
    if a.has("--max-rows"):
        args.max_rows = robot_int("--max-rows", a.get("--max-rows"), a.json)
        if args.max_rows < 0:
            robot_usage("--max-rows needs a whole number, found `" + a.get("--max-rows") + "`", a.json)
    if a.has("--device"):
        args.device = a.get("--device")
        if args.device != "cpu" and args.device != "gpu" and args.device != "auto":
            robot_usage("--device is cpu, gpu or auto, found `" + args.device + "`", a.json)
    for i in range(len(a.names)):
        if a.names[i] == "--vector":
            args.params.append("file:" + a.values[i])
        elif a.names[i] == "--param":
            args.params.append("list:" + a.values[i])
    var ds = open_dataset(a.positional[0], a.json, a.get("--reader"))
    var cat = ds.catalog()
    var notes = List[String]()
    notes.append("dataset " + ds.repo + ": tables episodes (" + String(ds.episodes.rows()) + " rows), frames (" + String(ds.frames.rows()) +
                 " rows), tasks (" + String(ds.tasks.rows()) + " rows)")
    run_and_print(args, cat, a.positional[1], notes, True, a.json)


# ---- decode -------------------------------------------------------------------------------------------------------

def npy_header(shape: List[Int]) -> List[UInt8]:
    """A version 1.0 .npy header for uint8 values of `shape` (C order), padded so the data starts at a multiple of 64 bytes."""
    var dims = String()
    for i in range(len(shape)):
        dims += (", " if i > 0 else "") + String(shape[i])
    if len(shape) == 1:
        dims += ","
    var d = "{'descr': '|u1', 'fortran_order': False, 'shape': (" + dims + "), }"
    var total = 10 + d.byte_length() + 1
    for _ in range((64 - total % 64) % 64):
        d += " "
    d += "\n"
    var out = List[UInt8]()
    out.append(UInt8(0x93))
    for c in "NUMPY".as_bytes():
        out.append(c)
    out.append(UInt8(1))
    out.append(UInt8(0))
    var n = d.byte_length()
    out.append(UInt8(n & 0xFF))
    out.append(UInt8((n >> 8) & 0xFF))
    for c in d.as_bytes():
        out.append(c)
    return out^


def cmd_robot_decode() raises:
    var t0 = perf_counter_ns()
    var a = parse_robot("decode", "--json --episode --times --camera --out --gpu-budget --decoder --device --reader", robot_wants_json())
    var name = one_dataset(a, "decode")
    if not a.has("--episode") or not a.has("--times"):
        robot_usage("mx robot decode needs --episode E and --times t1,t2,... (seconds from the episode's start)", a.json)
    var out = a.get("--out")
    if out.byte_length() == 0:
        robot_usage("mx robot decode needs --out frames.npy (or frames.raw: the raw bytes, with a .json sidecar)", a.json)
    var decoder = a.get("--decoder")                        # auto | nvdec | a decoder plugin's name (F-240), checked once the dataset is open
    if decoder.byte_length() == 0:
        decoder = String("auto")
    var dev = a.get("--device")
    if dev.byte_length() > 0 and dev != "auto" and dev != "gpu" and dev != "cpu":
        robot_usage("--device is auto, gpu or cpu, found `" + dev + "`", a.json)
    if dev == "gpu" and not gpu_available():
        robot_exit(OMX_E_NO_GPU, "--device gpu: this machine (or build) has no GPU the engine can use", "use --device cpu (a CPU decoder plugin, plugins/dav1d)", a.json, 1)
    var episode = robot_int("--episode", a.get("--episode"), a.json)
    var times = List[Float64]()
    for part in a.get("--times").split(","):
        var p = String(String(part).strip())
        if p.byte_length() > 0:
            times.append(robot_float("--times", p, a.json))
    if len(times) == 0 or len(times) > 1 << 20:
        robot_usage("--times needs 1 .. 1,048,576 times (seconds, comma-separated), found " + String(len(times)), a.json)
    var budget = robot_bytes("--gpu-budget", a.get("--gpu-budget"), a.json) if a.has("--gpu-budget") else -1
    var ds = open_dataset(name, a.json, a.get("--reader"))
    var cam = a.get("--camera")
    if cam.byte_length() == 0:
        if len(ds.cameras) == 0:
            robot_exit(OMX_E_ARG, "dataset `" + ds.repo + "` has no cameras", "", a.json, 1)
        cam = ds.cameras[0]
    try:
        if ds.own_frames():                              # F-241: a reader plugin that decodes its own pixels (no video files)
            _ = ds.camera_index(cam)
            _ = ds.episode_row(episode)
        else:
            _ = ds.video_file(cam, episode)              # the camera and the episode exist, before any decoding work
    except e:
        robot_raise(e, OMX_E_ARG, a.json)
    try:
        ds.set_decoder(decoder)                          # OMX_E_PLUGIN for a name no registered decoder has
    except e:
        robot_raise(e, OMX_E_PLUGIN, a.json)
    var ctx: DeviceContext
    try:
        ctx = DeviceContext(api="cpu") if dev == "cpu" else engine_context()    # --device auto: the GPU when there is one
        if not ds.own_frames():
            decoder_possible(decoder, ctx)               # a decoder can run here (NVDEC on the GPU, or a CPU plugin)
    except e:
        robot_raise(e, OMX_E_NO_GPU, a.json)
        return
    try:
        check_out_directory(out)
    except e:
        robot_exit(OMX_E_IO, String(e), "", a.json, 1)
    var n = len(times)
    var eps = List[Int](length=n, fill=episode)
    var shape = List[Int]()
    var sidecar = String()
    var used = String()
    try:
        var buf = frames_at(ds, eps, times, cam, ctx, budget)     # checked against the budget before anything is decoded (OMX_E_BUDGET)
        var hw = ds.frames_size(eps, cam, ctx)
        used = ds.decoder_name(cam, episode, ctx)
        shape = [n, 3, hw[0], hw[1]]
        var host = List[UInt8](length=n * 3 * hw[0] * hw[1], fill=0)
        ctx.enqueue_copy(dst_ptr=UnsafePointer[UInt8, MutAnyOrigin](unsafe_from_address=Int(host.unsafe_ptr())), src_buf=buf)
        ctx.synchronize()
        _ = buf^
        try:
            var fh = open_for_write(out)
            if extension(out) == "npy":
                fh.write_bytes(Span(npy_header(shape)))
            fh.write_bytes(Span(host))
            fh.close()
            if extension(out) != "npy":
                sidecar = out + ".json"
                var sh = open_for_write(sidecar)
                sh.write('{"shape":[' + String(n) + ",3," + String(hw[0]) + "," + String(hw[1]) + '],"dtype":"uint8","layout":"NCHW","dataset":' +
                         json_string(ds.repo) + ',"episode":' + String(episode) + ',"camera":' + json_string(cam) + "}\n")
                sh.close()
        except e:
            raise fail(OMX_E_IO, String(e))
    except e:
        robot_raise(e, OMX_E_FAILED, a.json)
    var ts = String("[")
    for i in range(n):
        ts += ("," if i > 0 else "") + jfloat(times[i])
    print('{"shape":[' + String(shape[0]) + "," + String(shape[1]) + "," + String(shape[2]) + "," + String(shape[3]) + '],"dtype":"uint8","layout":"NCHW","out":' +
          json_string(out) + ',"sidecar":' + (json_string(sidecar) if sidecar.byte_length() > 0 else "null") + ',"dataset":' + json_string(ds.repo) +
          ',"episode":' + String(episode) + ',"camera":' + json_string(cam) + ',"times":' + ts + '],"decoder":' + json_string(used) + ',"device":' +
          (String('"gpu"') if on_gpu(ctx) else String('"cpu"')) + ',"ms":' +
          String(Float64(perf_counter_ns() - t0) / 1e6) + "}")


# ---- search -------------------------------------------------------------------------------------------------------

def index_column(t: SharedTable, name: String, kind: Int, path: String) raises -> Int:
    var c = t.index(name)
    if c < 0 or t.kind(c).value != kind:
        raise fail(OMX_E_FORMAT, "the index `" + path + "` has no " + kind_text(kind) + " column `" + name +
                   "` (an index holds dataset, robot, episode, t, task, seconds and vector: `python -m omxcore.robot embed` writes one)")
    return c


def where_flags(t: SharedTable, rows: List[Int], with_t: Bool, where: String) raises -> List[UInt8]:
    """1 for each id (rows[id] is its row of `t`) where the SQL boolean `where` holds over dataset, robot, episode[, t], task, seconds: the engine
    runs `SELECT _row FROM m WHERE <where>` (the Python CLI runs the same query in DuckDB)."""
    var names = List[String]()
    names.append("dataset")
    names.append("robot")
    names.append("episode")
    if with_t:
        names.append("t")
    names.append("task")
    names.append("seconds")
    var m = Table.empty()
    for name in names:
        var c = t.index(name)
        var k = t.kind(c)
        var mc = m.add_column(name, k)
        for id in range(len(rows)):
            var r = rows[id]
            if t.is_null(c, r):
                m.append_null(mc)
            elif k == TEXT:
                m.append_text(mc, t.text_of(c, Int(t.get(c, r))))
            elif k == FLOAT:
                m.append_float(mc, t.get_float(c, r))
            else:
                m.append(mc, t.get(c, r))
    var rc = m.add_column("_row", INT)
    for id in range(len(rows)):
        m.append(rc, Int64(id))
    var cat = Catalog()
    cat.add_table("m", m^.share())
    var r = SqlResult()
    try:
        r = sql(cat, "SELECT _row FROM m WHERE " + where)
    except e:
        raise sql_failure(Error("--where: " + String(e)) if not String(e).startswith("SQL error") else e)
    var flags = List[UInt8](length=len(rows), fill=0)
    for i in range(r.table.rows()):
        flags[Int(r.table.get(0, i))] = 1
    return flags^


def bits_of(flags: List[UInt8]) -> List[UInt8]:
    var b = List[UInt8](length=(len(flags) + 7) // 8, fill=0)
    for i in range(len(flags)):
        if flags[i] != 0:
            b[i >> 3] |= UInt8(1) << UInt8(i & 7)
    return b^


def cmd_robot_search() raises:
    var t0 = perf_counter_ns()
    var a = parse_robot("search", "--json --index --like --vector --param --phrase --where -k --unit --device --embedder", robot_wants_json())
    if len(a.positional) > 1:
        robot_usage("mx robot search takes an index file (or a dataset with --index), found " + String(len(a.positional)) + " arguments", a.json)
    var index_path = a.get("--index")
    var only = String()                                  # the dataset the search is limited to ("" for the whole index)
    if len(a.positional) == 1:
        var p = a.positional[0]
        if index_path.byte_length() == 0 and extension(p) == "parquet":
            index_path = p
        else:
            try:
                only = resolve_dataset(p)[1]
            except e:
                robot_raise(e, OMX_E_IO, a.json)
    if index_path.byte_length() == 0:
        robot_exit(OMX_E_STATE, "no index to search" + (" for dataset `" + only + "`" if only.byte_length() > 0 else ""),
                   "pass the index file: `mx robot search idx.parquet ...` or `--index idx.parquet` (`python -m omxcore.robot embed` writes one)", a.json, 1)
    var kinds = (1 if a.has("--like") else 0) + (1 if a.has("--phrase") else 0) + (1 if (a.has("--vector") or a.has("--param")) else 0)
    if kinds != 1:
        robot_usage("mx robot search needs exactly one of --like ds:ep, --vector q.f32 (or --param v1,v2,...) and --phrase", a.json)
    if len(a.all("--vector")) + len(a.all("--param")) > 1:
        robot_usage("mx robot search takes one query vector (--vector or --param once)", a.json)
    var unit = a.get("--unit") if a.has("--unit") else "episode"
    if unit != "episode" and unit != "moment":
        robot_usage("--unit is episode or moment, found `" + unit + "`", a.json)
    var k = robot_int("-k", a.get("-k"), a.json) if a.has("-k") else 10
    if k < 1 or k > VEC_MAX_K:
        robot_usage("-k is 1 .. " + String(VEC_MAX_K) + ", found " + String(k), a.json)
    var dev = a.get("--device") if a.has("--device") else "auto"
    if dev != "auto" and dev != "cpu" and dev != "gpu":
        robot_usage("--device is cpu, gpu or auto, found `" + dev + "`", a.json)
    if a.has("--phrase"):
        robot_exit(OMX_E_PLUGIN, "mx robot search --phrase needs an embedder with embed_text, and mx runs native embedder plugins only (none is registered yet: F-238 / F-239)",
                   "run `python -m omxcore.robot search --index " + index_path + " --phrase \"...\"` (a Python plugin), or pass --vector q.f32 (the phrase embedded by your model)",
                   a.json, 1)
    if a.has("--embedder"):
        robot_exit(OMX_E_PLUGIN, "--embedder `" + a.get("--embedder") + "`: mx runs native embedder plugins only, and none is registered yet (F-238 / F-239)",
                   "embed a phrase with `python -m omxcore.robot search --phrase`, or pass --vector", a.json, 1)
    if not isfile(index_path):
        robot_exit(OMX_E_IO, "the index `" + index_path + "` is not a file this process can read", "", a.json, 1)
    var t = Table.empty().share()
    try:
        var rp = read_parquet(index_path)
        t = rp.take_table().share()
    except e:
        robot_raise(e, OMX_E_FORMAT, a.json)
    var dc = 0
    var ec = 0
    var tcol = 0
    var kc = 0
    var vc = 0
    var rc = 0
    try:
        dc = index_column(t, "dataset", TEXT.value, index_path)
        rc = index_column(t, "robot", TEXT.value, index_path)
        ec = index_column(t, "episode", INT.value, index_path)
        tcol = index_column(t, "t", FLOAT.value, index_path)
        kc = index_column(t, "task", TEXT.value, index_path)
        _ = index_column(t, "seconds", FLOAT.value, index_path)
        vc = index_column(t, "vector", VECTOR.value, index_path)
    except e:
        robot_raise(e, OMX_E_FORMAT, a.json)
    var n = t.rows()
    var dim = t.dim(vc)
    # episodes: one each, in first-seen order (the reference's ep_keys); ep_of[i] is moment i's episode, first[g] episode g's first moment
    var ep_pos = Dict[String, Int]()
    var ep_of = List[Int](capacity=n)
    var first = List[Int]()
    for i in range(n):
        var key = (t.text_of(dc, Int(t.get(dc, i))) if not t.is_null(dc, i) else String()) + "\x00" + String(t.get(ec, i))
        var g = ep_pos.get(key, -1)
        if g < 0:
            g = len(first)
            ep_pos[key] = g
            first.append(i)
        ep_of.append(g)
    var n_eps = len(first)
    var idx = VectorIndex(dim)
    var use_gpu = dev == "gpu" or (dev == "auto" and n >= ROBOT_SEARCH_GPU_ROWS and gpu_available())
    if dev == "gpu" and not gpu_available():
        robot_exit(OMX_E_NO_GPU, "--device gpu: no GPU on this machine (or build)", "use --device cpu (or auto)", a.json, 1)
    try:
        idx.add_rows_from(UnsafePointer[Float32, ImmutAnyOrigin](unsafe_from_address=Int(t.vectors(vc).unsafe_ptr())), n, ep_of)
        idx.build(use_gpu)
    except e:
        robot_raise(e, OMX_E_FAILED, a.json)
    # the query
    var q = List[Float32]()
    var groups = List[Int]()
    var how = VEC_GROUP_MAX
    if a.has("--like"):
        how = VEC_GROUP_MEAN
        for spec in a.all("--like"):
            for part in spec.split(","):
                var p = String(String(part).strip())
                if p.byte_length() == 0:
                    continue
                var colon = p.rfind(":")
                var dname = only
                var etext = p
                if colon >= 0:
                    dname = String(p[byte=:colon])
                    etext = String(p[byte=colon + 1:])
                elif only.byte_length() == 0:
                    robot_usage("--like needs dataset:episode (as the index names the dataset, e.g. lerobot/svla_so100_pickplace:3), found `" + p + "`", a.json)
                var e = robot_int("--like", etext, a.json)
                var g = ep_pos.get(dname + "\x00" + String(e), -1)
                if g < 0:
                    robot_exit(OMX_E_ARG, "--like " + p + ": the index `" + index_path + "` has no episode " + String(e) + " of dataset `" + dname + "`", "", a.json, 1)
                groups.append(g)
        if len(groups) == 0:
            robot_usage("--like needs at least one dataset:episode", a.json)
        try:
            q = idx.group_vector(groups)
        except e:
            robot_raise(e, OMX_E_ARG, a.json)
    else:
        var specs = List[String]()
        if a.has("--vector"):
            specs.append("file:" + a.get("--vector"))
        else:
            specs.append("list:" + a.get("--param"))
        try:
            q = load_params(specs)[0].copy()
        except e:
            robot_raise(e, OMX_E_ARG, a.json)
        if len(q) != dim:
            robot_exit(OMX_E_MISMATCH, "a query vector of shape (" + String(len(q)) + ",); the pool holds " + String(dim) + "-wide vectors", "", a.json, 2)
    var ids = n if unit == "moment" else n_eps
    var rows_of_ids = List[Int](capacity=ids)                 # each id's row of the index table (a moment, or an episode's first moment)
    for i in range(ids):
        rows_of_ids.append(i if unit == "moment" else first[i])
    var flags = List[UInt8]()
    var notes = List[String]()
    try:
        if a.has("--where"):
            flags = where_flags(t, rows_of_ids, unit == "moment", a.get("--where"))
        if only.byte_length() > 0:                                 # a dataset's search: its rows only
            if len(flags) == 0:
                flags = List[UInt8](length=ids, fill=1)
            for i in range(ids):
                var r = rows_of_ids[i]
                if t.is_null(dc, r) or t.text_of(dc, Int(t.get(dc, r))) != only:
                    flags[i] = 0
            notes.append("limited to dataset " + only)
    except e:
        robot_raise(e, OMX_E_ARG, a.json)
    var keep = List[UInt8]()
    var search_unit = VEC_ROWS if unit == "moment" else how
    if len(flags) > 0:
        if search_unit == VEC_GROUP_MAX:                           # an episode filter is a filter of its moments (each episode's best kept moment)
            var row_flags = List[UInt8](length=n, fill=0)
            for i in range(n):
                row_flags[i] = flags[ep_of[i]]
            keep = bits_of(row_flags)
        else:
            keep = bits_of(flags)
    var hits = List[Hit]()
    try:
        hits = idx.search(q, k, search_unit, keep, groups, 1 if use_gpu else 0)
    except e:
        robot_raise(e, OMX_E_ARG, a.json)
    var out = String("[")
    for j in range(len(hits)):
        var i = hits[j].id
        var r = i if unit == "moment" else first[i]
        out += (("," if j > 0 else "") + '{"dataset":' + (json_string(t.text_of(dc, Int(t.get(dc, r)))) if not t.is_null(dc, r) else "null") +
                ',"episode":' + String(t.get(ec, r)) + ',"task":' + (json_string(t.text_of(kc, Int(t.get(kc, r)))) if not t.is_null(kc, r) else "null") +
                ',"robot":' + (json_string(t.text_of(rc, Int(t.get(rc, r)))) if not t.is_null(rc, r) else "null") + ',"score":' +
                jfloat(rounded(Float64(hits[j].score), 4)) + ',"row":' + String(i) + (',"t":' + jfloat(t.get_float(tcol, r)) if unit == "moment" else "") + "}")
    out += "]"
    notes.append("the recorded embedder (Parquet key omxcore.embedder) is not read natively yet")
    print('{"hits":' + out + ',"index":{"path":' + json_string(index_path) + ',"moments":' + String(n) + ',"episodes":' + String(n_eps) + ',"dim":' + String(dim) +
          ',"embedder":null},"unit":"' + unit + '","k":' + String(k) + ',"device":"' + ("gpu" if use_gpu else "cpu") + '","ms":' +
          String(Float64(perf_counter_ns() - t0) / 1e6) + ',"notes":' + notes_json(notes) + "}")


# ---- export -------------------------------------------------------------------------------------------------------

def episodes_from_search(path: String, repo: String) raises -> List[Int]:
    """The episodes of dataset `repo` in a search answer (`{"hits": [...]}` or the bare list `python -m omxcore.robot search --json`
    printed before D-W13), in order, each once."""
    if not isfile(path):
        raise fail(OMX_E_IO, "--from-search: `" + path + "` is not a file this process can read")
    var text = String()
    try:
        with open(path, "r") as fh:
            text = fh.read()
    except:
        raise fail(OMX_E_IO, "--from-search: couldn't read `" + path + "`")
    var doc = parse_json(text)
    var list = doc.root()
    if doc.kind(list) == J_OBJ:
        list = doc.get(list, "hits")
    if list < 0 or doc.kind(list) != J_ARR:
        raise fail(OMX_E_FORMAT, "--from-search: `" + path + "` holds no search answer (an object with \"hits\", or a list of hits)")
    var out = List[Int]()
    var seen = Dict[Int, Int]()
    for i in range(doc.size(list)):
        var h = doc.child(list, i)
        var dn = doc.get(h, "dataset") if doc.kind(h) == J_OBJ else -1
        var en = doc.get(h, "episode") if doc.kind(h) == J_OBJ else -1
        if dn < 0 or en < 0 or doc.kind(dn) != J_STR or doc.kind(en) != J_NUM:
            raise fail(OMX_E_FORMAT, "--from-search: hit " + String(i) + " of `" + path + "` has no \"dataset\" text and \"episode\" number")
        if doc.string(dn) != repo:
            continue
        var e = Int(doc.number(en))
        if e not in seen:
            seen[e] = 1
            out.append(e)
    if len(out) == 0:
        raise fail(OMX_E_ARG, "--from-search: `" + path + "` holds no hits of dataset `" + repo + "`",
                   "the hits name their dataset as the index does (e.g. lerobot/svla_so100_pickplace): open the dataset by that repo id")
    return out^


def cmd_robot_export() raises:
    var t0 = perf_counter_ns()
    var a = parse_robot("export", "--json --episodes --from-search --ranges --out --repo-id --reader", robot_wants_json())
    var name = one_dataset(a, "export")
    var out = a.get("--out")
    if out.byte_length() == 0:
        robot_usage("mx robot export needs --out DIR (a new or empty folder)", a.json)
    var kinds = (1 if a.has("--episodes") else 0) + (1 if a.has("--from-search") else 0) + (1 if a.has("--ranges") else 0)
    if kinds != 1:
        robot_usage("mx robot export needs exactly one of --episodes 1,2,3, --from-search hits.json and --ranges ep:t0:t1,...", a.json)
    var eps = List[Int]()
    var t0s = List[Float64]()
    var t1s = List[Float64]()
    if a.has("--episodes"):
        for spec in a.all("--episodes"):
            for e in robot_ints("--episodes", spec, a.json):
                eps.append(e)
    elif a.has("--ranges"):
        for spec in a.all("--ranges"):
            for part in spec.split(","):
                var p = String(String(part).strip())
                if p.byte_length() == 0:
                    continue
                var bits = List[String]()
                for x in p.split(":"):
                    bits.append(String(x))
                if len(bits) != 3:
                    robot_usage("--ranges needs episode:t0:t1 (seconds from the episode's start), found `" + p + "`", a.json)
                eps.append(robot_int("--ranges", bits[0], a.json))
                t0s.append(robot_float("--ranges", bits[1], a.json))
                t1s.append(robot_float("--ranges", bits[2], a.json))
        if len(eps) == 0:
            robot_usage("--ranges needs at least one episode:t0:t1", a.json)
    var ds = open_dataset(name, a.json, a.get("--reader"))
    try:
        if a.has("--from-search"):
            eps = episodes_from_search(a.get("--from-search"), ds.repo)
        var r = export_moments(ds, eps, t0s, t1s, out, a.get("--repo-id")) if a.has("--ranges") else export(ds, eps, out, a.get("--repo-id"))
        print('{"out":' + json_string(r.out) + ',"episodes":' + String(r.episodes) + ',"frames":' + String(r.frames) + ',"videos_linked":' + String(r.videos_linked) +
              ',"videos_copied":' + String(r.videos_copied) + ',"ms":' + String(Float64(perf_counter_ns() - t0) / 1e6) + "}")
    except e:
        robot_raise(e, OMX_E_FAILED, a.json)


# ---- embed, plugins -----------------------------------------------------------------------------------------------

def cmd_robot_embed() raises:
    """F-239: the engine's embed pipeline (omxcore.robot.embed) through a native embedder plugin, into one index over the datasets."""
    var a = parse_robot("embed", "--json --out --fps --per-task --embedder --camera --episodes --device --batch --gpu-budget", robot_wants_json())
    if len(a.positional) < 1:
        robot_usage("mx robot embed takes one or more datasets (folders or cached Hugging Face repo ids)", a.json)
    if not a.has("--embedder"):
        robot_usage("mx robot embed needs --embedder NAME (a native embedder plugin, e.g. meancolor: `mx robot plugins`)", a.json)
    if not a.has("--out"):
        robot_usage("mx robot embed needs --out idx.parquet", a.json)
    var opts = EmbedOptions()
    if a.has("--fps"):
        opts.fps = robot_float("--fps", a.get("--fps"), a.json)
    if a.has("--per-task"):
        opts.per_task = robot_int("--per-task", a.get("--per-task"), a.json)
    if a.has("--batch"):
        opts.batch = robot_int("--batch", a.get("--batch"), a.json)
    if a.has("--camera"):
        opts.camera = a.get("--camera")
    if a.has("--episodes"):
        opts.episodes = robot_ints("--episodes", a.get("--episodes"), a.json)
        opts.has_episodes = True
    if a.has("--gpu-budget"):
        opts.budget = robot_bytes("--gpu-budget", a.get("--gpu-budget"), a.json)
    if a.has("--device"):
        var d = a.get("--device")
        if d == "auto":
            opts.device = DEVICE_AUTO
        elif d == "cpu":
            opts.device = DEVICE_CPU
        elif d == "gpu" or d == "cuda":
            opts.device = DEVICE_GPU
        else:
            robot_usage("--device is auto, cpu (host frames for the plugin) or gpu (device frames), not `" + d + "`", a.json)
    var name = a.get("--embedder")
    var plugin = 0
    try:
        plugin = plugin_find(KIND_EMBEDDER, name)
    except e:
        var f = failure(e, OMX_E_PLUGIN)
        robot_exit(OMX_E_PLUGIN, f.message + "; mx runs native embedder plugins only (it links no Python)",
                   f.hint + ", or embed with a Python plugin through the Python CLI: `python -m omxcore.robot embed <dataset> --out idx.parquet " +
                   "--embedder " + name + "` (then search the index here: `mx robot search idx.parquet --like ds:ep`)", a.json, 1)
    var t0 = perf_counter_ns()                              # no NVDEC check: the decode's own decoder choice (NVDEC, or plugins/dav1d) reports
    try:
        var entry = plugin_entry(plugin, KIND_EMBEDDER)
        var idx = MomentIndex(embedder_info(entry))
        var ctx = engine_context()                          # the GPU, or MAX's CPU context when this process has none (F-240)
        var per = String("{")
        var seen = List[String]()
        for i in range(len(a.positional)):
            var ds = open_dataset(a.positional[i], a.json)
            for r in seen:
                if r == ds.repo:
                    robot_usage("mx robot embed: dataset `" + ds.repo + "` is named twice (its moments would be added twice)", a.json)
            seen.append(ds.repo)
            var st = embed_into(ds, plugin, opts, ctx, idx)
            per += ("," if i > 0 else "") + json_string(ds.repo) + ':{"frames":' + String(st.frames) + ',"decode_s":' + jfloat(rounded(st.decode_s, 3)) +
                   ',"embed_s":' + jfloat(rounded(st.embed_s, 3)) + ',"wall_s":' + jfloat(rounded(st.wall_s, 3)) + "}"
        per += "}"
        var out = a.get("--out")
        idx.save(out)
        print('{"index":' + json_string(out) + ',"moments":' + String(idx.rows()) + ',"per_dataset":' + per + ',"embedder":{"plugin":' +
              json_string(entry.name) + ',"model_id":' + json_string(entry.model_id) + ',"dim":' + String(entry.dim) + ',"normalized":' +
              ("true" if entry.normalized == 1 else "false") + '},"ms":' + String(Float64(perf_counter_ns() - t0) / 1e6) + "}")
    except e:
        robot_raise(e, OMX_E_FAILED, a.json)


def cmd_robot_plugins() raises:
    var a = parse_robot("plugins", "--json --kind", robot_wants_json())
    _ = a.json
    print('{"plugins":[],"notes":["mx sees native plugins only (it links no Python); the native plugin registry comes with F-238, so none is listed yet"]}')


def cmd_robot() raises:
    var all = argv()
    var as_json = robot_wants_json()
    if len(all) < 3 or String(all[2]).startswith("-") and String(all[2]) != "--help" and String(all[2]) != "-h":
        robot_usage("mx robot needs a verb: describe, sql, decode, search, export, embed or plugins", as_json)
    var verb = String(all[2])
    if verb == "help" or verb == "--help" or verb == "-h":
        print(ROBOT_USAGE)
        return
    if verb == "describe":
        cmd_robot_describe()
    elif verb == "sql":
        cmd_robot_sql()
    elif verb == "decode":
        cmd_robot_decode()
    elif verb == "search":
        cmd_robot_search()
    elif verb == "export":
        cmd_robot_export()
    elif verb == "embed":
        cmd_robot_embed()
    elif verb == "plugins":
        cmd_robot_plugins()
    else:
        robot_usage("unknown verb `" + verb + "`: describe, sql, decode, search, export, embed or plugins", as_json)


def main() raises:
    var all = argv()
    if len(all) < 2:
        _ = usage_error("a command is needed: sql, explain, schema or robot")
    var cmd = String(all[1])
    if cmd == "help" or cmd == "--help" or cmd == "-h":
        print(USAGE)
        return
    if cmd == "robot":                         # F-231: its own arguments (parse_robot)
        cmd_robot()
        return
    var args = parse_args(2)
    if cmd == "sql":
        cmd_sql(args)
    elif cmd == "explain":
        cmd_explain(args)
    elif cmd == "schema":
        cmd_schema(args)
    else:
        _ = usage_error("unknown command `" + cmd + "`: sql, explain, schema or robot")
