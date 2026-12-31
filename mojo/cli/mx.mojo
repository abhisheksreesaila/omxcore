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
from omxcore.addr import ptr_at
from std.sys import argv, exit, stderr, CompilationTarget
from std.os import getenv, listdir, stat, lstat
from std.time import perf_counter_ns
from std.os.path import dirname, isdir, isfile, exists, islink, realpath
from std.ffi import external_call
from std.memory import Pointer
from omxcore import (Catalog, PlannerOptions, CPU, GPU, GROUP_AUTO, GROUP_DENSE, GROUP_HASHED, GROUP_RUNS, BUILD_LEFT, BUILD_RIGHT, sql, SqlResult, Table, SharedTable, read_csv, CsvOptions,
                     read_parquet, read_parquet_named, names_in, scan_parquet, ParquetScan, write_parquet, sql_to_parquet, ZSTD, parse_query, query_files, TEXT, INT, DECIMAL, DATE, BOOL, FLOAT)
from omxcore.sql import lex_sql, Token, T_STR, T_IDENT, T_SYM
from omxcore.output import (json_string, columns_json, rows_json, rows_json_one, row_jsonl, csv_header, csv_row, cell_json, kind_text)
from omxcore.parquet import physical_memory, DEFAULT_ROW_GROUP
from omxcore.fdio import write_all, write_error, sync_fd, last_errno
from omxcore.gpu_age import old_gpu_note
from omxcore import VectorIndex, Hit, VEC_ROWS, VEC_GROUP_MAX, VEC_GROUP_MEAN, VEC_MAX_K, gpu_available, float_text, VECTOR
from omxcore.robot import Dataset, frames_at, export, export_moments, nvdec_available, parse_json, JsonDoc
from omxcore.robot.readers import register_readers, open_dataset as read_dataset      # F-241: --reader auto | lerobot | a native reader plugin
from omxcore.json import J_ARR, J_OBJ, J_STR, J_NUM
from omxcore.robot.embed import embed_into, EmbedOptions, embedder_info
from omxcore.plugins import (plugin_find, plugin_entry, plugin_registry_json, plugin_call_begin, plugin_call_end, plugin_check, PluginEntry,
                                   KIND_EMBEDDER, CAP_TEXT, PATH_VAR, _OFF_SELF, _OFF_EMBED_TEXT)
from omxcore.robot.index import MomentIndex, EmbedderInfo, parse_embedder, EMBEDDER_KEY, NORM_TOLERANCE, DEVICE_AUTO, DEVICE_CPU, DEVICE_GPU
from omxcore.video.nvdec import NO_NVDEC_MESSAGE
from omxcore.video.decoder import cpu_context, engine_context, on_gpu, decoder_possible
from omxcore.errors import (fail, failure, sql_failure, code_name, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_STATE, OMX_E_NO_GPU,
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
        var c_at = text.find(", column ").or_else(-1)
        var colon = text.find(": ", c_at if c_at >= 0 else 0).or_else(-1)
        if c_at >= 0 and colon > c_at:
            line = Int(String(text[byte=18:c_at]))
            col = Int(String(text[byte=c_at + 9:colon]))
            message = String(text[byte=colon + 2:])
    var dym = message.find(" (did you mean ").or_else(-1)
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
    var force: Bool                  # F-231b (mx robot sql): --out may replace an existing file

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
        self.force = False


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
                if v.find("=").or_else(-1) <= 0:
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
    var dot = path.rfind(".").or_else(-1)
    if dot < 0:
        return String()
    var e = String()
    for b in String(path[byte=dot + 1:]).as_bytes():
        e += chr(Int(b + 32)) if UInt8(65) <= b <= UInt8(90) else chr(Int(b))
    return e^


def columns_note(t: SharedTable) -> String:
    """F-293: ", 2 of 19 columns" when the statement needs only some of the file's."""
    var n = 0
    for c in range(t.columns()):
        n += 1 if t.is_decoded(c) else 0
    return ", " + String(n) + " of " + String(t.columns()) + " columns" if n < t.columns() else String()


def load_file(mut cat: Catalog, name: String, path: String, stream: String, memory_bytes: Int, names: Optional[List[String]], mut notes: List[String]) raises -> Bool:
    """Registers the file `path` as table `name`, a Parquet file with only the columns in `names` decoded (F-293; None: all); True when it was
    read into memory for its VECTOR column (an index)."""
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
            var rv = read_parquet_named(path, names)
            var vt = rv.take_table().share()
            notes.append("file " + path + ": read into memory (" + String(vt.rows()) + " rows" + columns_note(vt) + ", " + String(Int(Float64(perf_counter_ns() - t0) / 1e6)) + " ms; it holds a VECTOR column)")
            cat.add_table(name, vt)
            return True
        var scan = scan_or.take()
        var memory = memory_bytes if memory_bytes > 0 else physical_memory()
        var ncols = max(scan.columns(), 1)
        var streamed = stream == "always" or (stream == "auto" and memory > 0 and (scan.file_bytes() * 4 > memory or (memory >= (128 << 20) and scan.rows() > memory // (16 * ncols))))
        if streamed:
            cat.add_scan(name, scan)
            notes.append("file " + path + ": streamed a row group at a time (" + String(scan.row_groups()) + " row groups, " + String(scan.rows()) + " rows)")
        else:
            var rp = read_parquet_named(path, names)
            var table = rp.take_table().share()
            notes.append("file " + path + ": read into memory (" + String(table.rows()) + " rows" + columns_note(table) + ", " + String(Int(Float64(perf_counter_ns() - t0) / 1e6)) + " ms)")
            cat.add_table(name, table)
    elif ext == "csv" or ext == "tsv" or ext == "tab" or ext == "txt":
        var r = read_csv(path, CsvOptions())
        var table = r.take_table().share()
        notes.append("file " + path + ": read into memory (" + String(table.rows()) + " rows, " + String(Int(Float64(perf_counter_ns() - t0) / 1e6)) + " ms)")
        cat.add_table(name, table)
    else:
        raise Error("cannot tell the format of `" + path + "`: use a .parquet, .csv or .tsv file")
    return False


def file_as_name(text: String, path: String) -> String:
    """F-231b: `text` with the file literal 'path' as a FROM / JOIN item (after FROM, JOIN, or a comma of a FROM list) written as the
    name "path" (the same length, so error positions hold), for a file mx read whole and registered under its path: nearest-k
    (`dot(vector, ?)`) reads a registered table, not a file named in FROM. F-231c: read from the SQL lexer's tokens, so the same
    string elsewhere (an IN list, a comparison, a comment) is left alone. Unchanged when the path holds a quote."""
    if "'" in path or '"' in path:
        return text
    var toks: List[Token]
    try:
        toks = lex_sql(text)
    except:
        return text                                  # (the parser reports what is wrong with it)
    var b = text.as_bytes()
    var line_at = List[Int]()                        # the byte each line starts at
    line_at.append(0)
    for i in range(len(b)):
        if b[i] == UInt8(10):
            line_at.append(i + 1)
    var lit = "'" + path + "'"
    var out = String()
    var rest = 0
    var in_from = List[Bool]()                       # per level of parentheses: inside a FROM list now
    in_from.append(False)
    var in_on = List[Bool]()                         # per level: in a join's ON / USING, where a comma starts the next FROM item (F-231d)
    in_on.append(False)
    var ends: List[String] = ["WHERE", "GROUP", "HAVING", "ORDER", "LIMIT", "OFFSET", "ON", "USING", "UNION", "EXCEPT", "INTERSECT",
                              "SELECT", "QUALIFY", "WINDOW"]
    for k in range(len(toks)):
        ref t = toks[k]
        var top = len(in_from) - 1
        if t.kind == T_SYM and t.text == "(":
            in_from.append(False)
            in_on.append(False)
        elif t.kind == T_SYM and t.text == ")":
            if len(in_from) > 1:
                _ = in_from.pop()
                _ = in_on.pop()
        elif t.kind == T_SYM and t.text == "," and in_on[top]:
            in_from[top] = True                      # (`JOIN b ON a.x = b.x, 'f.parquet' c`: the comma ends the ON condition)
            in_on[top] = False
        elif t.kind == T_IDENT:
            if t.up == "FROM" or t.up == "JOIN":
                in_from[top] = True
                in_on[top] = False
            else:
                for w in ends:
                    if t.up == w:
                        var joined = in_from[top] or in_on[top]
                        in_from[top] = False
                        in_on[top] = joined and (w == "ON" or w == "USING")
        elif t.kind == T_STR and t.text == path and k > 0:
            ref p = toks[k - 1]
            var item = (p.kind == T_IDENT and (p.up == "FROM" or p.up == "JOIN")) or (p.kind == T_SYM and p.text == "," and in_from[len(in_from) - 1])
            if item and t.line - 1 < len(line_at):
                var at = line_at[t.line - 1]
                var col = 1
                while at < len(b) and col < t.col:           # (a column counts characters: skip UTF-8 continuation bytes)
                    at += 1
                    while at < len(b) and (b[at] & UInt8(0xC0)) == UInt8(0x80):
                        at += 1
                    col += 1
                if at >= rest and at + lit.byte_length() <= len(b) and String(text[byte=at:at + lit.byte_length()]) == lit:
                    out += String(text[byte=rest:at]) + '"' + path + '"'
                    rest = at + lit.byte_length()
    if rest == 0:
        return text
    return out + String(text[byte=rest:])


def open_tables(mut cat: Catalog, args: Args, text: String, mut notes: List[String]) raises -> String:
    """Registers the -t tables and the files the query names; the query to run (files with a VECTOR column as names: file_as_name)."""
    var names = names_in(text)
    for spec in args.tables:
        var eq = spec.find("=").or_else(-1)
        _ = load_file(cat, String(spec[byte=:eq]), String(spec[byte=eq + 1:]), args.stream, args.memory, names, notes)
    var run = text
    try:
        for f in query_files(parse_query(text)):
            if cat.find(f) < 0:
                if load_file(cat, f, f, args.stream, args.memory, names, notes):
                    run = file_as_name(run, f)
    except e:
        _ = query_error(String(e))
    return run^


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
                if t.byte_length() == 0:          # (F-231b: `1,,2` and `1,2,` were read as two values)
                    raise fail(OMX_E_ARG, "--param needs numbers separated by commas, found an empty value in `" + String(s[byte=5:]) + "`")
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


def count_params(text: String) -> Int:
    """The `?` placeholders of a SQL text: those outside '...' strings, "..." names and -- / /* */ comments."""
    var b = text.as_bytes()
    var n = len(b)
    var i = 0
    var count = 0
    while i < n:
        var c = b[i]
        if c == UInt8(39) or c == UInt8(34):                       # ' or ": to the closing one (a doubled one is an escape)
            i += 1
            while i < n:
                if b[i] == c:
                    if i + 1 < n and b[i + 1] == c:
                        i += 2
                        continue
                    break
                i += 1
        elif c == UInt8(45) and i + 1 < n and b[i + 1] == UInt8(45):     # -- comment
            while i < n and b[i] != UInt8(10):
                i += 1
        elif c == UInt8(47) and i + 1 < n and b[i + 1] == UInt8(42):     # /* comment */
            i += 2
            while i + 1 < n and not (b[i] == UInt8(42) and b[i + 1] == UInt8(47)):
                i += 1
            i += 1
        elif c == UInt8(63):
            count += 1
        i += 1
    return count


def extra_params(text: String, given: Int) -> String:
    """F-231b: the refusal of more query vectors than the query has `?`s ("" when they match or fall short: the engine names a missing one)."""
    var want = count_params(text)
    if given <= want:
        return String()
    return (String(given) + " query vector" + ("s" if given != 1 else "") + " given (--vector / --param) but the query has " + String(want) +
            " `?`" + ("s" if want != 1 else "") + ": each binds one `?`, in the order written")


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
        var sh = header.find("'shape': (").or_else(-1)
        var close = header.find(")", sh).or_else(-1) if sh >= 0 else -1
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
    var p = (b.unsafe_ptr() + start).unsafe_bitcast[Float32]()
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


def _refuse_slashed_fd(path: String) raises:
    """F-231h: `/dev/fd/3/` is a descriptor's name with a slash after it (was refused as "a folder")."""
    if not path.endswith("/"):
        return
    var cut = path.byte_length()
    while cut > 1 and path.as_bytes()[cut - 1] == UInt8(47):
        cut -= 1
    var p = String(path[byte=:cut])
    var n = fd_target(p)
    if n != -1:
        raise fail(OMX_E_ARG, "--out `" + path + "` names an open descriptor (" + _fd_label(n) + ") with a `/` after it: a descriptor is not a folder",
                   "name the descriptor without the slash (--out " + p + "), or a file")


def check_out_directory(path: String) raises:
    """`path`'s directory must exist: mx never creates directories (Mojo's open would). F-231f: a folder at `path` (a link to one too)
    is refused here, before the query runs (it was replaced by a file, or failed late as "rename failed")."""
    _refuse_slashed_fd(path)
    if path.endswith("/") or isdir(path):
        raise Error("couldn't write `" + path + "`: it is a folder (or a link to one): name a file")
    var dir = dirname(path)
    if dir.byte_length() > 0 and not isdir(dir):
        raise Error("couldn't write `" + path + "`: the directory `" + dir + "` does not exist")


def put_fd_bytes(fd: Int, data: List[UInt8], name: String) raises:
    var err = write_all(fd, Int(data.unsafe_ptr()), len(data))
    if err != 0:
        raise fail(OMX_E_IO, write_error(name, err))


def put_fd_text(fd: Int, text: String, name: String) raises:
    var err = write_all(fd, Int(text.unsafe_ptr()), text.byte_length())
    if err != 0:
        raise fail(OMX_E_IO, write_error(name, err))


def put(fd: Int, mut buf: String, piece: String, name: String) raises:
    """Adds to the buffer and writes it out in chunks of about a megabyte, so a big result never sits in one String."""
    buf += piece
    if buf.byte_length() >= FLUSH_AT:
        put_fd_text(fd, buf, name)
        buf = String()


def rows_to_fd(fd: Int, name: String, t: Table, fmt: String) raises:
    """All rows of `t` to descriptor `fd` (`name`, the --out, is what an error names) as json, jsonl or csv."""
    var buf = String()
    var n = t.rows()
    if fmt == "csv":
        put(fd, buf, csv_header(t) + "\n", name)
        for i in range(n):
            put(fd, buf, csv_row(t, i) + "\n", name)
    elif fmt == "jsonl":
        for i in range(n):
            put(fd, buf, row_jsonl(t, i) + "\n", name)
    else:
        put(fd, buf, '{"columns":' + columns_json(t) + ',"rows":[', name)
        for i in range(n):
            put(fd, buf, ("," if i > 0 else "") + rows_json_one(t, i), name)
        put(fd, buf, "]}\n", name)
    put_fd_text(fd, buf, name)


# ── commands ─────────────────────────────────────────────────────────────────────────────────────────

def cmd_sql(args: Args) raises:
    check_device(args)
    _ = sql_format(args)
    var text = query_text(args, "mx sql")
    try:
        _ = load_params(args.params)                # each vector read and checked first (its own error), then counted
    except e:
        _ = query_error(String(e))
    var extra = extra_params(text, len(args.params))
    if extra.byte_length() > 0:
        print(error_json(extra, 0, 0, "drop the extra --vector / --param, or add a `?` for it"))
        exit(1)
    var cat = Catalog()
    var notes = List[String]()
    var run = text
    try:
        run = open_tables(cat, args, text, notes)
    except e:
        _ = query_error(String(e))
    run_and_print(args, cat, run, notes, False, False)


def sql_format(args: Args) -> String:
    var fmt = args.format if args.format.byte_length() > 0 else "json"
    if fmt != "json" and fmt != "jsonl" and fmt != "csv" and fmt != "parquet":
        _ = usage_error("--format is json, jsonl, csv or parquet, found `" + fmt + "`")
    if fmt == "parquet" and args.out.byte_length() == 0:
        _ = usage_error("--format parquet needs --out file.parquet")
    return fmt


def sql_fails(e: Error, robot: Bool, as_json: Bool, tables: String = "") raises:
    """A failed query: `mx sql`'s error object (line, column, hint), or for `mx robot sql` the robot error (code, message, hint); a name
    the query does not find gets the tables and columns it can name as the hint (F-231b)."""
    if robot:
        var f = failure(sql_failure(e), OMX_E_FAILED)
        if tables.byte_length() > 0 and " not found" in f.message and f.hint.byte_length() == 0:
            robot_exit(f.code, f.message, "the tables and columns sql sees: " + tables + " (`mx robot describe` lists them)", as_json, 1)
        robot_raise(sql_failure(e), OMX_E_FAILED, as_json)
    _ = query_error(String(e))


def out_fails(e: Error, robot: Bool, as_json: Bool) raises:
    """--out could not be written (exit 1): OMX_E_IO naming it, or a code the error carries (OMX_E_ARG: it appeared meanwhile)."""
    var f = failure(e, OMX_E_IO)
    var msg = f.message if f.message.find("`").or_else(-1) >= 0 else "couldn't write --out: " + f.message
    if robot:
        robot_exit(f.code, msg, f.hint, as_json, 1)
    _ = query_error(String(fail(f.code, msg, f.hint)))     # (mx sql's error object: the message and hint, no code field)


def run_and_print(args: Args, mut cat: Catalog, text: String, mut notes: List[String], robot: Bool, as_json: Bool, tables: String = "") raises:
    """Runs `text` over `cat` (the `?`s bound from --vector / --param) and prints the answer as `mx sql` does (json, jsonl, csv, or a file)."""
    check_device(args)
    var fmt = sql_format(args)
    var r = SqlResult()
    var to_file = args.out.byte_length() > 0
    # mx robot (F-231c) and, since F-231d, mx sql: a nameless file in --out's folder (or a hidden temp name), put at --out once it is
    # all written and synced; a failure on the way (a full disk, an I/O error) leaves nothing. `mx sql` replaces an existing regular
    # --out (it always did; now by rename, as its Parquet writer did, keeping the old file's mode: F-231e) and makes no folders; an
    # --out that is a pipe, a device or a socket (through a link too: /dev/stdout) is written in place (F-231e).
    var dest = args.out
    var fo = FreshOut(args.out, True, 0)
    if to_file:
        try:
            if robot:
                fo = fresh_out(args.out, args.force)
            else:
                check_out_directory(args.out)           # (F-231f: a folder, a link to one too, refused here)
                var kind = out_kind(args.out)
                if kind == OUT_SPECIAL or kind == OUT_FD:   # F-231e: a pipe, a device, a socket; F-231f: a descriptor's name (/dev/stdout,
                    fo = in_place_out(args.out, fmt == "parquet")   # /proc/self/fd/N) even when it is a regular file: written in place
                else:
                    if kind == OUT_FILE:
                        check_writable(args.out)        # F-231f: a file mx could not write is not replaced
                    fo = fresh_file(args.out, True, 0)
            dest = fo.write_path
        except e:
            if robot:
                robot_raise(e, OMX_E_IO, as_json)
            _ = query_error(String(e))
    try:
        if fmt == "parquet":                    # F-167: an ORDER BY bigger than the sort budget is merged straight into the file
            r = sql_to_parquet(cat, text, dest, options_of(args), "", ZSTD, args.row_group_rows if args.row_group_rows > 0 else DEFAULT_ROW_GROUP)
        else:
            r = sql(cat, text, options_of(args))
    except e:
        if to_file:
            discard(fo)
            var m = String(e)
            if fmt == "parquet" and dest in m:  # F-231d: the Parquet writer's own failure (its file): OMX_E_IO naming --out, not a query error
                out_fails(Error(m.replace(dest, args.out)), robot, as_json)
        sql_fails(e, robot, as_json, tables)
    for n in r.notes:
        notes.append(n.replace(dest, args.out) if to_file and dest != args.out else n)
    var total = r.rows_written if r.rows_written >= 0 else r.table.rows()
    var shown = total if (to_file or args.max_rows == 0) else min(total, args.max_rows)
    if to_file:
        try:
            if fmt != "parquet":                    # (a Parquet file was written by sql_to_parquet above)
                rows_to_fd(Int(fo.fd), args.out, r.table, fmt)     # (F-231g: always through the descriptor, never by name)
            commit(fo)
        except e:
            discard(fo)
            out_fails(Error(String(e).replace(dest, args.out)), robot, as_json)
        notes.append("wrote " + plural(total, "row") + " to " + args.out + " as " + fmt)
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
        var run = open_tables(cat, args, body, notes)
        r = sql(cat, ("EXPLAIN ANALYZE " if args.analyze else "EXPLAIN ") + run, options_of(args))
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


# ── mx robot (F-231, F-231b): robot datasets on the command line (docs/design/robot-api.md 2.2) ───────────────────────────
#
# The verbs of `python -m omxcore.robot` with the same JSON, natively (no Python linked). `<dataset>` is a folder or a Hugging Face repo id
# already in the HF cache (HF_HUB_CACHE, HF_HOME/hub or ~/.cache/huggingface/hub): mx never downloads (D-W11). Errors: with --json,
# {"error": {"code", "message", "hint"}} on stdout and nothing on stderr; otherwise one line on stderr, `mx robot: error: <message>
# (hint: ...)`. Exit status 0; 1 an error; 2 a usage error (the command line, and a --vector or --embedder of another model or width than
# the index, OMX_E_MISMATCH, as the Python CLI). Answers are JSON on stdout whatever --json says (`sql --csv` / `--format` excepted).
# `mx robot <verb> --help` prints the verb's options and an example (verb_help). The JSON keys of every answer are pinned by
# tests/fixtures/robot_json_keys.json, which the Python CLI's tests read too.

comptime ROBOT_USAGE = ("usage: mx robot describe <dataset> [--json]\n"
                        "       mx robot sql <dataset> \"<SQL>\" [--vector q.f32 | --param v1,v2,...]... [--index idx.parquet [--repo-id NAME]] [--json | --csv | --format json|jsonl|csv|parquet] [--out f [--force]] [--max-rows N] [--device cpu|gpu|auto]\n"
                        "       mx robot decode <dataset> (--episode E --times t1,t2,... | --rows e:t,e:t,...) [--camera C] --out frames.npy|frames.raw [--force] [--decoder auto|nvdec|dav1d] [--device auto|gpu|cpu] [--gpu-budget 4G] [--json]\n"
                        "       mx robot search <index.parquet | dataset --index index.parquet> (--like ds:ep[,ds:ep...] | --vector q.f32 | --param v1,v2,... | --phrase \"...\") [--embedder NAME] [--where SQL] [-k 10] [--unit episode|moment] [--device cpu|gpu|auto] [--json]\n"
                        "       mx robot export <dataset> (--episodes 1,2,3 | --from-search hits.json | --ranges ep:t0:t1,...) --out DIR [--repo-id ID] [--json]\n"
                        "       mx robot embed <dataset>... --embedder NAME --out idx.parquet [--force] [--fps 1] [--camera C] [--episodes 1,2 | --per-task N] [--batch 256] [--device auto|cpu|gpu] [--gpu-budget 4G] [--json]   (native embedder plugins: meancolor)\n"
                        "       mx robot plugins [--kind embedder|reader|decoder] [--json]\n"
                        "       mx robot <verb> --help   (the verb's options and an example)\n"
                        "<dataset>: a LeRobot v3 folder, an .mcap bag / folder of .mcap bags, or a Hugging Face repo id already in the HF cache (mx never downloads).\n"
                        "--reader NAME (describe, sql, decode, export): auto (default: the reader that claims the folder/file), lerobot, mcap, or a native reader plugin.\n"
                        "--reader-options JSON (describe, sql, decode, export): reader-specific JSON options object (e.g. '{\"fps\":50,\"drop_incomplete\":true}' for mcap).\n"
                        "--plugin-path DIR (every verb, repeatable): an absolute folder of native plugin libraries, searched before OMXCORE_PLUGIN_PATH.\n"
                        "Errors: {\"error\": {\"code\", \"message\", \"hint\"}} on stdout with --json, one line on stderr otherwise; exit 0 ok, 1 error, 2 usage.")

comptime ROBOT_HELP_HINT = "`mx robot help`"
comptime ROBOT_SEARCH_GPU_ROWS = 1000000    # `--device auto` searches on the GPU from this many moments (below, one CLI call is faster on the CPU)
comptime DECODE_CHUNK_BYTES = 256 << 20     # F-231b: the host bytes of frames one decode step holds (the file is written a step at a time)
comptime EPISODE_LIMIT = 1 << 40            # an episode number is 0 .. 2^40 - 1 (the moments index's rule)
comptime _TextFn = def(Int, Pointer[Int, MutAnyOrigin], Int64, Pointer[Float32, MutAnyOrigin]) thin abi("C") -> Int32


def verb_help(verb: String) -> String:
    """`mx robot <verb> --help`: the verb's line, its options and one example."""
    var common = ("\n  --json             an error as {\"error\": {...}} on stdout (answers are JSON either way)"
                  "\n  --plugin-path DIR  an absolute folder of native plugin libraries (repeatable; before OMXCORE_PLUGIN_PATH)")
    if verb == "describe":
        return ("usage: mx robot describe <dataset> [--reader NAME] [--reader-options JSON] [--json]\n"
                "What a dataset holds: robot, fps, episodes, frames, hours, cameras, tasks, license, and the tables and columns `mx robot sql` sees.\n"
                "  <dataset>          a LeRobot v3 folder, an .mcap file/folder, or a Hugging Face repo id already in the HF cache\n"
                "  --reader NAME      auto (default), lerobot, mcap, or a native reader plugin\n"
                "  --reader-options JSON  reader options object (e.g. '{\"fps\":50,\"drop_incomplete\":true}')" + common +
                "\nexample: mx robot describe lerobot/svla_so100_pickplace")
    if verb == "sql":
        return ("usage: mx robot sql <dataset> \"<SQL>\" [options]\n"
                "SQL over the dataset's tables episodes, frames and tasks (`mx robot describe` lists their columns); `?` binds a query vector.\n"
                "  --vector q.f32     a query vector for the next `?` (raw float32 or a 1-d float32 .npy; repeatable, in order)\n"
                "  --param v1,v2,...  the same, written out\n"
                "  --index idx.parquet  adds table `moments` (dataset, robot, episode, t, task, seconds, vector): this dataset's rows of the index\n"
                "  --repo-id NAME     with --index: the name the index holds this dataset under (default: the dataset's repo id)\n"
                "  --format json|jsonl|csv|parquet, --csv   the answer's format (parquet needs --out)\n"
                "  --out FILE [--force]  write the rows to FILE (an existing FILE only with --force; folders are made)\n"
                "  --max-rows N       rows printed (default 1000; 0: all)\n"
                "  --device cpu|gpu|auto\n"
                "  --reader NAME   --reader-options JSON" + common +
                "\nexample: mx robot sql lerobot/svla_so100_pickplace \"SELECT task, count(*) AS n FROM episodes GROUP BY task\"")
    if verb == "decode":
        return ("usage: mx robot decode <dataset> (--episode E --times t1,t2,... | --rows e:t,e:t,...) --out FILE [options]\n"
                "Frames as uint8 (n, 3, h, w): FILE.npy for NumPy, any other name the raw bytes with FILE.json beside it.\n"
                "  --episode E --times t1,t2,...   seconds from the episode's start\n"
                "  --rows e:t,e:t,...  (episode, seconds) pairs, any episodes\n"
                "  --camera C         the camera (default: the dataset's first)\n"
                "  --out FILE [--force]  an existing FILE only with --force (written to a new name, then renamed); folders are made\n"
                "  --decoder auto|nvdec|dav1d|NAME   --device auto|gpu|cpu   --gpu-budget 4G   --reader NAME   --reader-options JSON" + common +
                "\nexample: mx robot decode lerobot/svla_so100_pickplace --episode 3 --times 0,0.5,1 --out frames.npy")
    if verb == "search":
        return ("usage: mx robot search <index.parquet | dataset --index index.parquet> (--like ds:ep | --vector q.f32 | --param v1,... | --phrase \"...\") [options]\n"
                "Ranks the index's episodes (or moments) by example, by vector, or by a phrase through the native embedder the index records.\n"
                "  --like ds:ep[,ds:ep...]  examples (repeatable); with a dataset argument, a bare episode number\n"
                "  --vector q.f32 | --param v1,v2,...   a query vector as wide as the index's\n"
                "  --phrase \"...\"     embedded by the index's embedder (a native plugin with embed_text), or --embedder NAME\n"
                "  --embedder NAME    a native embedder plugin; refused (OMX_E_MISMATCH) when it is not the model the index records\n"
                "  --where SQL        over dataset, robot, episode, task, seconds (and t with --unit moment)\n"
                "  -k 10   --unit episode|moment   --device cpu|gpu|auto" + common +
                "\nexample: mx robot search build/robotics/index.parquet --like lerobot/svla_so100_pickplace:3 --where \"seconds > 10\" -k 5 > hits.json")
    if verb == "export":
        return ("usage: mx robot export <dataset> (--episodes 1,2,3 | --from-search hits.json | --ranges ep:t0:t1,...) --out DIR [options]\n"
                "Writes the episodes (or ranges of them) as a new LeRobot v3 dataset; videos are hard-linked when they can be.\n"
                "  --episodes 1,2,3   --from-search hits.json (a search answer: its hits of this dataset)   --ranges ep:t0:t1,...\n"
                "  --out DIR          a new or empty folder (its parents are made)\n"
                "  --repo-id ID   --reader NAME   --reader-options JSON" + common +
                "\nexample: mx robot export lerobot/svla_so100_pickplace --from-search hits.json --out out/picked")
    if verb == "embed":
        return ("usage: mx robot embed <dataset>... --embedder NAME --out idx.parquet [options]\n"
                "Embeds the datasets' moments with a native embedder plugin into one index (`mx robot plugins --kind embedder` lists them).\n"
                "  --out idx.parquet [--force]   --fps 1   --camera C   --episodes 1,2 | --per-task N   --batch 256\n"
                "  --device auto|cpu|gpu   --gpu-budget 4G" + common +
                "\nexample: mx robot embed lerobot/svla_so100_pickplace --embedder meancolor --out idx.parquet")
    if verb == "plugins":
        return ("usage: mx robot plugins [--kind embedder|reader|decoder] [--json]\n"
                "The native plugin registry: every plugin, the libraries it refused and why, and the folders searched.\n"
                "  --kind K           only this kind" + common +
                "\nexample: mx robot plugins --kind embedder --plugin-path /opt/omx/plugins")
    return ROBOT_USAGE


def plural(n: Int, word: String) -> String:
    return String(n) + " " + word + ("" if n == 1 else "s")


def looks_like_option(v: String) -> Bool:
    """A value that is an option (`--json`, `-k`), not a negative number (`-0.5,1`): argparse's rule for a missing value."""
    var b = v.as_bytes()
    if len(b) < 2 or b[0] != UInt8(45) or " " in v:     # (argparse: a value with a space is a value, `--phrase "-- a b"`)
        return False
    return b[1] == UInt8(45) or (b[1] >= UInt8(65) and b[1] <= UInt8(90)) or (b[1] >= UInt8(97) and b[1] <= UInt8(122))


def robot_takes(arg: String) -> Bool:
    """The options of `mx robot` that take a value."""
    return (arg == "--vector" or arg == "--param" or arg == "--format" or arg == "--out" or arg == "--max-rows" or arg == "--device" or
            arg == "--episode" or arg == "--times" or arg == "--camera" or arg == "--like" or arg == "--where" or arg == "-k" or arg == "--unit" or
            arg == "--index" or arg == "--episodes" or arg == "--from-search" or arg == "--ranges" or arg == "--gpu-budget" or arg == "--embedder" or
            arg == "--fps" or arg == "--phrase" or arg == "--repo-id" or arg == "--per-task" or arg == "--decoder" or arg == "--reader" or
            arg == "--reader-options" or arg == "--kind" or arg == "--batch" or arg == "--rows" or arg == "--plugin-path")


def robot_wants_json() -> Bool:
    """Whether --json is on the line as the option (before a `--`, not the value of an option that takes one): decided before parsing, so
    a usage error is JSON too (the Python CLI's `_wants_json`). A value that looks like an option is none (`--max-rows --json`)."""
    var all = argv()
    var i = 2
    while i < len(all):
        var arg = String(all[i])
        if arg == "--":
            return False
        if arg == "--json":
            return True
        if robot_takes(arg) and i + 1 < len(all) and not looks_like_option(String(all[i + 1])):
            i += 2
        else:
            i += 1
    return False


def robot_exit(code: Int32, message: String, hint: String, as_json: Bool, status: Int):
    """Prints a robot error the CLI's way and exits with `status`."""
    if as_json:
        print('{"error":{"code":' + json_string(code_name(code)) + ',"message":' + json_string(message) + ',"hint":' + json_string(hint) + "}}")
    else:
        print("mx robot: error: " + message + ((" (hint: " + hint + ")") if hint.byte_length() > 0 else ""), file=stderr)
    for slot in range(2):                       # F-231c: a fallback temp --out still named (an error raised past its discard)
        var p = _slot_text(slot)
        if p.byte_length() > 0:
            drop_temp(p)
            unguard_temp(slot)
    remove_made()                               # F-231d: and the folders out_ready made for it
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
    var force: Bool

    def __init__(out self, verb: String, as_json: Bool):
        self.verb = verb
        self.positional = List[String]()
        self.names = List[String]()
        self.values = List[String]()
        self.json = as_json
        self.csv = False
        self.force = False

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


def set_env(name: String, value: String) -> Bool:
    var a = String(name)
    var b = String(value)
    var rc = external_call["setenv", Int32](a.as_c_string_span().ptr(), b.as_c_string_span().ptr(), Int32(1))
    _ = a^
    _ = b^
    return rc == 0


def parse_robot(verb: String, allowed: String, as_json: Bool) -> RobotArgs:
    """`mx robot <verb> ...`'s arguments; `allowed` lists the verb's options (space-separated; --plugin-path, --help and -h are every
    verb's). --help prints verb_help and exits 0; --plugin-path folders go before OMXCORE_PLUGIN_PATH (before the registry is read)."""
    var a = RobotArgs(verb, as_json)
    var all = argv()
    var ok = " " + allowed + " --plugin-path "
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
        if arg == "--help" or arg == "-h":
            print(verb_help(verb))
            exit(0)
        if arg.startswith("-") and arg.byte_length() > 1:
            if (" " + arg + " ") not in ok:
                robot_usage("mx robot " + verb + ": unknown option `" + arg + "`", as_json)
            if arg == "--json":
                a.json = True
            elif arg == "--csv":
                a.csv = True
            elif arg == "--force":
                a.force = True
            else:
                if i >= len(all) or looks_like_option(String(all[i])):     # (argparse's "expected one argument": `--max-rows --json`)
                    robot_usage("mx robot " + verb + ": " + arg + " needs a value", a.json or (i < len(all) and String(all[i]) == "--json"))
                a.names.append(arg)
                a.values.append(String(all[i]))
                i += 1
            continue
        a.positional.append(arg)
    var dirs = a.all("--plugin-path")
    if len(dirs) > 0:
        var joined = String()
        for d in dirs:
            if not d.startswith("/"):
                robot_usage("--plugin-path needs an absolute folder (the plugin registry refuses relative ones), found `" + d + "`", a.json)
            if ":" in d:                                 # (F-231c: OMXCORE_PLUGIN_PATH is `:`-separated: it would be two folders)
                robot_usage("--plugin-path `" + d + "` holds a `:`, which separates folders in OMXCORE_PLUGIN_PATH: name one folder per --plugin-path " +
                            "(rename or link a folder whose name has one)", a.json)
            if not isdir(d):
                robot_exit(OMX_E_IO, "--plugin-path `" + d + "` is not a folder", "", a.json, 1)
            joined += (":" if joined.byte_length() > 0 else "") + d
        var old = getenv(PATH_VAR)
        _ = set_env(PATH_VAR, joined + ((":" + old) if old.byte_length() > 0 else ""))
    return a^


# ---- output files (F-231b: export's rules for every --out) ---------------------------------------------------------

def lexists(path: String) -> Bool:
    return exists(path) or islink(path)


comptime OUT_NONE = 0           # nothing at --out (or a link to nothing)
comptime OUT_FILE = 1           # a regular file (through a link too)
comptime OUT_DIR = 2            # a folder (through a link too)
comptime OUT_SPECIAL = 3        # a pipe, a device or a socket (through a link too)
comptime OUT_FD = 4             # F-231f: the name of an open descriptor (/dev/stdout, /dev/fd/N, /proc/<pid>/fd/N; through a link too),
                                # whatever it is open on: following it to a regular file and renaming over it replaced /dev/stdout (root)


def _digits(s: String) -> Int:
    """`s` as a non-negative number, -1 when it is not all digits."""
    if s.byte_length() == 0 or s.byte_length() > 9:
        return -1
    var n = 0
    for b in s.as_bytes():
        if b < UInt8(48) or b > UInt8(57):
            return -1
        n = n * 10 + Int(b) - 48
    return n


def _fd_name(p: String) -> Int:
    """Which descriptor the absolute path `p` names: N (this process's fd N), -2 (another process's), -1 (none)."""
    if p == "/dev/stdin":
        return 0
    if p == "/dev/stdout":
        return 1
    if p == "/dev/stderr":
        return 2
    if p.startswith("/dev/fd/"):
        var n = _digits(String(p[byte=8:]))
        return n if n >= 0 else -1
    if not p.startswith("/proc/"):
        return -1
    var parts = p.split("/")                            # "", "proc", <pid>, "fd", <n>  |  "", "proc", <pid>, "task", <tid>, "fd", <n>
    var at = -1
    if len(parts) == 5 and parts[3] == "fd":
        at = 4
    elif len(parts) == 7 and parts[3] == "task" and parts[5] == "fd":
        at = 6
    if at < 0:
        return -1
    var n = _digits(String(parts[at]))
    if n < 0:
        return -1
    var who = String(parts[2])
    if who == "self" or who == "thread-self" or _digits(who) == Int(external_call["getpid", Int32]()):
        return n
    return -2


def _readlink(path: String) -> String:
    var buf = List[UInt8](length=4097, fill=0)
    var c = String(path)
    var n = external_call["readlink", Int](c.as_c_string_span().ptr(), buf.unsafe_ptr(), 4096)
    var out = String(unsafe_from_utf8=Span(buf)[:n]) if n > 0 else String()
    _ = buf^
    _ = c^
    return out^


def fd_target(path: String) -> Int:
    """F-231f: whether `path`, or a link on the way to what it names, is a descriptor's name: N (this process's fd N), -2 (another
    process's), -1 (no). Each step's folder is resolved (realpath) so `/proc/self/fd` and a link to it are seen as /proc/<pid>/fd."""
    var p = path
    for _ in range(40):
        var slash = p.rfind("/").or_else(-1)
        var dir = String(p[byte=:slash]) if slash > 0 else (String("/") if slash == 0 else String("."))
        var base = String(p[byte=slash + 1:]) if slash >= 0 else p
        var full = p
        try:
            var r = realpath(dir)
            full = (r if r != "/" else String()) + "/" + base
        except:
            pass
        var n = _fd_name(full)
        if n != -1:
            return n
        if not islink(p):
            return -1
        var t = _readlink(p)
        if t.byte_length() == 0:
            return -1
        p = t if t.startswith("/") else dir + "/" + t
    return -1


def out_kind(path: String) -> Int:
    """What is at --out, its link followed (F-231e); OUT_FD first (F-231f)."""
    if fd_target(path) != -1:
        return OUT_FD
    if not lexists(path):
        return OUT_NONE
    try:
        var m = Int(stat(path).st_mode) & 0o170000
        if m == 0o100000:
            return OUT_FILE
        if m == 0o040000:
            return OUT_DIR
        return OUT_SPECIAL
    except:
        return OUT_NONE         # (a link to nothing, or one that cannot be followed: replaced as before)


def check_writable(path: String) raises:
    """F-231f: an existing regular file at --out (its link followed) is replaced only when this user could write it: a mode-444 file,
    or another user's file in a folder this user can write, was replaced by rename. OMX_E_IO, nothing written."""
    var c = String(path)
    var rc = external_call["access", Int32](c.as_c_string_span().ptr(), Int32(2))     # W_OK
    _ = c^
    if rc != 0:
        raise fail(OMX_E_IO, "couldn't write `" + path + "`: the file is not writable (its mode, or another user's file): mx leaves it as it is",
                   "make it writable (chmod u+w), remove it, or name another file")


def out_ready(path: String, force: Bool) raises:
    """An --out of mx robot: an existing path (a file, a link, even one to nothing) is refused unless --force, a folder always (a link
    to one too: F-231f); the parent folders are made, as export makes its own (D-W231b-3). The file is then written as a FreshOut and
    put in place by `commit`, so a link at `path` is replaced, never written through. F-231d: the folders it makes are listed in the
    stop block, and robot_exit (every failure's way out) removes each that is still empty; F-231e: a pipe, device or socket at `path`
    is refused even with --force, and a Ctrl-C removes the folders too; F-231f: so is a descriptor's name (/dev/stdout), and with
    --force a regular file this user could not write."""
    _refuse_slashed_fd(path)
    var kind = out_kind(path)
    if path.endswith("/") or kind == OUT_DIR:
        raise fail(OMX_E_ARG, "--out `" + path + "` is a folder (or a link to one): name a file (in it)")
    if kind == OUT_SPECIAL or kind == OUT_FD:          # F-231e: --force would replace a pipe or a device (as root: /dev/null)
        var what = "names an open file descriptor (/dev/stdout, /dev/fd/N, /proc/<pid>/fd/N), " if kind == OUT_FD else String()
        raise fail(OMX_E_ARG, "--out `" + path + "` " + what + "is not a regular file (a pipe, a device or a socket): mx robot writes --out as a new file",
                   "name a file (mx robot never writes into a pipe or a device, even with --force); `mx robot sql` without --out prints the rows on stdout")
    if lexists(path) and not force:
        raise fail(OMX_E_ARG, "--out `" + path + "` already exists",
                   "pass --force to replace it (mx writes a new file and renames it into place: it never writes through a link)")
    if kind == OUT_FILE:
        check_writable(path)
    var parent = dirname(path)
    if parent.byte_length() > 0 and not isdir(parent):
        var missing = List[String]()                   # the folders to make, deepest first
        var d = parent
        while d.byte_length() > 0 and d != "/" and not lexists(d):
            missing.append(d)
            var up = dirname(d)
            if up == d:
                break
            d = up
        var err = 0
        for i in range(len(missing) - 1, -1, -1):      # F-231e: listed only once its mkdir made it (one that appeared meanwhile is not ours)
            var c = String(missing[i])
            var rc = external_call["mkdir", Int32](c.as_c_string_span().ptr(), Int(0o777))     # (Int: the stdlib declares mkdir so)
            _ = c^
            if rc == 0:
                _add_made(missing[i])
                install_stop_handler()                 # (a Ctrl-C removes them too)
            else:
                err = last_errno()
                if err != 17 or not isdir(missing[i]):     # (EEXIST: made by someone else meanwhile, fine if a folder)
                    break
                err = 0
        if err != 0 or not isdir(parent):
            raise fail(OMX_E_IO, "couldn't make the folder `" + parent + "` for --out (a part of it is a file, or no permission to write there)")


# F-231f: the cleanup state the signal handler reads is one block of process memory, never the environment (F-231e read it with getenv
# while setenv could be moving it). The block is allocated first thing in main and its address put once in STOP_VAR (never changed
# after, so the handler's getenv of it reads a stable value):
#   [0, 4096)        slot 0: a fallback temp name to unlink (NUL-terminated; first byte 0 = none, written last)
#   [4096, 8192)     slot 1 (a decode's sidecar)
#   8192             Int64: how many folders out_ready made (each counted once its name is in place)
#   8200             Int64: the bytes the folder names use
#   8208             Int64: the umask mx started with
#   8216             (unused: F-231f's narrowed-umask flag; F-231g, the Parquet writer makes no temp file of its own now)
#   8224             Int64: 1 while SIGPIPE is ignored (an in-place --out being written)
#   [8256, +32768)   the folder names, NUL-terminated, in the order they were made (the outermost first)
comptime STOP_VAR = "OMXCORE_MX_STOP"
comptime _SLOT_BYTES = 4096
comptime _MADE_COUNT = 8192
comptime _MADE_USED = 8200
comptime _UMASK_AT = 8208
comptime _SIGPIPE_AT = 8224
comptime _MADE_AT = 8256
comptime _MADE_BYTES = 32768
comptime _BLOCK_BYTES = _MADE_AT + _MADE_BYTES


def _block() -> Int:
    """The stop block's address, read from STOP_VAR with no allocation (the signal handler calls it), 0 when there is none."""
    var p = external_call["getenv", Int](STOP_VAR.ptr())
    if p == 0:
        return 0
    var b = ptr_at[Pointer[UInt8, MutAnyOrigin]](p)
    var n = 0
    var i = 0
    while b[i] >= 48 and b[i] <= 57 and i < 20:
        n = n * 10 + Int(b[i]) - 48
        i += 1
    return n if b[i] == 0 else 0


def _word(b: Int, at: Int) -> Pointer[Int64, MutAnyOrigin]:
    return ptr_at[Pointer[Int64, MutAnyOrigin]](b + at)


def stop_state_init():
    """F-231e/F-231f: the cleanup lists are this process's own: an inherited value would have robot_exit or the handler unlink a file or
    rmdir a folder mx never made. A fresh zeroed block, its address in STOP_VAR (overwriting an inherited one). Called first in main."""
    for name in ["OMXCORE_MX_TMP_0", "OMXCORE_MX_TMP_1", "OMXCORE_MX_MADE"]:     # (F-231e's names: never read now, never passed on)
        _ = external_call["unsetenv", Int32](name.unsafe_ptr())
    _ = external_call["unsetenv", Int32](STOP_VAR.ptr())    # F-231g: first, so no path below leaves an inherited block in place
    var b = external_call["calloc", Int](1, _BLOCK_BYTES)
    if b == 0:
        return
    var um = external_call["umask", UInt32](UInt32(0o022))
    _ = external_call["umask", UInt32](um)
    _word(b, _UMASK_AT)[] = Int64(um)
    if not set_env(STOP_VAR, String(b)):                 # (no block then: nothing is listed, the handler does nothing)
        _ = external_call["unsetenv", Int32](STOP_VAR.ptr())
        external_call["free", NoneType](b)


def _c_text(addr: Int) -> String:
    var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](addr)
    var out = List[UInt8]()
    var i = 0
    while p[i] != 0:
        out.append(p[i])
        i += 1
    return String(unsafe_from_utf8=Span(out))


def _put_slot(slot: Int, path: String) raises:
    var b = _block()
    if b == 0:
        return
    var n = path.byte_length()
    if n == 0 or n >= _SLOT_BYTES:
        raise fail(OMX_E_IO, "couldn't write `" + path + "`: the path is too long")
    var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](b + slot * _SLOT_BYTES)
    p[0] = 0                                             # (none while it is being written: the handler never reads half a name)
    var s = path.as_bytes()
    for i in range(1, n):
        p[i] = s[i]
    p[n] = 0
    p[0] = s[0]


def _slot_text(slot: Int) -> String:
    var b = _block()
    if b == 0:
        return String()
    return _c_text(b + slot * _SLOT_BYTES)


def _clear_slot(slot: Int):
    var b = _block()
    if b != 0:
        ptr_at[Pointer[UInt8, MutAnyOrigin]](b + slot * _SLOT_BYTES)[0] = 0


def _add_made(path: String):
    """A folder out_ready made, listed for removal (left, if the list is full: 32 KB of names)."""
    var b = _block()
    if b == 0:
        return
    var used = Int(_word(b, _MADE_USED)[])
    var n = path.byte_length()
    if used + n + 1 > _MADE_BYTES:
        return
    var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](b + _MADE_AT + used)
    var s = path.as_bytes()
    for i in range(n):
        p[i] = s[i]
    p[n] = 0
    _word(b, _MADE_USED)[] = Int64(used + n + 1)
    _word(b, _MADE_COUNT)[] = _word(b, _MADE_COUNT)[] + 1    # (counted last: the handler reads only names in place)


def _made_entry(b: Int, k: Int) -> Int:
    """The address of the k-th folder name in the block (no allocation: the handler calls it)."""
    var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](b + _MADE_AT)
    var at = 0
    for _ in range(k):
        while p[at] != 0:
            at += 1
        at += 1
    return b + _MADE_AT + at


def _rmdir_made(b: Int):
    """rmdir each folder mx made while it is empty, the deepest (the last made) first; no allocation (the handler calls it)."""
    var count = Int(_word(b, _MADE_COUNT)[])
    for k in range(count - 1, -1, -1):
        _ = external_call["rmdir", Int32](ptr_at[Pointer[Int8, MutAnyOrigin]](_made_entry(b, k)))


def remove_made():
    """The folders out_ready made, each removed while it is empty: a failed command leaves no folder it made."""
    var b = _block()
    if b != 0:
        _rmdir_made(b)
        _word(b, _MADE_COUNT)[] = 0
        _word(b, _MADE_USED)[] = 0


def umask_at_start() -> Int:
    var b = _block()
    return Int(_word(b, _UMASK_AT)[]) if b != 0 else 0o022


def _ignore_sigpipe():
    """F-231f: an in-place --out whose reader goes away (a FIFO, /dev/stdout into `head`) is EPIPE, a clean error with exit 1, not a
    death by SIGPIPE. F-231g: it stays ignored after a failed write (discard), through the error object printed to that same pipe;
    only a commit restores it."""
    var b = _block()
    _ = external_call["signal", Int](Int32(13), 1)       # SIG_IGN
    if b != 0:
        _word(b, _SIGPIPE_AT)[] = 1


def _default_sigpipe():
    var b = _block()
    if b != 0 and _word(b, _SIGPIPE_AT)[] != 0:
        _ = external_call["signal", Int](Int32(13), _SIG_DFL)
        _word(b, _SIGPIPE_AT)[] = 0


def temp_name(path: String) -> String:
    """A fresh name beside `path` (same folder, so the rename is atomic): `.<name>.mx-<pid>-<ns>.tmp`."""
    var slash = path.rfind("/").or_else(-1)
    var dir = String(path[byte=:slash + 1]) if slash >= 0 else String()
    var base = String(path[byte=slash + 1:]) if slash >= 0 else path
    return dir + "." + base + ".mx-" + String(external_call["getpid", Int32]()) + "-" + String(perf_counter_ns()) + ".tmp"


def move_into_place(tmp: String, path: String) raises:
    var a = String(tmp)
    var b = String(path)
    var rc = external_call["rename", Int32](a.as_c_string_span().ptr(), b.as_c_string_span().ptr())
    _ = a^
    _ = b^
    if rc != 0:
        raise fail(OMX_E_IO, "couldn't move the new file onto `" + path + "` (rename failed)")


def drop_temp(tmp: String):
    var a = String(tmp)
    _ = external_call["unlink", Int32](a.as_c_string_span().ptr())
    _ = a^


# F-231c: an --out is written with no name in its folder until it is complete. On Linux the file is open(folder, O_TMPFILE), written
# through /proc/self/fd/N and linked in by `commit` (linkat refuses a name that appeared meanwhile; --force links a fresh name and
# renames it over); a Ctrl-C leaves nothing, since the file has no name. Where O_TMPFILE is refused (a file system without it), or
# /proc/self/fd/N cannot be opened (no /proc: F-231d), it is a hidden temp name that a SIGINT / SIGTERM / SIGHUP handler unlinks (its
# path in the stop block's slot) and `commit` puts in place with link (no replacing) or rename (--force). F-231d: every write is
# checked (fdio.write_all: a full disk is OMX_E_IO naming --out, never a cut file or an abort) and `commit` fsyncs before linking.
# F-231f: the file is mode 0600 until `commit` (it was 0644 for the whole write: a private file's rows readable by others meanwhile),
# which gives it its final mode: the replaced file's (& 0o1777), or a new file's 0666 & ~umask. F-231g: everything is written, synced,
# chowned and chmodded through the one descriptor made here (the temp name's too); a name is used only to link or rename it into place.
comptime _AT_FDCWD = Int32(-100) if CompilationTarget.is_linux() else Int32(-2)           # (macOS: -2)
comptime _O_TMPFILE_WRONLY = Int32(0o20200000 | 0o2000000 | 1)     # Linux O_TMPFILE (it includes O_DIRECTORY) | O_CLOEXEC | O_WRONLY
comptime _O_RDONLY_CLOEXEC = Int32(0o2000000)                     # Linux O_RDONLY | O_CLOEXEC (the /proc probe and the fsync before commit)
comptime _O_NEW_WRONLY = Int32(0o2000000 | 0o200 | 0o100 | 1) if CompilationTarget.is_linux() else Int32(0x1000000 | 0x800 | 0x200 | 1)   # O_CLOEXEC | O_EXCL | O_CREAT | O_WRONLY
comptime _O_TRUNC = Int32(0o1000) if CompilationTarget.is_linux() else Int32(0x400)
comptime _F_DUPFD_CLOEXEC = Int32(1030) if CompilationTarget.is_linux() else Int32(67)
comptime _AT_SYMLINK_FOLLOW = Int32(0x400) if CompilationTarget.is_linux() else Int32(0x40)
comptime _SIG_DFL = 0
comptime TEST_HOOK_VAR = "OMXCORE_MX_TEST_HOOK"         # tests only: `no-tmpfile` (the fallback), `out-appears` (a file at --out before commit),
                                                        # `sigint-before-commit` (F-231e: a Ctrl-C then)


def test_hook(name: String) -> Bool:
    for part in getenv(TEST_HOOK_VAR).split(","):
        if String(part.strip()) == name:
            return True
    return False


def _on_stop(sig: Int32) abi("C"):
    """SIGINT / SIGTERM / SIGHUP while a fallback temp file exists or out_ready made folders: unlink it (and the second one, a decode's
    sidecar), rmdir the folders still empty, then die of the signal. F-231f: it reads only the stop block (no getenv of a list)."""
    var b = _block()
    if b != 0:
        for slot in range(2):
            var p = ptr_at[Pointer[UInt8, MutAnyOrigin]](b + slot * _SLOT_BYTES)
            if p[0] != 0:
                _ = external_call["unlink", Int32](ptr_at[Pointer[Int8, MutAnyOrigin]](b + slot * _SLOT_BYTES))
        _rmdir_made(b)
    _ = external_call["signal", Int](sig, _SIG_DFL)
    _ = external_call["raise", Int32](sig)


comptime _StopFn = def(Int32) thin abi("C") -> None


def guard_temp(slot: Int, path: String) raises:
    _put_slot(slot, path)
    install_stop_handler()


def install_stop_handler():
    var h: _StopFn = _on_stop
    var addr = Pointer(to=h).unsafe_bitcast[Int]()[]    # lifetime: ok (read at once)
    _ = external_call["signal", Int](Int32(2), addr)     # SIGINT
    _ = external_call["signal", Int](Int32(15), addr)    # SIGTERM
    _ = external_call["signal", Int](Int32(1), addr)     # SIGHUP (a closed terminal)


def unguard_temp(slot: Int):
    _clear_slot(slot)


struct FreshOut(Movable):
    """An --out being written: `fd` is the file's descriptor, the one every write, fsync, fchown and fchmod goes through (F-231g);
    `write_path` names it for a writer that takes a path (the Parquet writer writes through the fd it names: /proc/self/fd/N
    of a nameless file, /dev/fd/N of a temp name); `commit` puts it at `path`, `discard` drops it."""
    var path: String
    var write_path: String
    var fd: Int32           # the O_TMPFILE file, the O_EXCL temp name's descriptor (F-231g: kept), or an in-place --out's descriptor
    var name: String        # the temp name (the fallback), else empty: what link / rename / unlink use, never what is written through
    var slot: Int           # the stop block's slot of a temp name (and, on --force, of the name linked before the rename)
    var force: Bool
    var in_place: Bool      # F-231e: `path` itself (a pipe or a device), written in place: commit and discard never link, rename or unlink
    var acl: List[UInt8]    # F-231g: the replaced file's POSIX ACL (system.posix_acl_access), given to the new file once it is in place

    def __init__(out self, path: String, force: Bool, slot: Int):
        self.path = path
        self.write_path = String()
        self.fd = -1
        self.name = String()
        self.slot = slot
        self.force = force
        self.in_place = False
        self.acl = List[UInt8]()


comptime _O_WRONLY_CLOEXEC = Int32(0o2000001) if CompilationTarget.is_linux() else Int32(0x1000001)   # O_WRONLY | O_CLOEXEC
comptime _O_APPEND = 0o2000 if CompilationTarget.is_linux() else 0x8
comptime _STAT_BYTES = 512


def _open_w(path: String, flags: Int32) raises -> Int32:
    var c = String(path)
    var fd = external_call["openat", Int32](_AT_FDCWD, c.as_c_string_span().ptr(), flags, Int32(0))
    _ = c^
    if fd < 0:
        raise fail(OMX_E_IO, write_error(path, last_errno()))
    return fd


def _file_ids(fd: Int32, path: String = "") -> Tuple[Int, Int]:
    """F-231g: (st_dev, st_ino) of descriptor `fd` (fstat), or of `path` itself via `std.os.lstat`
    (link not followed) when fd < 0; (-1, -1) when it cannot be read."""
    if fd < 0:
        try:
            var s = lstat(path)
            return (Int(s.st_dev), Int(s.st_ino))
        except:
            return (-1, -1)
    var buf = List[UInt8](length=_STAT_BYTES, fill=0)
    var at = Int(buf.unsafe_ptr())
    var rc = external_call["fstat", Int32](fd, at)
    var dev = -1
    var ino = -1
    if rc == 0:
        comptime if CompilationTarget.is_linux():
            dev = Int(ptr_at[Pointer[UInt64, MutAnyOrigin]](at)[])
        else:
            dev = Int(ptr_at[Pointer[Int32, MutAnyOrigin]](at)[])
        ino = Int(ptr_at[Pointer[UInt64, MutAnyOrigin]](at + 8)[])
    _ = buf^
    return (dev, ino)


def _same_ids(a: Tuple[Int, Int], b: Tuple[Int, Int]) -> Bool:
    return a[1] != -1 and a[0] == b[0] and a[1] == b[1]


def _fd_label(n: Int) -> String:
    if n == 0:
        return "this process's stdin"
    if n == 1:
        return "this process's stdout"
    if n == 2:
        return "this process's stderr"
    return "descriptor " + String(n) + " of this process" if n >= 0 else "another process's descriptor"


def _shares_stdout_offset(own: Int) -> Bool:
    """F-231g: whether descriptor `own` and fd 1 are one open (`3>&1`: one offset, so the summary follows the rows). Seen by moving
    own's offset one byte and reading fd 1's, then moving it back (both are a regular file's, so a seek is harmless)."""
    var o = external_call["lseek", Int](Int(own), Int(0), Int32(1))
    if o < 0 or external_call["lseek", Int](Int(1), Int(0), Int32(1)) != o:
        return False
    if external_call["lseek", Int](Int(own), o + 1, Int32(0)) != o + 1:
        return False
    var shared = external_call["lseek", Int](Int(1), Int(0), Int32(1)) == o + 1
    _ = external_call["lseek", Int](Int(own), o, Int32(0))
    return shared


def _check_text_fd(own: Int, path: String) raises:
    """F-231g: text through this process's descriptor `own`: it must be open for writing (`3<f` was a write error, errno 9), and when
    it is open on stdout's regular file through another open (`3>f >f`: two offsets) the summary object printed to stdout would land
    inside the rows: refused (one open, `3>&1`, or both appending, is fine: the summary follows)."""
    var fl = external_call["fcntl", Int32](Int32(own), Int32(3), Int32(0))      # F_GETFL
    if fl < 0:
        raise fail(OMX_E_IO, "couldn't write `" + path + "`: " + _fd_label(own) + " is not open")
    if (Int(fl) & 3) == 0:
        raise fail(OMX_E_IO, "couldn't write `" + path + "`: " + _fd_label(own) + " is open for reading only", "open it for writing (3>f or 3>>f)")
    if own == 1:
        return
    try:
        if (Int(stat(path).st_mode) & 0o170000) != 0o100000:
            return
    except:
        return
    if not _same_ids(_file_ids(Int32(own)), _file_ids(Int32(1))):
        return
    var f1 = external_call["fcntl", Int32](Int32(1), Int32(3), Int32(0))
    if (Int(fl) & _O_APPEND) != 0 and f1 >= 0 and (Int(f1) & _O_APPEND) != 0:
        return
    if not _shares_stdout_offset(own):
        raise fail(OMX_E_ARG, "couldn't write `" + path + "`: " + _fd_label(own) + " is open on stdout's file through another open, so the " +
                   "summary object printed to stdout would land inside the rows", "write the rows to stdout itself (--out /dev/stdout), or to another file")


def in_place_out(path: String, parquet: Bool) raises -> FreshOut:
    """F-231e: `mx sql --out` naming a pipe, a device or a socket: written in place, never replaced. F-231f: and a descriptor's name
    (/dev/stdout, /dev/fd/N, /proc/<pid>/fd/N), even one open on a regular file (`--out /dev/stdout > f`). Text goes through a
    descriptor: a dup of this process's own fd N (written at that fd's offset, after what the shell's `>` or `>>` left; F-231g: it must
    be open for writing, and not stdout's file through another open, see _check_text_fd; a socket too), else `path` opened for writing
    (another process's descriptor on a regular file: truncated, as `>` would). F-231g: Parquet to any descriptor's name is refused (it
    was reopened by name and the writer truncated the file behind it: `--out /dev/stdin < keep.csv` made keep.csv Parquet); to a pipe or
    a device it is written through the descriptor opened here (/dev/fd/N), on macOS too. A socket named by a path is
    refused (ENXIO: it cannot be opened). SIGPIPE is ignored meanwhile: a reader that goes away is EPIPE, exit 1."""
    var f = FreshOut(path, True, 0)
    f.in_place = True
    f.write_path = path
    var own = fd_target(path)
    if parquet and own != -1:
        raise fail(OMX_E_ARG, "--format parquet cannot be written to `" + path + "`: it names an open descriptor (" + _fd_label(own) +
                   "); mx writes Parquet only to a file it makes, a pipe or a device, never through a descriptor's file (it would be cut, " +
                   "or the summary object written into it)", "name a file (--out out.parquet)")
    if own < 0:
        try:
            if (Int(stat(path).st_mode) & 0o170000) == 0o140000:
                raise fail(OMX_E_IO, "couldn't write `" + path + "`: it is a socket, which cannot be opened by name (ENXIO: no reader)",
                           "name a file, a pipe or a device (or pass the socket as stdout: --out /dev/stdout)")
        except e:
            if String(e).startswith("OMX_E_"):
                raise e^
    if parquet:
        var fd = _open_w(path, _O_WRONLY_CLOEXEC)
        f.fd = fd
        f.write_path = "/dev/fd/" + String(fd)
    elif own >= 0:
        _check_text_fd(own, path)
        var fd = external_call["fcntl", Int32](Int32(own), _F_DUPFD_CLOEXEC, Int32(0))
        if fd < 0:
            raise fail(OMX_E_IO, "couldn't write `" + path + "`: " + _fd_label(own) + " is not open")
        f.fd = fd
    else:
        var regular = False
        try:
            regular = (Int(stat(path).st_mode) & 0o170000) == 0o100000
        except:
            pass
        f.fd = _open_w(path, _O_WRONLY_CLOEXEC | (_O_TRUNC if regular else Int32(0)))
    _ignore_sigpipe()
    return f^


def fresh_out(path: String, force: Bool, slot: Int = 0) raises -> FreshOut:
    """out_ready's checks, then the nameless file (or the guarded temp name) the writer writes."""
    out_ready(path, force)
    return fresh_file(path, force, slot)


def _proc_path_opens(p: String) -> Bool:
    """Whether /proc/self/fd/N opens (no /proc in a container or chroot: F-231d)."""
    var c = String(p)
    var fd = external_call["openat", Int32](_AT_FDCWD, c.as_c_string_span().ptr(), _O_RDONLY_CLOEXEC, Int32(0))
    _ = c^
    if fd < 0:
        return False
    _ = external_call["close", Int32](fd)
    return True


def fresh_file(path: String, force: Bool, slot: Int = 0) raises -> FreshOut:
    """The nameless file (or the guarded temp name) the writer writes for `path` (no checks of `path` itself). F-231f: mode 0600 (set
    with fchmod, whatever the umask) until `commit` gives it its final mode. F-231g: the temp name's O_EXCL descriptor is kept and is
    what everything goes through (writes: the writers take `fd`, or /dev/fd/N, which the Parquet writer writes through; fsync, fchown, fchmod),
    so a link swapped in at the temp name never redirects a write, a chown or a chmod; only the link / rename into place uses the name
    (checked first to still be this file)."""
    var f = FreshOut(path, force, slot)
    comptime if CompilationTarget.is_linux():
        if not test_hook("no-tmpfile"):
            var dir = dirname(path)
            if dir.byte_length() == 0:
                dir = "."
            var fd = external_call["openat", Int32](_AT_FDCWD, dir.as_c_string_span().ptr(), _O_TMPFILE_WRONLY, Int32(0o600))
            _ = dir^
            if fd >= 0:
                var p = "/proc/self/fd/" + String(fd)
                if external_call["fchmod", Int32](fd, UInt32(0o600)) == 0 and _proc_path_opens(p):
                    f.fd = fd
                    f.write_path = p
                    return f^
                _ = external_call["close", Int32](fd)    # (linkat needs that path: the temp name instead)
    var t = temp_name(path)
    var c = String(t)
    var fd = external_call["openat", Int32](_AT_FDCWD, c.as_c_string_span().ptr(), _O_NEW_WRONLY, Int32(0o600))
    _ = c^
    if fd < 0:
        var err = last_errno()
        if err == 13 or err == 1:
            raise fail(OMX_E_IO, "couldn't write `" + path + "`: no permission to write in its folder")
        raise fail(OMX_E_IO, write_error(path, err))
    f.fd = fd
    f.name = t
    f.write_path = "/dev/fd/" + String(fd)
    try:
        guard_temp(slot, t)                              # (named once it is ours: O_EXCL made it)
    except e:
        discard(f)
        raise e^
    if external_call["fchmod", Int32](fd, UInt32(0o600)) != 0:
        discard(f)
        raise fail(OMX_E_IO, "couldn't write `" + path + "`: the new file's mode could not be set (fchmod failed)")
    return f^


def _sync(f: FreshOut) raises:
    """fsync the written file before it is put in place: a write error the file system reports only now is OMX_E_IO, not a file linked in."""
    if f.fd < 0:
        return
    var err = sync_fd(Int(f.fd))
    if err != 0:
        raise fail(OMX_E_IO, write_error(f.path, err))


def discard(mut f: FreshOut):
    """Drops what mx made (an in-place --out stays: nothing of mx's to drop). F-231g: SIGPIPE stays ignored (the error object is printed
    next, maybe to the pipe that broke); only commit restores it."""
    if f.fd >= 0:
        _ = external_call["close", Int32](f.fd)
        f.fd = -1
    if not f.in_place and f.name.byte_length() > 0:
        drop_temp(f.name)
        unguard_temp(f.slot)
        f.name = String()
    f.write_path = String()


def _swap_temp(name: String, path: String):
    """Test hook (F-231h): the temp name replaced by a link to `<path>.decoy` (made here, holding `decoy`)."""
    var decoy = path + ".decoy"
    try:
        with open(decoy, "w") as h:
            h.write("decoy\n")
    except:
        pass
    drop_temp(name)
    var a = String(decoy)
    var b = String(name)
    _ = external_call["symlink", Int32](a.as_c_string_span().ptr(), b.as_c_string_span().ptr())
    _ = a^
    _ = b^


def _folder_there(path: String) -> Bool:
    var dir = dirname(path)
    return lexists(dir if dir.byte_length() > 0 else ".")


comptime _REPLACED = -1     # _link_fd: the temp name is no longer the written file (a link put there)


def _link_fd(f: FreshOut) -> Int:
    """F-231h: the temp-name file linked at `f.path` without --force: 0, linkat's errno, or _REPLACED. On Linux through
    /proc/self/fd/N (AT_SYMLINK_FOLLOW links the open file itself, so a link swapped in at the temp name after the (dev, ino) check is
    never what lands at --out: D-W231g-4's residual race; a file whose name was taken away has no links left and is refused, ENOENT);
    elsewhere, or with no /proc, by the temp name. F-231i: by name, the temp name is checked to be the file again right before the link,
    and what the link put at --out right after it (not the file: it is unlinked again and the write refused, _REPLACED)."""
    var ids = _file_ids(f.fd)
    comptime if CompilationTarget.is_linux():
        var p = "/proc/self/fd/" + String(f.fd)
        if not test_hook("no-proc-link") and _proc_path_opens(p):
            if _link(p, f.path, True):
                return 0
            var err = last_errno()
            if err == 2 and _folder_there(f.path) and not _same_ids(ids, _file_ids(-1, f.name)):
                return _REPLACED                         # (F-231i: a removed folder is ENOENT too, and takes the temp name with it)
            return err if err != 0 else 5
    if not _same_ids(ids, _file_ids(-1, f.name)):
        return _REPLACED if _folder_there(f.path) else 2
    if test_hook("temp-swapped-at-link"):                # (tests: a swap between that check and the link)
        _swap_temp(f.name, f.path)
    if _link(f.name, f.path, False):
        if _same_ids(ids, _file_ids(-1, f.path)):
            return 0
        var c = String(f.path)                           # (what landed at --out is the swapped link, made by this link: taken back)
        _ = external_call["unlink", Int32](c.as_c_string_span().ptr())
        _ = c^
        return _REPLACED
    var err = last_errno()
    return err if err != 0 else 5


def _link(a: String, b: String, follow: Bool) -> Bool:
    var x = String(a)
    var y = String(b)
    var rc = external_call["linkat", Int32](_AT_FDCWD, x.as_c_string_span().ptr(), _AT_FDCWD, y.as_c_string_span().ptr(),
                                            _AT_SYMLINK_FOLLOW if follow else Int32(0))
    _ = x^
    _ = y^
    return rc == 0


comptime _ACL_XATTR = "system.posix_acl_access"


comptime _ACL_DEFAULT_XATTR = "system.posix_acl_default"


def _xattr(path: String, name: String, mut out: List[UInt8]) -> Int:
    """F-231h: extended attribute `name` of `path` (its link followed) into `out`, whatever its size (getxattr asked for the size
    first; F-231g read into 8192 bytes and took a larger ACL, ERANGE, for no ACL). 0: read; 1: there is none (ENODATA, or a file system
    without them: ENOTSUP), or not on Linux; -1: it could not be read (the caller then narrows, never widens)."""
    comptime if CompilationTarget.is_linux():
        var c = String(path)
        var nm = String(name)
        var got = -1
        for _ in range(8):                               # (it may grow between the two calls: ERANGE, asked again)
            var n = external_call["getxattr", Int](c.as_c_string_span().ptr(), nm.as_c_string_span().ptr(), Int(0), Int(0))
            if n < 0:
                var err = last_errno()
                got = 1 if err == 61 or err == 95 else -1
                break
            if n == 0:
                got = 1
                break
            var buf = List[UInt8](length=n, fill=0)
            var m = external_call["getxattr", Int](c.as_c_string_span().ptr(), nm.as_c_string_span().ptr(), Int(buf.unsafe_ptr()), n)
            if m < 0:
                var err = last_errno()
                if err == 34:
                    continue
                got = 1 if err == 61 or err == 95 else -1
                break
            out = List[UInt8]()
            for i in range(m):
                out.append(buf[i])
            _ = buf^
            got = 0
            break
        _ = c^
        _ = nm^
        return got
    return 1


def _inherited_acl(dacl: List[UInt8], create: Int) -> List[UInt8]:
    """F-231h: the access ACL the kernel gives a file created with mode `create` in a folder whose default ACL is `dacl` (the umask
    is not used then): the default's entries, the owner's, the mask's (the group's when there is no mask) and the other's masked by
    `create`'s bits."""
    var out = dacl.copy()
    var has_mask = False
    var at = 4
    while at + 8 <= len(out):
        if (Int(out[at]) | (Int(out[at + 1]) << 8)) == 0x10:
            has_mask = True
        at += 8
    at = 4
    while at + 8 <= len(out):
        var tag = Int(out[at]) | (Int(out[at + 1]) << 8)
        var keep = -1
        if tag == 0x01:
            keep = (create >> 6) & 7
        elif tag == 0x20:
            keep = create & 7
        elif tag == 0x10 or (tag == 0x04 and not has_mask):
            keep = (create >> 3) & 7
        if keep >= 0:
            out[at + 2] = UInt8(Int(out[at + 2]) & keep)
        at += 8
    return out^


def _acl_mode(acl: List[UInt8]) -> Int:
    """F-231h: the mode bits an access ACL stands for: owner, mask (the group's entry when there is no mask), other."""
    var u = 0
    var g = 0
    var m = -1
    var o = 0
    var at = 4
    while at + 8 <= len(acl):
        var tag = Int(acl[at]) | (Int(acl[at + 1]) << 8)
        var perm = Int(acl[at + 2]) & 7
        if tag == 0x01:
            u = perm
        elif tag == 0x04:
            g = perm
        elif tag == 0x10:
            m = perm
        elif tag == 0x20:
            o = perm
        at += 8
    return (u << 6) | ((m if m >= 0 else g) << 3) | o


def _acl_group_bits(acl: List[UInt8]) -> Int:
    """F-231g: what an ACL gives the owning group: its group:: entry masked by its mask:: entry (rwx as 0..7). With an ACL st_mode's
    group bits are the mask, wider than group:: when a named user or group has more."""
    var grp = 0
    var mask = 7
    var at = 4                                           # (a u32 version, then entries: u16 tag, u16 perm, u32 id)
    while at + 8 <= len(acl):
        var tag = Int(acl[at]) | (Int(acl[at + 1]) << 8)
        var perm = Int(acl[at + 2]) & 7
        if tag == 0x04:
            grp = perm
        elif tag == 0x10:
            mask = perm
        at += 8
    return grp & mask


def _final_mode(mut f: FreshOut) raises -> Int:
    """F-231f: the mode the written file gets once it is in place (0600 until then). Replacing a regular file at `f.path` (its link
    followed): that file's mode & 0o1777 (setuid and setgid dropped, as cp does) and, where allowed (root), its owner (set here through
    the descriptor, the file still 0600), so a private file never becomes readable by others (F-231e); the group bits go when the group
    could not be kept. F-231g: a file with a POSIX ACL keeps it (copied once the file is in place, when the group was kept) and its group
    bits are what the ACL gives the group, never the mask (`chmod 600; setfacl -m u:nobody:r` made group::r--). A new file: 0666 &
    ~umask, as other tools make it (F-231h: or the folder's default ACL, see _new_file_mode). Read before the file is put in place (after, `f.path` is the new file)."""
    var mode = 0o666 & ~umask_at_start()
    var st_mode = -1
    var st_uid = 0
    var st_gid = 0
    try:
        var st = stat(f.path)
        st_mode = Int(st.st_mode)
        st_uid = Int(st.st_uid)
        st_gid = Int(st.st_gid)
    except:
        pass
    if st_mode < 0:
        return _new_file_mode(f, mode)                  # (nothing there, or a link to nothing: a new file's mode)
    if (st_mode & 0o170000) != 0o100000:
        return _new_file_mode(f, mode)                  # F-231i: (a device or a socket replaced with --force) a new file's mode and ACL
    mode = st_mode & 0o1777
    var acl = List[UInt8]()
    var got = _xattr(f.path, _ACL_XATTR, acl)
    if got == 0 and len(acl) > 4:
        mode = (mode & ~0o070) | (_acl_group_bits(acl) << 3)
    else:
        acl = List[UInt8]()
        if got < 0:                                      # F-231h: an ACL that could not be read: no group bits (never the mask's)
            mode &= ~0o070
    var keep = UInt32(0xFFFFFFFF)                        # (chown's "leave it")
    _ = external_call["fchown", Int32](f.fd, UInt32(st_uid), keep)               # (refused unless root, or already the owner: fine)
    if external_call["fchown", Int32](f.fd, keep, UInt32(st_gid)) != 0:          # (allowed when this user is in that group)
        mode &= ~0o070
        acl = List[UInt8]()                              # (its group:: entry would now be about another group)
    f.acl = acl^
    return mode


def _new_file_mode(mut f: FreshOut, mode: Int) -> Int:
    """F-231h: a new file's mode: 0666 & ~umask, or, in a folder with a default ACL (Linux), what the kernel gives a file created with
    0666 there (the umask unused: `echo > dacl/f`), its access ACL kept in `f.acl` for _placed. A default ACL that could not be read:
    0666 & ~umask without the group's and others' bits (narrower, never wider)."""
    comptime if CompilationTarget.is_linux():
        var dir = dirname(f.path)
        if dir.byte_length() == 0:
            dir = "."
        var dacl = List[UInt8]()
        var got = _xattr(dir, _ACL_DEFAULT_XATTR, dacl)
        if got < 0:
            return mode & ~0o077
        if got == 0 and len(dacl) > 4:
            var acl = _inherited_acl(dacl, 0o666)
            var m = _acl_mode(acl)
            f.acl = acl^
            return m
    return mode


def _placed(mut f: FreshOut, mode: Int):
    """The file is at `f.path`: its final mode through the descriptor (a failure leaves it 0600, narrower, never wider), the old file's
    ACL (F-231g) or the one its folder's default ACL gives a new file (F-231h), then the writer's names dropped and the descriptor closed.
    F-231i: the file ends with exactly `f.acl` as its access ACL, or none: in a folder with a default ACL the file was created with the
    folder's entries (masked by 0600 while written), and an fchmod only sets the mask, so a replaced 0640 file with no ACL came out with
    the folder's named users and groups (user:nobody:rwx under mask::r--). With no ACL to give, the inherited one is removed first; an
    ACL that could not be removed or set leaves the file with no group or other bits (narrower, never wider)."""
    var m = mode
    comptime if CompilationTarget.is_linux():
        var name = String(_ACL_XATTR)
        if len(f.acl) == 0:
            if external_call["fremovexattr", Int32](f.fd, name.as_c_string_span().ptr()) != 0:
                var err = last_errno()
                if err != 61 and err != 95:              # (ENODATA: it had none; ENOTSUP: a file system without ACLs)
                    m &= ~0o077                          # (the mask then hides every named entry)
            _ = name^
            _ = external_call["fchmod", Int32](f.fd, UInt32(m))
        else:
            _ = external_call["fchmod", Int32](f.fd, UInt32(m))
            var acl = f.acl.copy()                       # (a local kept alive past the call: the field, reassigned below, was freed
                                                         # before fsetxattr read it and the ACL never reached the file)
            var rc = external_call["fsetxattr", Int32](f.fd, name.as_c_string_span().ptr(), Int(acl.unsafe_ptr()), len(acl), Int32(0))
            _ = acl^
            if rc != 0:                                  # (the inherited ACL is still there: removed, and no group or other bits)
                _ = external_call["fremovexattr", Int32](f.fd, name.as_c_string_span().ptr())
                _ = external_call["fchmod", Int32](f.fd, UInt32(m & ~0o077))
            _ = name^
    else:
        _ = external_call["fchmod", Int32](f.fd, UInt32(m))
    f.acl = List[UInt8]()
    if f.name.byte_length() > 0:
        unguard_temp(f.slot)
        f.name = String()
    discard(f)


def _appeared(path: String) -> Error:
    return fail(OMX_E_ARG, "--out `" + path + "` already exists (it appeared while mx was writing; it was left as it is)",
                "pass --force to replace it (mx writes a new file and renames it into place: it never writes through a link)")


def commit(mut f: FreshOut) raises:
    """Puts the written file at `f.path`: a name that exists by now is refused (OMX_E_ARG, nothing replaced) unless --force, which
    replaces it with the old file's mode (F-231e). F-231f: the file is 0600 until it is in place, then gets its final mode. An
    in-place --out (a pipe or a device) is only synced and closed (and SIGPIPE restored)."""
    var mode = 0o600
    try:
        _sync(f)
        if not f.in_place:
            mode = _final_mode(f)
    except e:
        discard(f)
        raise e^
    if f.in_place:
        discard(f)
        _default_sigpipe()
        return
    if test_hook("sigint-before-commit"):               # F-231e: a Ctrl-C with the file written, before it has a name at --out
        _ = external_call["raise", Int32](Int32(2))
    if test_hook("out-appears") and not lexists(f.path):
        with open(f.path, "w") as h:
            h.write("appeared\n")
    if f.name.byte_length() == 0:                        # the nameless file: linked in through /proc/self/fd/N
        if not f.force:
            if not _link(f.write_path, f.path, True):
                discard(f)
                if lexists(f.path):
                    raise _appeared(f.path)
                raise fail(OMX_E_IO, "couldn't put the new file at `" + f.path + "` (link failed)")
        else:
            var t = temp_name(f.path)
            if not _link(f.write_path, t, True):
                discard(f)
                raise fail(OMX_E_IO, "couldn't put the new file at `" + f.path + "` (link failed)")
            try:
                guard_temp(f.slot, t)                    # F-231g: a Ctrl-C between the link and the rename unlinks it
                if test_hook("sigint-after-link"):
                    _ = external_call["raise", Int32](Int32(2))
                move_into_place(t, f.path)
            except e:
                drop_temp(t)
                unguard_temp(f.slot)
                discard(f)
                raise e^
            unguard_temp(f.slot)
        _placed(f, mode)
        return
    if test_hook("temp-swapped"):                        # F-231h: a link put at the temp name while mx was writing
        _swap_temp(f.name, f.path)
    if not _same_ids(_file_ids(f.fd), _file_ids(-1, f.name)):    # F-231g: the temp name must still be this file (not a link put there)
        var msg = "couldn't put the new file at `" + f.path + "`: its temp name `" + f.name + "` was replaced while mx was writing"
        discard(f)                                       # (F-231h: the message first: discard clears the name)
        raise fail(OMX_E_IO, msg)
    if test_hook("temp-swapped-after-check"):            # F-231h: the same after the check (D-W231g-4's race): never what lands at --out
        _swap_temp(f.name, f.path)
    if test_hook("out-folder-moved"):                    # F-231i (tests): --out's folder renamed away (with the temp name) before the link
        var dir = dirname(f.path)
        var x = String(dir)
        var y = dir + ".moved"
        _ = external_call["rename", Int32](x.as_c_string_span().ptr(), y.as_c_string_span().ptr())
        _ = x^
        _ = y^
    if not f.force:
        var err = _link_fd(f)
        if err == 0:
            drop_temp(f.name)                            # (the temp name goes; the file stays under f.path)
            _placed(f, mode)
            return
        if lexists(f.path):
            discard(f)
            raise _appeared(f.path)
        if err == _REPLACED:                             # F-231h: the file lost its temp name (a link put there): never renamed in
            var gone = "couldn't put the new file at `" + f.path + "`: its temp name `" + f.name + "` was replaced while mx was writing"
            discard(f)
            raise fail(OMX_E_IO, gone)
        if err == 2:                                     # F-231i: ENOENT for another reason (its folder removed): said as it is
            var nodir = write_error(f.path, err) + " (its folder was removed while mx was writing?)"
            discard(f)
            raise fail(OMX_E_IO, nodir)
    if test_hook("sigint-after-link"):                   # (the temp name is in the stop block: a Ctrl-C here leaves nothing)
        _ = external_call["raise", Int32](Int32(2))
    if not _same_ids(_file_ids(f.fd), _file_ids(-1, f.name)):    # F-231h: checked again right before the rename (D-W231h-5)
        var moved = "couldn't put the new file at `" + f.path + "`: its temp name `" + f.name + "` was replaced while mx was writing"
        discard(f)
        raise fail(OMX_E_IO, moved)
    try:
        move_into_place(f.name, f.path)                  # --force, or a file system without hard links
    except e:
        discard(f)
        raise e^
    f.name = String()                                    # (moved: it is `f.path` now, never unlinked by name)
    unguard_temp(f.slot)
    _placed(f, mode)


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
    """`4G`, `512M`, `64KB`, `1000` (K / M / G / T 1024-based, as MXFRAME_GPU_MEM_BUDGET); at most 2^62 bytes."""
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
    if n > (1 << 62) // mult:                         # (F-231b: 99999999999999T wrapped around to a small or negative budget)
        robot_usage(what + " `" + text + "` is too big (at most 4096P, 2^62 bytes)", as_json)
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
    if abs(y) >= 4503599627370496.0:                   # (F-231c: 2^52 and up is a whole number already; Int() saturated at 2^63)
        return x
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
    return ("download it first: `hf download --repo-type dataset " + repo + "` (older huggingface_hub: `huggingface-cli download --repo-type dataset " +
            repo + "`; or `python -c 'import omxcore.robot as r; r.open_lerobot(\"" + repo + "\")'`), then run mx again")


def snapshot_repo(root: String) -> String:
    """F-231b: the repo id of a Hugging Face cache snapshot folder (`.../datasets--org--name/snapshots/<rev>` -> `org/name`), "" for any
    other folder (D-W231b-4)."""
    var parts = List[String]()
    for p in root.split("/"):
        parts.append(String(p))
    var n = len(parts)
    if n < 3 or parts[n - 2] != "snapshots" or not parts[n - 3].startswith("datasets--") or parts[n - 1].byte_length() == 0:
        return String()
    var rest = String(parts[n - 3][byte=10:])
    var cut = rest.find("--").or_else(-1)
    if cut <= 0 or cut + 2 >= rest.byte_length():
        return String()
    var org = String(rest[byte=:cut])
    var name = String(rest[byte=cut + 2:])
    if "--" in name or "/" in name:
        return String()
    return org + "/" + name


def resolve_dataset(arg: String) raises -> Tuple[String, String]:
    """The dataset's folder and its name: a folder as given (named by its repo id when it is a Hugging Face cache snapshot, else after its
    last part, as the Python CLI names it), or a repo id's snapshot in the Hugging Face cache (refs/main's, else the last by name), named
    by the repo id. Raises OMX_E_IO with the download hint otherwise."""
    if isdir(arg):
        var root = arg
        while root.byte_length() > 1 and root.endswith("/"):
            var cut = String(root[byte=:root.byte_length() - 1])
            root = cut^
        var repo = snapshot_repo(root)
        if repo.byte_length() > 0:
            return (root, repo)
        var slash = root.rfind("/").or_else(-1)
        return (root, String(root[byte=slash + 1:]) if slash >= 0 else root)
    if isfile(arg):
        var slash = arg.rfind("/").or_else(-1)
        return (arg, String(arg[byte=slash + 1:]) if slash >= 0 else arg)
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


def open_dataset(arg: String, as_json: Bool, reader: String = "auto", options_json: String = "") raises -> Dataset:
    """The dataset `arg` names, read by `reader` (--reader: "auto", "lerobot", "mcap" or a native reader plugin's name; mx links no Python,
    so Python readers such as plugins/aloha_hdf5 are not seen)."""
    try:
        var rr = resolve_dataset(arg)
        var ds = read_dataset(rr[0], reader if reader.byte_length() > 0 else String("auto"), options_json)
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

def table_names(ds: Dataset) -> List[String]:
    return ["episodes", "frames", "tasks"]


def table_schema_of(ds: Dataset, name: String) -> SharedTable:
    if name == "episodes":
        return ds.episodes_meta()
    if name == "frames":
        return ds.frames_schema()
    return ds.tasks


def table_rows_of(ds: Dataset, name: String) -> Int:
    if name == "episodes":
        return ds.episodes_meta().rows()
    if name == "frames":
        return ds.frame_count()
    return ds.tasks.rows()


def table_columns_json(t: SharedTable) -> String:
    var out = String("[")
    for c in range(t.columns()):
        var k = t.kind(c).value
        out += (("," if c > 0 else "") + '{"name":' + json_string(t.name(c)) + ',"kind":"' + kind_text(k) + '"' +
                (',"dim":' + String(t.dim(c)) if k == VECTOR.value else "") + "}")
    return out + "]"


def tables_json(ds: Dataset) -> String:
    """F-231b: the tables `mx robot sql` sees, with their columns: {"episodes": {"rows", "columns": [{"name", "kind"[, "dim"]}]}, ...}."""
    var out = String("{")
    var names = table_names(ds)
    for i in range(len(names)):
        var t = table_schema_of(ds, names[i])
        out += ("," if i > 0 else "") + json_string(names[i]) + ':{"rows":' + String(table_rows_of(ds, names[i])) + ',"columns":' + table_columns_json(t) + "}"
    return out + "}"


def columns_text(t: SharedTable) -> String:
    var out = String()
    for c in range(t.columns()):
        var n = t.name(c)
        var plain = True
        for b in n.as_bytes():
            if not ((b >= UInt8(97) and b <= UInt8(122)) or (b >= UInt8(48) and b <= UInt8(57)) or b == UInt8(95)):
                plain = False
        out += (", " if c > 0 else "") + (n if plain else '"' + n + '"')
    return out^


def tables_text(ds: Dataset) -> String:
    """`episodes (a, b, ...); frames (...); tasks (...)`: what a "column not found" error lists (names that need quotes are quoted)."""
    var out = String()
    var names = table_names(ds)
    for i in range(len(names)):
        out += ("; " if i > 0 else "") + names[i] + " (" + columns_text(table_schema_of(ds, names[i])) + ")"
    return out^


def describe_json(ds: Dataset) raises -> String:
    """The Python CLI's describe object (repo, robot, fps, episodes, frames, hours, cameras, tasks, license), then root, reader and the
    tables sql sees (F-231b)."""
    var ep = ds.episodes_table()
    var tc = ep.index("task")
    var sc = ep.index("seconds")
    var names = List[String]()
    var counts = Dict[String, Int]()
    var secs = Float64(0)
    for r in range(ep.rows()):
        if tc >= 0 and not ep.is_null(tc, r):
            var w = ep.text_of(tc, Int(ep.get(tc, r)))
            if w not in counts:
                names.append(w)
                counts[w] = 0
            counts[w] = counts[w] + 1
        if sc >= 0 and not ep.is_null(sc, r):
            secs += ep.get_float(sc, r)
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
    return ('{"repo":' + json_string(ds.repo) + ',"robot":' + json_string(ds.robot) + ',"fps":' + jfloat(ds.fps) + ',"episodes":' + String(ep.rows()) +
            ',"frames":' + String(ds.frame_count()) + ',"hours":' + jfloat(rounded(secs / 3600.0, 3)) + ',"cameras":' + json_strings(ds.cameras) +
            ',"tasks":' + tasks + ',"license":' + lic + ',"root":' + json_string(ds.root) + ',"reader":' + json_string(ds.reader) +
            ',"tables":' + tables_json(ds) + '}')


def cmd_robot_describe() raises:
    var a = parse_robot("describe", "--json --reader --reader-options", robot_wants_json())
    var ds = open_dataset(one_dataset(a, "describe"), a.json, a.get("--reader"), a.get("--reader-options"))
    try:
        print(describe_json(ds))
    except e:
        robot_raise(e, OMX_E_FORMAT, a.json)


# ---- sql ----------------------------------------------------------------------------------------------------------

def cmd_robot_sql() raises:
    var a = parse_robot("sql", "--json --csv --vector --param --format --out --force --max-rows --device --reader --reader-options --index --repo-id", robot_wants_json())
    if len(a.positional) != 2:
        robot_usage("mx robot sql takes a dataset and one SQL string, found " + String(len(a.positional)) + " arguments", a.json)
    var args = Args()
    args.format = a.get("--format")
    args.force = a.force
    if a.csv:
        if args.format.byte_length() > 0 and args.format != "csv":
            robot_usage("--csv and --format " + args.format + " ask for two formats", a.json)
        args.format = "csv"
    var fmt = args.format if args.format.byte_length() > 0 else "json"
    if fmt != "json" and fmt != "jsonl" and fmt != "csv" and fmt != "parquet":
        robot_usage("--format is json, jsonl, csv or parquet, found `" + fmt + "`", a.json)
    args.out = a.get("--out")
    if a.json and fmt != "json" and args.out.byte_length() == 0:     # (with --out the format is the file's; stdout is the JSON summary)
        robot_usage("--json and --format " + fmt + " ask for two formats", a.json)
    if fmt == "parquet" and args.out.byte_length() == 0:
        robot_usage("--format parquet needs --out file.parquet", a.json)
    if a.force and args.out.byte_length() == 0:
        robot_usage("--force goes with --out (it lets --out replace an existing file)", a.json)
    if a.has("--repo-id") and not a.has("--index"):
        robot_usage("--repo-id goes with --index (the name the index holds this dataset's moments under)", a.json)
    if a.has("--max-rows"):
        args.max_rows = robot_int("--max-rows", a.get("--max-rows"), a.json)
        if args.max_rows < 0:
            robot_usage("--max-rows needs a whole number, found `" + a.get("--max-rows") + "`", a.json)
    if a.has("--device"):
        args.device = a.get("--device")
        if args.device != "cpu" and args.device != "gpu" and args.device != "auto":
            robot_usage("--device is cpu, gpu or auto, found `" + args.device + "`", a.json)
    if args.device == "gpu" and not gpu_available():                 # (F-231b: it ran on the CPU and said device "cpu")
        robot_exit(OMX_E_NO_GPU, "--device gpu: no GPU on this machine (or build)" + old_gpu_note(), "use --device cpu (or auto)", a.json, 1)
    for i in range(len(a.names)):
        if a.names[i] == "--vector":
            args.params.append("file:" + a.values[i])
        elif a.names[i] == "--param":
            args.params.append("list:" + a.values[i])
    try:
        _ = load_params(args.params)                    # each vector read and checked first (its own error), then counted
    except e:
        robot_raise(e, OMX_E_ARG, a.json)
    var extra = extra_params(a.positional[1], len(args.params))
    if extra.byte_length() > 0:
        robot_exit(OMX_E_ARG, extra, "drop the extra --vector / --param, or add a `?` for it", a.json, 1)
    var ds = open_dataset(a.positional[0], a.json, a.get("--reader"), a.get("--reader-options"))
    var cat = Catalog()
    try:
        cat = ds.catalog_for_sql(a.positional[1])
    except e:
        robot_raise(e, OMX_E_FORMAT, a.json)
    var notes = List[String]()
    notes.append("dataset " + ds.repo + ": tables episodes (" + plural(ds.episodes_meta().rows(), "row") + "), frames (" + plural(ds.frame_count(), "row") +
                 "), tasks (" + plural(ds.tasks.rows(), "row") + ")")
    var tables = tables_text(ds)
    if a.has("--index"):                                 # F-231b: the index's rows of this dataset as table `moments` (omx_dataset_attach_index)
        try:
            var idx = MomentIndex.open(a.get("--index"))
            var under = a.get("--repo-id") if a.has("--repo-id") else ds.repo     # F-231c: the name the index holds the dataset under
            var m = idx.rows_of(under)
            notes.append("index " + a.get("--index") + ": table moments (" + plural(m.rows(), "row") + " of dataset " + under + ")")
            tables += "; moments (" + columns_text(m) + ")"
            cat.add_table("moments", m^)
        except e:
            var f = failure(e, OMX_E_FORMAT)
            if "holds no moments of" in f.message:           # (the engine's hint names the C call's argument; here it is --repo-id)
                robot_exit(f.code, f.message, "pass --repo-id NAME, one of the names it holds, when the index names this dataset otherwise", a.json, 1)
            robot_raise(e, OMX_E_FORMAT, a.json)
    run_and_print(args, cat, a.positional[1], notes, True, a.json, tables)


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


def ints_json(xs: List[Int]) -> String:
    var out = String("[")
    for i in range(len(xs)):
        out += ("," if i > 0 else "") + String(xs[i])
    return out + "]"


def cmd_robot_decode() raises:
    var t0 = perf_counter_ns()
    var a = parse_robot("decode", "--json --episode --times --rows --camera --out --force --gpu-budget --decoder --device --reader --reader-options", robot_wants_json())
    var name = one_dataset(a, "decode")
    var by_rows = a.has("--rows")
    if by_rows and (a.has("--episode") or a.has("--times")):
        robot_usage("mx robot decode takes --episode E --times t1,t2,... or --rows e:t,e:t,..., not both", a.json)
    if not by_rows and (not a.has("--episode") or not a.has("--times")):
        robot_usage("mx robot decode needs --episode E and --times t1,t2,... (seconds from the episode's start), or --rows e:t,e:t,...", a.json)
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
        robot_exit(OMX_E_NO_GPU, "--device gpu: this machine (or build) has no GPU the engine can use" + old_gpu_note(), "use --device cpu (a CPU decoder plugin, plugins/dav1d)", a.json, 1)
    var eps = List[Int]()
    var times = List[Float64]()
    if by_rows:                                             # F-231b: (episode, seconds) pairs, any episodes
        for spec in a.all("--rows"):
            for part in spec.split(","):
                var p = String(String(part).strip())
                if p.byte_length() == 0:
                    continue
                var bits = List[String]()
                for x in p.split(":"):
                    bits.append(String(x))
                if len(bits) != 2:
                    robot_usage("--rows needs episode:seconds pairs (3:0.5,7:2.0), found `" + p + "`", a.json)
                eps.append(robot_int("--rows", bits[0], a.json))
                times.append(robot_float("--rows", bits[1], a.json))
    else:
        var episode = robot_int("--episode", a.get("--episode"), a.json)
        for part in a.get("--times").split(","):
            var p = String(String(part).strip())
            if p.byte_length() > 0:
                times.append(robot_float("--times", p, a.json))
                eps.append(episode)
    if len(times) == 0 or len(times) > 1 << 20:
        robot_usage(("--rows" if by_rows else "--times") + " needs 1 .. 1,048,576 frames, found " + String(len(times)), a.json)
    var budget = robot_bytes("--gpu-budget", a.get("--gpu-budget"), a.json) if a.has("--gpu-budget") else -1
    var ds = open_dataset(name, a.json, a.get("--reader"), a.get("--reader-options"))
    var cam = a.get("--camera")
    if cam.byte_length() == 0:
        if len(ds.cameras) == 0:
            robot_exit(OMX_E_ARG, "dataset `" + ds.repo + "` has no cameras", "", a.json, 1)
        cam = ds.cameras[0]
    var distinct = List[Int]()                              # the episodes named, each once, in order
    var seen = Dict[Int, Int]()
    for e in eps:
        if e not in seen:
            seen[e] = 1
            distinct.append(e)
    try:
        for e in distinct:
            if ds.own_frames():                          # F-241: a reader plugin that decodes its own pixels (no video files)
                _ = ds.camera_index(cam)
                _ = ds.episode_row(e)
            else:
                _ = ds.video_file(cam, e)                # the camera and the episodes exist, before any decoding work
    except e:
        robot_raise(e, OMX_E_ARG, a.json)
    try:
        ds.set_decoder(decoder)                          # OMX_E_PLUGIN for a name no registered decoder has
    except e:
        robot_raise(e, OMX_E_PLUGIN, a.json)
    var ctx: DeviceContext[]
    try:
        if dev == "cpu":
            ctx = cpu_context()
        else:
            ctx = engine_context()                       # --device auto: the GPU when there is one
        if not ds.own_frames():
            decoder_possible(decoder, ctx)               # a decoder can run here (NVDEC on the GPU, or a CPU plugin)
    except e:
        robot_raise(e, OMX_E_NO_GPU, a.json)
        return
    var raw = extension(out) != "npy"
    var sidecar = out + ".json" if raw else String()
    var fo = FreshOut(out, a.force, 0)
    var fs = FreshOut(sidecar, a.force, 1)
    try:
        out_ready(out, a.force)                         # (both checked before either file is made)
        if raw:
            out_ready(sidecar, a.force)
        fo = fresh_file(out, a.force, 0)
        if raw:
            fs = fresh_file(sidecar, a.force, 1)
    except e:
        discard(fs)
        discard(fo)
        robot_raise(e, OMX_E_IO, a.json)
    var tmp = fo.write_path
    var n = len(times)
    var shape = List[Int]()
    var used = String()
    var steps = 0
    try:
        var hw = ds.frames_size(eps, cam, ctx)
        used = ds.decoder_name(cam, eps[0], ctx)
        shape = [n, 3, hw[0], hw[1]]
        var frame_bytes = 3 * hw[0] * hw[1]
        var per = max(1, DECODE_CHUNK_BYTES // max(1, frame_bytes))   # F-231b: frames a step decodes and writes (host memory stays bounded)
        var host = List[UInt8](length=min(n, per) * frame_bytes, fill=0)
        var fd = Int(fo.fd)                              # F-231g: written through the descriptor fresh_file made, never reopened by name
        if not raw:
            put_fd_bytes(fd, npy_header(shape), out)    # F-231d: every write checked (write_bytes aborted on a full disk)
        var at = 0
        while at < n:
            var m = min(per, n - at)
            var ce = List[Int](capacity=m)
            var ct = List[Float64](capacity=m)
            for j in range(at, at + m):
                ce.append(eps[j])
                ct.append(times[j])
            var buf = frames_at(ds, ce, ct, cam, ctx, budget)     # each step checked against the budget before it is decoded (OMX_E_BUDGET)
            ctx.enqueue_copy(dst_ptr=ptr_at[Pointer[UInt8, MutAnyOrigin]](Int(host.unsafe_ptr())), src_buf=buf)
            ctx.synchronize()
            _ = buf^
            var err = write_all(fd, Int(host.unsafe_ptr()), m * frame_bytes)
            if err != 0:
                raise fail(OMX_E_IO, write_error(out, err))
            at += m
            steps += 1
        _ = host^
        if raw:
            put_fd_text(Int(fs.fd), '{"shape":[' + String(n) + ",3," + String(hw[0]) + "," + String(hw[1]) + '],"dtype":"uint8","layout":"NCHW","dataset":' +
                     json_string(ds.repo) + ',"episode":' + (String(distinct[0]) if len(distinct) == 1 else "null") + ',"episodes":' + ints_json(eps) +
                     ',"camera":' + json_string(cam) + "}\n", sidecar)
            _sync(fs)                                    # (both synced before either is put in place: a failure here leaves no half pair)
        commit(fo)                                       # (the data before its sidecar: a sidecar never describes a missing file)
        if raw:
            try:
                commit(fs)
            except e:
                drop_temp(out)                           # F-231d: no data file without its sidecar
                var f = failure(e, OMX_E_IO)
                raise fail(f.code, f.message + "; the data file `" + out + "` it had just put in place was removed" +
                           (" (--force: the file it replaced is gone too)" if a.force else ""), f.hint)
    except e:
        discard(fs)
        discard(fo)
        var m = String(e)
        robot_raise(e if m.startswith("OMX_E_") else fail(OMX_E_IO, m.replace(tmp, out)), OMX_E_FAILED, a.json)
    var ts = String("[")
    for i in range(n):
        ts += ("," if i > 0 else "") + jfloat(times[i])
    print('{"shape":[' + String(shape[0]) + "," + String(shape[1]) + "," + String(shape[2]) + "," + String(shape[3]) + '],"dtype":"uint8","layout":"NCHW","out":' +
          json_string(out) + ',"sidecar":' + (json_string(sidecar) if raw else "null") + ',"dataset":' + json_string(ds.repo) +
          ',"episode":' + (String(distinct[0]) if len(distinct) == 1 else "null") + ',"episodes":' + ints_json(eps) + ',"camera":' + json_string(cam) +
          ',"times":' + ts + '],"decoder":' + json_string(used) + ',"device":' + (String('"gpu"') if on_gpu(ctx) else String('"cpu"')) +
          ',"steps":' + String(steps) + ',"ms":' + String(Float64(perf_counter_ns() - t0) / 1e6) + "}")


# ---- search -------------------------------------------------------------------------------------------------------

def index_column(t: SharedTable, name: String, kind: Int, path: String) raises -> Int:
    var c = t.index(name)
    if c < 0 or t.kind(c).value != kind:
        raise fail(OMX_E_FORMAT, "the index `" + path + "` has no " + kind_text(kind) + " column `" + name +
                   "` (an index holds dataset, robot, episode, t, task, seconds and vector: `mx robot embed` or `python -m omxcore.robot embed` writes one)")
    return c


comptime WHERE_PREFIX = "SELECT _row FROM moments WHERE "


def where_error(m: String, columns: String) -> Error:
    """F-231b: a --where SQL error at the user's text: `--where: SQL error at line 1, column C: ...`, C counted in --where's value (the
    hidden `SELECT _row FROM moments WHERE ` taken off), with the columns --where may name as the hint."""
    var hint = "--where may name " + columns
    var head = String("SQL error at line 1, column ")
    if m.startswith(head):
        var colon = m.find(": ", head.byte_length()).or_else(-1)
        if colon > head.byte_length():
            try:
                var col = Int(String(m[byte=head.byte_length():colon])) - WHERE_PREFIX.byte_length()
                return fail(OMX_E_ARG, "--where: SQL error at line 1, column " + String(max(col, 1)) + String(m[byte=colon:]), hint)
            except:
                pass
    if m.startswith("SQL error at line "):
        return fail(OMX_E_ARG, "--where: " + m, hint)        # (a later line: its columns are the user's already)
    return sql_failure(Error("--where: " + m))


def where_flags(t: SharedTable, rows: List[Int], with_t: Bool, where: String) raises -> List[UInt8]:
    """1 for each id (rows[id] is its row of `t`) where the SQL boolean `where` holds over dataset, robot, episode[, t], task, seconds: the engine
    runs `SELECT _row FROM moments WHERE <where>` (the Python CLI runs the same query in DuckDB)."""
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
    cat.add_table("moments", m^.share())
    var r = SqlResult()
    try:
        r = sql(cat, WHERE_PREFIX + where)
    except e:
        var cols = String()
        for i in range(len(names)):
            cols += (", " if i > 0 else "") + names[i]
        raise where_error(String(e), cols + ("" if with_t else " (and t with --unit moment)"))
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


def python_search_hint(index_path: String, name: String) -> String:
    return ("run `python -m omxcore.robot search --index " + index_path + " --phrase \"...\"" + ((" --embedder " + name) if name.byte_length() > 0 else "") +
            "` (a Python plugin), or pass --vector q.f32 (the phrase embedded by your model)")


def native_embedder(name: String, index_path: String, as_json: Bool) raises -> PluginEntry:
    """The registered native embedder `name` (OMX_E_PLUGIN with the Python command as the hint when there is none)."""
    try:
        return plugin_entry(plugin_find(KIND_EMBEDDER, name), KIND_EMBEDDER)
    except e:
        var f = failure(e, OMX_E_PLUGIN)
        robot_exit(OMX_E_PLUGIN, f.message + "; mx runs native embedder plugins only (it links no Python)", python_search_hint(index_path, name), as_json, 1)
    raise Error("unreachable")


def check_model(info: EmbedderInfo, dim: Int, e: PluginEntry, as_json: Bool):
    """MomentIndex.check_embedder's rule: another model than the index records, or another width, is OMX_E_MISMATCH (exit 2)."""
    var got = embedder_info(e)
    if info.recorded and not info.same_model(got):
        robot_exit(OMX_E_MISMATCH, "the index was embedded by " + info.describe() + "; the embedder " + got.describe() + " makes vectors it cannot be searched with",
                   "use the plugin of " + info.model_id + " (--embedder), or embed the datasets again with this one", as_json, 2)
    if got.dim != dim:
        robot_exit(OMX_E_MISMATCH, "the embedder " + got.describe() + " makes vectors the index cannot be searched with: the index holds " + String(dim) +
                   "-wide vectors", "", as_json, 2)


def embed_phrase(e: PluginEntry, phrase: String) raises -> List[Float32]:
    """The phrase through the plugin's embed_text (one row of e.dim floats), under the registry's per-plugin guard; the row checked
    as the embed pipeline checks a batch: nothing written past it, finite, unit length when the plugin declares normalized."""
    var dim = e.dim
    comptime GUARD: Float32 = 1.2345678e30
    var out = List[Float32](length=2 * dim, fill=GUARD)
    var nan_bits = UInt32(0x7FC00000)
    var not_written = Pointer(to=nan_bits).unsafe_bitcast[Float32]()[]   # lifetime: ok (read at once)
    for i in range(dim):                                 # F-231c: NaN until written (embed.mojo's rule): a row left unwritten is refused
        out[i] = not_written
    var who = "embedder plugin `" + e.name + "`: embed_text"
    var self_ = Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](e.addr + _OFF_SELF)[])
    var fn_addr = Int(ptr_at[Pointer[Int64, MutUntrackedOrigin]](e.addr + _OFF_EMBED_TEXT)[])
    if fn_addr == 0:
        raise fail(OMX_E_PLUGIN, who + " is NULL")
    var f = Pointer(to=fn_addr).unsafe_bitcast[_TextFn]()[]   # lifetime: ok (read at once)
    var text = String(phrase)
    var ptrs = List[Int](length=1, fill=Int(text.as_c_string_span().ptr()))
    var token = plugin_call_begin(e.addr)
    try:
        var st = f(self_, ptr_at[Pointer[Int, MutAnyOrigin]](Int(ptrs.unsafe_ptr())), Int64(1),
                   ptr_at[Pointer[Float32, MutAnyOrigin]](Int(out.unsafe_ptr())))
        plugin_check(e.addr, st, who)                    # inside the guard: the message is this call's
    except err:
        plugin_call_end(token)
        raise err^
    plugin_call_end(token)
    _ = ptrs^
    _ = text^
    for i in range(dim, 2 * dim):
        if out[i] != GUARD:
            raise fail(OMX_E_PLUGIN, who + " wrote past the " + String(dim) + " floats of its row (it declares dim " + String(dim) + ")")
    var s = Float64(0)
    for i in range(dim):
        s += Float64(out[i]) * Float64(out[i])
    if s != s or s - s != s - s:
        raise fail(OMX_E_PLUGIN, who + " gave a row with a NaN or an infinity (or did not write it)")
    if e.normalized == 1 and not (abs(s - 1.0) <= NORM_TOLERANCE):
        raise fail(OMX_E_PLUGIN, who + " gave a row of length^2 " + String(s) + "; the plugin declares normalized vectors")
    out.resize(dim, 0.0)
    return out^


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
                   "pass the index file: `mx robot search idx.parquet ...` or `--index idx.parquet` (`mx robot embed` writes one)", a.json, 1)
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
    if not isfile(index_path):
        robot_exit(OMX_E_IO, "the index `" + index_path + "` is not a file this process can read", "", a.json, 1)
    var t = Table.empty().share()
    var info = EmbedderInfo(1)                          # F-231b: the embedder the index records (its Parquet key omxcore.embedder), natively
    try:
        var rp = read_parquet(index_path)
        var raw = rp.value(EMBEDDER_KEY)
        if raw:
            info = parse_embedder(raw.value(), "`" + index_path + "`")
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
    if info.recorded and info.dim != dim:
        robot_exit(OMX_E_FORMAT, "`" + index_path + "`: the index records " + info.describe() + " but holds " + String(dim) + "-wide vectors", "", a.json, 1)
    # the embedder: --embedder must be the model the index records (OMX_E_MISMATCH); --phrase runs it (or the recorded plugin)
    var emb_name = a.get("--embedder")
    if a.has("--phrase") and emb_name.byte_length() == 0:
        if not info.recorded or info.plugin.byte_length() == 0:
            robot_exit(OMX_E_PLUGIN, "mx robot search --phrase needs the embedder that made the index, and `" + index_path + "` records " +
                       ("no plugin name (its embedder: " + info.describe() + ")" if info.recorded else "none (no omxcore.embedder key)"),
                       "pass --embedder NAME (a native embedder plugin with embed_text: `mx robot plugins --kind embedder`), or " + python_search_hint(index_path, ""),
                       a.json, 1)
        emb_name = info.plugin
    var q = List[Float32]()
    if emb_name.byte_length() > 0:
        var entry = native_embedder(emb_name, index_path, a.json)
        check_model(info, dim, entry, a.json)
        if a.has("--phrase"):
            if entry.caps & CAP_TEXT == 0:
                robot_exit(OMX_E_PLUGIN, "embedder plugin `" + entry.name + "` has no text side (it does not declare OMX_CAP_TEXT: no embed_text), so it cannot embed a phrase",
                           "search this index by example (--like dataset:episode) or by a vector (--vector q.f32)", a.json, 1)
            try:
                q = embed_phrase(entry, a.get("--phrase"))
            except e:
                robot_raise(e, OMX_E_PLUGIN, a.json)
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
        robot_exit(OMX_E_NO_GPU, "--device gpu: no GPU on this machine (or build)" + old_gpu_note(), "use --device cpu (or auto)", a.json, 1)
    try:
        idx.add_rows_from(ptr_at[Pointer[Float32, ImmutAnyOrigin]](Int(t.vectors(vc).unsafe_ptr())), n, ep_of)
        idx.build(use_gpu)
    except e:
        robot_raise(e, OMX_E_FAILED, a.json)
    # the query
    var groups = List[Int]()
    var how = VEC_GROUP_MAX
    if a.has("--like"):
        how = VEC_GROUP_MEAN
        for spec in a.all("--like"):
            for part in spec.split(","):
                var p = String(String(part).strip())
                if p.byte_length() == 0:
                    continue
                var colon = p.rfind(":").or_else(-1)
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
    elif not a.has("--phrase"):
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
    if a.has("--phrase"):
        notes.append("phrase embedded by native plugin " + emb_name)
    if not info.recorded:
        notes.append("the index records no embedder (Parquet key omxcore.embedder): --phrase needs --embedder NAME")
    print('{"hits":' + out + ',"index":{"path":' + json_string(index_path) + ',"moments":' + String(n) + ',"episodes":' + String(n_eps) + ',"dim":' + String(dim) +
          ',"embedder":' + (info.json() if info.recorded else String("null")) + '},"unit":"' + unit + '","k":' + String(k) + ',"device":"' +
          ("gpu" if use_gpu else "cpu") + '","ms":' + String(Float64(perf_counter_ns() - t0) / 1e6) + ',"notes":' + notes_json(notes) + "}")


# ---- export -------------------------------------------------------------------------------------------------------

def episodes_from_search(path: String, repo: String) raises -> List[Int]:
    """The episodes of dataset `repo` in a search answer (`{"hits": [...]}` or the bare list `python -m omxcore.robot search --json`
    printed before D-W13), in order, each once. An episode must be a whole number 0 .. 2^40 - 1."""
    if not isfile(path):
        raise fail(OMX_E_IO, "--from-search: `" + path + "` is not a file this process can read")
    var text = String()
    try:
        with open(path, "r") as fh:
            text = fh.read()
    except:
        raise fail(OMX_E_IO, "--from-search: couldn't read `" + path + "`")
    var doc: JsonDoc
    try:
        doc = parse_json(text)
    except e:
        raise fail(OMX_E_FORMAT, "--from-search: `" + path + "` is not JSON: " + failure(e, OMX_E_FORMAT).message,
                   "pass the answer of `mx robot search ... > hits.json` (or of `python -m omxcore.robot search --json`)")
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
        var x = doc.number(en)
        if not (x >= 0.0 and x < Float64(EPISODE_LIMIT) and Float64(Int(x)) == x):     # (F-231b: 2.7 was read as 2, 1e300 overflowed)
            raise fail(OMX_E_FORMAT, "--from-search: hit " + String(i) + " of `" + path + "` names episode " + doc.raw(en) +
                       ": an episode is a whole number 0 .. 2^40 - 1")
        if doc.string(dn) != repo:
            continue
        var e = Int(x)
        if e not in seen:
            seen[e] = 1
            out.append(e)
    if len(out) == 0:
        raise fail(OMX_E_ARG, "--from-search: `" + path + "` holds no hits of dataset `" + repo + "`",
                   "the hits name their dataset as the index does (e.g. lerobot/svla_so100_pickplace): open the dataset by that repo id")
    return out^


def cmd_robot_export() raises:
    var t0 = perf_counter_ns()
    var a = parse_robot("export", "--json --episodes --from-search --ranges --out --repo-id --reader --reader-options", robot_wants_json())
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
    var ds = open_dataset(name, a.json, a.get("--reader"), a.get("--reader-options"))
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
    var a = parse_robot("embed", "--json --out --force --fps --per-task --embedder --camera --episodes --device --batch --gpu-budget", robot_wants_json())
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
    var named = List[String]()                              # a dataset named twice is a usage error before --out is looked at
    for p in a.positional:
        try:
            var r = resolve_dataset(p)[1]
            for x in named:
                if x == r:
                    robot_usage("mx robot embed: dataset `" + r + "` is named twice (its moments would be added twice)", a.json)
            named.append(r)
        except:
            pass                                            # (opening it below reports what is wrong with it)
    var out = a.get("--out")
    try:
        out_ready(out, a.force)
    except e:
        robot_raise(e, OMX_E_IO, a.json)
    var fo = FreshOut(out, a.force, 0)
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
    var tmp = String()
    try:
        fo = fresh_file(out, a.force)
        tmp = fo.write_path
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
        idx.save(tmp)
        commit(fo)
        print('{"index":' + json_string(out) + ',"moments":' + String(idx.rows()) + ',"per_dataset":' + per + ',"embedder":{"plugin":' +
              json_string(entry.name) + ',"model_id":' + json_string(entry.model_id) + ',"dim":' + String(entry.dim) + ',"normalized":' +
              ("true" if entry.normalized == 1 else "false") + '},"ms":' + String(Float64(perf_counter_ns() - t0) / 1e6) + "}")
    except e:
        discard(fo)
        var m = String(e)
        robot_raise(Error(m.replace(tmp, out)) if tmp.byte_length() > 0 else Error(m), OMX_E_FAILED, a.json)


def c_text(p: Int) -> String:
    """A NUL-terminated C string the engine owns, copied."""
    var n = external_call["strlen", Int](p)
    var b = List[UInt8](capacity=n)
    var src = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    for i in range(n):
        b.append(src[i])
    return String(unsafe_from_utf8=Span(b))


def cmd_robot_plugins() raises:
    """F-231b: the native plugin registry (omx_plugin_registry_json): every plugin, every refusal with its reason, the folders searched."""
    var a = parse_robot("plugins", "--json --kind", robot_wants_json())
    var kind = a.get("--kind")
    if a.has("--kind") and kind != "embedder" and kind != "reader" and kind != "decoder":
        robot_usage("--kind is embedder, reader or decoder, found `" + kind + "`", a.json)
    if len(a.positional) > 0:
        robot_usage("mx robot plugins takes no arguments, found `" + a.positional[0] + "`", a.json)
    try:
        register_readers()
        var doc = parse_json(c_text(plugin_registry_json()))
        var root = doc.root()
        var lists = ["plugins", "refused"]
        var parts = List[String]()
        for which in lists:
            var arr = doc.get(root, which)
            var s = String("[")
            var first = True
            if arr >= 0 and doc.kind(arr) == J_ARR:
                for i in range(doc.size(arr)):
                    var item = doc.child(arr, i)
                    var kn = doc.get(item, "kind")
                    var kindless = not (kn >= 0 and doc.kind(kn) == J_STR)       # (F-231c: a folder's refusal names no kind: kept under any --kind)
                    if kind.byte_length() > 0 and not (which == "refused" and kindless) and not (not kindless and doc.string(kn) == kind):
                        continue
                    s += ("" if first else ",") + doc.raw(item)
                    first = False
            parts.append(s + "]")
        var sp = doc.get(root, "search_path")
        var ab = doc.get(root, "abi")
        var notes = List[String]()
        notes.append("mx sees native plugins only (it links no Python): Python plugins (entry point group omxcore.plugins) are listed by " +
                     "`python -c 'import omxcore.robot.plugins as p; print(p.list())'`")
        print('{"plugins":' + parts[0] + ',"refused":' + parts[1] + ',"search_path":' + (doc.raw(sp) if sp >= 0 else String("[]")) + ',"abi":' +
              (doc.raw(ab) if ab >= 0 else String("null")) + ',"notes":' + notes_json(notes) + "}")
    except e:
        robot_raise(e, OMX_E_PLUGIN, a.json)


def cmd_robot() raises:
    var all = argv()
    var as_json = robot_wants_json()
    if len(all) < 3 or String(all[2]).startswith("-") and String(all[2]) != "--help" and String(all[2]) != "-h":
        robot_usage("mx robot needs a verb: describe, sql, decode, search, export, embed or plugins", as_json)
    var verb = String(all[2])
    if verb == "help" or verb == "--help" or verb == "-h":
        if len(all) > 3:
            var v = String(all[3])
            if v != "describe" and v != "sql" and v != "decode" and v != "search" and v != "export" and v != "embed" and v != "plugins":
                robot_usage("mx robot help: unknown verb `" + v + "`: describe, sql, decode, search, export, embed or plugins", as_json)
            print(verb_help(v))
        else:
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
    stop_state_init()                          # F-231e/F-231f: before anything can act on the cleanup lists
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
