"""omxcore.errors: one error model for coded errors (F-234; moved out of robot/ in F-264, which re-exports it, docs/design/robot-api.md 1.4, D-W06).

Every robot module raises through `fail(code, message, hint)`, which writes the code's name in front of the message:

    raise fail(OMX_E_FORMAT, "`" + path + "` is not an MP4 file (no ftyp box)")
        -> Error("OMX_E_FORMAT: `.../x.mp4` is not an MP4 file (no ftyp box)")
    raise fail(OMX_E_UNSUPPORTED, "... is not supported yet (AV1 only)", hint="re-encode the video as AV1")
        -> Error("OMX_E_UNSUPPORTED: ... is not supported yet (AV1 only)\nhint: re-encode the video as AV1")

so the C boundary (mojo/capi/omxcore_robot.mojo) maps an error to its status by that prefix (`failure(e, default)`),
never by guessing from the words, and a Mojo caller can match the code too (`code_of(e)`). A budget refusal also carries
its numbers (`budget_fail`: what the call needs, what can be used, how many frames would fit) so C and Python read them
as values. An error raised by the shared engine below robot/ (Parquet, SQL) has no prefix (the vector index's device calls have one): the C
function names the code it stands for (`failure`'s `default`). The one exception is the SQL front end, whose messages
are shared with `mx sql` and pinned by its own tests: `sql_failure` gives those a code here, in one place.

The markers ("\nhint: ", "\nbudget: ") come only from the coded form: `coded` (and `within`) write a newline of the message, the hint
or the context as the two characters `\n`, so a user's text (a camera key, a path, a quoted SQL name) cannot add a hint or
budget numbers or cut the message short (F-234 review). `failure` reads the last hint marker, and budget numbers only of OMX_E_BUDGET.

The status values are the C header's (include/omxcore_robot.h); existing ones never change.
"""

comptime OMX_OK: Int32 = 0
comptime OMX_E_ARG: Int32 = -1           # a bad argument: a range, a size, NULL data, a NaN or non-finite value, SQL refused
comptime OMX_E_HANDLE: Int32 = -2        # a NULL (or closed) handle
comptime OMX_E_STATE: Int32 = -3         # the handle is not ready for the call (an index not built, not on the GPU)
comptime OMX_E_NO_GPU: Int32 = -4        # a GPU or NVDEC was asked for and this machine or build has none
comptime OMX_E_IO: Int32 = -5            # a file or folder cannot be opened or read
comptime OMX_E_FORMAT: Int32 = -6        # a file is malformed or truncated, a dataset is inconsistent
comptime OMX_E_UNSUPPORTED: Int32 = -7   # valid input the engine does not handle yet (a codec, a LeRobot version)
comptime OMX_E_FAILED: Int32 = -8        # the engine raised past the checks
comptime OMX_E_BUDGET: Int32 = -9        # the call does not fit the GPU memory that can be used now
comptime OMX_E_MISMATCH: Int32 = -10     # another model, or another vector width, than the index records
comptime OMX_E_PLUGIN: Int32 = -11       # a plugin not found, of another ABI, or breaking its contract
comptime OMX_E_LAST: Int32 = -11         # the lowest status in use

comptime HINT_MARK = "\nhint: "
comptime BUDGET_MARK = "\nbudget: "


def code_name(code: Int32) -> String:
    """The status's C name ("OMX_E_FORMAT"), "OMX_OK" for 0, "" for a value that is no status."""
    if code == OMX_OK:
        return "OMX_OK"
    if code == OMX_E_ARG:
        return "OMX_E_ARG"
    if code == OMX_E_HANDLE:
        return "OMX_E_HANDLE"
    if code == OMX_E_STATE:
        return "OMX_E_STATE"
    if code == OMX_E_NO_GPU:
        return "OMX_E_NO_GPU"
    if code == OMX_E_IO:
        return "OMX_E_IO"
    if code == OMX_E_FORMAT:
        return "OMX_E_FORMAT"
    if code == OMX_E_UNSUPPORTED:
        return "OMX_E_UNSUPPORTED"
    if code == OMX_E_FAILED:
        return "OMX_E_FAILED"
    if code == OMX_E_BUDGET:
        return "OMX_E_BUDGET"
    if code == OMX_E_MISMATCH:
        return "OMX_E_MISMATCH"
    if code == OMX_E_PLUGIN:
        return "OMX_E_PLUGIN"
    return ""


def one_line(text: String) -> String:
    """`text` with each newline written as the two characters `\\n` (so it cannot hold a marker)."""
    if "\n" not in text:
        return text
    return text.replace("\n", "\\n")


def coded(code: Int32, message: String, hint: String = "") -> String:
    """The text `fail` raises: "<CODE>: <message>", then "\\nhint: <hint>" when there is one (newlines in either escaped)."""
    var s = code_name(code) + ": " + one_line(message)
    if hint.byte_length() > 0:
        s += HINT_MARK + one_line(hint)
    return s^


def fail(code: Int32, message: String, hint: String = "") -> Error:
    """The error to raise for a failure with status `code` (`raise fail(OMX_E_IO, "...")`)."""
    return Error(coded(code, message, hint))


def budget_fail(message: String, needed: Int, available: Int, max_frames: Int, hint: String = "") -> Error:
    """An OMX_E_BUDGET refusal carrying its numbers: bytes the call needs, bytes that can be used now, and how many frames
    of this size would fit (0 when not even one does). The hint defaults to the obvious fix."""
    var h = hint
    if h.byte_length() == 0:
        h = budget_hint(max_frames)
    return Error(coded(OMX_E_BUDGET, message, h) + BUDGET_MARK + String(needed) + " " + String(available) + " " +
                 String(max_frames))


def budget_hint(max_frames: Int) -> String:
    if max_frames > 0:
        return "ask for at most " + String(max_frames) + " frames a call (or free GPU memory)"
    return "not even one frame fits now: free GPU memory (other processes), or decode on another GPU"


def _prefix_end(m: String) -> Int:
    """The byte after "<CODE>: " when `m` starts with a status name, else -1."""
    if not m.startswith("OMX_E_"):
        return -1
    var colon = m.find(": ").or_else(-1)
    if colon < 0:
        return -1
    var name = String(m[byte=:colon])
    for c in range(Int(OMX_E_LAST), 0):
        if code_name(Int32(c)) == name:
            return colon + 2
    return -1


def _code_named(name: String) -> Int32:
    for c in range(Int(OMX_E_LAST), 0):
        if code_name(Int32(c)) == name:
            return Int32(c)
    return OMX_OK


def code_of(e: Error) -> Int32:
    """The status `e` was raised with (`fail`), or OMX_OK when it carries none."""
    var m = String(e)
    var end = _prefix_end(m)
    if end < 0:
        return OMX_OK
    return _code_named(String(m[byte=:end - 2]))


def within(e: Error, context: String) -> Error:
    """`e` with `context` written before its message, its code (and hint) kept: `within(e, "`info.json`: ")`."""
    var m = String(e)
    var end = _prefix_end(m)
    if end < 0:
        return Error(context + m)
    return Error(String(m[byte=:end]) + one_line(context) + String(m[byte=end:]))


@fieldwise_init
struct Failure(Copyable, Movable):
    """An error taken apart for the C boundary: its status, its message without the code, its hint ("" without one), and
    for OMX_E_BUDGET the numbers (-1 otherwise)."""
    var code: Int32
    var message: String
    var hint: String
    var needed: Int
    var available: Int
    var max_frames: Int


def failure(e: Error, default: Int32) -> Failure:
    """`e`'s status from its prefix, or `default` when it has none (an error of the shared engine below robot/)."""
    var m = String(e)
    var end = _prefix_end(m)
    if end < 0:
        return Failure(default, m, String(), -1, -1, -1)
    var code = _code_named(String(m[byte=:end - 2]))
    var rest = String(m[byte=end:])
    var needed = -1
    var available = -1
    var max_frames = -1
    var b = rest.rfind(BUDGET_MARK).or_else(-1) if code == OMX_E_BUDGET else -1
    if b >= 0:
        var nums = String(rest[byte=b + BUDGET_MARK.byte_length():]).split(" ")
        var head = String(rest[byte=:b])
        rest = head^
        if len(nums) == 3:
            try:
                needed = Int(String(nums[0]))
                available = Int(String(nums[1]))
                max_frames = Int(String(nums[2]))
            except:
                pass
    var hint = String()
    var h = rest.rfind(HINT_MARK).or_else(-1)
    if h >= 0:
        hint = String(rest[byte=h + HINT_MARK.byte_length():])
        var body = String(rest[byte=:h])
        rest = body^
    return Failure(code, rest^, hint^, needed, available, max_frames)


# The SQL engine's own refusals of a feature it does not have yet, and its no-GPU errors, by how the engine starts them. Only
# the start counts: a message that quotes the user's SQL (a CAST error names the expression) can hold any words after it.
def _sql_unsupported_starts() -> List[String]:
    var s = List[String]()
    s.append("join: a side of 2^31 rows")
    s.append("a LEFT join on keys too wide")
    s.append("the tables are not all reached by equalities")
    s.append("nearest-k per group: GROUP BY a DECIMAL")
    s.append("sum(...) OVER is not supported")
    s.append("avg(...) OVER is not supported")
    s.append("this aggregate is not supported")
    s.append("plan node kind ")
    s.append("`//` on a FLOAT is not supported")
    s.append("`%` on a FLOAT is not supported")
    s.append("`//` and `%` on a FLOAT are not supported")
    s.append("compression codec ")
    s.append("a Parquet column chunk lives in another file")
    s.append("zstd: dictionaries are not supported")
    return s^


def _sql_no_gpu_starts() -> List[String]:
    var s = List[String]()
    s.append("no GPU on this build")
    s.append("DeviceTable: no GPU found")
    s.append("device GPU: no GPU found")
    return s^


def sql_failure(e: Error) -> Error:
    """An error from running a query, coded: the SQL front end's refusals ("SQL error at line L, column C: ...", shared with
    `mx sql`) are OMX_E_ARG; the engine's refusal of a feature it does not have yet OMX_E_UNSUPPORTED and no GPU when one was
    asked for OMX_E_NO_GPU, each known by how the engine starts that message (`_sql_*_starts`), never by words anywhere in
    it; an error that already has a code keeps it; anything else is OMX_E_FAILED. The SQL engine's messages are pinned by
    its own tests, so they get their code here rather than at each raise."""
    var m = String(e)
    if _prefix_end(m) >= 0:
        return Error(m)
    if m.startswith("SQL error at line "):
        return fail(OMX_E_ARG, m)
    for start in _sql_unsupported_starts():
        if m.startswith(start):
            return fail(OMX_E_UNSUPPORTED, m)
    for start in _sql_no_gpu_starts():
        if m.startswith(start):
            return fail(OMX_E_NO_GPU, m)
    return fail(OMX_E_FAILED, m)
