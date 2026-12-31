"""Native ROS 2 `.mcap` reader and shredder (F-250; docs/briefs/robotics-gpu-v2.md).

    var probe = probe_mcap(path)                              # 95 for an .mcap file or a folder of .mcap bags, else 0
    var topic_r = read_mcap_topic(path, "/joint_states")      # (Table with TIMESTAMP[ns] + VECTOR columns, chunks_total, chunks_read)
    var ds = open_mcap(path, options_json)                    # aligns multi-rate topics onto a spine via F-249 ASOF JOIN

Container layout (MCAP v0, magic `\\x89MCAP0\\r\\n` at byte 0 and `size - 8`):
  - Summary-first in place: reads the 29-byte Footer (`0x02`) at `size - 37`, verifies `summary_crc32` (IEEE CRC-32) when
    non-zero, and parses `Schema` (`0x03`), `Channel` (`0x04`), `ChunkIndex` (`0x08`) and `Metadata` (`0x0C`) from the
    Summary section without touching unindexed chunk pages (`MappedFile`, virtual memory only). Falls back to a streaming scan
    when `summary_start == 0`.
  - Chunk & `MessageIndex` (`0x07`) pruning: skips chunks disjoint from `[start_ns, end_ns)`, skips chunks whose indexed
    channel map omits the requested topic(s), and checks per-channel `MessageIndex` `(log_time, offset)` records before
    decompressing `zstd` (`codec.zstd_decompress`) or reading uncompressed chunk payloads (`uncompressed_crc32` verified).
  - Shredders: ROS 2 CDR (`XCDR1` LE/BE `0x0001`/`0x0000`, `XCDR2` LE/BE `0x0007`/`0x0006`) and `json` encodings for
    `sensor_msgs/JointState`, `sensor_msgs/Imu`, `geometry_msgs/Twist`, `geometry_msgs/TwistStamped`,
    `sensor_msgs/CompressedImage`, and `std_msgs/String`.
"""
from omxcore.fdio import fd_of
from omxcore.addr import ptr_at
from std.collections import Dict
from std.os import listdir
from std.os.path import isdir, isfile, islink, realpath
from std.time import perf_counter_ns
from std.memory import Pointer
from omxcore.table import Table, SharedTable, INT, FLOAT, TEXT, VECTOR, VECTOR_MAX_DIM, TIMESTAMP, TS_UTC, F32_COLUMN, take_rows
from omxcore.asof import AsofSpec, asof_join, parse_asof_direction, ASOF_BACKWARD
from omxcore.codec import zstd_decompress
from omxcore.mapped import MappedFile, file_seek
from omxcore.query import CPU
from ..dataset import Dataset
from omxcore.trust import FileTrust, close_quietly
from omxcore.json import parse_json, JsonDoc, json_string, J_OBJ, J_ARR, J_STR, J_NUM, J_BOOL
from omxcore.errors import fail, within, OMX_E_ARG, OMX_E_IO, OMX_E_FORMAT, OMX_E_UNSUPPORTED


comptime _OP_HEADER: UInt8 = 0x01
comptime _OP_FOOTER: UInt8 = 0x02
comptime _OP_SCHEMA: UInt8 = 0x03
comptime _OP_CHANNEL: UInt8 = 0x04
comptime _OP_MESSAGE: UInt8 = 0x05
comptime _OP_CHUNK: UInt8 = 0x06
comptime _OP_MESSAGE_INDEX: UInt8 = 0x07
comptime _OP_CHUNK_INDEX: UInt8 = 0x08
comptime _OP_METADATA: UInt8 = 0x0C
comptime _OP_METADATA_INDEX: UInt8 = 0x0D
comptime _OP_DATA_END: UInt8 = 0x0F

comptime _MAX_CHUNK_BYTES = 512 * 1024 * 1024      # 512 MiB cap per uncompressed MCAP chunk
comptime _MAX_BAG_FILES = 100_000
comptime _MAX_TICKS_PER_BAG = 10_000_000           # cap uniform fps grid ticks per bag to prevent unbounded allocation

comptime _SCH_NONE = 0
comptime _SCH_JOINT_STATE = 1
comptime _SCH_IMU = 2
comptime _SCH_TWIST = 3
comptime _SCH_TWIST_STAMPED = 4
comptime _SCH_COMPRESSED_IMAGE = 5
comptime _SCH_STRING = 6

comptime _U8P = Pointer[UInt8, ImmutAnyOrigin]


# ── binary, UTF-8 & IEEE CRC-32 helpers ──────────────────────────────────────────────────────────────────────────

@always_inline
def _b(addr: Int, ofs: Int) -> UInt8:
    return ptr_at[_U8P](addr + ofs)[]


@always_inline
def _u16_le(addr: Int, ofs: Int) -> Int:
    var p = ptr_at[_U8P](addr + ofs)
    return Int(p[0]) | (Int(p[1]) << 8)


@always_inline
def _u32_le(addr: Int, ofs: Int) -> UInt32:
    var p = ptr_at[_U8P](addr + ofs)
    return UInt32(p[0]) | (UInt32(p[1]) << 8) | (UInt32(p[2]) << 16) | (UInt32(p[3]) << 24)


@always_inline
def _u32_be(addr: Int, ofs: Int) -> UInt32:
    var p = ptr_at[_U8P](addr + ofs)
    return (UInt32(p[0]) << 24) | (UInt32(p[1]) << 16) | (UInt32(p[2]) << 8) | UInt32(p[3])


@always_inline
def _u64_le(addr: Int, ofs: Int) -> UInt64:
    return UInt64(_u32_le(addr, ofs)) | (UInt64(_u32_le(addr, ofs + 4)) << 32)


@always_inline
def _u64_be(addr: Int, ofs: Int) -> UInt64:
    return (UInt64(_u32_be(addr, ofs)) << 32) | UInt64(_u32_be(addr, ofs + 4))


def _crc32(addr: Int, length: Int) -> UInt32:
    """IEEE 802.3 CRC-32 (`0xEDB88320`) over `length` bytes at `addr`."""
    var table = List[UInt32](length=256, fill=0)
    for i in range(256):
        var c = UInt32(i)
        for _ in range(8):
            if (c & 1) != 0:
                c = (c >> 1) ^ UInt32(0xEDB88320)
            else:
                c >>= 1
        table[i] = c
    var p = ptr_at[_U8P](addr)
    var crc = UInt32(0xFFFFFFFF)
    for i in range(length):
        crc = table[Int((crc ^ UInt32(p[i])) & 0xFF)] ^ (crc >> 8)
    _ = table^
    return crc ^ UInt32(0xFFFFFFFF)


def _check_utf8_no_nul(addr: Int, ofs: Int, length: Int, what: String) raises -> String:
    """Validates UTF-8 with no NUL bytes over `[ofs, ofs + length)` and returns a `String`."""
    if length == 0:
        return String()
    var p = ptr_at[_U8P](addr + ofs)
    var i = 0
    while i < length:
        var b0 = Int(p[i])
        if b0 == 0:
            raise fail(OMX_E_FORMAT, what + ": string contains an embedded NUL byte")
        if b0 < 0x80:
            i += 1
        elif 0xC2 <= b0 <= 0xDF:
            if i + 1 >= length or (Int(p[i + 1]) & 0xC0) != 0x80:
                raise fail(OMX_E_FORMAT, what + ": invalid UTF-8 byte sequence")
            i += 2
        elif 0xE0 <= b0 <= 0xEF:
            if i + 2 >= length:
                raise fail(OMX_E_FORMAT, what + ": truncated UTF-8 byte sequence")
            var b1 = Int(p[i + 1])
            var b2 = Int(p[i + 2])
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80:
                raise fail(OMX_E_FORMAT, what + ": invalid UTF-8 byte sequence")
            if (b0 == 0xE0 and b1 < 0xA0) or (b0 == 0xED and b1 >= 0xA0):
                raise fail(OMX_E_FORMAT, what + ": invalid UTF-8 surrogate or overlong sequence")
            i += 3
        elif 0xF0 <= b0 <= 0xF4:
            if i + 3 >= length:
                raise fail(OMX_E_FORMAT, what + ": truncated UTF-8 byte sequence")
            var b1 = Int(p[i + 1])
            var b2 = Int(p[i + 2])
            var b3 = Int(p[i + 3])
            if (b1 & 0xC0) != 0x80 or (b2 & 0xC0) != 0x80 or (b3 & 0xC0) != 0x80:
                raise fail(OMX_E_FORMAT, what + ": invalid UTF-8 byte sequence")
            if (b0 == 0xF0 and b1 < 0x90) or (b0 == 0xF4 and b1 >= 0x90):
                raise fail(OMX_E_FORMAT, what + ": invalid UTF-8 codepoint")
            i += 4
        else:
            raise fail(OMX_E_FORMAT, what + ": invalid UTF-8 leading byte")
    return String(unsafe_from_utf8=Span[UInt8, ImmutAnyOrigin](unsafe_ptr=p, length=length))


def _mcap_str(addr: Int, mut pos: Int, end: Int, what: String) raises -> String:
    if pos + 4 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated string length")
    var slen = Int(_u32_le(addr, pos))
    pos += 4
    if slen < 0 or pos + slen > end:
        raise fail(OMX_E_FORMAT, what + ": string length " + String(slen) + " exceeds record bounds")
    var s = _check_utf8_no_nul(addr, pos, slen, what)
    pos += slen
    return s^


def _has_magic_at(addr: Int, ofs: Int) -> Bool:
    var p = ptr_at[_U8P](addr + ofs)
    return (p[0] == 0x89 and p[1] == 0x4D and p[2] == 0x43 and p[3] == 0x41 and
            p[4] == 0x50 and p[5] == 0x30 and p[6] == 0x0D and p[7] == 0x0A)


def _file_starts_with_mcap_magic(path: String) -> Bool:
    if islink(path) or not isfile(path):
        return False
    try:
        var f = open(path, "r")
        var b = f.read_bytes(8)
        f^.close()
        if len(b) < 8:
            return False
        return (b[0] == 0x89 and b[1] == 0x4D and b[2] == 0x43 and b[3] == 0x41 and
                b[4] == 0x50 and b[5] == 0x30 and b[6] == 0x0D and b[7] == 0x0A)
    except:
        return False


def probe_mcap(path: String) -> Int:
    """Scores `95` when `path` is an MCAP v0 file (magic `\\x89MCAP0\\r\\n`) or a folder (without `meta/info.json`) holding `.mcap` bags."""
    if islink(path):
        return 95 if path.endswith(".mcap") else 0
    if isfile(path):
        return 95 if _file_starts_with_mcap_magic(path) else 0
    if not isdir(path) or isfile(path + "/meta/info.json"):
        return 0
    try:
        for name in listdir(path):
            var sub = path + "/" + name
            if name.endswith(".mcap") and (islink(sub) or _file_starts_with_mcap_magic(sub)):
                return 95
            if isdir(sub) and not islink(sub):
                for subname in listdir(sub):
                    var p2 = sub + "/" + subname
                    if subname.endswith(".mcap") and (islink(p2) or _file_starts_with_mcap_magic(p2)):
                        return 95
    except:
        return 0
    return 0


# ── MCAP container structures ────────────────────────────────────────────────────────────────────────────────────

struct _SchemaInfo(Copyable, Movable):
    var id: Int
    var name: String
    var encoding: String
    var kind: Int

    def __init__(out self, id: Int, name: String, encoding: String, kind: Int):
        self.id = id
        self.name = name
        self.encoding = encoding
        self.kind = kind


struct _ChannelInfo(Copyable, Movable):
    var id: Int
    var schema_id: Int
    var topic: String
    var message_encoding: String

    def __init__(out self, id: Int, schema_id: Int, topic: String, message_encoding: String):
        self.id = id
        self.schema_id = schema_id
        self.topic = topic
        self.message_encoding = message_encoding


struct _ChunkIdx(Copyable, Movable):
    var start_time: UInt64
    var end_time: UInt64
    var chunk_offset: Int
    var chunk_length: Int
    var msg_idx_channels: List[Int]
    var msg_idx_offsets: List[Int]
    var msg_idx_length: Int
    var compression: String
    var compressed_size: Int
    var uncompressed_size: Int

    def __init__(out self):
        self.start_time = 0
        self.end_time = 0
        self.chunk_offset = 0
        self.chunk_length = 0
        self.msg_idx_channels = List[Int]()
        self.msg_idx_offsets = List[Int]()
        self.msg_idx_length = 0
        self.compression = String()
        self.compressed_size = 0
        self.uncompressed_size = 0


struct _McapSummary(Movable):
    var profile: String
    var library: String
    var header_end: Int
    var footer_pos: Int
    var summary_start: Int
    var schemas: Dict[Int, _SchemaInfo]
    var channels: Dict[Int, _ChannelInfo]
    var channel_order: List[Int]
    var chunk_indexes: List[_ChunkIdx]
    var meta_robot: String
    var meta_task: String

    def __init__(out self):
        self.profile = String()
        self.library = String()
        self.header_end = 0
        self.footer_pos = 0
        self.summary_start = 0
        self.schemas = Dict[Int, _SchemaInfo]()
        self.channels = Dict[Int, _ChannelInfo]()
        self.channel_order = List[Int]()
        self.chunk_indexes = List[_ChunkIdx]()
        self.meta_robot = String()
        self.meta_task = String()


def _canon_schema_kind(name: String) -> Int:
    if name == "sensor_msgs/msg/JointState" or name == "sensor_msgs/JointState":
        return _SCH_JOINT_STATE
    if name == "sensor_msgs/msg/Imu" or name == "sensor_msgs/Imu":
        return _SCH_IMU
    if name == "geometry_msgs/msg/Twist" or name == "geometry_msgs/Twist":
        return _SCH_TWIST
    if name == "geometry_msgs/msg/TwistStamped" or name == "geometry_msgs/TwistStamped":
        return _SCH_TWIST_STAMPED
    if name == "sensor_msgs/msg/CompressedImage" or name == "sensor_msgs/CompressedImage":
        return _SCH_COMPRESSED_IMAGE
    if name == "std_msgs/msg/String" or name == "std_msgs/String":
        return _SCH_STRING
    return _SCH_NONE


def _check_time_u64(t: UInt64, what: String) raises -> Int64:
    if t > UInt64(Int64.MAX):
        raise fail(OMX_E_FORMAT, what + ": nanosecond timestamp " + String(t) + " overflows signed int64")
    return Int64(t)


def _parse_schema_rec(addr: Int, body: Int, end: Int, mut sum: _McapSummary, what: String) raises:
    if body + 2 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated Schema record")
    var sid = _u16_le(addr, body)
    if sid == 0:
        raise fail(OMX_E_FORMAT, what + ": Schema id 0 is invalid in MCAP")
    var p = body + 2
    var name = _mcap_str(addr, p, end, what)
    var enc = _mcap_str(addr, p, end, what)
    if p + 4 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated Schema data length")
    var dlen = Int(_u32_le(addr, p))
    p += 4
    if dlen < 0 or p + dlen != end:
        raise fail(OMX_E_FORMAT, what + ": Schema data length disagrees with record length")
    sum.schemas[sid] = _SchemaInfo(sid, name, enc, _canon_schema_kind(name))


def _parse_channel_rec(addr: Int, body: Int, end: Int, mut sum: _McapSummary, what: String) raises:
    if body + 4 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated Channel record")
    var cid = _u16_le(addr, body)
    var sid = _u16_le(addr, body + 2)
    var p = body + 4
    var topic = _mcap_str(addr, p, end, what)
    var menc = _mcap_str(addr, p, end, what)
    if p + 4 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated Channel metadata length")
    var mlen = Int(_u32_le(addr, p))
    p += 4
    if mlen < 0 or p + mlen != end:
        raise fail(OMX_E_FORMAT, what + ": Channel metadata length disagrees with record length")
    var mend = p + mlen
    while p < mend:
        _ = _mcap_str(addr, p, mend, what)
        _ = _mcap_str(addr, p, mend, what)
    if cid not in sum.channels:
        sum.channel_order.append(cid)
    sum.channels[cid] = _ChannelInfo(cid, sid, topic, menc)


def _parse_metadata_rec(addr: Int, body: Int, end: Int, mut sum: _McapSummary, what: String) raises:
    var p = body
    var mname = _mcap_str(addr, p, end, what)
    if p + 4 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated Metadata map length")
    var mlen = Int(_u32_le(addr, p))
    p += 4
    if mlen < 0 or p + mlen != end:
        raise fail(OMX_E_FORMAT, what + ": Metadata map length disagrees with record length")
    var mend = p + mlen
    while p < mend:
        var k = _mcap_str(addr, p, mend, what)
        var v = _mcap_str(addr, p, mend, what)
        if (mname == "omxcore" or mname == "lerobot" or mname == "robot_info") or sum.meta_robot.byte_length() == 0:
            if k == "robot_type" or k == "robot":
                sum.meta_robot = v
        if (mname == "omxcore" or mname == "lerobot" or mname == "robot_info") or sum.meta_task.byte_length() == 0:
            if k == "task" or k == "instruction":
                sum.meta_task = v


def _parse_metadata_index_rec(addr: Int, body: Int, end: Int, data_limit: Int, mut sum: _McapSummary, what: String) raises:
    """Follows a Summary `MetadataIndex` (`0x0D`) record `(offset: u64, length: u64, name: str)` to its `Metadata` (`0x0C`) in Data."""
    if body + 20 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated MetadataIndex record")
    var m_ofs_u = _u64_le(addr, body)
    var m_len_u = _u64_le(addr, body + 8)
    var p = body + 16
    _ = _mcap_str(addr, p, end, what)
    if p != end:
        raise fail(OMX_E_FORMAT, what + ": MetadataIndex record has trailing bytes")
    if m_len_u < 9 or m_ofs_u > UInt64(data_limit) or m_len_u > UInt64(data_limit) or Int(m_ofs_u) < sum.header_end or Int(m_ofs_u) + Int(m_len_u) > data_limit:
        raise fail(OMX_E_FORMAT, what + ": MetadataIndex span [" + String(m_ofs_u) + ", +" + String(m_len_u) + ") is outside the Data section")
    var m_ofs = Int(m_ofs_u)
    var m_len = Int(m_len_u)
    if _b(addr, m_ofs) != _OP_METADATA:
        raise fail(OMX_E_FORMAT, what + ": MetadataIndex points to opcode " + String(Int(_b(addr, m_ofs))) + " instead of Metadata (0x0C)")
    var rec_len_u = _u64_le(addr, m_ofs + 1)
    if rec_len_u != UInt64(m_len - 9):
        raise fail(OMX_E_FORMAT, what + ": MetadataIndex length disagrees with target Metadata record length")
    _parse_metadata_rec(addr, m_ofs + 9, m_ofs + m_len, sum, what)


def _scan_defs_in_buf(addr: Int, start: Int, end: Int, mut sum: _McapSummary, what: String) raises:
    """Scans uncompressed chunk bytes for `Schema` (`0x03`) and `Channel` (`0x04`) records in unindexed streaming MCAP bags."""
    var pos = start
    while pos < end:
        if pos + 9 > end:
            raise fail(OMX_E_FORMAT, what + ": truncated record header inside MCAP chunk")
        var op = _b(addr, pos)
        var rlen_u = _u64_le(addr, pos + 1)
        if rlen_u > UInt64(end - (pos + 9)):
            raise fail(OMX_E_FORMAT, what + ": record length overflows MCAP chunk bounds")
        var body = pos + 9
        var rend = body + Int(rlen_u)
        if op == _OP_SCHEMA:
            _parse_schema_rec(addr, body, rend, sum, what)
        elif op == _OP_CHANNEL:
            _parse_channel_rec(addr, body, rend, sum, what)
        pos = rend


def _discover_chunk_defs(addr: Int, chunk_ofs: Int, limit: Int, mut sum: _McapSummary, what: String) raises:
    """Extracts `Schema`/`Channel` definitions from a `Chunk` (`0x06`) when `summary_start == 0`."""
    var rlen_u = _u64_le(addr, chunk_ofs + 1)
    if rlen_u < 40 or rlen_u > UInt64(limit - (chunk_ofs + 9)):
        raise fail(OMX_E_FORMAT, what + ": MCAP Chunk record at offset " + String(chunk_ofs) + " overflows file bounds")
    var body = chunk_ofs + 9
    var rend = body + Int(rlen_u)
    var uncomp_u = _u64_le(addr, body + 16)
    var uncomp_crc = _u32_le(addr, body + 24)
    var p = body + 28
    var comp = _mcap_str(addr, p, rend, what + " Chunk")
    if p + 8 > rend:
        raise fail(OMX_E_FORMAT, what + ": truncated MCAP Chunk records length")
    var rec_bytes_u = _u64_le(addr, p)
    p += 8
    if rec_bytes_u != UInt64(rend - p):
        raise fail(OMX_E_FORMAT, what + ": MCAP Chunk records length disagrees with record end")
    if uncomp_u == 0:
        return
    if uncomp_u > UInt64(_MAX_CHUNK_BYTES):
        raise fail(OMX_E_FORMAT, what + ": MCAP Chunk uncompressed_size " + String(uncomp_u) + " exceeds 512 MiB cap")
    var uncomp_len = Int(uncomp_u)
    var comp_len = Int(rec_bytes_u)
    if comp == "" or comp == "none":
        if comp_len != uncomp_len:
            raise fail(OMX_E_FORMAT, what + ": uncompressed MCAP Chunk has records length " + String(comp_len) + " != uncompressed_size " + String(uncomp_len))
        if uncomp_crc != 0 and _crc32(addr + p, uncomp_len) != uncomp_crc:
            raise fail(OMX_E_FORMAT, what + ": MCAP Chunk CRC-32 mismatch")
        _scan_defs_in_buf(addr, p, p + uncomp_len, sum, what)
        return
    if comp == "zstd":
        var decomp = List[UInt8]()
        try:
            decomp = zstd_decompress(addr + p, comp_len, uncomp_len)
        except e:
            raise fail(OMX_E_FORMAT, what + ": MCAP zstd chunk decompression failed: " + String(e))
        if len(decomp) != uncomp_len:
            raise fail(OMX_E_FORMAT, what + ": MCAP zstd chunk decompressed to " + String(len(decomp)) + " bytes, expected " + String(uncomp_len))
        var d_addr = Int(decomp.unsafe_ptr())
        if uncomp_crc != 0 and _crc32(d_addr, uncomp_len) != uncomp_crc:
            _ = decomp^
            raise fail(OMX_E_FORMAT, what + ": MCAP Chunk CRC-32 mismatch after zstd decode")
        try:
            _scan_defs_in_buf(d_addr, 0, uncomp_len, sum, what)
        except err:
            _ = decomp^
            raise err^
        _ = decomp^
        return
    raise fail(OMX_E_UNSUPPORTED, what + ": MCAP chunk compression `" + comp + "` is not supported (supported: uncompressed, `zstd`)",
               hint="re-write the MCAP with `zstd` or uncompressed chunks (`mcap compress --compression zstd`)")


def _parse_chunk_index_rec(addr: Int, body: Int, end: Int, data_limit: Int, mut sum: _McapSummary, what: String) raises:
    if body + 36 > end:
        raise fail(OMX_E_FORMAT, what + ": truncated ChunkIndex record")
    var ci = _ChunkIdx()
    ci.start_time = _u64_le(addr, body)
    ci.end_time = _u64_le(addr, body + 8)
    var c_ofs = _u64_le(addr, body + 16)
    var c_len = _u64_le(addr, body + 24)
    if c_ofs > UInt64(data_limit) or c_len > UInt64(data_limit) or Int(c_ofs) < sum.header_end or Int(c_ofs) + Int(c_len) > data_limit:
        raise fail(OMX_E_FORMAT, what + ": ChunkIndex chunk span [" + String(c_ofs) + ", +" + String(c_len) + ") is outside the Data section")
    ci.chunk_offset = Int(c_ofs)
    ci.chunk_length = Int(c_len)
    var map_bytes = Int(_u32_le(addr, body + 32))
    var p = body + 36
    if map_bytes < 0 or map_bytes % 10 != 0 or p + map_bytes + 8 > end:
        raise fail(OMX_E_FORMAT, what + ": invalid ChunkIndex message_index_offsets table")
    var n_pairs = map_bytes // 10
    for _ in range(n_pairs):
        var ch_id = _u16_le(addr, p)
        var mi_ofs = _u64_le(addr, p + 2)
        if mi_ofs > UInt64(data_limit):
            raise fail(OMX_E_FORMAT, what + ": ChunkIndex message_index offset is outside the Data section")
        ci.msg_idx_channels.append(ch_id)
        ci.msg_idx_offsets.append(Int(mi_ofs))
        p += 10
    var mi_len = _u64_le(addr, p)
    p += 8
    if mi_len > UInt64(data_limit) or ci.chunk_offset + ci.chunk_length + Int(mi_len) > data_limit:
        raise fail(OMX_E_FORMAT, what + ": ChunkIndex message_index_length exceeds the Data section")
    ci.msg_idx_length = Int(mi_len)
    ci.compression = _mcap_str(addr, p, end, what)
    if p + 16 != end:
        raise fail(OMX_E_FORMAT, what + ": ChunkIndex trailing sizes do not match record length")
    var comp_sz = _u64_le(addr, p)
    var uncomp_sz = _u64_le(addr, p + 8)
    if uncomp_sz > UInt64(_MAX_CHUNK_BYTES):
        raise fail(OMX_E_FORMAT, what + ": ChunkIndex uncompressed_size " + String(uncomp_sz) + " exceeds 512 MiB cap")
    ci.compressed_size = Int(comp_sz)
    ci.uncompressed_size = Int(uncomp_sz)
    sum.chunk_indexes.append(ci^)


def _check_magic_or_version(addr: Int, ofs: Int, path: String, where_name: String) raises:
    if _has_magic_at(addr, ofs):
        return
    var p = ptr_at[_U8P](addr + ofs)
    if p[0] == 0x89 and p[1] == 0x4D and p[2] == 0x43 and p[3] == 0x41 and p[4] == 0x50 and p[6] == 0x0D and p[7] == 0x0A:
        raise fail(OMX_E_UNSUPPORTED, "`" + path + "`: MCAP spec major byte `" + String(Int(p[5])) + "` at " + where_name + " is not supported (MCAP v0 `0` only)")
    raise fail(OMX_E_FORMAT, "`" + path + "` is not a valid MCAP v0 file (bad " + where_name + " magic)")


def _read_summary_in_place(addr: Int, size: Int, path: String) raises -> _McapSummary:
    """Validates MCAP magic, Header, Footer and `summary_crc32`, and parses the Summary section in place."""
    var what = "`" + path + "`"
    if size < 62:
        if size >= 8:
            _check_magic_or_version(addr, 0, path, "header")
            raise fail(OMX_E_FORMAT, what + ": truncated MCAP file (" + String(size) + " bytes)")
        raise fail(OMX_E_FORMAT, what + " is not an MCAP file (only " + String(size) + " bytes)")
    _check_magic_or_version(addr, 0, path, "header")
    _check_magic_or_version(addr, size - 8, path, "footer")

    # Header record at offset 8
    if _b(addr, 8) != _OP_HEADER:
        raise fail(OMX_E_FORMAT, what + ": expected MCAP Header record (0x01) at offset 8, got opcode " + String(Int(_b(addr, 8))))
    var hdr_len_u = _u64_le(addr, 9)
    var footer_pos = size - 37
    if hdr_len_u > UInt64(footer_pos - 17):
        raise fail(OMX_E_FORMAT, what + ": MCAP Header record length overflows file size")
    var hdr_end = 17 + Int(hdr_len_u)
    var hp = 17
    var sum = _McapSummary()
    sum.profile = _mcap_str(addr, hp, hdr_end, what + " Header")
    sum.library = _mcap_str(addr, hp, hdr_end, what + " Header")
    if hp != hdr_end:
        raise fail(OMX_E_FORMAT, what + ": MCAP Header record has trailing bytes")
    sum.header_end = hdr_end
    sum.footer_pos = footer_pos

    # Footer record at size - 37
    if _b(addr, footer_pos) != _OP_FOOTER:
        raise fail(OMX_E_FORMAT, what + ": expected MCAP Footer record (0x02) at offset " + String(footer_pos))
    if _u64_le(addr, footer_pos + 1) != 20:
        raise fail(OMX_E_FORMAT, what + ": MCAP Footer record length must be 20, got " + String(_u64_le(addr, footer_pos + 1)))
    var sum_start_u = _u64_le(addr, footer_pos + 9)
    var sum_ofs_u = _u64_le(addr, footer_pos + 17)
    var sum_crc = _u32_le(addr, footer_pos + 25)

    if sum_start_u != 0:
        if sum_start_u < UInt64(hdr_end) or sum_start_u > UInt64(footer_pos):
            raise fail(OMX_E_FORMAT, what + ": MCAP Footer summary_start " + String(sum_start_u) + " is outside [" + String(hdr_end) + ", " + String(footer_pos) + "]")
        sum.summary_start = Int(sum_start_u)
    var crc_begin = sum.summary_start if sum.summary_start != 0 else footer_pos
    if sum_ofs_u != 0:
        if sum_ofs_u < UInt64(crc_begin) or sum_ofs_u > UInt64(footer_pos):
            raise fail(OMX_E_FORMAT, what + ": MCAP Footer summary_offset_start " + String(sum_ofs_u) + " is outside Summary bounds")
    if sum_crc != 0:
        var got_crc = _crc32(addr + crc_begin, (size - 12) - crc_begin)
        if got_crc != sum_crc:
            raise fail(OMX_E_FORMAT, what + ": MCAP summary CRC-32 mismatch (expected " + String(sum_crc) + ", computed " + String(got_crc) + ")")

    if sum.summary_start != 0:
        var sum_end = Int(sum_ofs_u) if sum_ofs_u != 0 else footer_pos
        var pos = sum.summary_start
        while pos < sum_end:
            if pos + 9 > sum_end:
                raise fail(OMX_E_FORMAT, what + ": truncated record header in MCAP Summary section")
            var op = _b(addr, pos)
            var rlen_u = _u64_le(addr, pos + 1)
            if rlen_u > UInt64(sum_end - (pos + 9)):
                raise fail(OMX_E_FORMAT, what + ": record in MCAP Summary overflows section bounds")
            var body = pos + 9
            var rend = body + Int(rlen_u)
            if op == _OP_SCHEMA:
                _parse_schema_rec(addr, body, rend, sum, what)
            elif op == _OP_CHANNEL:
                _parse_channel_rec(addr, body, rend, sum, what)
            elif op == _OP_CHUNK_INDEX:
                _parse_chunk_index_rec(addr, body, rend, sum.summary_start, sum, what)
            elif op == _OP_METADATA_INDEX:
                _parse_metadata_index_rec(addr, body, rend, sum.summary_start, sum, what)
            elif op == _OP_METADATA:
                _parse_metadata_rec(addr, body, rend, sum, what)
            pos = rend
    else:
        # Unindexed streaming MCAP: scan Data records (and chunk interiors) for Schema, Channel & Metadata
        var pos = hdr_end
        while pos < footer_pos:
            if pos + 9 > footer_pos:
                raise fail(OMX_E_FORMAT, what + ": truncated record header in MCAP Data section")
            var op = _b(addr, pos)
            var rlen_u = _u64_le(addr, pos + 1)
            if rlen_u > UInt64(footer_pos - (pos + 9)):
                raise fail(OMX_E_FORMAT, what + ": record in MCAP Data section overflows file bounds")
            var body = pos + 9
            var rend = body + Int(rlen_u)
            if op == _OP_SCHEMA:
                _parse_schema_rec(addr, body, rend, sum, what)
            elif op == _OP_CHANNEL:
                _parse_channel_rec(addr, body, rend, sum, what)
            elif op == _OP_METADATA:
                _parse_metadata_rec(addr, body, rend, sum, what)
            elif op == _OP_CHUNK:
                _discover_chunk_defs(addr, pos, footer_pos, sum, what)
            pos = rend
    return sum^


def _message_index_overlaps(addr: Int, ci: _ChunkIdx, want_channels: Dict[Int, Int],
                            has_start: Bool, start_ns: Int64, has_end: Bool, end_ns: Int64, what: String) raises -> Bool:
    """Checks per-channel `MessageIndex` (`0x07`) records after `ci` before decompressing the chunk."""
    var mi_base = ci.chunk_offset + ci.chunk_length
    var mi_limit = mi_base + ci.msg_idx_length
    for i in range(len(ci.msg_idx_channels)):
        var ch_id = ci.msg_idx_channels[i]
        if ch_id not in want_channels:
            continue
        var ofs = ci.msg_idx_offsets[i]
        if ofs < mi_base or ofs + 9 > mi_limit:
            raise fail(OMX_E_FORMAT, what + ": MessageIndex offset " + String(ofs) + " is outside the chunk's MessageIndex region")
        if _b(addr, ofs) != _OP_MESSAGE_INDEX:
            raise fail(OMX_E_FORMAT, what + ": expected MessageIndex record (0x07) at offset " + String(ofs))
        var rlen_u = _u64_le(addr, ofs + 1)
        if rlen_u < 6 or rlen_u > UInt64(mi_limit - (ofs + 9)):
            raise fail(OMX_E_FORMAT, what + ": invalid MessageIndex record length")
        var body = ofs + 9
        var rend = body + Int(rlen_u)
        var rec_ch = _u16_le(addr, body)
        if rec_ch != ch_id:
            raise fail(OMX_E_FORMAT, what + ": MessageIndex channel_id " + String(rec_ch) + " disagrees with ChunkIndex channel_id " + String(ch_id))
        var pairs_len = Int(_u32_le(addr, body + 2))
        if pairs_len < 0 or pairs_len % 16 != 0 or body + 6 + pairs_len != rend:
            raise fail(OMX_E_FORMAT, what + ": invalid MessageIndex records byte length")
        var p = body + 6
        var n_entries = pairs_len // 16
        for _ in range(n_entries):
            var t_ns = _check_time_u64(_u64_le(addr, p), what)
            var u_ofs = _u64_le(addr, p + 8)
            if u_ofs >= UInt64(ci.uncompressed_size):
                raise fail(OMX_E_FORMAT, what + ": MessageIndex uncompressed offset " + String(u_ofs) + " is past chunk uncompressed_size " + String(ci.uncompressed_size))
            if (not has_start or t_ns >= start_ns) and (not has_end or t_ns < end_ns):
                return True
            p += 16
    return False


# ── CDR & JSON robotics message shredders ────────────────────────────────────────────────────────────────────────

struct _Cdr:
    var addr: Int
    var length: Int
    var pos: Int
    var little_endian: Bool
    var max_align: Int
    var what: String

    def __init__(out self, addr: Int, length: Int, what: String) raises:
        if length < 4:
            raise fail(OMX_E_FORMAT, what + ": CDR payload is " + String(length) + " bytes (needs a 4-byte encapsulation header)")
        self.addr = addr
        self.length = length
        self.pos = 4
        self.what = what
        var rep = (Int(_b(addr, 0)) << 8) | Int(_b(addr, 1))
        if rep == 0x0001:
            self.little_endian = True
            self.max_align = 8
        elif rep == 0x0000:
            self.little_endian = False
            self.max_align = 8
        elif rep == 0x0007:
            self.little_endian = True
            self.max_align = 4
        elif rep == 0x0006:
            self.little_endian = False
            self.max_align = 4
        else:
            raise fail(OMX_E_UNSUPPORTED, what + ": unsupported CDR encapsulation identifier " + String(rep) + " (supported: XCDR1/XCDR2 LE/BE)")

    @always_inline
    def align(mut self, n: Int) raises:
        var a = n if n < self.max_align else self.max_align
        if a > 1:
            var rem = (self.pos - 4) % a
            if rem != 0:
                self.pos += a - rem
        if self.pos > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": truncated CDR message during " + String(a) + "-byte alignment")

    @always_inline
    def u32(mut self) raises -> UInt32:
        self.align(4)
        if self.pos + 4 > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": truncated CDR uint32")
        var v = _u32_le(self.addr, self.pos) if self.little_endian else _u32_be(self.addr, self.pos)
        self.pos += 4
        return v

    @always_inline
    def i32(mut self) raises -> Int32:
        var u = Int(self.u32())
        return Int32(u - 0x100000000) if u >= 0x80000000 else Int32(u)

    @always_inline
    def f64(mut self) raises -> Float64:
        self.align(8)
        if self.pos + 8 > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": truncated CDR float64")
        var u = _u64_le(self.addr, self.pos) if self.little_endian else _u64_be(self.addr, self.pos)
        self.pos += 8
        return Float64(from_bits=u)

    def string(mut self) raises -> String:
        var slen = Int(self.u32())
        if slen < 0 or self.pos + slen > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": CDR string length " + String(slen) + " exceeds message bounds")
        if slen == 0:
            return String()
        var text_len = slen - 1 if _b(self.addr, self.pos + slen - 1) == 0 else slen
        var s = _check_utf8_no_nul(self.addr, self.pos, text_len, self.what)
        self.pos += slen
        return s^

    def _peek_u32(self, at: Int) -> Int:
        """The u32 at `at`, -1 past the end."""
        if at < 0 or at + 4 > self.length:
            return -1
        return Int(_u32_le(self.addr, at) if self.little_endian else _u32_be(self.addr, at))

    def _prefix_end(self, at: Int) -> Int:
        """Where a DHEADER at `at` says its sequence ends, -2 when it cannot be one."""
        var n = self._peek_u32(at)
        return at + 4 + n if n >= 4 and at + 4 + n <= self.length else -2

    def _names_end(self, at: Int) -> Int:
        """Where the `sequence<string>` that starts with its count at `at` ends (4-byte alignment), -1 when it does not fit the message."""
        var n = self._peek_u32(at)
        if n < 0 or n > VECTOR_MAX_DIM:
            return -1
        var p = at + 4
        for _ in range(n):
            p = 4 + (p - 4 + 3) // 4 * 4
            var sl = self._peek_u32(p)
            if sl < 0 or p + 4 + sl > self.length:
                return -1
            p += 4 + sl
        return p

    def _joint_walk(self, at: Int, prefix: Int) -> Bool:
        """Whether a JointState's names (count at `at`) and its three float64 sequences end where the message does (a writer may pad it by up
        to 3 bytes); `prefix` is where their DHEADER is, -1 without one."""
        var p = self._names_end(at)
        if p < 0 or (prefix >= 0 and p != self._prefix_end(prefix)):
            return False
        for _ in range(3):
            p = 4 + (p - 4 + 3) // 4 * 4
            var n = self._peek_u32(p)
            if n < 0 or n > VECTOR_MAX_DIM or p + 4 + 8 * n > self.length:
                return False
            p += 4 + 8 * n
        return self.length - p < 4

    def string_seq(mut self) raises -> List[String]:
        """Reads `sequence<string>`, supporting OMG XCDR2's 4-byte `DHEADER` byte-length prefix (`max_align == 4`) as well as plain XCDR1."""
        if self.max_align == 4:
            self.align(4)
            # The standard puts the prefix there; some writers leave it out. Whichever reading walks the whole message to its end is right
            # (the prefix one when both do). When neither does the message is broken, and reading on says how.
            if self._joint_walk(self.pos + 4, self.pos) or not self._joint_walk(self.pos, -1):
                if self._names_end(self.pos + 4) == self._prefix_end(self.pos):
                    self.pos += 4                     # consume the DHEADER
        var n_names = Int(self.u32())
        if n_names < 0 or n_names > VECTOR_MAX_DIM:
            raise fail(OMX_E_FORMAT, self.what + ": JointState name count " + String(n_names) + " is out of range")
        var out = List[String](capacity=n_names)
        for _ in range(n_names):
            out.append(self.string())
        return out^

    def header(mut self) raises -> Tuple[Int64, String]:
        var sec_u = self.u32()
        var sec = Int64(Int(sec_u) - (1 << 32) if Int(sec_u) >= (1 << 31) else Int(sec_u))
        var nsec = Int64(self.u32())
        var fid = self.string()
        return (_checked_stamp_ns(sec, nsec, self.what), fid^)

    def seq_f32_from_f64(mut self) raises -> List[Float32]:
        var count = Int(self.u32())
        if count < 0 or count > VECTOR_MAX_DIM:
            raise fail(OMX_E_FORMAT, self.what + ": CDR sequence length " + String(count) + " is outside 0 .. " + String(VECTOR_MAX_DIM))
        if count == 0:
            return List[Float32]()
        self.align(8)
        if self.pos + 8 * count > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": truncated CDR float64[" + String(count) + "] sequence")
        var out = List[Float32](capacity=count)
        for _ in range(count):
            var u = _u64_le(self.addr, self.pos) if self.little_endian else _u64_be(self.addr, self.pos)
            self.pos += 8
            out.append(Float32(Float64(from_bits=u)))
        return out^

    def fixed_f32_from_f64(mut self, count: Int) raises -> List[Float32]:
        self.align(8)
        if self.pos + 8 * count > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": truncated CDR fixed float64[" + String(count) + "]")
        var out = List[Float32](capacity=count)
        for _ in range(count):
            var u = _u64_le(self.addr, self.pos) if self.little_endian else _u64_be(self.addr, self.pos)
            self.pos += 8
            out.append(Float32(Float64(from_bits=u)))
        return out^

    def skip_f64(mut self, count: Int) raises:
        self.align(8)
        if self.pos + 8 * count > self.length:
            raise fail(OMX_E_FORMAT, self.what + ": truncated CDR fixed float64[" + String(count) + "]")
        self.pos += 8 * count


def _checked_stamp_ns(sec: Int64, nsec: Int64, what: String) raises -> Int64:
    if nsec < 0 or nsec >= 4_294_967_296:
        raise fail(OMX_E_FORMAT, what + ": header.stamp.nanosec " + String(nsec) + " is out of range")
    if sec < -9_223_372_032 or sec > 9_223_372_032:
        raise fail(OMX_E_FORMAT, what + ": header.stamp.sec " + String(sec) + " overflows int64 nanoseconds")
    return sec * 1_000_000_000 + nsec


def _json_int64(doc: JsonDoc, n: Int) raises -> Int64:
    if n < 0 or doc.kind(n) != J_NUM:
        raise fail(OMX_E_FORMAT, "JSON: expected a number")
    var raw = doc.raw(n)
    var b = raw.as_bytes()
    if len(b) > 0:
        var i = 0
        var neg = False
        if b[0] == 45:
            neg = True
            i = 1
        elif b[0] == 43:
            i = 1
        var digits_only = i < len(b)
        var acc = UInt64(0)
        for k in range(i, len(b)):
            var c = b[k]
            if c < 48 or c > 57:
                digits_only = False
                break
            var d = UInt64(c - 48)
            var lim = UInt64(9223372036854775808) if neg else UInt64(9223372036854775807)
            if acc > (lim - d) // 10:
                digits_only = False
                break
            acc = acc * 10 + d
        if digits_only:
            if neg:
                if acc == UInt64(9223372036854775808):
                    return Int64.MIN
                return -Int64(acc)
            return Int64(acc)
    var f = doc.number(n)
    if not (f >= -9.223372e18 and f < 9.223372e18):
        raise fail(OMX_E_FORMAT, "JSON integer " + raw + " overflows int64")
    return Int64(f)


def _json_header(doc: JsonDoc, obj: Int, what: String) raises -> Tuple[Int64, String]:
    var h = doc.get(obj, "header")
    if h < 0 or doc.kind(h) != J_OBJ:
        return (Int64(0), String())
    var sec = Int64(0)
    var nsec = Int64(0)
    var st = doc.get(h, "stamp")
    if st >= 0 and doc.kind(st) == J_OBJ:
        var sc = doc.get(st, "sec")
        if sc < 0:
            sc = doc.get(st, "secs")
        if sc >= 0 and doc.kind(sc) == J_NUM:
            sec = _json_int64(doc, sc)
        var ns = doc.get(st, "nanosec")
        if ns < 0:
            ns = doc.get(st, "nsecs")
        if ns >= 0 and doc.kind(ns) == J_NUM:
            nsec = _json_int64(doc, ns)
    var fid_n = doc.get(h, "frame_id")
    var fid = doc.string(fid_n) if fid_n >= 0 and doc.kind(fid_n) == J_STR else String()
    return (_checked_stamp_ns(sec, nsec, what), fid^)


def _json_vec_arr(doc: JsonDoc, obj: Int, key: String) raises -> List[Float32]:
    var n = doc.get(obj, key)
    if n < 0:
        return List[Float32]()
    if doc.kind(n) != J_ARR:
        raise fail(OMX_E_FORMAT, "JSON message field `" + key + "` must be an array")
    var cnt = doc.size(n)
    if cnt > VECTOR_MAX_DIM:
        raise fail(OMX_E_FORMAT, "JSON message field `" + key + "` length exceeds " + String(VECTOR_MAX_DIM))
    var out = List[Float32](capacity=cnt)
    for i in range(cnt):
        out.append(Float32(doc.number(doc.child(n, i))))
    return out^


def _json_xyz(doc: JsonDoc, obj: Int, key: String, want_w: Bool, what: String) raises -> List[Float32]:
    var n = doc.get(obj, key)
    var need = 4 if want_w else 3
    if n < 0:
        return List[Float32](length=need, fill=0.0)
    if doc.kind(n) == J_ARR:
        if doc.size(n) != need:
            raise fail(OMX_E_FORMAT, what + ": JSON `" + key + "` array must have " + String(need) + " numbers")
        var out = List[Float32](capacity=need)
        for i in range(need):
            out.append(Float32(doc.number(doc.child(n, i))))
        return out^
    if doc.kind(n) != J_OBJ:
        raise fail(OMX_E_FORMAT, what + ": JSON `" + key + "` must be an object or array")
    var out = List[Float32](capacity=need)
    var x = doc.get(n, "x")
    var y = doc.get(n, "y")
    var z = doc.get(n, "z")
    out.append(Float32(doc.number(x)) if x >= 0 else Float32(0.0))
    out.append(Float32(doc.number(y)) if y >= 0 else Float32(0.0))
    out.append(Float32(doc.number(z)) if z >= 0 else Float32(0.0))
    if want_w:
        var w = doc.get(n, "w")
        out.append(Float32(doc.number(w)) if w >= 0 else Float32(1.0))
    return out^


def _base64_decoded_len(s: String) -> Int:
    var b = s.as_bytes()
    var clean = 0
    var pad = 0
    for i in range(len(b)):
        var c = b[i]
        if c == 32 or c == 9 or c == 10 or c == 13:
            continue
        clean += 1
        if c == 61:          # '='
            pad += 1
    if clean == 0:
        return 0
    return max(0, (clean * 3) // 4 - pad)


struct _TopicAccum(Copyable, Movable):
    var topic: String
    var schema_name: String
    var schema_kind: Int
    var log_times: List[Int64]
    var pub_times: List[Int64]
    var hdr_times: List[Int64]
    var frame_ids: List[String]
    var joint_names: List[String]
    # JointState / Imu / Twist vectors (3 slots)
    var v0: List[List[Float32]]
    var v1: List[List[Float32]]
    var v2: List[List[Float32]]
    var d0: Int
    var d1: Int
    var d2: Int
    # CompressedImage / String fields
    var texts: List[String]
    var sizes: List[Int64]

    def __init__(out self, topic: String, schema_name: String, schema_kind: Int):
        self.topic = topic
        self.schema_name = schema_name
        self.schema_kind = schema_kind
        self.log_times = List[Int64]()
        self.pub_times = List[Int64]()
        self.hdr_times = List[Int64]()
        self.frame_ids = List[String]()
        self.joint_names = List[String]()
        self.v0 = List[List[Float32]]()
        self.v1 = List[List[Float32]]()
        self.v2 = List[List[Float32]]()
        self.d0 = 0
        self.d1 = 0
        self.d2 = 0
        self.texts = List[String]()
        self.sizes = List[Int64]()

    def _record_dim(mut self, slot: Int, got: Int, field: String, what: String) raises:
        if got == 0:
            return
        var cur = self.d0 if slot == 0 else (self.d1 if slot == 1 else self.d2)
        if cur == 0:
            if slot == 0:
                self.d0 = got
            elif slot == 1:
                self.d1 = got
            else:
                self.d2 = got
        elif cur != got:
            raise fail(OMX_E_FORMAT, what + ": topic `" + self.topic + "` field `" + field + "` changes vector width (" + String(cur) + " vs " + String(got) + ")")

    def _record_joint_names(mut self, names: List[String], what: String) raises:
        if len(names) == 0:
            return
        if len(self.joint_names) == 0:
            self.joint_names = names.copy()
            return
        if len(names) != len(self.joint_names):
            raise fail(OMX_E_FORMAT, what + ": JointState `name` count changes across messages (" + String(len(self.joint_names)) + " vs " + String(len(names)) + ")")
        for i in range(len(names)):
            if names[i] != self.joint_names[i]:
                raise fail(OMX_E_FORMAT, what + ": JointState `name[" + String(i) + "]` reorders joints (`" + self.joint_names[i] + "` vs `" + names[i] + "`)")

    def push_message(mut self, menc: String, log_ns: Int64, pub_ns: Int64, data_addr: Int, data_len: Int, path: String) raises:
        var what = "`" + path + "` topic `" + self.topic + "`"
        var is_cdr = menc == "cdr" or menc == "ros2cdr"
        var is_json = menc == "json"
        if not is_cdr and not is_json:
            raise fail(OMX_E_UNSUPPORTED, what + ": message_encoding `" + menc + "` is not supported (expected `cdr` or `json`)")

        if self.schema_kind == _SCH_JOINT_STATE:
            var hdr_ns = Int64(0)
            var fid = String()
            var pos_v = List[Float32]()
            var vel_v = List[Float32]()
            var eff_v = List[Float32]()
            if is_cdr:
                var cdr = _Cdr(data_addr, data_len, what)
                var h = cdr.header()
                hdr_ns = h[0]
                fid = h[1]
                var msg_names = cdr.string_seq()
                self._record_joint_names(msg_names, what)
                pos_v = cdr.seq_f32_from_f64()
                vel_v = cdr.seq_f32_from_f64()
                eff_v = cdr.seq_f32_from_f64()
            else:
                var doc = parse_json(_check_utf8_no_nul(data_addr, 0, data_len, what))
                var root = doc.root()
                if doc.kind(root) != J_OBJ:
                    raise fail(OMX_E_FORMAT, what + ": JSON JointState must be an object")
                var h = _json_header(doc, root, what)
                hdr_ns = h[0]
                fid = h[1]
                var nm_n = doc.get(root, "name")
                if nm_n >= 0 and doc.kind(nm_n) == J_ARR:
                    if doc.size(nm_n) > VECTOR_MAX_DIM:
                        raise fail(OMX_E_FORMAT, what + ": JSON JointState `name` length exceeds " + String(VECTOR_MAX_DIM))
                    var msg_names = List[String](capacity=doc.size(nm_n))
                    for i in range(doc.size(nm_n)):
                        msg_names.append(doc.string(doc.child(nm_n, i)))
                    self._record_joint_names(msg_names, what)
                pos_v = _json_vec_arr(doc, root, "position")
                vel_v = _json_vec_arr(doc, root, "velocity")
                eff_v = _json_vec_arr(doc, root, "effort")
            self._record_dim(0, len(pos_v), "position", what)
            self._record_dim(1, len(vel_v), "velocity", what)
            self._record_dim(2, len(eff_v), "effort", what)
            self.log_times.append(log_ns)
            self.pub_times.append(pub_ns)
            self.hdr_times.append(hdr_ns)
            self.frame_ids.append(fid^)
            self.v0.append(pos_v^)
            self.v1.append(vel_v^)
            self.v2.append(eff_v^)
            return

        if self.schema_kind == _SCH_IMU:
            var hdr_ns = Int64(0)
            var fid = String()
            var ori = List[Float32]()
            var ang = List[Float32]()
            var lin = List[Float32]()
            if is_cdr:
                var cdr = _Cdr(data_addr, data_len, what)
                var h = cdr.header()
                hdr_ns = h[0]
                fid = h[1]
                ori = cdr.fixed_f32_from_f64(4)
                cdr.skip_f64(9)
                ang = cdr.fixed_f32_from_f64(3)
                cdr.skip_f64(9)
                lin = cdr.fixed_f32_from_f64(3)
                cdr.skip_f64(9)
            else:
                var doc = parse_json(_check_utf8_no_nul(data_addr, 0, data_len, what))
                var root = doc.root()
                if doc.kind(root) != J_OBJ:
                    raise fail(OMX_E_FORMAT, what + ": JSON Imu must be an object")
                var h = _json_header(doc, root, what)
                hdr_ns = h[0]
                fid = h[1]
                ori = _json_xyz(doc, root, "orientation", True, what)
                ang = _json_xyz(doc, root, "angular_velocity", False, what)
                lin = _json_xyz(doc, root, "linear_acceleration", False, what)
            self.d0 = 4
            self.d1 = 3
            self.d2 = 3
            self.log_times.append(log_ns)
            self.pub_times.append(pub_ns)
            self.hdr_times.append(hdr_ns)
            self.frame_ids.append(fid^)
            self.v0.append(ori^)
            self.v1.append(ang^)
            self.v2.append(lin^)
            return

        if self.schema_kind == _SCH_TWIST or self.schema_kind == _SCH_TWIST_STAMPED:
            var hdr_ns = Int64(0)
            var fid = String()
            var lin = List[Float32]()
            var ang = List[Float32]()
            if is_cdr:
                var cdr = _Cdr(data_addr, data_len, what)
                if self.schema_kind == _SCH_TWIST_STAMPED:
                    var h = cdr.header()
                    hdr_ns = h[0]
                    fid = h[1]
                lin = cdr.fixed_f32_from_f64(3)
                ang = cdr.fixed_f32_from_f64(3)
            else:
                var doc = parse_json(_check_utf8_no_nul(data_addr, 0, data_len, what))
                var root = doc.root()
                if doc.kind(root) != J_OBJ:
                    raise fail(OMX_E_FORMAT, what + ": JSON Twist must be an object")
                var body_obj = root
                if self.schema_kind == _SCH_TWIST_STAMPED:
                    var h = _json_header(doc, root, what)
                    hdr_ns = h[0]
                    fid = h[1]
                    var tw = doc.get(root, "twist")
                    if tw >= 0 and doc.kind(tw) == J_OBJ:
                        body_obj = tw
                lin = _json_xyz(doc, body_obj, "linear", False, what)
                ang = _json_xyz(doc, body_obj, "angular", False, what)
            var tw6 = List[Float32](capacity=6)
            for x in lin:
                tw6.append(x)
            for x in ang:
                tw6.append(x)
            self.d0 = 3
            self.d1 = 3
            self.d2 = 6
            self.log_times.append(log_ns)
            self.pub_times.append(pub_ns)
            if self.schema_kind == _SCH_TWIST_STAMPED:
                self.hdr_times.append(hdr_ns)
                self.frame_ids.append(fid^)
            self.v0.append(lin^)
            self.v1.append(ang^)
            self.v2.append(tw6^)
            return

        if self.schema_kind == _SCH_COMPRESSED_IMAGE:
            var hdr_ns = Int64(0)
            var fid = String()
            var fmt = String()
            var blen = Int64(0)
            if is_cdr:
                var cdr = _Cdr(data_addr, data_len, what)
                var h = cdr.header()
                hdr_ns = h[0]
                fid = h[1]
                fmt = cdr.string()
                var nb = Int(cdr.u32())
                if nb < 0 or cdr.pos + nb > cdr.length:
                    raise fail(OMX_E_FORMAT, what + ": truncated CompressedImage byte sequence (" + String(nb) + " bytes)")
                blen = Int64(nb)
            else:
                var doc = parse_json(_check_utf8_no_nul(data_addr, 0, data_len, what))
                var root = doc.root()
                if doc.kind(root) != J_OBJ:
                    raise fail(OMX_E_FORMAT, what + ": JSON CompressedImage must be an object")
                var h = _json_header(doc, root, what)
                hdr_ns = h[0]
                fid = h[1]
                var fmt_n = doc.get(root, "format")
                fmt = doc.string(fmt_n) if fmt_n >= 0 and doc.kind(fmt_n) == J_STR else String()
                var dn = doc.get(root, "data")
                if dn >= 0 and doc.kind(dn) == J_ARR:
                    blen = Int64(doc.size(dn))
                elif dn >= 0 and doc.kind(dn) == J_STR:
                    blen = Int64(_base64_decoded_len(doc.string(dn)))
            self.log_times.append(log_ns)
            self.pub_times.append(pub_ns)
            self.hdr_times.append(hdr_ns)
            self.frame_ids.append(fid^)
            self.texts.append(fmt^)
            self.sizes.append(blen)
            return

        if self.schema_kind == _SCH_STRING:
            var txt = String()
            if is_cdr:
                var cdr = _Cdr(data_addr, data_len, what)
                txt = cdr.string()
            else:
                var doc = parse_json(_check_utf8_no_nul(data_addr, 0, data_len, what))
                var root = doc.root()
                if doc.kind(root) == J_OBJ:
                    var dn = doc.get(root, "data")
                    txt = doc.string(dn) if dn >= 0 and doc.kind(dn) == J_STR else String()
                elif doc.kind(root) == J_STR:
                    txt = doc.string(root)
            self.log_times.append(log_ns)
            self.pub_times.append(pub_ns)
            self.texts.append(txt^)
            return

        raise fail(OMX_E_UNSUPPORTED, what + ": schema `" + self.schema_name + "` is not supported")


def _row_order_by_log_time(times: List[Int64]) -> List[Int]:
    var n = len(times)
    var rows = List[Int](capacity=n)
    var ordered = True
    for i in range(n):
        rows.append(i)
        if i > 0 and times[i] < times[i - 1]:
            ordered = False
    if ordered:
        return rows^
    var tmp = List[Int](length=n, fill=0)
    var width = 1
    while width < n:
        var lo = 0
        while lo < n:
            var mid = min(lo + width, n)
            var hi = min(lo + 2 * width, n)
            var a = lo
            var b = mid
            var k = lo
            while a < mid and b < hi:
                if times[rows[b]] < times[rows[a]]:
                    tmp[k] = rows[b]
                    b += 1
                else:
                    tmp[k] = rows[a]
                    a += 1
                k += 1
            while a < mid:
                tmp[k] = rows[a]
                a += 1
                k += 1
            while b < hi:
                tmp[k] = rows[b]
                b += 1
                k += 1
            lo += 2 * width
        for i in range(n):
            rows[i] = tmp[i]
        width *= 2
    return rows^


def _build_topic_table(acc: _TopicAccum) raises -> Table:
    """Builds the standalone per-topic `Table` returned by `read_mcap_topic` (sorted by `log_time`)."""
    var order = _row_order_by_log_time(acc.log_times)
    var t = Table()
    var c_log = t.add_column("log_time", TIMESTAMP, scale=TS_UTC)
    var c_pub = t.add_column("publish_time", TIMESTAMP, scale=TS_UTC)
    var has_hdr = acc.schema_kind != _SCH_TWIST and acc.schema_kind != _SCH_STRING
    var c_hdr = t.add_column("header_stamp", TIMESTAMP, scale=TS_UTC) if has_hdr else -1
    var c_fid = t.add_column("frame_id", TEXT) if has_hdr else -1

    var c0 = -1
    var c1 = -1
    var c2 = -1
    if acc.schema_kind == _SCH_JOINT_STATE:
        if acc.d0 > 0:
            c0 = t.add_vector_column("position", acc.d0)
        if acc.d1 > 0:
            c1 = t.add_vector_column("velocity", acc.d1)
        if acc.d2 > 0:
            c2 = t.add_vector_column("effort", acc.d2)
    elif acc.schema_kind == _SCH_IMU:
        c0 = t.add_vector_column("orientation", 4)
        c1 = t.add_vector_column("angular_velocity", 3)
        c2 = t.add_vector_column("linear_acceleration", 3)
    elif acc.schema_kind == _SCH_TWIST or acc.schema_kind == _SCH_TWIST_STAMPED:
        c0 = t.add_vector_column("linear", 3)
        c1 = t.add_vector_column("angular", 3)
        c2 = t.add_vector_column("twist", 6)
    elif acc.schema_kind == _SCH_COMPRESSED_IMAGE:
        c0 = t.add_column("format", TEXT)
        c1 = t.add_column("byte_length", INT)
    elif acc.schema_kind == _SCH_STRING:
        c0 = t.add_column("data", TEXT)

    for r in order:
        t.append(c_log, acc.log_times[r])
        t.append(c_pub, acc.pub_times[r])
        if has_hdr:
            t.append(c_hdr, acc.hdr_times[r])
            t.append_text(c_fid, acc.frame_ids[r])
        if acc.schema_kind == _SCH_JOINT_STATE:
            if c0 >= 0:
                if len(acc.v0[r]) == acc.d0:
                    t.append_vector(c0, acc.v0[r])
                else:
                    t.append_null(c0)
            if c1 >= 0:
                if len(acc.v1[r]) == acc.d1:
                    t.append_vector(c1, acc.v1[r])
                else:
                    t.append_null(c1)
            if c2 >= 0:
                if len(acc.v2[r]) == acc.d2:
                    t.append_vector(c2, acc.v2[r])
                else:
                    t.append_null(c2)
        elif acc.schema_kind == _SCH_IMU or acc.schema_kind == _SCH_TWIST or acc.schema_kind == _SCH_TWIST_STAMPED:
            t.append_vector(c0, acc.v0[r])
            t.append_vector(c1, acc.v1[r])
            t.append_vector(c2, acc.v2[r])
        elif acc.schema_kind == _SCH_COMPRESSED_IMAGE:
            t.append_text(c0, acc.texts[r])
            t.append(c1, acc.sizes[r])
        elif acc.schema_kind == _SCH_STRING:
            t.append_text(c0, acc.texts[r])
    t.check()
    return t^


# ── Chunk decoding & filtered record scan ────────────────────────────────────────────────────────────────────────

def _scan_records(addr: Int, start: Int, end: Int, sum: _McapSummary, want_channels: Dict[Int, Int],
                  has_start: Bool, start_ns: Int64, has_end: Bool, end_ns: Int64,
                  mut accs: List[_TopicAccum], path: String) raises:
    var what = "`" + path + "`"
    var pos = start
    while pos < end:
        if pos + 9 > end:
            raise fail(OMX_E_FORMAT, what + ": truncated MCAP record header inside chunk/data")
        var op = _b(addr, pos)
        var rlen_u = _u64_le(addr, pos + 1)
        if rlen_u > UInt64(end - (pos + 9)):
            raise fail(OMX_E_FORMAT, what + ": MCAP record length overflows chunk/data bounds")
        var body = pos + 9
        var rend = body + Int(rlen_u)
        if op == _OP_MESSAGE:
            if body + 22 > rend:
                raise fail(OMX_E_FORMAT, what + ": truncated MCAP Message record")
            var cid = _u16_le(addr, body)
            var slot = want_channels.get(cid, -1)
            if slot >= 0:
                var log_ns = _check_time_u64(_u64_le(addr, body + 6), what)
                if (not has_start or log_ns >= start_ns) and (not has_end or log_ns < end_ns):
                    var pub_ns = _check_time_u64(_u64_le(addr, body + 14), what)
                    var menc = sum.channels[cid].message_encoding
                    accs[slot].push_message(menc, log_ns, pub_ns, addr + body + 22, rend - (body + 22), path)
        pos = rend


def _decode_chunk_at(addr: Int, chunk_ofs: Int, limit: Int, sum: _McapSummary, want_channels: Dict[Int, Int],
                     has_start: Bool, start_ns: Int64, has_end: Bool, end_ns: Int64,
                     mut accs: List[_TopicAccum], path: String) raises -> Bool:
    """Validates and decodes one `Chunk` (`0x06`) record if its `[message_start_time, message_end_time]` overlaps `[start_ns, end_ns)`.
    Returns `True` when the chunk payload was read/decompressed, `False` when pruned by chunk header timestamps."""
    var what = "`" + path + "`"
    if chunk_ofs + 9 > limit or _b(addr, chunk_ofs) != _OP_CHUNK:
        raise fail(OMX_E_FORMAT, what + ": expected MCAP Chunk record (0x06) at offset " + String(chunk_ofs))
    var rlen_u = _u64_le(addr, chunk_ofs + 1)
    if rlen_u < 40 or rlen_u > UInt64(limit - (chunk_ofs + 9)):
        raise fail(OMX_E_FORMAT, what + ": MCAP Chunk record at offset " + String(chunk_ofs) + " overflows file bounds")
    var body = chunk_ofs + 9
    var rend = body + Int(rlen_u)
    var msg_start_u = _u64_le(addr, body)
    var msg_end_u = _u64_le(addr, body + 8)
    var uncomp_u = _u64_le(addr, body + 16)
    var uncomp_crc = _u32_le(addr, body + 24)
    var p = body + 28
    var comp = _mcap_str(addr, p, rend, what + " Chunk")
    if p + 8 > rend:
        raise fail(OMX_E_FORMAT, what + ": truncated MCAP Chunk records length")
    var rec_bytes_u = _u64_le(addr, p)
    p += 8
    if rec_bytes_u != UInt64(rend - p):
        raise fail(OMX_E_FORMAT, what + ": MCAP Chunk records length disagrees with record end")
    if uncomp_u == 0:
        return False
    if uncomp_u > UInt64(_MAX_CHUNK_BYTES):
        raise fail(OMX_E_FORMAT, what + ": MCAP Chunk uncompressed_size " + String(uncomp_u) + " exceeds 512 MiB cap")
    var c_start = _check_time_u64(msg_start_u, what)
    var c_end = _check_time_u64(msg_end_u, what)
    if (has_end and c_start >= end_ns) or (has_start and c_end < start_ns):
        return False

    var uncomp_len = Int(uncomp_u)
    var comp_len = Int(rec_bytes_u)
    if comp == "" or comp == "none":
        if comp_len != uncomp_len:
            raise fail(OMX_E_FORMAT, what + ": uncompressed MCAP Chunk has records length " + String(comp_len) + " != uncompressed_size " + String(uncomp_len))
        if uncomp_crc != 0:
            var got = _crc32(addr + p, uncomp_len)
            if got != uncomp_crc:
                raise fail(OMX_E_FORMAT, what + ": MCAP Chunk CRC-32 mismatch (expected " + String(uncomp_crc) + ", computed " + String(got) + ")")
        _scan_records(addr, p, p + uncomp_len, sum, want_channels, has_start, start_ns, has_end, end_ns, accs, path)
        return True

    if comp == "zstd":
        var decomp = List[UInt8]()
        try:
            decomp = zstd_decompress(addr + p, comp_len, uncomp_len)
        except e:
            raise fail(OMX_E_FORMAT, what + ": MCAP zstd chunk decompression failed: " + String(e))
        if len(decomp) != uncomp_len:
            raise fail(OMX_E_FORMAT, what + ": MCAP zstd chunk decompressed to " + String(len(decomp)) + " bytes, expected " + String(uncomp_len))
        var d_addr = Int(decomp.unsafe_ptr())
        if uncomp_crc != 0:
            var got = _crc32(d_addr, uncomp_len)
            if got != uncomp_crc:
                _ = decomp^
                raise fail(OMX_E_FORMAT, what + ": MCAP Chunk CRC-32 mismatch after zstd decode (expected " + String(uncomp_crc) + ", computed " + String(got) + ")")
        try:
            _scan_records(d_addr, 0, uncomp_len, sum, want_channels, has_start, start_ns, has_end, end_ns, accs, path)
        except err:
            _ = decomp^
            raise err^
        _ = decomp^
        return True

    raise fail(OMX_E_UNSUPPORTED, what + ": MCAP chunk compression `" + comp + "` is not supported (supported: uncompressed, `zstd`)",
               hint="re-write the MCAP with `zstd` or uncompressed chunks (`mcap compress --compression zstd`)")


def _read_bag_topics(trust: FileTrust, path: String, requested_topics: List[String], strict_topics: Bool,
                     has_start: Bool, start_ns: Int64, has_end: Bool, end_ns: Int64,
                     mut out_summary: _McapSummary) raises -> Tuple[List[_TopicAccum], Int, Int]:
    """Reads `requested_topics` (empty: all supported robotics topics in the bag) from `path` under `trust`, returning
    `(accumulators, chunks_total, chunks_read)`."""
    if has_start and has_end and end_ns <= start_ns:
        raise fail(OMX_E_ARG, "`" + path + "`: end_ns (" + String(end_ns) + ") must be greater than start_ns (" + String(start_ns) + ")")
    var f = trust.open(path)
    var fd = fd_of(f)
    var size = 0
    try:
        size = file_seek(fd, 0, 2)
    except e:
        close_quietly(f^)
        raise fail(OMX_E_IO, "couldn't size `" + path + "`: " + String(e))
    if size < 62:
        # Read small prefix so _read_summary_in_place gives the exact magic/truncation diagnosis without mmap(0)
        var small = List[UInt8]()
        try:
            _ = file_seek(fd, 0, 0)
            small = f.read_bytes(size if size > 0 else 1)
        except:
            pass
        close_quietly(f^)
        var s_addr = Int(small.unsafe_ptr())
        try:
            _ = _read_summary_in_place(s_addr, len(small), path)
        except err:
            _ = small^
            raise err^
        _ = small^
        raise fail(OMX_E_FORMAT, "`" + path + "` is truncated")

    var mapped: MappedFile
    try:
        mapped = MappedFile(fd, 0, size, path)
    except e:
        close_quietly(f^)
        raise fail(OMX_E_IO, "couldn't map `" + path + "`: " + String(e))
    close_quietly(f^)

    var addr = mapped.data
    try:
        var sum = _read_summary_in_place(addr, size, path)
        var want_filter = Dict[String, Int]()
        for tp in requested_topics:
            want_filter[tp] = 1

        var topic_slot = Dict[String, Int]()
        var want_channels = Dict[Int, Int]()
        var accs = List[_TopicAccum]()

        for cid in sum.channel_order:
            var ch = sum.channels[cid].copy()
            if len(requested_topics) > 0 and ch.topic not in want_filter:
                continue
            if ch.schema_id == 0 or ch.schema_id not in sum.schemas:
                if strict_topics and ch.topic in want_filter:
                    raise fail(OMX_E_UNSUPPORTED, "`" + path + "`: topic `" + ch.topic + "` has no known ROS 2 schema")
                continue
            var sch = sum.schemas[ch.schema_id].copy()
            if sch.kind == _SCH_NONE:
                if strict_topics and ch.topic in want_filter:
                    raise fail(OMX_E_UNSUPPORTED, "`" + path + "`: topic `" + ch.topic + "` uses unsupported schema `" + sch.name + "`")
                continue
            var menc_ok = ch.message_encoding == "cdr" or ch.message_encoding == "ros2cdr" or ch.message_encoding == "json"
            if not menc_ok:
                if strict_topics and ch.topic in want_filter:
                    raise fail(OMX_E_UNSUPPORTED, "`" + path + "` topic `" + ch.topic + "`: message_encoding `" + ch.message_encoding + "` is not supported (expected `cdr` or `json`)")
                continue
            # In open_mcap automatic discovery (len(requested_topics) == 0), skip std_msgs/String unless explicitly requested
            if sch.kind == _SCH_STRING and len(requested_topics) == 0:
                continue
            var slot = topic_slot.get(ch.topic, -1)
            if slot < 0:
                slot = len(accs)
                topic_slot[ch.topic] = slot
                accs.append(_TopicAccum(ch.topic, sch.name, sch.kind))
            elif accs[slot].schema_kind != sch.kind:
                raise fail(OMX_E_FORMAT, "`" + path + "`: topic `" + ch.topic + "` is registered with two incompatible schemas")
            want_channels[cid] = slot

        if strict_topics:
            for tp in requested_topics:
                if tp not in topic_slot:
                    var avail = String()
                    var seen_av = Dict[String, Int]()
                    for cid in sum.channel_order:
                        var tn = sum.channels[cid].topic
                        if tn not in seen_av:
                            seen_av[tn] = 1
                            avail += (", " if avail.byte_length() > 0 else "") + tn
                    raise fail(OMX_E_ARG, "`" + path + "`: no topic `" + tp + "` in MCAP (available: " +
                               (avail if avail.byte_length() > 0 else String("none")) + ")")

        var chunks_total = 0
        var chunks_read = 0
        if sum.summary_start != 0 and len(sum.chunk_indexes) > 0:
            chunks_total = len(sum.chunk_indexes)
            for i in range(len(sum.chunk_indexes)):
                ref ci = sum.chunk_indexes[i]
                if ci.uncompressed_size == 0 or len(want_channels) == 0:
                    continue
                var c_start = _check_time_u64(ci.start_time, "`" + path + "`")
                var c_end = _check_time_u64(ci.end_time, "`" + path + "`")
                if (has_end and c_start >= end_ns) or (has_start and c_end < start_ns):
                    continue
                if ci.msg_idx_length > 0:
                    var any_ch = False
                    for ch_id in ci.msg_idx_channels:
                        if ch_id in want_channels:
                            any_ch = True
                            break
                    if not any_ch:
                        continue
                    if has_start or has_end:
                        if not _message_index_overlaps(addr, ci, want_channels, has_start, start_ns, has_end, end_ns, "`" + path + "`"):
                            continue
                if _decode_chunk_at(addr, ci.chunk_offset, sum.summary_start, sum, want_channels, has_start, start_ns, has_end, end_ns, accs, path):
                    chunks_read += 1
        else:
            var data_end = sum.summary_start if sum.summary_start != 0 else sum.footer_pos
            var pos = sum.header_end
            while pos < data_end:
                if pos + 9 > data_end:
                    raise fail(OMX_E_FORMAT, "`" + path + "`: truncated record header in MCAP Data section")
                var op = _b(addr, pos)
                var rlen_u = _u64_le(addr, pos + 1)
                if rlen_u > UInt64(data_end - (pos + 9)):
                    raise fail(OMX_E_FORMAT, "`" + path + "`: record in MCAP Data section overflows section bounds")
                var rend = pos + 9 + Int(rlen_u)
                if op == _OP_CHUNK:
                    chunks_total += 1
                    if len(want_channels) > 0:
                        if _decode_chunk_at(addr, pos, data_end, sum, want_channels, has_start, start_ns, has_end, end_ns, accs, path):
                            chunks_read += 1
                elif op == _OP_MESSAGE and len(want_channels) > 0:
                    _scan_records(addr, pos, rend, sum, want_channels, has_start, start_ns, has_end, end_ns, accs, path)
                pos = rend

        out_summary = sum^
        mapped.release()
        return (accs^, chunks_total, chunks_read)
    except err:
        mapped.release()
        raise err^


# ── Public standalone topic reader ───────────────────────────────────────────────────────────────────────────────

def _parent_and_name(path: String) -> Tuple[String, String]:
    var p = String(path)
    while p.byte_length() > 1 and p.endswith("/"):
        var cut = String(p[byte=:p.byte_length() - 1])
        p = cut
    var s = p.rfind("/").or_else(-1)
    var folder = String(p[byte=:s]) if s > 0 else (String("/") if s == 0 else String("."))
    var name = String(p[byte=s + 1:]) if s >= 0 else p
    return (folder, name)


def read_mcap_topic(path: String, topic: String, has_start: Bool = False, start_ns: Int64 = 0,
                    has_end: Bool = False, end_ns: Int64 = 0) raises -> Tuple[SharedTable, Int, Int]:
    """Reads `topic` from a single `.mcap` file into a typed `SharedTable` (`TIMESTAMP[ns]` + `VECTOR` / `INT` / `TEXT` columns),
    pruning chunks and `MessageIndex` ranges outside `[start_ns, end_ns)` in place. Returns `(table, chunks_total, chunks_read)`."""
    if topic.byte_length() == 0:
        raise fail(OMX_E_ARG, "read_mcap_topic: topic is empty")
    if not isfile(path):
        raise fail(OMX_E_IO, "`" + path + "` is not an MCAP file this process can read")
    var pn = _parent_and_name(path)
    var trust = FileTrust(pn[0], pn[1])
    var sum = _McapSummary()
    var req = List[String]()
    req.append(topic)
    var res = _read_bag_topics(trust, path, req, True, has_start, start_ns, has_end, end_ns, sum)
    var tbl = _build_topic_table(res[0][0])
    return (tbl^.share(), res[1], res[2])


# ── Multi-rate spine alignment (`open_mcap`) ─────────────────────────────────────────────────────────────────────

struct _McapOptions(Movable):
    var has_fps: Bool
    var fps: Float64
    var spine_topic: String
    var topics: List[String]
    var fmap_from: List[String]
    var fmap_to: List[String]
    var direction: Int
    var has_tol: Bool
    var tol_ns: Int64
    var has_start: Bool
    var start_ns: Int64
    var has_end: Bool
    var end_ns: Int64
    var robot_type: String
    var task: String
    var drop_incomplete: Bool

    def __init__(out self):
        self.has_fps = False
        self.fps = 0.0
        self.spine_topic = String()
        self.topics = List[String]()
        self.fmap_from = List[String]()
        self.fmap_to = List[String]()
        self.direction = ASOF_BACKWARD
        self.has_tol = False
        self.tol_ns = 0
        self.has_start = False
        self.start_ns = 0
        self.has_end = False
        self.end_ns = 0
        self.robot_type = String()
        self.task = String()
        self.drop_incomplete = False

    def mapped_name(self, key: String) -> String:
        for i in range(len(self.fmap_from)):
            if self.fmap_from[i] == key:
                return self.fmap_to[i]
        return String()


def _parse_options(options_json: String) raises -> _McapOptions:
    var opts = _McapOptions()
    if options_json.byte_length() == 0:
        return opts^
    var doc: JsonDoc
    try:
        doc = parse_json(options_json)
    except e:
        raise fail(OMX_E_ARG, "mcap options_json is not valid JSON: " + String(e))
    var r = doc.root()
    if doc.kind(r) != J_OBJ:
        raise fail(OMX_E_ARG, "mcap options_json must be a JSON object")
    for i in range(doc.size(r)):
        var c = doc.child(r, i)
        var k = doc.key(c)
        var kd = doc.kind(c)
        if k == "fps":
            if kd != J_NUM:
                raise fail(OMX_E_ARG, "mcap option `fps` must be a number")
            var v = doc.number(c)
            if not (v >= 0.001 and v <= 1_000_000.0) or (v - v != 0.0):
                raise fail(OMX_E_ARG, "mcap option `fps` must be finite and in [0.001, 1000000]")
            opts.has_fps = True
            opts.fps = v
        elif k == "spine_topic":
            if kd != J_STR:
                raise fail(OMX_E_ARG, "mcap option `spine_topic` must be a string")
            opts.spine_topic = doc.string(c)
        elif k == "topics":
            if kd != J_ARR:
                raise fail(OMX_E_ARG, "mcap option `topics` must be an array of topic strings")
            for j in range(doc.size(c)):
                var el = doc.child(c, j)
                if doc.kind(el) != J_STR:
                    raise fail(OMX_E_ARG, "mcap option `topics` entries must be strings")
                opts.topics.append(doc.string(el))
        elif k == "feature_map":
            if kd != J_OBJ:
                raise fail(OMX_E_ARG, "mcap option `feature_map` must be an object")
            for j in range(doc.size(c)):
                var fc = doc.child(c, j)
                if doc.kind(fc) != J_STR:
                    raise fail(OMX_E_ARG, "mcap option `feature_map` values must be strings")
                var dst = doc.string(fc)
                if dst.byte_length() == 0:
                    raise fail(OMX_E_ARG, "mcap option `feature_map` target cannot be empty")
                opts.fmap_from.append(doc.key(fc))
                opts.fmap_to.append(dst)
        elif k == "direction":
            if kd != J_STR:
                raise fail(OMX_E_ARG, "mcap option `direction` must be a string (`backward`, `forward`, `nearest`)")
            try:
                opts.direction = parse_asof_direction(doc.string(c))
            except e:
                raise fail(OMX_E_ARG, "mcap option `direction`: " + String(e))
        elif k == "tolerance_ns":
            if kd != J_NUM:
                raise fail(OMX_E_ARG, "mcap option `tolerance_ns` must be a number")
            var v = doc.number(c)
            if not (v >= 0.0 and v < 9.223372e18):
                raise fail(OMX_E_ARG, "mcap option `tolerance_ns` must be >= 0")
            opts.has_tol = True
            opts.tol_ns = _json_int64(doc, c)
        elif k == "tolerance_s":
            if kd != J_NUM:
                raise fail(OMX_E_ARG, "mcap option `tolerance_s` must be a number")
            var v = doc.number(c)
            if not (v >= 0.0 and v * 1e9 < 9.223372e18):
                raise fail(OMX_E_ARG, "mcap option `tolerance_s` must be >= 0")
            opts.has_tol = True
            opts.tol_ns = Int64(v * 1e9 + 0.5)
        elif k == "start_ns":
            if kd != J_NUM:
                raise fail(OMX_E_ARG, "mcap option `start_ns` must be an integer number")
            opts.has_start = True
            opts.start_ns = _json_int64(doc, c)
        elif k == "end_ns":
            if kd != J_NUM:
                raise fail(OMX_E_ARG, "mcap option `end_ns` must be an integer number")
            opts.has_end = True
            opts.end_ns = _json_int64(doc, c)
        elif k == "robot_type":
            if kd != J_STR:
                raise fail(OMX_E_ARG, "mcap option `robot_type` must be a string")
            opts.robot_type = doc.string(c)
        elif k == "task":
            if kd != J_STR:
                raise fail(OMX_E_ARG, "mcap option `task` must be a string")
            opts.task = doc.string(c)
        elif k == "drop_incomplete":
            if kd != J_BOOL:
                raise fail(OMX_E_ARG, "mcap option `drop_incomplete` must be a boolean")
            opts.drop_incomplete = doc.raw(c) == "true"
        else:
            raise fail(OMX_E_ARG, "mcap: unknown option `" + k + "`")
    return opts^


def _clean_topic_prefix(topic: String) -> String:
    var b = topic.as_bytes()
    var out = String()
    for i in range(len(b)):
        var c = b[i]
        if c == 47:          # '/'
            if out.byte_length() > 0 and not out.endswith("."):
                out += "."
        else:
            out += String(unsafe_from_utf8=b[i:i + 1])
    while out.endswith("."):
        var cut = String(out[byte=:out.byte_length() - 1])
        out = cut
    return out if out.byte_length() > 0 else String("topic")


def _natural_less(a: String, b: String) -> Bool:
    """Natural path order so `rosbag2_2.mcap` precedes `rosbag2_10.mcap`."""
    var ab = a.as_bytes()
    var bb = b.as_bytes()
    var ia = 0
    var ib = 0
    var na = len(ab)
    var nb = len(bb)
    while ia < na and ib < nb:
        var ca = ab[ia]
        var cb = bb[ib]
        var da = ca >= 48 and ca <= 57
        var db = cb >= 48 and cb <= 57
        if da and db:
            var za = ia
            while za < na and ab[za] == 48:
                za += 1
            var ea = za
            while ea < na and ab[ea] >= 48 and ab[ea] <= 57:
                ea += 1
            var zb = ib
            while zb < nb and bb[zb] == 48:
                zb += 1
            var eb = zb
            while eb < nb and bb[eb] >= 48 and bb[eb] <= 57:
                eb += 1
            var la = ea - za
            var lb = eb - zb
            if la != lb:
                return la < lb
            for k in range(la):
                if ab[za + k] != bb[zb + k]:
                    return ab[za + k] < bb[zb + k]
            if (ea - ia) != (eb - ib):
                return (ea - ia) < (eb - ib)
            ia = ea
            ib = eb
        else:
            if ca != cb:
                return ca < cb
            ia += 1
            ib += 1
    return na < nb


def _natural_sort(mut xs: List[String]):
    for i in range(1, len(xs)):
        var key = xs[i]
        var j = i - 1
        while j >= 0 and _natural_less(key, xs[j]):
            xs[j + 1] = xs[j]
            j -= 1
        xs[j + 1] = key


def _mcap_bag_files(folder: String) raises -> List[String]:
    var top = List[String]()
    var subs = List[String]()
    for name in listdir(folder):
        var p = folder + "/" + name
        if name.endswith(".mcap") and (isfile(p) or islink(p)):
            top.append(p)
        elif isdir(p) and not islink(p):
            subs.append(p)
        if len(top) > _MAX_BAG_FILES:
            raise fail(OMX_E_FORMAT, "`" + folder + "` holds more than " + String(_MAX_BAG_FILES) + " MCAP files")
    if len(top) > 0:
        _natural_sort(top)
        return top^
    _natural_sort(subs)
    var nested = List[String]()
    for d in subs:
        for name in listdir(d):
            var p = d + "/" + name
            if name.endswith(".mcap") and (isfile(p) or islink(p)):
                nested.append(p)
                if len(nested) > _MAX_BAG_FILES:
                    raise fail(OMX_E_FORMAT, "`" + folder + "` holds more than " + String(_MAX_BAG_FILES) + " MCAP files")
    _natural_sort(nested)
    return nested^


def _infer_fps(times: List[Int64]) -> Float64:
    var n = len(times)
    if n < 2:
        return 30.0
    var dts = List[Int64]()
    for i in range(1, n):
        var dt = times[i] - times[i - 1]
        if dt > 0:
            dts.append(dt)
    if len(dts) == 0:
        return 30.0
    sort(dts)
    var med = Float64(dts[len(dts) // 2])
    var raw = 1e9 / med
    var near = Float64(Int(raw + 0.5))
    if near >= 1.0 and abs(raw - near) / near <= 0.015:
        return near
    return raw


def _build_episode_topic_table(ep_accs: List[_TopicAccum], ep_ids: List[Int], opts: _McapOptions,
                               mut feat_names: List[String], mut feat_joint_names: Dict[String, List[String]]) raises -> SharedTable:
    """Combines per-episode `_TopicAccum` rows for one topic into a `(episode_index, log_time, <features>...)` `SharedTable`."""
    ref a0 = ep_accs[0]
    var topic = a0.topic
    var prefix = _clean_topic_prefix(topic)
    var direct = opts.mapped_name(topic)
    if direct.byte_length() == 0:
        direct = opts.mapped_name(prefix)

    # Unify dimensions and joint names across episodes
    var d0 = 0
    var d1 = 0
    var d2 = 0
    var jnames = List[String]()
    for i in range(len(ep_accs)):
        if len(ep_accs[i].joint_names) > 0:
            if len(jnames) == 0:
                jnames = ep_accs[i].joint_names.copy()
            else:
                if len(ep_accs[i].joint_names) != len(jnames):
                    raise fail(OMX_E_FORMAT, "mcap: topic `" + topic + "` changes JointState `name` count across episodes")
                for ji in range(len(jnames)):
                    if ep_accs[i].joint_names[ji] != jnames[ji]:
                        raise fail(OMX_E_FORMAT, "mcap: topic `" + topic + "` reorders JointState joints across episodes (`" + jnames[ji] + "` vs `" + ep_accs[i].joint_names[ji] + "`)")
        if ep_accs[i].d0 > 0:
            if d0 == 0:
                d0 = ep_accs[i].d0
            elif d0 != ep_accs[i].d0:
                raise fail(OMX_E_FORMAT, "mcap: topic `" + topic + "` changes vector dimension across episodes (" + String(d0) + " vs " + String(ep_accs[i].d0) + ")")
        if ep_accs[i].d1 > 0:
            if d1 == 0:
                d1 = ep_accs[i].d1
            elif d1 != ep_accs[i].d1:
                raise fail(OMX_E_FORMAT, "mcap: topic `" + topic + "` changes vector dimension across episodes (" + String(d1) + " vs " + String(ep_accs[i].d1) + ")")
        if ep_accs[i].d2 > 0:
            if d2 == 0:
                d2 = ep_accs[i].d2
            elif d2 != ep_accs[i].d2:
                raise fail(OMX_E_FORMAT, "mcap: topic `" + topic + "` changes vector dimension across episodes (" + String(d2) + " vs " + String(ep_accs[i].d2) + ")")

    var t = Table()
    var c_ep = t.add_column("episode_index", INT)
    var c_lt = t.add_column("log_time", TIMESTAMP, scale=TS_UTC)

    var c0 = -1
    var c1 = -1
    var c2 = -1
    var only_twist6 = False

    if a0.schema_kind == _SCH_JOINT_STATE:
        var n_pos = opts.mapped_name(topic + ".position")
        if n_pos.byte_length() == 0:
            n_pos = opts.mapped_name(prefix + ".position")
        if n_pos.byte_length() == 0:
            n_pos = direct if direct.byte_length() > 0 else prefix + ".position"
        var n_vel = opts.mapped_name(topic + ".velocity")
        if n_vel.byte_length() == 0:
            n_vel = opts.mapped_name(prefix + ".velocity")
        if n_vel.byte_length() == 0:
            n_vel = (direct + ".velocity") if direct.byte_length() > 0 else prefix + ".velocity"
        var n_eff = opts.mapped_name(topic + ".effort")
        if n_eff.byte_length() == 0:
            n_eff = opts.mapped_name(prefix + ".effort")
        if n_eff.byte_length() == 0:
            n_eff = (direct + ".effort") if direct.byte_length() > 0 else prefix + ".effort"
        if d0 > 0:
            c0 = t.add_vector_column(n_pos, d0)
            feat_names.append(n_pos)
            if len(jnames) == d0:
                feat_joint_names[n_pos] = jnames.copy()
        if d1 > 0:
            c1 = t.add_vector_column(n_vel, d1)
            feat_names.append(n_vel)
            if len(jnames) == d1:
                feat_joint_names[n_vel] = jnames.copy()
        if d2 > 0:
            c2 = t.add_vector_column(n_eff, d2)
            feat_names.append(n_eff)
            if len(jnames) == d2:
                feat_joint_names[n_eff] = jnames.copy()
    elif a0.schema_kind == _SCH_IMU:
        var base = direct if direct.byte_length() > 0 else prefix
        var n0 = opts.mapped_name(topic + ".orientation")
        if n0.byte_length() == 0:
            n0 = base + ".orientation"
        var n1 = opts.mapped_name(topic + ".angular_velocity")
        if n1.byte_length() == 0:
            n1 = base + ".angular_velocity"
        var n2 = opts.mapped_name(topic + ".linear_acceleration")
        if n2.byte_length() == 0:
            n2 = base + ".linear_acceleration"
        c0 = t.add_vector_column(n0, 4)
        c1 = t.add_vector_column(n1, 3)
        c2 = t.add_vector_column(n2, 3)
        feat_names.append(n0)
        feat_names.append(n1)
        feat_names.append(n2)
    elif a0.schema_kind == _SCH_TWIST or a0.schema_kind == _SCH_TWIST_STAMPED:
        if direct.byte_length() > 0:
            only_twist6 = True
            c2 = t.add_vector_column(direct, 6)
            feat_names.append(direct)
            var tnames = List[String]()
            tnames.append("linear.x")
            tnames.append("linear.y")
            tnames.append("linear.z")
            tnames.append("angular.x")
            tnames.append("angular.y")
            tnames.append("angular.z")
            feat_joint_names[direct] = tnames^
        else:
            var n0 = opts.mapped_name(topic + ".linear")
            if n0.byte_length() == 0:
                n0 = prefix + ".linear"
            var n1 = opts.mapped_name(topic + ".angular")
            if n1.byte_length() == 0:
                n1 = prefix + ".angular"
            var n2 = opts.mapped_name(topic + ".twist")
            if n2.byte_length() == 0:
                n2 = prefix + ".twist"
            c0 = t.add_vector_column(n0, 3)
            c1 = t.add_vector_column(n1, 3)
            c2 = t.add_vector_column(n2, 6)
            feat_names.append(n0)
            feat_names.append(n1)
            feat_names.append(n2)
    elif a0.schema_kind == _SCH_COMPRESSED_IMAGE:
        var base = direct if direct.byte_length() > 0 else prefix
        var n_sz = opts.mapped_name(topic + ".byte_length")
        if n_sz.byte_length() == 0:
            n_sz = base + ".byte_length"
        c1 = t.add_column(n_sz, INT)
        feat_names.append(n_sz)
    elif a0.schema_kind == _SCH_STRING:
        var n_txt = opts.mapped_name(topic + ".data")
        if n_txt.byte_length() == 0:
            n_txt = opts.mapped_name(prefix + ".data")
        if n_txt.byte_length() == 0:
            n_txt = direct if direct.byte_length() > 0 else prefix + ".data"
        c0 = t.add_column(n_txt, TEXT)
        feat_names.append(n_txt)

    for e_i in range(len(ep_accs)):
        ref acc = ep_accs[e_i]
        var ep_id = Int64(ep_ids[e_i])
        var order = _row_order_by_log_time(acc.log_times)
        for r in order:
            t.append(c_ep, ep_id)
            t.append(c_lt, acc.log_times[r])
            if a0.schema_kind == _SCH_JOINT_STATE:
                if c0 >= 0:
                    if len(acc.v0[r]) == d0:
                        t.append_vector(c0, acc.v0[r])
                    else:
                        t.append_null(c0)
                if c1 >= 0:
                    if len(acc.v1[r]) == d1:
                        t.append_vector(c1, acc.v1[r])
                    else:
                        t.append_null(c1)
                if c2 >= 0:
                    if len(acc.v2[r]) == d2:
                        t.append_vector(c2, acc.v2[r])
                    else:
                        t.append_null(c2)
            elif a0.schema_kind == _SCH_IMU:
                t.append_vector(c0, acc.v0[r])
                t.append_vector(c1, acc.v1[r])
                t.append_vector(c2, acc.v2[r])
            elif a0.schema_kind == _SCH_TWIST or a0.schema_kind == _SCH_TWIST_STAMPED:
                if only_twist6:
                    t.append_vector(c2, acc.v2[r])
                else:
                    t.append_vector(c0, acc.v0[r])
                    t.append_vector(c1, acc.v1[r])
                    t.append_vector(c2, acc.v2[r])
            elif a0.schema_kind == _SCH_COMPRESSED_IMAGE:
                t.append(c1, acc.sizes[r])
            elif a0.schema_kind == _SCH_STRING:
                t.append_text(c0, acc.texts[r])
    t.check()
    return t^.share()


def _fps_json_num(fps: Float64) -> String:
    var iv = Int64(fps)
    if Float64(iv) == fps and iv > 0:
        return String(iv)
    return String(fps)


def open_mcap(path: String, options_json: String = "") raises -> Dataset:
    """Opens a single `.mcap` bag or a folder of `.mcap` bags as a `Dataset`, shredding standard ROS 2 messages and
    aligning multi-rate topics onto a spine frequency via F-249 `asof_join`."""
    var t0 = perf_counter_ns()
    var opts = _parse_options(options_json)

    var root = String(path)
    while root.byte_length() > 1 and root.endswith("/"):
        var cut = String(root[byte=:root.byte_length() - 1])
        root = cut

    var bag_files = List[String]()
    var ds_folder = root
    var ds_name = String()
    var single_file = False
    if isfile(root):
        single_file = True
        var pn = _parent_and_name(root)
        ds_folder = pn[0]
        ds_name = pn[1]
        bag_files.append(root)
    elif isdir(root):
        var pn = _parent_and_name(root)
        ds_name = pn[1]
        bag_files = _mcap_bag_files(root)
        if len(bag_files) == 0:
            raise fail(OMX_E_FORMAT, "`" + root + "` holds no `.mcap` files")
    else:
        raise fail(OMX_E_IO, "`" + root + "` is not a folder or an MCAP file this process can read")

    var trust = FileTrust(ds_folder, ds_name)
    var ds = Dataset(ds_folder, trust^)
    ds.reader = String("mcap")
    ds.version = String("v3.0")
    if single_file:
        ds.trust.check(root)
        ds.root = root
        ds.source_file = realpath(root)
    ds.data_files = len(bag_files)

    # Read each bag file via FileTrust + summary-first chunk pruning
    var all_topics = List[String]()
    var topic_seen = Dict[String, Int]()
    var folder_topics = List[String]()
    var folder_topic_seen = Dict[String, Int]()
    var per_topic_accs = List[List[_TopicAccum]]()
    var per_topic_eps = List[List[Int]]()
    var bag_spine_times = List[List[Int64]]()
    var bag_min_ns = List[Int64](length=len(bag_files), fill=Int64.MAX)
    var bag_max_ns = List[Int64](length=len(bag_files), fill=Int64.MIN)
    var bag_tasks = List[String](length=len(bag_files), fill=String())
    var total_chunks = 0
    var read_chunks = 0
    var robot_type = opts.robot_type

    for b_idx in range(len(bag_files)):
        var sum = _McapSummary()
        var res = _read_bag_topics(ds.trust, bag_files[b_idx], opts.topics, single_file and len(opts.topics) > 0,
                                   opts.has_start, opts.start_ns, opts.has_end, opts.end_ns, sum)
        total_chunks += res[1]
        read_chunks += res[2]
        for ch_e in sum.channels.items():
            var tp = ch_e.value.topic
            if tp not in folder_topic_seen:
                folder_topic_seen[tp] = 1
                folder_topics.append(tp)
        if robot_type.byte_length() == 0 and sum.meta_robot.byte_length() > 0:
            robot_type = sum.meta_robot
        bag_tasks[b_idx] = opts.task if opts.task.byte_length() > 0 else (sum.meta_task if sum.meta_task.byte_length() > 0 else String("ros2_bag"))
        for i in range(len(res[0])):
            var acc = res[0][i].copy()
            for t_ns in acc.log_times:
                if t_ns < bag_min_ns[b_idx]:
                    bag_min_ns[b_idx] = t_ns
                if t_ns > bag_max_ns[b_idx]:
                    bag_max_ns[b_idx] = t_ns
            var idx = topic_seen.get(acc.topic, -1)
            if idx < 0:
                idx = len(all_topics)
                topic_seen[acc.topic] = idx
                all_topics.append(acc.topic)
                per_topic_accs.append(List[_TopicAccum]())
                per_topic_eps.append(List[Int]())
            elif per_topic_accs[idx][0].schema_kind != acc.schema_kind:
                raise fail(OMX_E_FORMAT, "`" + bag_files[b_idx] + "`: topic `" + acc.topic + "` is a `" + acc.schema_name + "`, but `" +
                           bag_files[per_topic_eps[idx][0]] + "` has it as a `" + per_topic_accs[idx][0].schema_name + "`",
                           "open the bags one at a time, or choose other topics with the `topics` option")
            per_topic_accs[idx].append(acc^)
            per_topic_eps[idx].append(b_idx)

    if len(opts.topics) > 0:
        for wt in opts.topics:
            if wt not in topic_seen:
                var avail = String()
                for ai in range(len(folder_topics)):
                    avail += (", " if ai > 0 else "") + folder_topics[ai]
                raise fail(OMX_E_ARG, "`" + root + "`: topic `" + wt + "` is not present in MCAP" +
                           (" (available: " + avail + ")" if avail.byte_length() > 0 else " (no channels)"))

    if len(all_topics) == 0:
        raise fail(OMX_E_FORMAT, "`" + root + "`: MCAP holds no supported ROS 2 robotics topics (JointState, Imu, Twist, TwistStamped, CompressedImage)")

    # Choose the spine topic
    var spine_topic = opts.spine_topic
    if spine_topic.byte_length() > 0:
        if spine_topic not in topic_seen:
            raise fail(OMX_E_ARG, "`" + root + "`: spine_topic `" + spine_topic + "` is not among the selected topics")
    else:
        for i in range(len(all_topics)):
            if all_topics[i] == "/joint_states":
                spine_topic = all_topics[i]
                break
        if spine_topic.byte_length() == 0:
            for i in range(len(all_topics)):
                if per_topic_accs[i][0].schema_kind == _SCH_JOINT_STATE:
                    spine_topic = all_topics[i]
                    break
        if spine_topic.byte_length() == 0:
            spine_topic = all_topics[0]

    var spine_tidx = topic_seen[spine_topic]
    for _ in range(len(bag_files)):
        bag_spine_times.append(List[Int64]())
    for k in range(len(per_topic_eps[spine_tidx])):
        var ep_i = per_topic_eps[spine_tidx][k]
        ref st = per_topic_accs[spine_tidx][k].log_times
        var ord = _row_order_by_log_time(st)
        var sorted_t = List[Int64](capacity=len(ord))
        for r in ord:
            sorted_t.append(st[r])
        bag_spine_times[ep_i] = sorted_t^

    var fps = opts.fps
    if not opts.has_fps:
        var sample_times = List[Int64]()
        for b_idx in range(len(bag_files)):
            if len(bag_spine_times[b_idx]) >= 2:
                sample_times = bag_spine_times[b_idx].copy()
                break
        fps = _infer_fps(sample_times)
    ds.fps = fps
    ds.robot = robot_type if robot_type.byte_length() > 0 else String("ros2")

    # Build tasks table
    var tasks_t = Table()
    var tk_ci = tasks_t.add_column("task_index", INT)
    var tk_ct = tasks_t.add_column("task", TEXT)
    var task_code = Dict[String, Int]()
    for b_idx in range(len(bag_files)):
        var w = bag_tasks[b_idx]
        if w not in task_code:
            var tid = len(task_code)
            task_code[w] = tid
            tasks_t.append(tk_ci, Int64(tid))
            tasks_t.append_text(tk_ct, w)
    tasks_t.check()
    ds.tasks = tasks_t^.share()

    # Build spine table
    var spine = Table()
    var s_ep = spine.add_column("episode_index", INT)
    var s_fi = spine.add_column("frame_index", INT)
    var s_ix = spine.add_column("index", INT)
    var s_ti = spine.add_column("task_index", INT)
    var s_ts = spine.add_column("timestamp", FLOAT, scale=F32_COLUMN)
    var s_lt = spine.add_column("log_time", TIMESTAMP, scale=TS_UTC)

    var step_ns = Int64(1e9 / fps + 0.5)
    if step_ns < 1:
        step_ns = 1
    var step_u = step_ns.cast[DType.uint64]()
    var global_idx = Int64(0)
    for b_idx in range(len(bag_files)):
        var ticks = List[Int64]()
        if opts.has_fps:
            var have_span = False
            var t_min = Int64(0)
            var t_max = Int64(-1)
            if len(bag_spine_times[b_idx]) > 0:
                t_min = bag_spine_times[b_idx][0]
                t_max = bag_spine_times[b_idx][len(bag_spine_times[b_idx]) - 1]
                have_span = True
            elif bag_min_ns[b_idx] <= bag_max_ns[b_idx]:
                t_min = bag_min_ns[b_idx]
                t_max = bag_max_ns[b_idx]
                have_span = True
            if have_span and t_min <= t_max:
                var span_u = t_max.cast[DType.uint64]() - t_min.cast[DType.uint64]()
                var n_ticks_u = span_u // step_u + UInt64(1)
                if n_ticks_u > UInt64(_MAX_TICKS_PER_BAG):
                    raise fail(OMX_E_ARG, "mcap: uniform `fps` grid for `" + bag_files[b_idx] + "` would generate " +
                               String(n_ticks_u) + " ticks (limit " + String(_MAX_TICKS_PER_BAG) + ")",
                               "narrow the window with `start_ns` / `end_ns` or lower `fps`")
                var n_ticks = Int(n_ticks_u)
                ticks = List[Int64](capacity=n_ticks)
                var base_u = t_min.cast[DType.uint64]()
                for k in range(n_ticks):
                    ticks.append((base_u + UInt64(k) * step_u).cast[DType.int64]())
        else:
            ticks = bag_spine_times[b_idx].copy()
        var ep_len = len(ticks)
        var t_origin = ticks[0] if ep_len > 0 else Int64(0)
        var t_id = Int64(task_code[bag_tasks[b_idx]])
        for fi in range(ep_len):
            spine.append(s_ep, Int64(b_idx))
            spine.append(s_fi, Int64(fi))
            spine.append(s_ix, global_idx)
            spine.append(s_ti, t_id)
            var sec_f32 = Float64(Float32(Float64(ticks[fi].cast[DType.uint64]() - t_origin.cast[DType.uint64]()) / 1e9))
            spine.append_float(s_ts, sec_f32)
            spine.append(s_lt, ticks[fi])
            global_idx += 1

    spine.check()

    # Align every topic onto the spine via F-249 `asof_join` (`BY episode_index`, `left_outer = True`)
    var cur_frames = spine^.share()
    var feat_names = List[String]()
    var feat_joint_names = Dict[String, List[String]]()
    var seen_feat = Dict[String, Int]()
    seen_feat["episode_index"] = 1
    seen_feat["frame_index"] = 1
    seen_feat["index"] = 1
    seen_feat["task_index"] = 1
    seen_feat["timestamp"] = 1
    seen_feat["log_time"] = 1

    # Align spine topic first, then all remaining topics in deterministic order
    var align_order = List[Int]()
    align_order.append(spine_tidx)
    for i in range(len(all_topics)):
        if i != spine_tidx:
            align_order.append(i)

    for tidx in align_order:
        var t_feats = List[String]()
        var rhs = _build_episode_topic_table(per_topic_accs[tidx], per_topic_eps[tidx], opts, t_feats, feat_joint_names)
        if rhs.columns() <= 2:
            continue
        var l_cols = List[Int]()
        var out_names = List[String]()
        for c in range(cur_frames.columns()):
            l_cols.append(c)
            out_names.append(cur_frames.name(c))
        var r_cols = List[Int]()
        for c in range(2, rhs.columns()):
            var nm = rhs.name(c)
            if nm in seen_feat:
                raise fail(OMX_E_ARG, "mcap: duplicate aligned feature column `" + nm + "` (use `feature_map` to disambiguate)")
            seen_feat[nm] = 1
            feat_names.append(nm)
            r_cols.append(c)
            out_names.append(nm)
        var l_by = List[Int]()
        l_by.append(cur_frames.index("episode_index"))
        var r_by = List[Int]()
        r_by.append(0)
        var spec = AsofSpec(cur_frames.index("log_time"), 1, l_by^, r_by^,
                            direction=opts.direction, strict=False, left_outer=True,
                            has_tol=opts.has_tol, tol_i64=opts.tol_ns)
        var joined = asof_join(cur_frames, rhs, spec, l_cols^, r_cols^, out_names^, device=CPU)
        joined.check()
        cur_frames = joined^.share()

    # Optional `drop_incomplete`: retain only spine rows where every aligned feature column is non-NULL
    if opts.drop_incomplete and len(feat_names) > 0:
        var fcols = List[Int]()
        for fname in feat_names:
            var fc = cur_frames.index(fname)
            if fc >= 0:
                fcols.append(fc)
        var keep = List[Int]()
        for r in range(cur_frames.rows()):
            var ok = True
            for fc in fcols:
                if cur_frames.is_null(fc, r):
                    ok = False
                    break
            if ok:
                keep.append(r)
        if len(keep) < cur_frames.rows():
            var all_cols = List[Int](capacity=cur_frames.columns())
            for c in range(cur_frames.columns()):
                all_cols.append(c)
            var flt = take_rows(cur_frames, keep, all_cols)
            var c_ep = flt.index("episode_index")
            var c_fi = flt.index("frame_index")
            var c_ix = flt.index("index")
            var c_ts = flt.index("timestamp")
            var c_lt = flt.index("log_time")
            var cur_ep = Int64(-1)
            var ep_fi = Int64(0)
            var ep_t0 = Int64(0)
            for r in range(flt.rows()):
                var ep_v = flt.cols[c_ep].values[r]
                var lt_v = flt.cols[c_lt].values[r]
                if ep_v != cur_ep:
                    cur_ep = ep_v
                    ep_fi = 0
                    ep_t0 = lt_v
                flt.cols[c_fi].values[r] = ep_fi
                flt.cols[c_ix].values[r] = Int64(r)
                var sec_f32 = Float64(Float32(Float64(lt_v.cast[DType.uint64]() - ep_t0.cast[DType.uint64]()) / 1e9))
                flt.cols[c_ts].values[r] = Int64(sec_f32.to_bits())
                ep_fi += 1
            flt.check()
            cur_frames = flt^.share()

    # Build episodes table from final aligned `cur_frames` counts
    var ep_counts = List[Int](length=len(bag_files), fill=0)
    var cf_ep = cur_frames.index("episode_index")
    for r in range(cur_frames.rows()):
        var ei = Int(cur_frames.get(cf_ep, r))
        if ei >= 0 and ei < len(ep_counts):
            ep_counts[ei] += 1
    var ep_t = Table()
    var e_ei = ep_t.add_column("episode_index", INT)
    var e_len = ep_t.add_column("length", INT)
    var e_task = ep_t.add_column("task", TEXT)
    var e_sec = ep_t.add_column("seconds", FLOAT)
    var e_rob = ep_t.add_column("robot", TEXT)
    for b_idx in range(len(bag_files)):
        var ep_len = ep_counts[b_idx]
        ds._ep_index[b_idx] = b_idx
        ep_t.append(e_ei, Int64(b_idx))
        ep_t.append(e_len, Int64(ep_len))
        ep_t.append_text(e_task, bag_tasks[b_idx])
        ep_t.append_float(e_sec, Float64(ep_len) / fps)
        ep_t.append_text(e_rob, ds.robot)
    ep_t.check()
    ds.episodes = ep_t^.share()

    ds.frames = cur_frames
    ds.total_episodes = ds.episodes.rows()
    ds.total_frames = ds.frames.rows()

    # Synthesize LeRobot v3 compatible info_json (+ "mcap" summary metadata)
    var fps_str = _fps_json_num(fps)
    var info = String('{\n  "codebase_version": "v3.0"')
    info += ',\n  "robot_type": ' + json_string(ds.robot)
    info += ',\n  "total_episodes": ' + String(ds.total_episodes)
    info += ',\n  "total_frames": ' + String(ds.total_frames)
    info += ',\n  "total_tasks": ' + String(ds.tasks.rows())
    info += ',\n  "chunks_size": 1000'
    info += ',\n  "fps": ' + fps_str
    info += ',\n  "splits": {"train": "0:' + String(ds.total_episodes) + '"}'
    info += ',\n  "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"'
    info += ',\n  "video_path": null'
    info += ',\n  "source_format": "mcap"'
    info += ',\n  "features": {'
    var first_f = True
    for fname in feat_names:
        var fc = ds.frames.index(fname)
        if fc < 0:
            continue
        var fk = ds.frames.kind(fc)
        var dtype = String("float32") if fk == VECTOR else (String("int64") if fk == INT else (String("string") if fk == TEXT else String("float64")))
        var dim = ds.frames.dim(fc) if fk == VECTOR else 1
        var names_json = String("null")
        if fname in feat_joint_names:
            ref jn = feat_joint_names[fname]
            names_json = "["
            for ji in range(len(jn)):
                names_json += (", " if ji > 0 else "") + json_string(jn[ji])
            names_json += "]"
        info += ("\n    " if first_f else ",\n    ") + json_string(fname) + ': {"dtype": "' + dtype + '", "shape": [' + String(dim) + '], "names": ' + names_json + ', "fps": ' + fps_str + '}'
        first_f = False
    var std_cols = List[String]()
    std_cols.append("timestamp")
    std_cols.append("frame_index")
    std_cols.append("episode_index")
    std_cols.append("index")
    std_cols.append("task_index")
    std_cols.append("log_time")
    for sc in std_cols:
        var dt = String("float32") if sc == "timestamp" else String("int64")
        info += ("\n    " if first_f else ",\n    ") + json_string(sc) + ': {"dtype": "' + dt + '", "shape": [1], "names": null, "fps": ' + fps_str + '}'
        first_f = False
    info += "\n  }"
    info += ',\n  "mcap": {"spine_topic": ' + json_string(spine_topic) + ', "chunks_total": ' + String(total_chunks) + ', "chunks_read": ' + String(read_chunks) + ', "topics": ['
    for i in range(len(all_topics)):
        info += (", " if i > 0 else "") + json_string(all_topics[i])
    info += "]}\n}\n"
    ds.info_json = info^
    ds.open_seconds = Float64(perf_counter_ns() - t0) / 1e9
    return ds^
