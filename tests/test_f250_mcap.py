"""F-250: Native ROS 2 `.mcap` container reader, CDR / JSON shredder, multi-rate ASOF spine alignment, and LeRobot v3 export."""
from __future__ import annotations

import json
import os
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

import omxcore.robot as robot
from omxcore.robot import _lib
from omxcore.robot.errors import ArgError, FileError, FormatError, UnsupportedError

ROOT = Path(__file__).resolve().parent.parent
MX_BIN = ROOT / "build" / "mx"
MCAP_MAGIC = b"\x89MCAP0\r\n"

OP_HEADER = 0x01
OP_FOOTER = 0x02
OP_SCHEMA = 0x03
OP_CHANNEL = 0x04
OP_MESSAGE = 0x05
OP_CHUNK = 0x06
OP_MESSAGE_INDEX = 0x07
OP_CHUNK_INDEX = 0x08
OP_METADATA = 0x0C
OP_METADATA_INDEX = 0x0D
OP_DATA_END = 0x0F


# ── Pure-Python MCAP v0 + ROS 2 CDR builder ──────────────────────────────────────────────────────────────────────

def _mcap_str(s: str | bytes) -> bytes:
    b = s.encode("utf-8") if isinstance(s, str) else s
    return struct.pack("<I", len(b)) + b


def _mcap_bytes(b: bytes) -> bytes:
    return struct.pack("<I", len(b)) + b


def _mcap_map(d: dict[str, str]) -> bytes:
    body = b"".join(_mcap_str(k) + _mcap_str(v) for k, v in d.items())
    return struct.pack("<I", len(body)) + body


def _mcap_rec(op: int, body: bytes) -> bytes:
    return bytes([op]) + struct.pack("<Q", len(body)) + body


class CdrEncoder:
    """Encodes standard ROS 2 messages in XCDR1 / XCDR2 (little- or big-endian) with spec-exact payload alignment."""

    def __init__(self, *, little_endian: bool = True, xcdr2: bool = False):
        self.le = little_endian
        self.xcdr2 = xcdr2
        if xcdr2:
            self.encap = b"\x00\x07\x00\x00" if little_endian else b"\x00\x06\x00\x00"
        else:
            self.encap = b"\x00\x01\x00\x00" if little_endian else b"\x00\x00\x00\x00"
        self.buf = bytearray()

    @property
    def _e(self) -> str:
        return "<" if self.le else ">"

    def align(self, n: int) -> None:
        # In XCDR2, 8-byte primitives align to 4 bytes; in XCDR1, 8-byte primitives align to 8 bytes relative to payload start.
        eff = 4 if (self.xcdr2 and n == 8) else n
        rem = len(self.buf) % eff
        if rem:
            self.buf.extend(b"\x00" * (eff - rem))

    def u32(self, v: int) -> None:
        self.align(4)
        self.buf.extend(struct.pack(self._e + "I", v))

    def i32(self, v: int) -> None:
        self.align(4)
        self.buf.extend(struct.pack(self._e + "i", v))

    def f64(self, v: float) -> None:
        self.align(8)
        self.buf.extend(struct.pack(self._e + "d", v))

    def string(self, s: str) -> None:
        b = s.encode("utf-8") + b"\x00"
        self.u32(len(b))
        self.buf.extend(b)

    def string_seq(self, vals: list[str], *, dheader: bool = False) -> None:
        if dheader:
            self.align(4)
            dpos = len(self.buf)
            self.buf.extend(b"\x00\x00\x00\x00")
            body_start = len(self.buf)
            self.u32(len(vals))
            for s in vals:
                self.string(s)
            dlen = len(self.buf) - body_start
            self.buf[dpos:dpos + 4] = struct.pack(self._e + "I", dlen)
        else:
            self.u32(len(vals))
            for s in vals:
                self.string(s)

    def f64_seq(self, vals: list[float] | tuple[float, ...]) -> None:
        self.u32(len(vals))
        if vals:
            self.align(8)
            self.buf.extend(struct.pack(f"{self._e}{len(vals)}d", *vals))

    def f64_fixed(self, vals: list[float] | tuple[float, ...]) -> None:
        self.align(8)
        self.buf.extend(struct.pack(f"{self._e}{len(vals)}d", *vals))

    def header(self, stamp_ns: int, frame_id: str = "base_link") -> None:
        sec = int(stamp_ns // 1_000_000_000)
        nsec = int(stamp_ns % 1_000_000_000)
        self.i32(sec)
        self.u32(nsec)
        self.string(frame_id)

    def finish(self) -> bytes:
        return self.encap + bytes(self.buf)


def encode_joint_state_cdr(stamp_ns: int, names: list[str], pos: list[float], vel: list[float] | None = None,
                           eff: list[float] | None = None, *, frame_id: str = "arm",
                           little_endian: bool = True, xcdr2: bool = False, dheader_names: bool = False) -> bytes:
    c = CdrEncoder(little_endian=little_endian, xcdr2=xcdr2)
    c.header(stamp_ns, frame_id)
    c.string_seq(names, dheader=dheader_names)
    c.f64_seq(pos)
    c.f64_seq(vel or [])
    c.f64_seq(eff or [])
    return c.finish()


def encode_imu_cdr(stamp_ns: int, quat: list[float], ang_vel: list[float], lin_acc: list[float],
                   *, frame_id: str = "imu_link", little_endian: bool = True, xcdr2: bool = False) -> bytes:
    c = CdrEncoder(little_endian=little_endian, xcdr2=xcdr2)
    c.header(stamp_ns, frame_id)
    c.f64_fixed(quat)
    c.f64_fixed([0.0] * 9)
    c.f64_fixed(ang_vel)
    c.f64_fixed([0.0] * 9)
    c.f64_fixed(lin_acc)
    c.f64_fixed([0.0] * 9)
    return c.finish()


def encode_twist_cdr(lin: list[float], ang: list[float], *, stamped: bool = False, stamp_ns: int = 0,
                     frame_id: str = "cmd", little_endian: bool = True, xcdr2: bool = False) -> bytes:
    c = CdrEncoder(little_endian=little_endian, xcdr2=xcdr2)
    if stamped:
        c.header(stamp_ns, frame_id)
    c.f64_fixed(lin)
    c.f64_fixed(ang)
    return c.finish()


def encode_compressed_image_cdr(stamp_ns: int, fmt: str, payload: bytes, *, frame_id: str = "cam_top",
                                little_endian: bool = True, xcdr2: bool = False) -> bytes:
    c = CdrEncoder(little_endian=little_endian, xcdr2=xcdr2)
    c.header(stamp_ns, frame_id)
    c.string(fmt)
    c.u32(len(payload))
    c.buf.extend(payload)
    return c.finish()


class McapBuilder:
    """Builds spec-valid MCAP v0 files (Metadata in Data + DataEnd + MetadataIndex & ChunkIndex in Summary, or unindexed)."""

    def __init__(self, profile: str = "ros2"):
        self.profile = profile
        self.schemas: list[tuple[int, str, str, bytes]] = []
        self.channels: list[tuple[int, int, str, str, dict[str, str]]] = []
        self.metadata: list[tuple[str, dict[str, str]]] = []
        self.chunks: list[dict] = []
        self.raw_messages: list[tuple[int, int, int, int, bytes]] = []

    def add_schema(self, name: str, encoding: str = "ros2msg", data: bytes = b"") -> int:
        sid = len(self.schemas) + 1
        self.schemas.append((sid, name, encoding, data))
        return sid

    def add_channel(self, schema_id: int, topic: str, message_encoding: str = "cdr",
                    metadata: dict[str, str] | None = None) -> int:
        cid = len(self.channels) + 1
        self.channels.append((cid, schema_id, topic, message_encoding, metadata or {}))
        return cid

    def add_metadata(self, name: str, fields: dict[str, str]) -> None:
        self.metadata.append((name, fields))

    def add_chunk(self, messages: list[tuple[int, int, int, int, bytes]], *, compression: str = "zstd",
                  write_message_index: bool = True, corrupt_compressed_payload: bool = False,
                  embed_defs: bool = False) -> None:
        self.chunks.append({
            "messages": list(messages),
            "compression": compression,
            "write_message_index": write_message_index,
            "corrupt_compressed_payload": corrupt_compressed_payload,
            "embed_defs": embed_defs,
        })

    def add_unindexed_message(self, channel_id: int, seq: int, log_ns: int, pub_ns: int, data: bytes) -> None:
        self.raw_messages.append((channel_id, seq, log_ns, pub_ns, data))

    def to_bytes(self, *, indexed: bool = True, bad_summary_crc: bool = False, bad_chunk_crc: bool = False,
                 emit_top_level_defs: bool = True) -> bytes:
        out = bytearray(MCAP_MAGIC)
        out.extend(_mcap_rec(OP_HEADER, _mcap_str(self.profile) + _mcap_str("omxcore-test")))
        data_section_start = len(out)

        schema_recs: list[bytes] = []
        for sid, name, enc, sdata in self.schemas:
            rec = _mcap_rec(OP_SCHEMA, struct.pack("<H", sid) + _mcap_str(name) + _mcap_str(enc) + _mcap_bytes(sdata))
            schema_recs.append(rec)
            if emit_top_level_defs:
                out.extend(rec)

        channel_recs: list[bytes] = []
        for cid, sid, topic, menc, md in self.channels:
            rec = _mcap_rec(OP_CHANNEL, struct.pack("<HH", cid, sid) + _mcap_str(topic) + _mcap_str(menc) + _mcap_map(md))
            channel_recs.append(rec)
            if emit_top_level_defs:
                out.extend(rec)

        # Spec-compliant Metadata (0x0C) in Data section + MetadataIndex (0x0D) in Summary section
        meta_idx_recs: list[bytes] = []
        for mname, mfields in self.metadata:
            m_ofs = len(out)
            rec = _mcap_rec(OP_METADATA, _mcap_str(mname) + _mcap_map(mfields))
            out.extend(rec)
            mi_body = struct.pack("<QQ", m_ofs, len(rec)) + _mcap_str(mname)
            meta_idx_recs.append(_mcap_rec(OP_METADATA_INDEX, mi_body))

        chunk_indices: list[bytes] = []
        zstd_codec = pa.Codec("zstd")

        for ch in self.chunks:
            msgs = ch["messages"]
            uncomp = bytearray()
            if ch.get("embed_defs", False):
                for r in schema_recs:
                    uncomp.extend(r)
                for r in channel_recs:
                    uncomp.extend(r)
            per_chan_idx: dict[int, list[tuple[int, int]]] = {}
            min_t = (1 << 63) - 1
            max_t = 0
            for cid, seq, log_ns, pub_ns, payload in msgs:
                msg_ofs = len(uncomp)
                uncomp.extend(_mcap_rec(OP_MESSAGE, struct.pack("<HIQQ", cid, seq, log_ns, pub_ns) + payload))
                per_chan_idx.setdefault(cid, []).append((log_ns, msg_ofs))
                min_t = min(min_t, log_ns)
                max_t = max(max_t, log_ns)
            if not msgs:
                min_t, max_t = 0, 0

            raw_bytes = bytes(uncomp)
            crc = zlib.crc32(raw_bytes) & 0xFFFFFFFF
            if bad_chunk_crc:
                crc ^= 0xDEADBEEF

            comp = ch["compression"]
            if comp == "" or comp == "none":
                comp_name = ""
                comp_bytes = raw_bytes
            elif comp == "zstd":
                comp_name = "zstd"
                comp_bytes = bytes(zstd_codec.compress(raw_bytes))
            else:
                comp_name = comp
                comp_bytes = b"fake-" + raw_bytes

            if ch["corrupt_compressed_payload"]:
                comp_bytes = b"\xff\x00corrupted-zstd-payload"

            chunk_start = len(out)
            chunk_body = (
                struct.pack("<QQQI", min_t, max_t, len(raw_bytes), crc)
                + _mcap_str(comp_name)
                + struct.pack("<Q", len(comp_bytes))
                + comp_bytes
            )
            chunk_rec = _mcap_rec(OP_CHUNK, chunk_body)
            out.extend(chunk_rec)

            msg_idx_offsets: dict[int, int] = {}
            msg_idx_start = len(out)
            if ch["write_message_index"]:
                for cid, pairs in sorted(per_chan_idx.items()):
                    msg_idx_offsets[cid] = len(out)
                    arr = b"".join(struct.pack("<QQ", t_ns, ofs) for t_ns, ofs in pairs)
                    mi_body = struct.pack("<HI", cid, len(arr)) + arr
                    out.extend(_mcap_rec(OP_MESSAGE_INDEX, mi_body))
            msg_idx_len = len(out) - msg_idx_start

            offsets_arr = b"".join(struct.pack("<HQ", cid, ofs) for cid, ofs in msg_idx_offsets.items())
            ci_body = (
                struct.pack("<QQQQI", min_t, max_t, chunk_start, len(chunk_rec), len(offsets_arr))
                + offsets_arr
                + struct.pack("<Q", msg_idx_len)
                + _mcap_str(comp_name)
                + struct.pack("<QQ", len(comp_bytes), len(raw_bytes))
            )
            chunk_indices.append(_mcap_rec(OP_CHUNK_INDEX, ci_body))

        for cid, seq, log_ns, pub_ns, payload in self.raw_messages:
            out.extend(_mcap_rec(OP_MESSAGE, struct.pack("<HIQQ", cid, seq, log_ns, pub_ns) + payload))

        data_crc = zlib.crc32(bytes(out[data_section_start:])) & 0xFFFFFFFF
        out.extend(_mcap_rec(OP_DATA_END, struct.pack("<I", data_crc)))

        if indexed:
            summary_start = len(out)
            for r in schema_recs:
                out.extend(r)
            for r in channel_recs:
                out.extend(r)
            for r in meta_idx_recs:
                out.extend(r)
            for r in chunk_indices:
                out.extend(r)
            summary_offset_start = 0
            footer_prefix = bytes([OP_FOOTER]) + struct.pack("<QQQ", 20, summary_start, summary_offset_start)
            summary_crc = zlib.crc32(bytes(out[summary_start:]) + footer_prefix) & 0xFFFFFFFF
            if bad_summary_crc:
                summary_crc ^= 0x12345678
            out.extend(footer_prefix + struct.pack("<I", summary_crc))
        else:
            out.extend(_mcap_rec(OP_FOOTER, struct.pack("<QQI", 0, 0, 0)))

        out.extend(MCAP_MAGIC)
        return bytes(out)


# ── 1. Summary-in-place Chunk & MessageIndex Pruning ─────────────────────────────────────────────────────────────

def test_summary_chunk_and_message_index_pruning(tmp_path: Path):
    """Summary-first reader skips chunks outside `[start_ns, end_ns)`, skips chunks lacking the requested channel, and
    skips chunks whose per-channel `MessageIndex` has no timestamps in `[start_ns, end_ns)` WITHOUT decompressing them."""
    b = McapBuilder()
    s_js = b.add_schema("sensor_msgs/msg/JointState", "ros2msg")
    s_imu = b.add_schema("sensor_msgs/msg/Imu", "ros2msg")
    c_js = b.add_channel(s_js, "/joint_states", "cdr")
    c_imu = b.add_channel(s_imu, "/imu/data", "cdr")

    # Chunks 0, 1, 3, 4 are outside [2s, 3s) AND have corrupted zstd payloads to prove they are never decompressed!
    for sec in range(5):
        t0 = sec * 1_000_000_000
        msgs = [
            (c_js, sec * 2, t0 + 100_000_000, t0 + 100_000_000,
             encode_joint_state_cdr(t0 + 100_000_000, ["j0", "j1"], [float(sec), float(sec + 10)])),
            (c_js, sec * 2 + 1, t0 + 500_000_000, t0 + 500_000_000,
             encode_joint_state_cdr(t0 + 500_000_000, ["j0", "j1"], [float(sec) + 0.5, float(sec + 10) + 0.5])),
        ]
        b.add_chunk(msgs, compression="zstd", corrupt_compressed_payload=(sec != 2))

    # Chunk 5 overlaps [2s, 3s) ONLY on /imu/data (at 0s and 10s), while /joint_states in Chunk 5 is at 8s..9s!
    # MessageIndex pruning must skip Chunk 5 without decompressing its (corrupted!) payload!
    b.add_chunk([
        (c_imu, 0, 0, 0, encode_imu_cdr(0, [0, 0, 0, 1], [0, 0, 0], [0, 0, 9.81])),
        (c_js, 99, 8_500_000_000, 8_500_000_000, encode_joint_state_cdr(8_500_000_000, ["j0", "j1"], [99.0, 99.0])),
        (c_imu, 1, 10_000_000_000, 10_000_000_000, encode_imu_cdr(10_000_000_000, [0, 0, 0, 1], [0, 0, 0], [0, 0, 9.81])),
    ], compression="zstd", corrupt_compressed_payload=True)

    # Chunk 6 has time in [2s, 3s), but ONLY for /imu/data (channel pruning must skip it without decompressing!).
    b.add_chunk([
        (c_imu, 2, 2_200_000_000, 2_200_000_000, encode_imu_cdr(2_200_000_000, [0, 0, 0, 1], [0, 0, 0], [0, 0, 9.81])),
    ], compression="zstd", corrupt_compressed_payload=True)

    bag = tmp_path / "pruned.mcap"
    bag.write_bytes(b.to_bytes(indexed=True))

    tbl, stats = _lib.read_mcap_topic(bag, "/joint_states", start_ns=2_000_000_000, end_ns=3_000_000_000, return_stats=True)
    assert stats == {"chunks_total": 7, "chunks_read": 1}
    assert tbl.num_rows == 2
    assert tbl.schema.field("log_time").type == pa.timestamp("ns", tz="UTC")
    assert tbl.column("log_time").cast(pa.int64()).to_pylist() == [2_100_000_000, 2_500_000_000]
    assert tbl.column("position").to_pylist() == [[2.0, 12.0], [2.5, 12.5]]


def test_unindexed_streaming_fallback(tmp_path: Path):
    """When `summary_start == 0` (crash-truncated or streaming bag without Summary), the reader falls back cleanly."""
    b = McapBuilder()
    s_tw = b.add_schema("geometry_msgs/msg/Twist", "ros2msg")
    c_tw = b.add_channel(s_tw, "/cmd_vel", "cdr")
    b.add_chunk([(c_tw, 0, 1_000, 1_000, encode_twist_cdr([1.0, 2.0, 3.0], [0.1, 0.2, 0.3]))], compression="")
    b.add_unindexed_message(c_tw, 1, 2_000, 2_000, encode_twist_cdr([4.0, 5.0, 6.0], [0.4, 0.5, 0.6]))

    bag = tmp_path / "unindexed.mcap"
    bag.write_bytes(b.to_bytes(indexed=False))

    tbl = robot.read_mcap(bag, "/cmd_vel")
    assert tbl.num_rows == 2
    assert np.allclose(tbl.column("linear").to_pylist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    assert np.allclose(tbl.column("angular").to_pylist(), [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])


# ── 2. CDR (XCDR1/XCDR2 LE/BE) & JSON Shredders + 64-bit Epoch Precision + SQL ASOF JOIN ─────────────────────────

@pytest.mark.parametrize("little_endian,xcdr2", [(True, False), (False, False), (True, True), (False, True)])
def test_cdr_variants_and_all_ros2_schemas(tmp_path: Path, little_endian: bool, xcdr2: bool):
    """Shreds XCDR1/XCDR2 LE & BE across JointState, Imu, Twist, TwistStamped, CompressedImage with exact ns precision."""
    t_epoch = 1_796_191_200_123_456_789  # full 64-bit 2026 epoch ns (beyond Float64 53-bit mantissa)
    b = McapBuilder()
    c_js = b.add_channel(b.add_schema("sensor_msgs/msg/JointState"), "/joint_states", "cdr")
    c_imu = b.add_channel(b.add_schema("sensor_msgs/msg/Imu"), "/imu", "cdr")
    c_tw = b.add_channel(b.add_schema("geometry_msgs/msg/Twist"), "/cmd_vel", "cdr")
    c_tws = b.add_channel(b.add_schema("geometry_msgs/msg/TwistStamped"), "/cmd_stamped", "cdr")
    c_img = b.add_channel(b.add_schema("sensor_msgs/msg/CompressedImage"), "/cam/compressed", "cdr")

    b.add_chunk([
        (c_js, 0, t_epoch, t_epoch + 5,
         encode_joint_state_cdr(t_epoch - 3, ["shoulder", "elbow"], [0.25, -0.75], [1.5, -1.5], [0.1, 0.2],
                                little_endian=little_endian, xcdr2=xcdr2)),
        (c_imu, 0, t_epoch, t_epoch,
         encode_imu_cdr(t_epoch, [0.0, 0.0, 0.0, 1.0], [0.01, 0.02, 0.03], [0.0, 0.0, 9.81],
                        little_endian=little_endian, xcdr2=xcdr2)),
        (c_tw, 0, t_epoch, t_epoch,
         encode_twist_cdr([0.5, 0.0, 0.0], [0.0, 0.0, -0.25], little_endian=little_endian, xcdr2=xcdr2)),
        (c_tws, 0, t_epoch, t_epoch,
         encode_twist_cdr([1.0, 2.0, 3.0], [4.0, 5.0, 6.0], stamped=True, stamp_ns=t_epoch, frame_id="ee",
                          little_endian=little_endian, xcdr2=xcdr2)),
        (c_img, 0, t_epoch, t_epoch,
         encode_compressed_image_cdr(t_epoch, "jpeg", b"\xff\xd8\xff\xd9" * 8, frame_id="wrist_cam",
                                     little_endian=little_endian, xcdr2=xcdr2)),
    ], compression="zstd")

    bag = tmp_path / "cdr.mcap"
    bag.write_bytes(b.to_bytes())

    js = robot.read_mcap(bag, "/joint_states")
    assert js.column("log_time").cast(pa.int64()).to_pylist() == [t_epoch]
    assert js.column("publish_time").cast(pa.int64()).to_pylist() == [t_epoch + 5]
    assert js.column("header_stamp").cast(pa.int64()).to_pylist() == [t_epoch - 3]
    assert js.column("frame_id").to_pylist() == ["arm"]
    assert np.allclose(js.column("position").to_pylist(), [[0.25, -0.75]])
    assert np.allclose(js.column("velocity").to_pylist(), [[1.5, -1.5]])
    assert np.allclose(js.column("effort").to_pylist(), [[0.1, 0.2]])

    imu = robot.read_mcap(bag, "/imu")
    assert np.allclose(imu.column("orientation").to_pylist(), [[0.0, 0.0, 0.0, 1.0]])
    assert np.allclose(imu.column("angular_velocity").to_pylist(), [[0.01, 0.02, 0.03]])
    assert np.allclose(imu.column("linear_acceleration").to_pylist(), [[0.0, 0.0, 9.81]])

    tws = robot.read_mcap(bag, "/cmd_stamped")
    assert tws.column("frame_id").to_pylist() == ["ee"]
    assert np.allclose(tws.column("twist").to_pylist(), [[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]])

    img = robot.read_mcap(bag, "/cam/compressed")
    assert img.column("frame_id").to_pylist() == ["wrist_cam"]
    assert img.column("format").to_pylist() == ["jpeg"]
    assert img.column("byte_length").to_pylist() == [32]


def test_json_shredding_and_sql_asof_join(tmp_path: Path):
    """JSON-encoded ROS 2 topics shred into TIMESTAMP[ns] + VECTOR columns and join directly via SQL ASOF JOIN."""
    b = McapBuilder()
    c_js = b.add_channel(b.add_schema("sensor_msgs/JointState", "jsonschema"), "/joint_states", "json")
    c_cmd = b.add_channel(b.add_schema("geometry_msgs/Twist", "jsonschema"), "/cmd_vel", "json")

    t0 = 1_796_191_200_000_000_000
    b.add_chunk([
        (c_cmd, 0, t0, t0, json.dumps({"linear": {"x": 0.2, "y": 0.0, "z": 0.0}, "angular": {"x": 0, "y": 0, "z": 0.5}}).encode()),
        (c_cmd, 1, t0 + 20_000_000, t0 + 20_000_000, json.dumps({"linear": {"x": 0.8, "y": 0.0, "z": 0.0}, "angular": {"x": 0, "y": 0, "z": -0.5}}).encode()),
        (c_js, 0, t0 + 10_000_000, t0 + 10_000_000, json.dumps({
            "header": {"stamp": {"sec": 1796191200, "nanosec": 10_000_000}, "frame_id": "base"},
            "name": ["j0", "j1", "j2"],
            "position": [1.0, 2.0, 3.0],
        }).encode()),
        (c_js, 1, t0 + 30_000_000, t0 + 30_000_000, json.dumps({
            "header": {"stamp": {"sec": 1796191200, "nanosec": 30_000_000}, "frame_id": "base"},
            "name": ["j0", "j1", "j2"],
            "position": [4.0, 5.0, 6.0],
        }).encode()),
    ], compression="zstd")

    bag = tmp_path / "json_bag.mcap"
    bag.write_bytes(b.to_bytes())

    js = robot.read_mcap(bag, "/joint_states")
    cmd = robot.read_mcap(bag, "/cmd_vel")

    devices = ["cpu", "gpu"] if _lib.gpu_available() else ["cpu"]
    for dev in devices:
        aligned = robot.sql(
            "SELECT j.log_time, j.position, c.linear FROM js j ASOF JOIN cmd c ON j.log_time >= c.log_time",
            tables={"js": js, "cmd": cmd},
            device=dev,
        )
        assert aligned.num_rows == 2
        assert np.allclose(aligned.column("position").to_pylist(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        assert np.allclose(aligned.column("linear").to_pylist(), [[0.2, 0.0, 0.0], [0.8, 0.0, 0.0]])


# ── 3. Multi-rate `robot.open`, Multi-bag Folder, Horizon Windows & LeRobot v3 Export ────────────────────────────

def _write_multirate_bag(path: Path, *, ep_offset_s: int = 0, task: str = "Pick up the cube") -> None:
    b = McapBuilder()
    b.add_metadata("omxcore", {"robot_type": "so100", "task": task})
    c_js = b.add_channel(b.add_schema("sensor_msgs/msg/JointState"), "/joint_states", "cdr")
    c_imu = b.add_channel(b.add_schema("sensor_msgs/msg/Imu"), "/imu/data", "cdr")
    c_cmd = b.add_channel(b.add_schema("geometry_msgs/msg/Twist"), "/cmd_vel", "cdr")

    base_ns = (1_700_000_000 + ep_offset_s * 100) * 1_000_000_000
    msgs: list[tuple[int, int, int, int, bytes]] = []
    # /imu/data at 200 Hz (every 5 ms for 100 ms -> 21 samples)
    for k in range(21):
        t = base_ns + k * 5_000_000
        msgs.append((c_imu, k, t, t, encode_imu_cdr(t, [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, float(k)], [0.0, 0.0, 9.81])))
    # /joint_states at 100 Hz (every 10 ms for 100 ms -> 11 samples)
    for k in range(11):
        t = base_ns + k * 10_000_000
        v = float(ep_offset_s * 100 + k)
        msgs.append((c_js, k, t, t, encode_joint_state_cdr(t, ["j0", "j1", "j2", "j3", "j4", "j5"], [v + i for i in range(6)])))
    # /cmd_vel at 50 Hz (every 20 ms for 100 ms -> 6 samples)
    for k in range(6):
        t = base_ns + k * 20_000_000
        msgs.append((c_cmd, k, t, t, encode_twist_cdr([float(k), 0.0, 0.0], [0.0, 0.0, float(-k)])))

    b.add_chunk(msgs, compression="zstd")
    path.write_bytes(b.to_bytes())


def test_open_mcap_auto_multirate_alignment_and_windows(tmp_path: Path):
    """`robot.open(bag.mcap)` auto-probes MCAP, aligns 200Hz/100Hz/50Hz topics onto the 100Hz spine, and supports `ds.windows`."""
    bag = tmp_path / "episode0.mcap"
    _write_multirate_bag(bag)

    with robot.open(bag) as ds:
        assert ds.reader == "mcap"
        assert ds.robot == "so100"
        assert ds.fps == 100.0
        assert ds.episodes.num_rows == 1
        assert ds.frames.num_rows == 11
        assert ds.tasks.column("task").to_pylist() == ["Pick up the cube"]
        desc = ds.describe()
        assert desc["reader"] == "mcap" and desc["episodes"] == 1 and desc["frames"] == 11

        # At k=3 (t = 30 ms): /joint_states is k=3 ([3..8]), /imu/data is k=6 (ang_vel z=6.0), /cmd_vel backward is k=1 (t=20ms, linear x=1.0)
        row3_tbl = ds.frames.slice(3, 1).to_pylist()[0]
        assert np.allclose(row3_tbl["joint_states.position"], [3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        assert np.allclose(row3_tbl["imu.data.angular_velocity"], [0.0, 0.0, 6.0])
        assert np.allclose(row3_tbl["cmd_vel.linear"], [1.0, 0.0, 0.0])

        row3_sql = ds.sql(
            'SELECT "joint_states.position"[1] AS q0, "joint_states.position"[6] AS q5, '
            '"imu.data.angular_velocity"[3] AS wz, "cmd_vel.linear"[1] AS vx '
            'FROM frames WHERE frame_index = 3'
        ).to_pylist()[0]
        assert row3_sql == {"q0": 3.0, "q5": 8.0, "wz": 6.0, "vx": 1.0}

        # Horizon windows (`F-249`) work seamlessly over the aligned MCAP dataset
        win = ds.windows([-0.02, -0.01, 0.0], columns=["joint_states.position"])
        assert win.num_rows == 11 * 3
        assert win.column("is_pad").to_pylist()[:3] == [True, True, False]


def test_multibag_folder_options_and_lerobot_export(tmp_path: Path):
    """Folder of `.mcap` bags maps `feature_map` + uniform `fps` grid and exports directly to a valid LeRobot v3 dataset."""
    bag_dir = tmp_path / "bags"
    bag_dir.mkdir()
    _write_multirate_bag(bag_dir / "ep_000.mcap", ep_offset_s=0, task="Pick cube")
    _write_multirate_bag(bag_dir / "ep_001.mcap", ep_offset_s=1, task="Place cube")

    opts = {
        "fps": 50.0,
        "feature_map": {
            "/joint_states.position": "observation.state",
            "/cmd_vel.twist": "action",
        },
        "topics": ["/joint_states", "/cmd_vel"],
    }
    out_full = tmp_path / "lerobot_full"
    out_ranges = tmp_path / "lerobot_ranges"

    with robot.open(bag_dir, options=opts) as ds:
        assert ds.reader == "mcap"
        assert ds.fps == 50.0
        assert ds.episodes.num_rows == 2
        assert ds.frames.num_rows == 12  # 6 ticks per 100 ms bag at 50 Hz
        assert "observation.state" in ds.frames.column_names
        assert "action" in ds.frames.column_names

        # Episode 1 frame 0 must NOT leak episode 0's values (`BY episode_index` isolation)
        ep1_q0 = ds.episode_frames(1).column("observation.state").to_pylist()[0]
        assert np.allclose(ep1_q0, [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])
        assert ds.sql('SELECT "observation.state"[1] AS s0 FROM frames WHERE episode_index = 1 AND frame_index = 0').to_pylist() == [{"s0": 100.0}]

        ds.export(out_full, episodes=[0, 1])
        ds.export(out_ranges, ranges=[(1, 0.02, 0.08)])

    # Reopen exported LeRobot v3 datasets with the native `lerobot` reader
    with robot.open(out_full, reader="lerobot") as exported:
        assert exported.reader == "lerobot"
        assert exported.fps == 50.0
        assert exported.episodes.num_rows == 2
        assert exported.frames.num_rows == 12
        assert exported.tasks.num_rows == 2
        s_rows = exported.frames.to_pylist()
        assert len(s_rows) == 12
        assert np.allclose(s_rows[6]["observation.state"], [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])

    with robot.open(out_ranges, reader="lerobot") as sliced:
        assert sliced.episodes.num_rows == 1
        assert sliced.frames.num_rows == 3  # t = 0.02, 0.04, 0.06 re-based to 0.00, 0.02, 0.04
        assert np.allclose(sliced.frames.column("timestamp").to_pylist(), [0.0, 0.02, 0.04], atol=1e-5)

    # Also verify upstream `lerobot` Python package loads the exported dataset directly when installed (in `-e robotics` env)
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        return
    up = LeRobotDataset(repo_id="local/mcap_curated", root=out_full)
    assert len(up) == 12
    sample = up[6]
    assert tuple(sample["observation.state"].shape) == (6,)
    assert tuple(sample["action"].shape) == (6,)
    assert np.allclose(sample["observation.state"].numpy(), [100.0, 101.0, 102.0, 103.0, 104.0, 105.0])


# ── 4. `mx robot` CLI on `.mcap` ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.skipif(not MX_BIN.is_file(), reason="build/mx is not built")
def test_mx_cli_describe_sql_export_on_mcap(tmp_path: Path):
    bag = tmp_path / "cli_bag.mcap"
    _write_multirate_bag(bag, task="Stack block")

    r_desc = subprocess.run([str(MX_BIN), "robot", "describe", str(bag), "--json"], check=True, capture_output=True, text=True)
    cli_desc = json.loads(r_desc.stdout)
    with robot.open(bag) as ds:
        py_desc = ds.describe()
    for k in ("repo", "root", "reader", "robot", "fps", "episodes", "frames", "hours", "cameras", "tasks", "license"):
        assert cli_desc[k] == py_desc[k], f"mismatch on {k}: {cli_desc[k]!r} != {py_desc[k]!r}"

    r_sql = subprocess.run(
        [str(MX_BIN), "robot", "sql", str(bag), 'SELECT frame_index, "cmd_vel.linear"[1] AS vx FROM frames WHERE frame_index = 4', "--json"],
        check=True, capture_output=True, text=True,
    )
    sql_obj = json.loads(r_sql.stdout)
    assert sql_obj["row_count"] == 1
    assert sql_obj["rows"] == [[4, 2.0]]

    out_dir = tmp_path / "cli_export"
    r_exp = subprocess.run(
        [str(MX_BIN), "robot", "export", str(bag), "--episodes", "0", "--out", str(out_dir), "--json"],
        check=True, capture_output=True, text=True,
    )
    exp_obj = json.loads(r_exp.stdout)
    assert exp_obj["episodes"] == 1 and exp_obj["frames"] == 11
    with robot.open(out_dir, reader="lerobot") as exported:
        assert exported.frames.num_rows == 11


# ── 5. Security (`FileTrust`) & Adversarial Container / CDR Refusals ──────────────────────────────────────────────

def test_filetrust_refuses_symlink_escape_in_bag_folder(tmp_path: Path):
    outside = tmp_path / "outside"
    outside.mkdir()
    secret_bag = outside / "secret.mcap"
    _write_multirate_bag(secret_bag)

    bag_dir = tmp_path / "bag_dataset"
    bag_dir.mkdir()
    os.symlink(secret_bag, bag_dir / "escape.mcap")

    with pytest.raises(FormatError, match="outside the dataset folder"):
        robot.open(bag_dir, reader="mcap")


def test_adversarial_container_and_cdr_refusals(tmp_path: Path):
    # 1. Unsupported MCAP version byte
    bad_ver = tmp_path / "v1.mcap"
    bad_ver.write_bytes(b"\x89MCAP1\r\n" + b"\x00" * 64 + b"\x89MCAP1\r\n")
    with pytest.raises(UnsupportedError, match="MCAP v0"):
        robot.open(bad_ver, reader="mcap")

    # 2. Bad trailing magic
    bad_tail = tmp_path / "bad_tail.mcap"
    bad_tail.write_bytes(MCAP_MAGIC + b"\x00" * 64 + b"NOTMAGIC")
    with pytest.raises(FormatError, match="footer magic"):
        robot.open(bad_tail, reader="mcap")

    # 3. Corrupted Summary CRC-32
    b_sum = McapBuilder()
    c = b_sum.add_channel(b_sum.add_schema("geometry_msgs/Twist"), "/cmd_vel", "cdr")
    b_sum.add_chunk([(c, 0, 1000, 1000, encode_twist_cdr([1, 2, 3], [4, 5, 6]))])
    bad_scrc = tmp_path / "bad_scrc.mcap"
    bad_scrc.write_bytes(b_sum.to_bytes(bad_summary_crc=True))
    with pytest.raises(FormatError, match="summary CRC-32"):
        robot.read_mcap(bad_scrc, "/cmd_vel")

    # 4. Corrupted Chunk uncompressed CRC-32
    bad_ccrc = tmp_path / "bad_ccrc.mcap"
    bad_ccrc.write_bytes(b_sum.to_bytes(bad_chunk_crc=True))
    with pytest.raises(FormatError, match="CRC-32"):
        robot.read_mcap(bad_ccrc, "/cmd_vel")

    # 5. Unsupported lz4 chunk compression
    b_lz4 = McapBuilder()
    c_lz4 = b_lz4.add_channel(b_lz4.add_schema("geometry_msgs/Twist"), "/cmd_vel", "cdr")
    b_lz4.add_chunk([(c_lz4, 0, 1000, 1000, encode_twist_cdr([1, 2, 3], [4, 5, 6]))], compression="lz4")
    lz4_bag = tmp_path / "lz4.mcap"
    lz4_bag.write_bytes(b_lz4.to_bytes())
    with pytest.raises(UnsupportedError, match="lz4"):
        robot.read_mcap(lz4_bag, "/cmd_vel")

    # 6. Truncated CDR sequence & inconsistent JointState vector dimension
    b_trunc = McapBuilder()
    c_tr = b_trunc.add_channel(b_trunc.add_schema("sensor_msgs/JointState"), "/joint_states", "cdr")
    b_trunc.add_chunk([(c_tr, 0, 1000, 1000, b"\x00\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\x00\x00\x00")])
    trunc_bag = tmp_path / "trunc.mcap"
    trunc_bag.write_bytes(b_trunc.to_bytes())
    with pytest.raises(FormatError, match="CDR"):
        robot.read_mcap(trunc_bag, "/joint_states")

    b_dim = McapBuilder()
    c_dim = b_dim.add_channel(b_dim.add_schema("sensor_msgs/JointState"), "/joint_states", "cdr")
    b_dim.add_chunk([
        (c_dim, 0, 1000, 1000, encode_joint_state_cdr(1000, [], [1.0, 2.0])),
        (c_dim, 1, 2000, 2000, encode_joint_state_cdr(2000, [], [1.0, 2.0, 3.0])),
    ])
    dim_bag = tmp_path / "dim_mismatch.mcap"
    dim_bag.write_bytes(b_dim.to_bytes())
    with pytest.raises(FormatError, match="vector width"):
        robot.read_mcap(dim_bag, "/joint_states")

    # 7. Missing path still raises FileError with "is not a folder"
    with pytest.raises(FileError, match="is not a folder"):
        robot.open(tmp_path / "no_such_bag.mcap")


def test_review_p0_hostile_data_record_length_with_summary_no_chunks(tmp_path: Path):
    """P0 regression: Summary present (`summary_start != 0`) with 0 ChunkIndex records and hostile `rlen` in Data must fail cleanly."""
    out = bytearray(MCAP_MAGIC)
    out.extend(_mcap_rec(OP_HEADER, _mcap_str("ros2") + _mcap_str("test")))
    schema_rec = _mcap_rec(OP_SCHEMA, struct.pack("<H", 1) + _mcap_str("geometry_msgs/Twist") + _mcap_str("ros2msg") + _mcap_bytes(b""))
    chan_rec = _mcap_rec(OP_CHANNEL, struct.pack("<HH", 1, 1) + _mcap_str("/cmd_vel") + _mcap_str("cdr") + _mcap_map({}))
    # Hostile unchunked Message record in Data whose 8-byte length overflows / exceeds data_end
    out.extend(bytes([OP_MESSAGE]) + struct.pack("<Q", 0xFFFFFFFFFFFFFFF0) + b"\x00" * 16)
    summary_start = len(out)
    out.extend(schema_rec)
    out.extend(chan_rec)
    footer_prefix = bytes([OP_FOOTER]) + struct.pack("<QQQ", 20, summary_start, 0)
    summary_crc = zlib.crc32(bytes(out[summary_start:]) + footer_prefix) & 0xFFFFFFFF
    out.extend(footer_prefix + struct.pack("<I", summary_crc) + MCAP_MAGIC)

    bad = tmp_path / "hostile_rlen.mcap"
    bad.write_bytes(bytes(out))
    with pytest.raises(FormatError, match="overflows section bounds"):
        robot.read_mcap(bad, "/cmd_vel")


def test_review_p1_unindexed_zstd_chunk_embedded_defs_and_xcdr2_dheader(tmp_path: Path):
    """P1-4 + P2: unindexed (`summary_start == 0`) zstd bag with `Schema`/`Channel` ONLY inside chunks + XCDR2 `DHEADER` string_seq."""
    b = McapBuilder()
    c_js = b.add_channel(b.add_schema("sensor_msgs/msg/JointState"), "/joint_states", "cdr")
    # Unsupported ambient channel (protobuf) must be ignored during auto-discovery unless explicitly requested
    c_pb = b.add_channel(b.add_schema("foxglove.Log", "protobuf"), "/rosout_pb", "protobuf")
    t0 = 1_750_000_000_000_000_000
    b.add_chunk([
        (c_js, 0, t0, t0, encode_joint_state_cdr(t0, ["j_alpha", "j_beta"], [1.25, -2.5], xcdr2=True, dheader_names=True)),
        (c_js, 1, t0 + 10_000_000, t0 + 10_000_000, encode_joint_state_cdr(t0 + 10_000_000, ["j_alpha", "j_beta"], [2.25, -3.5], xcdr2=True, dheader_names=True)),
        (c_pb, 0, t0, t0, b"\x08\x01"),
    ], compression="zstd", embed_defs=True)

    bag = tmp_path / "streaming_zstd.mcap"
    bag.write_bytes(b.to_bytes(indexed=False, emit_top_level_defs=False))

    with robot.open(bag) as ds:
        assert ds.frames.num_rows == 2
        assert ds.info["features"]["joint_states.position"]["names"] == ["j_alpha", "j_beta"]
        assert np.allclose(ds.frames.column("joint_states.position").to_pylist(), [[1.25, -2.5], [2.25, -3.5]])


def test_review_p1_fps_spine_anchor_and_tick_cap(tmp_path: Path):
    """P1-1: uniform `fps` grid anchors to spine `[t_min, t_max]` (ignoring epoch-0 ambient topics) and refuses >10M ticks."""
    b = McapBuilder()
    c_js = b.add_channel(b.add_schema("sensor_msgs/msg/JointState"), "/joint_states", "cdr")
    c_cmd = b.add_channel(b.add_schema("geometry_msgs/msg/Twist"), "/cmd_vel", "cdr")
    t_base = 1_750_000_000_000_000_000
    b.add_chunk([
        # Ambient /cmd_vel message published at t=0 (uninitialized clock before NTP sync)
        (c_cmd, 0, 0, 0, encode_twist_cdr([0.0, 0.0, 0.0], [0.0, 0.0, 0.0])),
        (c_cmd, 1, t_base, t_base, encode_twist_cdr([1.0, 0.0, 0.0], [0.0, 0.0, 0.0])),
        (c_js, 0, t_base, t_base, encode_joint_state_cdr(t_base, ["j0"], [0.5])),
        (c_js, 1, t_base + 40_000_000, t_base + 40_000_000, encode_joint_state_cdr(t_base + 40_000_000, ["j0"], [1.5])),
    ], compression="zstd")
    bag = tmp_path / "ambient_epoch0.mcap"
    bag.write_bytes(b.to_bytes())

    # Anchored to /joint_states [t_base, t_base + 40ms] at 50 Hz -> 3 ticks (NOT 8.75e10 ticks!)
    with robot.open(bag, options={"fps": 50.0}) as ds:
        assert ds.frames.num_rows == 3

    # Span exceeding _MAX_TICKS_PER_BAG (10,000,000) raises ArgError cleanly instead of OOM
    b_wide = McapBuilder()
    c_w = b_wide.add_channel(b_wide.add_schema("sensor_msgs/msg/JointState"), "/joint_states", "cdr")
    b_wide.add_chunk([
        (c_w, 0, t_base, t_base, encode_joint_state_cdr(t_base, ["j0"], [0.0])),
        (c_w, 1, t_base + 1_000_000_000_000, t_base + 1_000_000_000_000, encode_joint_state_cdr(t_base + 1_000_000_000_000, ["j0"], [1.0])),
    ])
    wide_bag = tmp_path / "wide_span.mcap"
    wide_bag.write_bytes(b_wide.to_bytes())
    with pytest.raises(ArgError, match="10000000"):
        robot.open(wide_bag, options={"fps": 100_000.0})


def test_review_p1_staggered_null_export_refusal_and_drop_incomplete(tmp_path: Path):
    """P1-2: staggered sensor startup creates leading NULLs; `export` refuses NULL features unless `drop_incomplete=True` or `nearest`."""
    b = McapBuilder()
    c_js = b.add_channel(b.add_schema("sensor_msgs/msg/JointState"), "/joint_states", "cdr")
    c_imu = b.add_channel(b.add_schema("sensor_msgs/msg/Imu"), "/imu/data", "cdr")
    t0 = 1_750_000_000_000_000_000
    # /joint_states starts at t0 (0, 10ms, 20ms, 30ms), while /imu/data starts late at t0 + 20ms!
    b.add_chunk([
        (c_js, 0, t0, t0, encode_joint_state_cdr(t0, ["j0", "j1"], [0.0, 1.0])),
        (c_js, 1, t0 + 10_000_000, t0 + 10_000_000, encode_joint_state_cdr(t0 + 10_000_000, ["j0", "j1"], [1.0, 2.0])),
        (c_js, 2, t0 + 20_000_000, t0 + 20_000_000, encode_joint_state_cdr(t0 + 20_000_000, ["j0", "j1"], [2.0, 3.0])),
        (c_js, 3, t0 + 30_000_000, t0 + 30_000_000, encode_joint_state_cdr(t0 + 30_000_000, ["j0", "j1"], [3.0, 4.0])),
        (c_imu, 0, t0 + 20_000_000, t0 + 20_000_000, encode_imu_cdr(t0 + 20_000_000, [0, 0, 0, 1], [0.1, 0.2, 0.3], [0, 0, 9.81])),
        (c_imu, 1, t0 + 30_000_000, t0 + 30_000_000, encode_imu_cdr(t0 + 30_000_000, [0, 0, 0, 1], [0.4, 0.5, 0.6], [0, 0, 9.81])),
    ])
    bag = tmp_path / "staggered.mcap"
    bag.write_bytes(b.to_bytes())

    # Default backward join preserves leading NULLs for SQL inspection, and `export` refuses to write NULL features
    with robot.open(bag) as ds_raw:
        assert ds_raw.frames.num_rows == 4
        assert ds_raw.frames.column("imu.data.orientation").null_count == 2
        with pytest.raises(ArgError, match="NULL"):
            ds_raw.export(tmp_path / "refused_out", episodes=[0])

    # With `drop_incomplete=True`, incomplete leading rows are dropped and renumbered cleanly for LeRobot v3 export
    out_clean = tmp_path / "clean_lerobot"
    with robot.open(bag, options={"drop_incomplete": True, "feature_map": {"/joint_states.position": "observation.state"}}) as ds_clean:
        assert ds_clean.frames.num_rows == 2
        assert ds_clean.episodes.column("length").to_pylist() == [2]
        assert ds_clean.frames.column("frame_index").to_pylist() == [0, 1]
        assert ds_clean.frames.column("index").to_pylist() == [0, 1]
        assert np.allclose(ds_clean.frames.column("timestamp").to_pylist(), [0.0, 0.01], atol=1e-5)
        ds_clean.export(out_clean, episodes=[0])

    with robot.open(out_clean, reader="lerobot") as re_ds:
        assert re_ds.frames.num_rows == 2
        assert np.allclose(re_ds.frames.column("observation.state").to_pylist(), [[2.0, 3.0], [3.0, 4.0]])

    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError:
        return
    up = LeRobotDataset(repo_id="local/staggered_clean", root=out_clean)
    assert len(up) == 2
    assert np.allclose(up[0]["observation.state"].numpy(), [2.0, 3.0])


def test_review_p2_symlink_single_file_natural_sort_joint_reorder_and_cli_options(tmp_path: Path):
    """P2 regressions: single-file symlink escape, natural sort (`bag_2` < `bag_10`), joint reorder refusal, strict options & CLI."""
    outside = tmp_path / "outside_sec"
    outside.mkdir()
    secret = outside / "secret.mcap"
    _write_multirate_bag(secret)

    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    esc_link = sandbox / "link.mcap"
    os.symlink(secret, esc_link)
    with pytest.raises(FormatError, match="outside the dataset folder"):
        robot.open(esc_link)

    # Natural sort: bag_2.mcap precedes bag_10.mcap
    nat_dir = tmp_path / "nat_bags"
    nat_dir.mkdir()
    _write_multirate_bag(nat_dir / "rosbag2_2.mcap", ep_offset_s=2, task="ep_two")
    _write_multirate_bag(nat_dir / "rosbag2_10.mcap", ep_offset_s=10, task="ep_ten")
    with robot.open(nat_dir) as ds_nat:
        assert ds_nat.episodes.column("task").to_pylist() == ["ep_two", "ep_ten"]

    # JointState joint reorder refusal
    b_reord = McapBuilder()
    c_r = b_reord.add_channel(b_reord.add_schema("sensor_msgs/JointState"), "/joint_states", "cdr")
    b_reord.add_chunk([
        (c_r, 0, 1000, 1000, encode_joint_state_cdr(1000, ["a", "b"], [1.0, 2.0])),
        (c_r, 1, 2000, 2000, encode_joint_state_cdr(2000, ["b", "a"], [2.0, 1.0])),
    ])
    reord_bag = tmp_path / "reord.mcap"
    reord_bag.write_bytes(b_reord.to_bytes())
    with pytest.raises(FormatError, match="reorders joints"):
        robot.read_mcap(reord_bag, "/joint_states")

    # Strict option validation + lerobot non-empty options refusal
    with pytest.raises(ArgError, match="unknown option"):
        robot.open(nat_dir, options={"bogus_key": 1})
    with pytest.raises(ArgError, match="must be a number"):
        robot.open(nat_dir, options={"fps": "fast"})

    if MX_BIN.is_file():
        r = subprocess.run(
            [str(MX_BIN), "robot", "describe", str(nat_dir), "--reader-options", '{"fps":25,"drop_incomplete":true}', "--json"],
            check=True, capture_output=True, text=True,
        )
        desc = json.loads(r.stdout)
        assert desc["fps"] == 25 and desc["episodes"] == 2

