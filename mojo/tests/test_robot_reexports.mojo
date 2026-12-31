# F-233 review: the names F-233 promised stay importable from both `omxcore` (re-exports, one release) and `omxcore.robot`
# in the bundle build/omxcore.mojoc (F-311: mojo_test.sh builds this one test against it),
# and both routes reach the same code. Compiling this file is most of the test: drop a re-export and the build fails.
from omxcore import open_lerobot, frames, frames_at, LeRobotDataset, VideoDecoder, Mp4Video, decode_frames, nvdec_available, parse_json
from omxcore.robot import (open_lerobot as r_open_lerobot, frames as r_frames, frames_at as r_frames_at, LeRobotDataset as RLeRobotDataset,
                           VideoDecoder as RVideoDecoder, Mp4Video as RMp4Video, decode_frames as r_decode_frames,
                           nvdec_available as r_nvdec_available, parse_json as r_parse_json)


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAIL: " + what)


def test_both_routes_parse_the_same() raises:
    var text = String('{"fps": 30, "robot": "so100", "cams": ["top", "wrist"]}')
    var a = parse_json(text)
    var b = r_parse_json(text)
    expect(a.size(a.root()) == 3 and b.size(b.root()) == 3, "both routes see three keys")
    expect(a.number(a.get(a.root(), "fps")) == 30.0 and b.number(b.get(b.root(), "fps")) == 30.0, "fps is 30 via both routes")
    expect(a.string(a.get(a.root(), "robot")) == "so100" and b.string(b.get(b.root(), "robot")) == "so100", "robot via both routes")


def test_both_routes_agree_on_nvdec() raises:
    expect(nvdec_available() == r_nvdec_available(), "nvdec_available via both routes")


def main() raises:
    test_both_routes_parse_the_same()
    test_both_routes_agree_on_nvdec()
    print("test_robot_reexports: ok")
