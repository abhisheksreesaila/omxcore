# F-239: the embed pipeline's pieces from Mojo: the reference's sample times, the embedder facts an index records, and the
# refusals of a descriptor the pipeline cannot call (unregistered, another kind, header-only). The whole pipeline over a dataset
# (decode, batches, the plugin's rows, the checks) is tested from C, Python and mx: tests/test_robot_embed.py.
from omxcore.addr import ptr_at
from std.ffi import external_call
from std.memory import Pointer
from omxcore_robot.embed import sample_times, embedder_info, EmbedOptions, DEFAULT_BATCH
from omxcore.plugins import plugin_register, plugin_entry, plugin_find, KIND_EMBEDDER, KIND_READER, EMBEDDER_SIZE, PLUGIN_ABI_VERSION
from omxcore_robot import register_readers
from omxcore_robot.index import DEVICE_AUTO
from omxcore.errors import code_of, OMX_E_PLUGIN


def expect(cond: Bool, what: String) raises:
    if not cond:
        raise Error("FAILED: " + what)


def c_str(s: String) -> Int:
    var p = external_call["calloc", Int](1, s.byte_length() + 1)
    var d = ptr_at[Pointer[UInt8, MutUntrackedOrigin]](p)
    var src = s.unsafe_ptr()
    for i in range(s.byte_length()):
        d[i] = src[i]
    return p


def put(a: Int, v: Int):
    ptr_at[Pointer[Int64, MutUntrackedOrigin]](a)[] = Int64(v)


def refused(addr: Int, kind: Int32, part: String) raises:
    try:
        _ = plugin_entry(addr, kind)
        raise Error("FAILED: plugin_entry took it (" + part + ")")
    except e:
        expect(code_of(e) == OMX_E_PLUGIN and part in String(e), String(e))


def main() raises:
    var ts = sample_times(3.9, 1.0)                     # max(int(seconds * fps), 1) moments, i / fps
    expect(len(ts) == 3 and ts[0] == 0.0 and ts[2] == 2.0, "3.9 s at 1 fps: 0, 1, 2")
    ts = sample_times(0.2, 1.0)
    expect(len(ts) == 1 and ts[0] == 0.0, "a short episode still gives one moment")
    ts = sample_times(10.0, 0.5)
    expect(len(ts) == 5 and ts[4] == 8.0, "0.5 fps: every 2 s")
    var o = EmbedOptions()
    expect(o.fps == 1.0 and o.batch == DEFAULT_BATCH and o.device == DEVICE_AUTO and not o.has_episodes, "the defaults")

    # an embedder registered from memory: the facts the pipeline records
    var p = external_call["calloc", Int](1, EMBEDDER_SIZE)
    put(p, EMBEDDER_SIZE)
    ptr_at[Pointer[Int32, MutUntrackedOrigin]](p + 8)[] = PLUGIN_ABI_VERSION
    ptr_at[Pointer[Int32, MutUntrackedOrigin]](p + 12)[] = KIND_EMBEDDER
    put(p + 16, c_str("mojo_embed_test"))
    put(p + 24, c_str("2.5"))
    put(p + 56, c_str("test/model@3"))
    put(p + 64, 12)
    put(p + 72, 1)
    put(p + 96, 4096)                                   # embed_frames: never called here
    plugin_register(p)
    var e = plugin_entry(p, KIND_EMBEDDER)
    var info = embedder_info(e)
    expect(info.model_id == "test/model@3" and info.dim == 12 and info.normalized and info.plugin == "mojo_embed_test" and
           info.plugin_version == "2.5" and info.recorded, info.json())
    expect(info.json() == '{"model_id": "test/model@3", "dim": 12, "normalized": true, "plugin": "mojo_embed_test", "plugin_version": "2.5"}',
           info.json())

    # what the pipeline will not call
    refused(p + 8, KIND_EMBEDDER, "is not registered")
    refused(p, KIND_READER, "is not of kind reader")
    register_readers()
    refused(plugin_find(KIND_READER, "lerobot"), KIND_READER, "has no function table")
    print("ok embed pipeline pieces")
