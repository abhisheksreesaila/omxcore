# F-238: the plugin registry (omxcore/plugins.mojo) from Mojo: the built-ins, in-process registration of descriptors made
# here in memory (an embedder with its table, a header-only reader), every rule a descriptor is checked against, the duplicate
# refusal, the facts as JSON, a missing library (OMX_E_IO); the call guard (a plugin without OMX_CAP_THREAD_SAFE is called by
# one thread at a time: plugin_call_begin holds its mutex), the source-checkout test (needs a .git) and UTF-8 cleaning. Libraries (dlopen, omx_plugin_entry, OMXCORE_PLUGIN_PATH) are
# tested from C: tests/c/test_robot_plugins.c (tests/test_robot_plugin_registry.py).
from omxcore.addr import ptr_at
from std.ffi import external_call
from std.os import getenv
from std.memory import Pointer
from omxcore.plugins import (plugin_register, plugin_load, plugin_count, plugin_at, plugin_find, plugin_info_json,
                                   plugin_registry_json, KIND_EMBEDDER, KIND_READER, KIND_DECODER, CAP_TEXT, CAP_OWN_FRAMES,
                                   HEADER_SIZE, EMBEDDER_SIZE, PLUGIN_ABI_VERSION, cap_names, CAP_THREAD_SAFE, plugin_call_begin,
                                   plugin_call_end, is_checkout, utf8_clean, plugin_builtin, plugin_call_token_known)
from omxcore.robot import register_readers
from std.os import makedirs
from omxcore.errors import code_of, OMX_E_PLUGIN, OMX_E_IO, OMX_E_ARG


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


def put32(a: Int, v: Int32):
    ptr_at[Pointer[Int32, MutUntrackedOrigin]](a)[] = v


def descriptor(size: Int, kind: Int32, name: String, version: String, caps: UInt64) -> Int:
    """A descriptor in memory kept for the process (its strings too), every function slot pointing at a dummy address."""
    var p = external_call["calloc", Int](1, 128)
    put(p, size)
    put32(p + 8, PLUGIN_ABI_VERSION)
    put32(p + 12, kind)
    put(p + 16, c_str(name))
    put(p + 24, c_str(version) if version.byte_length() > 0 else 0)
    ptr_at[Pointer[UInt64, MutUntrackedOrigin]](p + 32)[] = caps
    for off in range(56, 128, 8):
        put(p + off, 4096)          # never called here: the registry only checks the slots are not NULL
    if kind == KIND_EMBEDDER:       # info.plugin / info.plugin_version are strings (F-237's fields), not function slots
        put(p + 80, 0)
        put(p + 88, 0)
    return p


def refused(addr: Int, part: String) raises:
    try:
        plugin_register(addr)
    except e:
        var m = String(e)
        expect(code_of(e) == OMX_E_PLUGIN, "refused with OMX_E_PLUGIN: " + m)
        expect(part in m, "`" + part + "` in: " + m)
        return
    raise Error("FAILED: not refused (" + part + ")")


def json_at(p: Int) -> String:
    return String(unsafe_from_utf8_ptr=ptr_at[Pointer[UInt8, ImmutAnyOrigin]](p))


def main() raises:
    # F-310: the core's decoder can't be declared over, even before the registry's first use (this is it)
    var own = False
    try:
        plugin_builtin(KIND_DECODER, "nvdec", "x", 0)
    except e:
        own = "one of the core's own names" in String(e) and code_of(e) == OMX_E_PLUGIN
    expect(own, "nvdec is the core's")
    expect("builtin (NVIDIA NVDEC" in json_at(plugin_info_json(plugin_find(KIND_DECODER, "nvdec"))), "the core's nvdec")
    # F-310: the core's registry names no robot format until the robot package declares its readers
    for name in ["lerobot", "mcap"]:
        try:
            _ = plugin_find(KIND_READER, name)
        except e:
            expect("no reader plugin `" + name + "` is registered" in String(e), String(e))
            continue
        raise Error("FAILED: the core knows " + name)
    # a plugin that took the name first gives way to the built-in one, and the refusal is listed
    var early = descriptor(HEADER_SIZE, KIND_READER, "lerobot", "0", 0)
    plugin_register(early)
    expect(plugin_find(KIND_READER, "lerobot") == early, "the name was free")
    var held = plugin_call_begin(early)
    register_readers()
    expect(held != 0 and plugin_call_token_known(held), "a call begun before it was put out can still end")
    plugin_call_end(held)
    var n1 = plugin_count(0)
    register_readers()
    expect(plugin_count(0) == n1, "declared once")
    expect(plugin_find(KIND_READER, "lerobot") != early, "the built-in reader wins")
    expect("plugin `lerobot` from an in-process registration is a duplicate: the name is built in" in json_at(plugin_registry_json()), "the refusal is listed")
    expect("\"version\": \"builtin (LeRobot v3)\"" in json_at(plugin_info_json(plugin_at(KIND_READER, 0))), "lerobot, then mcap")
    expect("\"version\": \"builtin (ROS 2 MCAP v0)\"" in json_at(plugin_info_json(plugin_at(KIND_READER, 1))), "lerobot, then mcap")
    refused(descriptor(HEADER_SIZE, KIND_READER, "mcap", "0", 0), "is a duplicate")
    # built-ins first, header-only
    expect(plugin_count(0) >= 2 and plugin_count(KIND_READER) >= 1 and plugin_count(KIND_DECODER) >= 1, "built-ins")
    var lr = plugin_find(KIND_READER, "lerobot")
    expect(lr == plugin_at(0, 0) and ptr_at[Pointer[Int64, MutUntrackedOrigin]](lr)[] == Int64(HEADER_SIZE), "lerobot first")
    expect("\"source\": \"builtin\"" in json_at(plugin_info_json(plugin_find(KIND_DECODER, "nvdec"))), "nvdec built in")
    var n0 = plugin_count(0)

    # an embedder with its table: model_id at 56, dim 64, normalized 72 (plugin 80, plugin_version 88), embed_frames 96, embed_text 104
    var emb = descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "mojo_embedder", "2.0", CAP_TEXT)
    put(emb + 56, c_str("example/mojo@2"))
    put(emb + 64, 8)
    put(emb + 72, 1)
    plugin_register(emb)
    expect(plugin_count(0) == n0 + 1 and plugin_find(KIND_EMBEDDER, "mojo_embedder") == emb, "registered and found")
    var j = json_at(plugin_info_json(emb))
    expect("\"kind\": \"embedder\", \"name\": \"mojo_embedder\", \"version\": \"2.0\", \"abi\": 1, \"size\": 112, \"caps\": [\"text\"]" in j, j)
    expect("\"source\": \"registered\", \"path\": null, \"table\": true, \"model_id\": \"example/mojo@2\", \"dim\": 8, \"normalized\": true" in j, j)
    refused(emb, "duplicate")

    # a header-only reader (a front end runs it)
    var head = descriptor(HEADER_SIZE, KIND_READER, "mojo_reader", "0.1", CAP_OWN_FRAMES)
    plugin_register(head)
    expect("\"table\": false" in json_at(plugin_info_json(head)), "header-only")

    # the rules
    var small = descriptor(40, KIND_DECODER, "small", "1", 0)
    refused(small, "smaller than the omx_plugin header (56 bytes)")
    var abi = descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "abi2", "1", 0)
    put32(abi + 8, 2)
    refused(abi, "built for plugin ABI 2; this engine speaks plugin ABI 1")
    refused(descriptor(EMBEDDER_SIZE, 9, "kind9", "1", 0), "kind 9 is not")
    refused(descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "Upper", "1", 0), "its name `Upper` is not 1 .. 64 characters")
    refused(descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "noversion", "", 0), "`version` is NULL")
    refused(descriptor(EMBEDDER_SIZE - 8, KIND_EMBEDDER, "partial", "1", 0), "smaller than the embedder's descriptor (omx_embedder, 112 bytes")
    var nomodel = descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "nomodel", "1", 0)
    put(nomodel + 56, 0)
    refused(nomodel, "`info.model_id` is NULL")
    var notext = descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "notext", "1", CAP_TEXT)
    put(notext + 56, c_str("m"))
    put(notext + 64, 4)
    put(notext + 72, 0)
    put(notext + 104, 0)                # embed_text (after the 40-byte omx_embedder_info)
    refused(notext, "`embed_text` function is NULL (it declares OMX_CAP_TEXT)")
    var dec = descriptor(104, KIND_DECODER, "mojo_decoder", "1", 0)
    put(dec + 56, c_str("av01"))
    refused(dec, "OMX_CAP_HOST_OUTPUT")
    expect(plugin_count(0) == n0 + 2, "nothing refused was registered")

    # arguments and libraries
    try:
        _ = plugin_count(4)
        raise Error("FAILED: kind 4 counted")
    except e:
        expect(code_of(e) == OMX_E_ARG, String(e))
    try:
        _ = plugin_find(KIND_DECODER, "no_such_decoder")
        raise Error("FAILED: no_such_decoder found")
    except e:
        expect(code_of(e) == OMX_E_PLUGIN and "no decoder plugin `no_such_decoder` is registered (decoders: nvdec" in String(e), String(e))
    try:
        plugin_load("/no/such/plugin.so")
        raise Error("FAILED: a missing library loaded")
    except e:
        expect(code_of(e) == OMX_E_IO and "does not exist" in String(e), String(e))
    var reg = json_at(plugin_registry_json())
    expect("\"name\": \"mojo_reader\"" in reg and "\"kind\": \"embedder\", \"name\": \"notext\", \"reason\": " in reg and
           "/no/such/plugin.so" in reg, reg)
    expect(len(cap_names(0xFFFFFFFFFFFFFFFF)) == 9, "nine named caps")

    # the call guard: mojo_embedder (caps TEXT only) is serialised, a thread-safe one is not
    var tok = plugin_call_begin(emb)
    expect(tok != 0, "a plugin without OMX_CAP_THREAD_SAFE has a call mutex")
    expect(external_call["pthread_mutex_trylock", Int32](tok) != 0, "held while the call runs (another thread would wait)")
    plugin_call_end(tok)
    expect(external_call["pthread_mutex_trylock", Int32](tok) == 0, "released after the call")
    _ = external_call["pthread_mutex_unlock", Int32](tok)
    var safe = descriptor(EMBEDDER_SIZE, KIND_EMBEDDER, "mojo_safe", "1", CAP_THREAD_SAFE)
    put(safe + 56, c_str("m"))
    put(safe + 64, 2)
    put(safe + 72, 0)
    plugin_register(safe)
    expect(plugin_call_begin(safe) == 0, "a thread-safe plugin: nothing held")
    try:
        _ = plugin_call_begin(4096)
        raise Error("FAILED: an unregistered address guarded")
    except e:
        expect(code_of(e) == OMX_E_ARG and "no registered plugin" in String(e), String(e))

    # a source checkout needs a .git beside include/ and plugins/ (an installed prefix with the header is not one)
    var root = String("/tmp/f238_checkout_") + String(Int(external_call["getpid", Int32]()))
    var tmpd = getenv("TMPDIR")
    if tmpd.byte_length() > 0:
        root = tmpd + "/f238_checkout_" + String(Int(external_call["getpid", Int32]()))
    makedirs(root + "/include", exist_ok=True)
    makedirs(root + "/plugins", exist_ok=True)
    with open(root + "/include/omxcore_robot.h", "w") as f:
        f.write("/* */\n")
    expect(not is_checkout(root), "header + plugins/ without .git: a prefix, not a checkout")
    with open(root + "/.git", "w") as f:
        f.write("gitdir: elsewhere\n")
    expect(is_checkout(root), "with a .git (a worktree's file): a checkout")

    # file names are bytes: what is not UTF-8 becomes U+FFFD in the registry's JSON
    var raw: List[UInt8] = [97, 0xFF, 98, 0xE2, 0x82, 0xAC, 0xC0, 0x80, 0xED, 0xA0, 0x80, 0xE2, 0x82]
    var want: List[UInt8] = [97, 0xEF, 0xBF, 0xBD, 98, 0xE2, 0x82, 0xAC]
    for _ in range(7):              # C0 80 (overlong), ED A0 80 (a surrogate), E2 82 (cut short): one U+FFFD a byte
        want.append(0xEF)
        want.append(0xBF)
        want.append(0xBD)
    var clean = utf8_clean(String(unsafe_from_utf8=Span(raw)))
    expect(clean == String(unsafe_from_utf8=Span(want)), "utf8_clean: " + clean)
    var ok: List[UInt8] = [112, 0xC3, 0xA9, 0xF0, 0x9F, 0x98, 0x80]       # p, e-acute, an emoji: valid, unchanged
    expect(utf8_clean(String(unsafe_from_utf8=Span(ok))) == String(unsafe_from_utf8=Span(ok)), "valid text unchanged")
    print("ok plugin registry:", plugin_count(0), "plugins")
