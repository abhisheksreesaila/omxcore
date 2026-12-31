"""Dataset readers (docs/design/robot-api.md 3.1, 4.5): the built-in LeRobot v3 reader (lerobot.mojo) and the reader plugin contract
(reader.mojo, F-241), chosen by `open_dataset`.

    var ds = open_dataset(path)                       # "auto": the reader that claims `path` (LeRobot built in, first)
    var ds = open_dataset(path, "aloha_hdf5")         # a registered reader by name ("lerobot" is the built-in one)

"auto" asks every registered reader: the built-in lerobot scores 100 for a folder with meta/info.json, a reader plugin its own
probe (0 .. 100; outside that it is skipped); the highest opens it, ties to the earlier registered. When none scores above 0 the
LeRobot reader opens it and says why it is not a LeRobot dataset (the errors omx_dataset_open always gave). Whichever reader opens it,
its tables meet the same checks (`check_tables`: the columns every reader hands over).
"""
from ..dataset import Dataset
from omxcore.errors import fail, OMX_E_ARG
from .lerobot import open_lerobot
from .mcap import open_mcap, read_mcap_topic
from .reader import open_with_plugin, pick_reader, find_reader, register_readers, check_episodes_meta, check_tables


def open_dataset(path: String, reader: String = "auto", options_json: String = "") raises -> Dataset:
    """The dataset at `path`, read by `reader` ("auto", "lerobot", "mcap" or a registered reader plugin's name; OMX_E_PLUGIN for none)."""
    var want = reader if reader.byte_length() > 0 else String("auto")
    var root = String(path)
    while root.byte_length() > 1 and root.endswith("/"):
        var cut = String(root[byte=:root.byte_length() - 1])
        root = cut
    var e = pick_reader(root) if want == "auto" else find_reader(want)
    if e.name == "lerobot" and e.source == "builtin":
        if options_json.byte_length() > 0 and options_json != "{}":
            raise fail(OMX_E_ARG, "reader `lerobot` takes no options")
        var ds = open_lerobot(root)
        check_episodes_meta(ds, "lerobot")
        return ds^
    if e.name == "mcap" and e.source == "builtin":
        var ds = open_mcap(root, options_json)
        check_tables(ds, "mcap")
        return ds^
    return open_with_plugin(e, root, options_json)

