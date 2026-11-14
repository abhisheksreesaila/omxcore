"""F-242: the robot surface lines up one to one (scripts/check_robot_surface.py): docs/design/robot-api.md 2.3's verb table
against Python (`omxcore.robot.__all__`), include/omxcore_robot.h, `mx robot --help` and the Mojo package, and every header
function in docs/c-api.md. The check needs no build (mx's help falls back to its source text); a built build/mx is used when
there. The negative cases prove each check fails when a side is missing."""
import importlib.util
import sys

import pytest

from capi_common import ROOT

spec = importlib.util.spec_from_file_location("check_robot_surface", ROOT / "scripts" / "check_robot_surface.py")
S = importlib.util.module_from_spec(spec)
sys.modules["check_robot_surface"] = S
spec.loader.exec_module(S)


@pytest.fixture(scope="module")
def robot():
    import omxcore.robot as r
    return r


@pytest.fixture(scope="module")
def parts():
    funcs, types = S.header_names(S.HEADER.read_text())
    return S.table_rows(S.DESIGN.read_text()), funcs, types


def test_the_line_up_holds():
    errs, facts = S.run(ROOT / "build" / "mx")
    assert not errs, "\n".join(errs)
    assert facts["rows"] >= 13 and facts["header functions"] >= 90 and facts["mx verbs"] == 7


def test_the_line_up_holds_from_the_source_help():
    """Without a binary, mx's help comes from mojo/cli/mx.mojo's ROBOT_USAGE: the same verbs and flags."""
    errs, facts = S.run(ROOT / "build" / "no-such-mx")
    assert not errs and facts["help from"].startswith("mojo/cli/mx.mojo"), "\n".join(errs)


def test_the_binary_help_is_the_source_text():
    mx = ROOT / "build" / "mx"
    if not mx.exists():
        pytest.skip("no build/mx")
    assert S.mx_help(mx)[0].strip() == S.mx_help(None)[0].strip()


def test_planned_names_are_absent_and_named(parts):
    rows, funcs, _ = parts
    planned = {n for r in rows for n in S.c_names(r["c"])[1]}
    assert {"omx_dataset_describe", "omx_dataset_decode", "omx_resolve_hf"} <= planned
    assert not planned & funcs


def test_shorthand_expands():
    have, planned = S.c_names("`omx_index_open` / `_save` / `_table`, `omx_frames_*`; planned: `omx_dataset_decode`, `_decode_device`")
    assert have == ["omx_index_open", "omx_index_save", "omx_index_table", "omx_frames_*"]
    assert planned == ["omx_dataset_decode", "omx_dataset_decode_device"]


def test_a_missing_c_name_fails(parts):
    _, funcs, types = parts
    row = {"verb": "x", "c": "`omx_dataset_open`, `omx_dataset_teleport`, `omx_nope_*`; planned: `omx_dataset_sql`"}
    errs = S.check_c([row], funcs, types)
    assert any("omx_dataset_teleport" in e for e in errs) and any("omx_nope_*" in e for e in errs)
    assert any("omx_dataset_sql" in e and "planned" in e for e in errs)       # a planned name that landed
    assert not any("omx_dataset_open`" in e for e in errs)


def test_an_undocumented_header_function_fails():
    errs = S.check_c_docs({"omx_dataset_open", "omx_dataset_open_with"}, "see `omx_dataset_open_with` (and nothing else)")
    assert errs == ["docs/c-api.md does not name `omx_dataset_open` (include/omxcore_robot.h declares it)"]


def test_a_missing_cli_verb_or_flag_fails():
    help_text = "usage: mx robot describe <dataset> [--json]\n       mx robot sql <dataset> \"<SQL>\" [--param v]\n"
    rows = [{"verb": "a", "cli": "`teleport`"}, {"verb": "b", "cli": "`sql <ds> \"x\" --param 1 --format csv`"},
            {"verb": "c", "cli": "`describe`"}]
    errs = S.check_cli(rows, help_text)
    assert any("mx robot teleport" in e for e in errs)
    assert any("--format" in e and "sql" in e for e in errs) and not any("--param" in e for e in errs)
    help_text += "       mx robot plugins [--json]\n"
    assert any("mx robot plugins" in e and "no row" in e for e in S.check_cli(rows, help_text))


def test_a_missing_python_name_or_keyword_fails(robot):
    rows = [{"verb": "a", "python": "`robot.teleport(x)`"}, {"verb": "b", "python": "`ds.decode(e, warp=)`"},
            {"verb": "c", "python": "`robot.plugins.list / get / beam`"}, {"verb": "d", "python": "`index.save`, `Frames`"}]
    errs, used = S.check_python(rows, robot)
    assert any("robot.teleport" in e for e in errs)
    assert any("ds.decode" in e and "warp" in e for e in errs)
    assert any("robot.plugins.beam" in e for e in errs) and not any(".get" in e for e in errs)
    assert {"plugins", "Dataset", "MomentIndex", "Frames"} <= used


def test_an_unlisted_public_name_fails(robot):
    errs = S.check_python_coverage(robot, used={"open"})
    assert any("omxcore.robot.Frames" in e for e in errs)
    assert not any("open_lerobot" in e or "ArgError" in e or ".Index " in e for e in errs)     # deprecated, errors


def test_the_mojo_row_is_checked():
    assert S.check_mojo([{"verb": "Mojo", "python": "`from omxcore.robot import open_dataset, teleport`"}]) == [
        "Mojo: `teleport` is not imported or defined by mojo/omxcore/robot/__init__.mojo"]
