"""M4: chosen episodes exported as LeRobot v3; lerobot's LeRobotDataset loads them, and every checked frame, action and task
equals what lerobot reads from the source dataset (frames bit for bit: the video is not re-encoded, D-R11). Both the reference
export (the oracle, tests/reference/robot_ref) and the engine's (`robot.open(...).export`, F-229; F-243)."""
import numpy as np
import pytest

from robot_common import SO100, torch
from omxcore import robot
from robot_ref.dataset import open_lerobot
from robot_ref.exporter import export as ref_export

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs the GPU")


def _export(how, ds, episodes, out):
    if how == "reference":
        return ref_export(ds, episodes, out)
    with robot.open(ds.root) as nat:
        return nat.export(out, episodes=episodes)


@pytest.mark.parametrize("how", ["reference", "native"])
@pytest.mark.parametrize("repo,episodes", [(SO100, [31, 4, 17]), ("lerobot/libero", [900, 12])])
def test_lerobot_loads_the_export(tmp_path, repo, episodes, how):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    ds = open_lerobot(repo)
    out = _export(how, ds, episodes, tmp_path / "out")
    got = LeRobotDataset("local/export", root=out)
    source = LeRobotDataset(repo, root=ds.root)
    lengths = [ds.episode(e)["length"] for e in episodes]
    assert got.num_episodes == len(episodes) and len(got) == sum(lengths)
    cam = ds.cameras[0]
    starts = np.cumsum([0] + lengths)
    for new, e in enumerate(episodes):
        src = ds.episode_frames(e).sort_by("frame_index")
        for fi in (0, lengths[new] // 2, lengths[new] - 1):
            item = got[int(starts[new] + fi)]
            assert int(item["episode_index"]) == new and int(item["frame_index"]) == fi
            assert np.allclose(item["action"].numpy(), np.asarray(src["action"][fi].as_py(), np.float32))
            assert item["task"] == ds.episode(e)["task"]
            # the same frame through lerobot's own loader, from the source dataset: equal exactly (D-R11, no re-encode)
            want = source[int(ds.episode(e)["dataset_from_index"] + fi)]
            assert int(want["episode_index"]) == e and int(want["frame_index"]) == fi
            assert torch.equal(item[cam], want[cam])


@pytest.mark.parametrize("how", ["reference", "native"])
def test_export_refuses_a_non_empty_folder(tmp_path, how):
    ds = open_lerobot(SO100)
    (tmp_path / "x").write_text("keep")
    with pytest.raises(FileExistsError):
        _export(how, ds, [1], tmp_path)
    assert [p.name for p in tmp_path.iterdir()] == ["x"]
