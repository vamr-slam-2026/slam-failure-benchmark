import csv
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "jobs" / "scripts"))
import orb_poses  # noqa: E402

from eval.evaluate import drop_timestamps, load_tum, read_lost  # noqa: E402

T0 = 1403636579.763555765
POSE = "0.1 0.2 0.3 0 0 0 1"


def write_run(tmp_path, states, pose_ids):
    ts = [T0 + 0.05 * i for i in range(len(states))]
    (tmp_path / "rgb.txt").write_text("# a\n# b\n# c\n" + "".join(
        f"{t:.9f} rgb/{i:06d}.png\n" for i, t in enumerate(ts)))
    (tmp_path / "FrameStates.txt").write_text("".join(f"{t:.9f} {s}\n" for t, s in zip(ts, states)))
    (tmp_path / "FrameTrajectory_euroc.txt").write_text("".join(f"{1e9 * ts[i]:.6f} {POSE}\n" for i in pose_ids))
    return ts


def read_csv(tmp_path):
    return list(csv.DictReader((tmp_path / "poses_per_image.csv").open()))


def test_states_duplicates_and_missing_poses(tmp_path):
    # 0,1 before init | 2,3 ok | 4 lost with a pose | 5 lost, stored as a copy of 4 | 6 ok, other map (no pose) | 7 ok
    write_run(tmp_path, [1, 1, 2, 2, 3, 3, 2, 2], [2, 3, 4, 4, 7])
    info = orb_poses.convert(tmp_path, tmp_path)
    assert info == dict(images=8, traj=4, csv_poses=3, lost=2, before_init=2)

    rows = read_csv(tmp_path)
    assert len(rows) == 8
    assert [r["tx"] != "nan" for r in rows] == [False, False, True, True, False, False, False, True]
    assert rows[0]["state"] == "NOT_INITIALIZED" and rows[4]["state"] == "RECENTLY_LOST"
    assert [rows[7][k] for k in ("tx", "ty", "tz", "qx", "qy", "qz", "qw")] == POSE.split()

    rgb = [line.split()[0] for line in (tmp_path / "rgb.txt").read_text().splitlines()[3:]]
    traj = [line.split()[0] for line in (tmp_path / "traj.txt").read_text().splitlines()]
    assert traj == [rgb[i] for i in (2, 3, 4, 7)]


def test_lost_file_is_matched_by_evaluate(tmp_path):
    write_run(tmp_path, [2, 2, 3, 2], [0, 1, 2, 3])
    orb_poses.convert(tmp_path, tmp_path)
    kept, n = drop_timestamps(load_tum(tmp_path / "traj.txt"), read_lost(tmp_path / "lost.txt"), tol=1e-6)
    assert n == 1 and kept.num_poses == 3


def test_never_initialised(tmp_path):
    write_run(tmp_path, [1, 1, 1], [])
    assert orb_poses.convert(tmp_path, tmp_path) == dict(images=3, traj=0, csv_poses=0, lost=0, before_init=3)
    assert all(r["tx"] == "nan" for r in read_csv(tmp_path))


def test_inconsistent_input_fails(tmp_path):
    ts = write_run(tmp_path, [2, 2], [0])
    (tmp_path / "FrameTrajectory_euroc.txt").write_text(f"{1e9 * (ts[0] + 0.02):.6f} {POSE}\n")
    with pytest.raises(ValueError, match="matches no input frame"):
        orb_poses.convert(tmp_path, tmp_path)
    (tmp_path / "FrameStates.txt").write_text("")
    with pytest.raises(ValueError, match="states"):
        orb_poses.convert(tmp_path, tmp_path)
