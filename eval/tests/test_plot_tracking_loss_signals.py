import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eval.plot_tracking_loss_signals import (
    _candidate_for_event,
    _load_orb_motion,
    _median_filter_segments,
    _orb_motion_signals,
    gt_motion_signals,
)


def test_pure_rotation_is_visible_without_translation():
    t_gt = np.arange(0.0, 2.0, 0.005)
    q = Rotation.from_rotvec(np.column_stack((np.zeros_like(t_gt), np.zeros_like(t_gt), 2 * t_gt))).as_quat()
    t_camera = np.arange(0.1, 1.9, 0.05)

    signals = gt_motion_signals(t_gt, q, t_camera)

    assert np.nanmedian(signals["rotation"]) == pytest.approx(np.degrees(2.0), rel=0.01)
    assert np.nanmax(signals["angular_acceleration"]) < 0.05


def test_angular_acceleration_comes_from_ground_truth_orientation():
    t_gt = np.arange(0.0, 2.0, 0.005)
    theta = 0.5 * t_gt**2
    q = Rotation.from_rotvec(np.column_stack((np.zeros_like(t_gt), np.zeros_like(t_gt), theta))).as_quat()
    t_camera = np.arange(0.1, 1.9, 0.05)

    signals = gt_motion_signals(t_gt, q, t_camera)

    assert np.nanmedian(signals["angular_acceleration"]) == pytest.approx(1.0, rel=0.05)
    assert np.nanmax(signals["rotation"]) > np.nanmin(signals["rotation"])


def test_candidate_marker_stops_at_first_failing_frame():
    brightness = np.full(100, 100.0)
    brightness[48] = 150.0
    brightness[51] = 200.0
    signals = {
        "brightness": brightness,
        "rotation": np.zeros(100),
        "angular_acceleration": np.zeros(100),
        "blur": np.full(100, 200.0),
    }
    inliers = {"run_1": np.full(100, 100.0)}

    candidate = _candidate_for_event({"bad_start_by_run": "run_1:50"}, signals, inliers)

    assert candidate["signal"] == "brightness"
    assert candidate["frame"] == 48
    assert candidate["run"] == "run_1"


def test_orb_motion_signals_track_rotation_and_omit_pose_gaps():
    timestamps = np.arange(8) * 0.05
    theta = 2.0 * timestamps
    q_xyzw = Rotation.from_rotvec(
        np.column_stack((np.zeros_like(theta), np.zeros_like(theta), theta))
    ).as_quat()
    valid = np.array([True, True, True, False, True, True, True, True])
    map_ids = np.array([0, 0, 0, 0, 0, 0, 1, 1])

    signals = _orb_motion_signals(timestamps, q_xyzw, valid, map_ids)

    assert signals["orb_rotation"][1] == pytest.approx(np.degrees(2.0), rel=0.01)
    assert np.isnan(signals["orb_rotation"][3:5]).all()
    assert np.isnan(signals["orb_rotation"][6])
    assert np.nanmax(signals["orb_angular_acceleration"]) < 1e-8


def test_orb_motion_loader_reads_run_output_directory(tmp_path):
    run_dir = tmp_path / "run_1" / "out"
    run_dir.mkdir(parents=True)
    rows = [
        "frame_idx,timestamp,pose_valid,map_id,qx,qy,qz,qw,n_inliers",
        "0,0.0,1,0,0,0,0,1,20",
        "1,0.05,1,0,0,0,0.04997917,0.99875026,18",
        "2,0.1,1,0,0,0,0.09983342,0.99500417,15",
    ]
    (run_dir / "poses_per_image.csv").write_text("\n".join(rows) + "\n", encoding="utf-8")

    signals = _load_orb_motion(tmp_path, 3)["run_1"]

    assert signals["orb_rotation"][1] == pytest.approx(np.degrees(2.0), rel=0.01)


def test_orb_motion_anomaly_can_be_selected_as_candidate():
    brightness = np.full(100, 100.0)
    signals = {
        "brightness": brightness,
        "rotation": np.zeros(100),
        "angular_acceleration": np.zeros(100),
        "blur": np.full(100, 200.0),
    }
    orb_rotation = np.zeros(100)
    orb_rotation[48] = 20.0
    orb_motion = {
        "run_1": {
            "orb_rotation": orb_rotation,
            "orb_angular_acceleration": np.zeros(100),
        }
    }

    candidate = _candidate_for_event(
        {"bad_start_by_run": "run_1:50"},
        signals,
        {"run_1": np.full(100, 100.0)},
        orb_motion,
    )

    assert candidate["signal"] == "orb_rotation"
    assert candidate["frame"] == 48


def test_orb_motion_filter_does_not_bridge_invalid_pose_gaps():
    values = np.array([1.0, 1.0, 1.0, np.nan, np.nan, 10.0, 10.0, 10.0])

    filtered = _median_filter_segments(values)

    assert np.isnan(filtered[3:5]).all()
    assert np.all(filtered[:3] == 1.0)
    assert np.all(filtered[5:] == 10.0)
