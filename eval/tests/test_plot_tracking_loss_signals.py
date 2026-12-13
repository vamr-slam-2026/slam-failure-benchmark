import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from eval.plot_tracking_loss_signals import _candidate_for_event, gt_motion_signals


def test_pure_rotation_is_visible_without_translation():
    t_gt = np.arange(0.0, 2.0, 0.005)
    q = Rotation.from_rotvec(np.column_stack((np.zeros_like(t_gt), np.zeros_like(t_gt), 2 * t_gt))).as_quat()
    velocity = np.zeros((len(t_gt), 3))
    t_camera = np.arange(0.1, 1.9, 0.05)

    signals = gt_motion_signals(t_gt, q, velocity, t_camera)

    assert np.nanmedian(signals["rotation"]) == pytest.approx(np.degrees(2.0), rel=0.01)
    assert np.nanmax(signals["angular_acceleration"]) < 0.05


def test_angular_acceleration_comes_from_ground_truth_orientation():
    t_gt = np.arange(0.0, 2.0, 0.005)
    theta = 0.5 * t_gt**2
    q = Rotation.from_rotvec(np.column_stack((np.zeros_like(t_gt), np.zeros_like(t_gt), theta))).as_quat()
    velocity = np.zeros((len(t_gt), 3))
    t_camera = np.arange(0.1, 1.9, 0.05)

    signals = gt_motion_signals(t_gt, q, velocity, t_camera)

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
        "shake": np.zeros(100),
        "blur": np.full(100, 200.0),
    }
    inliers = {"run_1": np.full(100, 100.0)}

    candidate = _candidate_for_event({"bad_start_by_run": "run_1:50"}, signals, inliers)

    assert candidate["signal"] == "brightness"
    assert candidate["frame"] == 48
    assert candidate["run"] == "run_1"
