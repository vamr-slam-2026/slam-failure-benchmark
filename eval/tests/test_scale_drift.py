"""Windowing rules of eval.plots.scale_drift on a synthetic circle trajectory (20 Hz)."""
import numpy as np

from eval.plots import scale_drift as sd


def _circle(n, hz=20.0):
    t = 1000.0 + np.arange(n) / hz
    a = t * 0.8
    return t, np.c_[np.cos(a), np.sin(a), 0.1 * np.sin(3 * a)]


def _windows(xyz, m, gt, t, s_map, breaks=None):
    n = len(t)
    return sd._windows("refined", t, np.arange(n), xyz, m, m, m, gt, np.ones(n, bool), s_map, set(), breaks=breaks)[0]


def test_windows_split_at_gaps_and_map_changes_and_normalise_per_map():
    t, gt = _circle(600)
    xyz = gt / 2.0                                 # map 0: s = 2
    m = np.zeros(600, int)
    m[300:] = 1
    xyz[300:] = gt[300:] / 4.0                     # map 1: s = 4, normalised with s_map 2 -> r = 2
    xyz[150:155] = np.nan                          # pose gap inside map 0
    rows = _windows(xyz, m, gt, t, {0: 2.0, 1: 2.0})
    for r in rows:                                 # never across the gap (150-154) or the map change (300)
        assert not (r["frame_start"] < 150 <= r["frame_end"]) and not (r["frame_start"] < 300 <= r["frame_end"])
        assert r["t_end"] - r["t_start"] <= sd.WINDOW_S + 1e-9
    valid = [r for r in rows if r["valid"]]
    assert valid and all(np.isclose(r["r_k"], 1.0 if r["map_final"] == 0 else 2.0) for r in valid)
    starts = sorted(r["t_start"] for r in rows if r["segment"] == 0)
    assert np.allclose(np.diff(starts), sd.STEP_S)


def test_invalid_windows_and_missing_map_scale():
    t, gt = _circle(200)
    xyz = gt.copy()
    m = np.zeros(200, int)
    m[100:] = 1
    xyz[105:] = gt[105] + 1e-4 * (gt[105:] - gt[105])   # map 1 nearly static -> GT still moves, est does not
    rows = _windows(xyz, m, gt, t, {0: 1.0})            # map 1 has no s_map
    assert {r["reason"] for r in rows if r["map_final"] == 1} <= {"map_not_aligned", "few_poses"}
    gt_static = np.repeat(gt[:1], 200, axis=0)
    rows = _windows(xyz, np.zeros(200, int), gt_static, t, {0: 1.0})
    assert all(r["reason"] == "short_path" for r in rows if r["n_gt"] >= sd.MIN_POSES)
    rows = _windows(xyz, m, gt, t, {0: 1.0, 1: 1.0})    # map 1 aligned but its estimate barely moves
    assert {r["reason"] for r in rows if r["map_final"] == 1 and r["n_gt"] >= sd.MIN_POSES} == {"static_estimate"}


def test_online_break_sits_on_the_pose_jump_after_the_event():
    _, gt = _circle(100)
    ox = gt.copy()
    ox[42:] += 5.0                                 # correction lands one frame after the event frame
    events = [""] * 100
    events[41] = "map_merge"
    b = sd.online_breaks(events, ox)
    assert np.flatnonzero(b).tolist() == [42]
