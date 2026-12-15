import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from eval.causes import plot_causes as pc
from eval.causes import sequence_signals as ss


def test_robust_z_sign_floor_and_log():
    x = np.r_[np.full(50, 10.0), 1.0]
    z = ss.robust_z(x, -1, "log", 0.05)          # low = worse: the outlier is positive
    assert z[-1] > 3 and np.allclose(z[:-1], 0)
    b = np.r_[np.zeros(99), 0.3]                 # MAD 0: the floor keeps z finite and small
    assert ss.robust_z(b, 1, "lin", 0.5)[-1] == 0.3 / 0.5


def test_interp_sampled_no_bridging():
    ts = np.array([0.0, 1.0, 2.0, 10.0])
    v = np.array([0.0, 1.0, np.nan, 5.0])
    t = np.array([0.5, 1.5, 6.0, 10.0])
    out = ss.interp_sampled(ts, v, t, max_gap=1.5)
    assert out[0] == 0.5 and np.isnan(out[1]) and np.isnan(out[2]) and out[3] == 5.0
    t0 = 1.4e9                                   # Unix times: no relative tolerance in the "exact" test
    out2 = ss.interp_sampled(ts + t0, v, t + t0, max_gap=1.5)
    assert np.allclose(out2, out, equal_nan=True)


def test_epipolar_and_triangulation_exact():
    rng = np.random.default_rng(0)
    K = np.array([[500, 0, 320], [0, 500, 240], [0, 0, 1.0]])
    X = np.c_[rng.uniform(-1, 1, 200), rng.uniform(-1, 1, 200), rng.uniform(2, 4, 200)]
    R = Rotation.from_euler("y", 3, degrees=True).as_matrix()
    t = np.array([0.3, 0.0, 0.0])
    p1 = X @ K.T
    p1 = p1[:, :2] / p1[:, 2:]
    X2 = X @ R.T + t
    p2 = X2 @ K.T
    p2 = p2[:, :2] / p2[:, 2:]
    assert np.median(ss.epi_dist(p1, p2, K, R, t)) < 1e-6
    z, good = ss.triangulate(p1, p2, K, R, t, ss.SETTINGS)
    assert good.mean() > 0.9 and np.allclose(z[good], X[good, 2], rtol=1e-4)


def test_gt_motion_constant_rotation():
    tg = np.arange(0, 5, 0.005)
    q = Rotation.from_euler("z", (30 * tg)[:, None], degrees=True).as_quat()      # 30 deg/s, no translation
    xyz = np.c_[tg * 0.5, np.zeros_like(tg), np.zeros_like(tg)]        # 0.5 m/s
    m = ss.gt_motion(tg, xyz, q, np.arange(1, 4, 0.05), ss.SETTINGS)
    assert np.allclose(m["gt_w_dps"], 30, atol=0.1) and np.allclose(m["gt_v_mps"], 0.5, atol=1e-3)
    assert np.nanmax(m["gt_alpha_radps2"]) < 0.05


def _frames(valid):
    return pd.DataFrame({"state": np.where(valid, "OK", "LOST"), "pose_valid": valid})


def test_episodes_init_blip_merge():
    t = np.arange(200) * 0.05
    v = np.ones(200, bool)
    v[:10] = False          # initialisation: never an episode
    v[40:45] = False        # 0.25 s gap: blip
    v[100:120] = False      # 1 s gap
    v[130:140] = False      # 0.5 s OK in between -> same episode
    v[190:] = False         # not recovered: never a blip
    st = pc.status(_frames(v))
    eps = pc.detect_episodes(st, t)
    assert [(e["start"], e["end"], e["recovered"]) for e in eps] == [(100, 140, True), (190, 200, False)]


def test_scale_episodes(tmp_path):
    """Two drifting windows in a row -> one episode; a single mild one is ignored; a single strong one is kept."""
    (tmp_path / "eval").mkdir()
    t0, step = 1000.0, 1.6
    r = [1.0, 1.15, 1.2, 1.0, 1.12, 1.0, 0.7, 1.0]
    W = pd.DataFrame({"pose_type": "final", "segment": 0, "t_center": t0 + 2 + step * np.arange(len(r)),
                      "r_k": r, "valid": 1, "reason": ""})
    W.to_csv(tmp_path / "eval" / "scale_windows.csv", index=False)
    t = np.arange(0, 20, 0.05)
    eps, _ = pc.scale_episodes(tmp_path, t0, t, "x")
    assert [e["id"] for e in eps] == ["s1", "s2"]
    assert eps[0]["direction"] == "shrunk" and eps[0]["n_windows"] == 2 and eps[1]["direction"] == "grown"
    assert eps[0]["t_start"] == pytest.approx(2 + step - step / 2)
