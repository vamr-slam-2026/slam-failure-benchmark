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


def _quiet_signals(n, rng):
    """Signals well inside every threshold, with some noise (baseline)."""
    return pd.DataFrame({
        "brightness": 120 + rng.normal(0, 3, n), "brightness_change_02s": np.abs(rng.normal(2, 1, n)),
        "exposure_bad_pct": np.abs(rng.normal(3, 1, n)), "gt_w_dps": np.abs(rng.normal(10, 3, n)),
        "parallax_deg": np.exp(rng.normal(np.log(8), 0.2, n)), "image_motion_px": np.abs(rng.normal(10, 2, n)),
        "gt_alpha_radps2": np.abs(rng.normal(2, 0.5, n)), "sharpness_rel": np.exp(rng.normal(0, 0.1, n)),
        "fast_rel": np.exp(rng.normal(0, 0.1, n)), "feature_coverage": np.clip(rng.normal(0.8, 0.03, n), 0, 1)})


def _one_episode(n=600, fps=30.0, a=300, b=360):
    t = np.arange(n) / fps
    st = np.ones(n, int)
    st[:30] = 0
    st[a:b] = 2
    return t, st, [{"kind": "tracking_loss", "id": "e1", "start": a, "end": b, "t_start": t[a], "t_end": t[b],
                    "recovered": True}]


def test_classify_flags_motion_blur_and_primary():
    from eval.causes import classify as cl
    rng = np.random.default_rng(1)
    t, st, eps = _one_episode()
    S = _quiet_signals(len(t), rng)
    win = (t >= t[299] - 1.0) & (t <= t[299] + 0.5)
    S.loc[win, "sharpness_rel"] = 0.2           # blurred
    S.loc[win, "gt_w_dps"] = 90.0               # while rotating fast: motion blur
    R = cl.classify(S, t, st, eps)
    r = R.iloc[0]
    assert r["n_window_frames"] == win.sum()
    assert r["flag_sharpness"] and r["flag_angular_speed"] and not r["flag_brightness"]
    assert set(r["causes"].split(";")) == {"blur", "pure_rotation"}
    assert r["blur_subtype"] == "motion blur"
    assert r["primary_cause"] == max(("blur", r["z_sharpness"]), ("pure_rotation", r["z_angular_speed"]),
                                     key=lambda x: x[1])[0]


def test_classify_needs_threshold_and_z_and_texture_dependency():
    from eval.causes import classify as cl
    rng = np.random.default_rng(2)
    t, st, eps = _one_episode()
    S = _quiet_signals(len(t), rng)
    assert cl.classify(S, t, st, eps).iloc[0]["causes"] == "unexplained"
    S2 = S.copy()                                # whole run dark (below 40) -> beyond threshold but z small
    S2["brightness"] = 30 + rng.normal(0, 3, len(t))
    r = cl.classify(S2, t, st, eps).iloc[0]
    assert not r["flag_brightness"] and abs(r["z_brightness"]) < 3
    S3 = S.copy()                                # few corners but blurred: texture not counted
    win = (t >= t[299] - 1.0) & (t <= t[299] + 0.5)
    S3.loc[win, "fast_rel"] = 0.1
    S3.loc[win, "sharpness_rel"] = 0.6           # < 0.7 (dependency) but > 0.5 (no blur flag)
    r = cl.classify(S3, t, st, eps).iloc[0]
    assert r["flag_fast_corners"] and "texture" not in r["causes"] and "sharpness_rel" in r["texture_suppressed"]
    S3.loc[win, "sharpness_rel"] = 1.0
    assert "texture" in cl.classify(S3, t, st, eps).iloc[0]["causes"]


def test_new_signals_helpers():
    t = np.arange(0, 2, 0.05)
    x = np.where(t < 1.0, 100.0, 140.0)
    c = ss.change_over(ss.running_mean(x, t, 0.05), t, 0.2)
    assert np.isnan(c[0]) and np.nanmax(c) == pytest.approx(40) and c[-1] == 0
    m = ss.image_motion(np.array([np.degrees(1.0)]), np.array([2.0]), np.array([4.0]), 500.0, 0.05)
    assert m[0] == pytest.approx(500 * 1.0 * 0.05 + 500 * 2.0 * 0.05 / 4.0)
    m = ss.image_motion(np.array([np.degrees(1.0), np.nan]), np.array([2.0, 1.0]), np.array([np.nan, 4.0]), 500.0, 0.05)
    assert m[0] == pytest.approx(500 * 1.0 * 0.05) and np.isnan(m[1])    # no depth: rotation only; no GT: NaN


def test_status_skipped_images_are_not_no_pose():
    f = pd.DataFrame({"state": ["NOT_INITIALIZED", "", "OK", "", "OK", "", "LOST", "", "OK", ""],
                      "pose_valid": [0, 0, 1, 0, 1, 0, 0, 0, 1, 0],
                      "processed": [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]})
    assert pc.status(f).tolist() == [0, 0, 1, 1, 1, 1, 2, 2, 1, 1]
    assert pc.status(f.drop(columns="processed")).tolist() == [0, 0, 1, 2, 1, 2, 2, 2, 1, 2]


def test_heatmap_and_profile_on_synthetic_run(tmp_path):
    """Both figures and the profile table from synthetic signals (no sequence needed)."""
    from eval.causes import thresholds
    rng = np.random.default_rng(3)
    t, st, eps = _one_episode()
    S = _quiet_signals(len(t), rng)
    win = (t >= t[299] - 1.0) & (t <= t[299] + 0.5)
    S.loc[win, "sharpness_rel"] = 0.2
    S.loc[win, "gt_w_dps"] = 90.0
    S["parallax_deg"] = np.nan                     # a signal without values: grey row / n/a bar
    cfg = thresholds.load()
    states = np.where(st == 1, "OK", np.where(st == 0, "NOT_INITIALIZED", "RECENTLY_LOST"))
    ids = {"system": "orbslam3", "dataset": "synthetic", "sequence": "seq", "run": 1}
    P = pc.profile_table(S, t, st, eps, cfg)
    pre = P[(P["window"] == "pre")].set_index("signal")
    assert len(P) == 2 * len(pc.SIGNAL_ROWS) and bool(pre.at["sharpness", "flagged"])
    assert np.isnan(pre.at["parallax", "z"])
    R = __import__("eval.causes.classify", fromlist=["x"]).classify(S, t, st, eps, cfg)
    for system in ("orbslam3", "dpvo"):
        ids["system"] = system
        pc.heatmap_figure(tmp_path / f"h_{system}.png", t, np.arange(len(t)), states, st, eps, S, system,
                          {"gt_available": True}, ids, {}, "synthetic", "", cfg)
        pc.profile_figure(tmp_path / f"p_{system}.png", P, R, eps, ids, {}, "synthetic", "", cfg)
        assert (tmp_path / f"h_{system}.png").stat().st_size > 10_000
        assert (tmp_path / f"p_{system}.png").stat().st_size > 10_000


def test_assign_ids_uses_the_runs_own_sequence_episode(tmp_path):
    """A run's first loss can be the sequence's second episode (ep01 only in other runs): label it ep02, not e1."""
    from eval.causes.plot_causes import assign_ids
    ep = tmp_path / "episodes"
    ep.mkdir()
    pd.DataFrame({"episode": ["ep01", "ep02"], "runs": ["4,5", "1"], "median_start_s": [7.84, 19.338],
                  "median_end_s": [13.25, 22.588]}).to_csv(ep / "episodes.csv", index=False)
    pd.DataFrame({"run": [1, 4, 5], "episode": ["ep02", "ep01", "ep01"],
                  "t_start": [19.338, 7.775, 7.909]}).to_csv(ep / "episodes_runs.csv", index=False)
    eps = [{"t_start": 19.338, "t_end": 22.588}]
    assign_ids(eps, ep / "episodes.csv", 1)
    assert eps[0]["id"] == "ep02"
    eps = [{"t_start": 50.0, "t_end": 51.0}]                       # not in the table: per-run fallback
    assign_ids(eps, ep / "episodes.csv", 1)
    assert eps[0]["id"] == "e1"
    eps = [{"t_start": 19.338, "t_end": 22.588}]
    assign_ids(eps, tmp_path / "none.csv", 1)                      # no table at all
    assert eps[0]["id"] == "e1"
