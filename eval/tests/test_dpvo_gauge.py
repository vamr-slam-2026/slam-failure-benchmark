"""DPV-SLAM gauge correction (eval/runs/dpvo_gauge.py): online poses logged in the gauge of their time are
mapped into the gauge of the final trajectory with the fork's normalize() records."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from eval.run_format import GAUGE_LOG_COLUMNS, POSE_COLUMNS
from eval.runs.dpvo_gauge import map_to_final_gauge, read_gauge_log

REPO = Path(__file__).resolve().parents[2]


def _runner():
    """jobs/scripts/dpvo_run.py (gauge_row, write_gauge_csv); torch is only imported inside main()."""
    spec = importlib.util.spec_from_file_location("dpvo_run", REPO / "jobs" / "scripts" / "dpvo_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- SE3 helpers (world->camera, as DPVO)
def to_mat(p):
    """[n, 7] tx ty tz qx qy qz qw -> [n, 4, 4]"""
    T = np.tile(np.eye(4), (len(p), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(p[:, 3:]).as_matrix()
    T[:, :3, 3] = p[:, :3]
    return T


def to_vec(T):
    q = Rotation.from_matrix(T[:, :3, :3]).as_quat()
    q *= np.where(q[:, 3:] < 0, -1.0, 1.0)
    return np.c_[T[:, :3, 3], q]


def gt_trajectory(n, seed=0):
    """camera->world poses along a smooth 3D path (metres), as [n, 4, 4]"""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, n)
    xyz = np.c_[2 * np.cos(t), 1.5 * np.sin(1.3 * t), 0.3 * np.sin(0.7 * t)] + rng.normal(0, 1e-3, (n, 3))
    rot = Rotation.from_euler("zyx", np.c_[0.8 * t, 0.2 * np.sin(t), 0.1 * np.cos(2 * t)])
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3], T[:, :3, 3] = rot.as_matrix(), xyz
    return T


def simulate(n=400, changes=(60, 61, 130, 200, 260, 330, 399), seed=1, anchor="poses0", noise=0.0):
    """DPVO-like run without optimisation: map in gauge 0 = an arbitrary Sim(3) of the GT. After frame i
    is added, if i in `changes`, normalize() runs exactly as PatchGraph.normalize (t *= s, then
    T_cw <- T_cw * A^-1, A = poses_[0] after scaling; anchor='random': A arbitrary). The online pose of
    frame i is read after that, in the current gauge. Returns online c2w [n,7], gauge_ids, log, final c2w."""
    rng = np.random.default_rng(seed)
    Twc = gt_trajectory(n, seed)
    s0 = 0.37                                                     # gauge 0: unknown scale and frame
    G = np.eye(4)
    G[:3, :3] = Rotation.from_rotvec([0.3, -0.5, 1.1]).as_matrix()
    G[:3, 3] = [4.0, -2.0, 0.5]
    Twc0 = Twc.copy()
    Twc0[:, :3, 3] *= s0
    Twc0 = G @ Twc0
    Tcw = np.linalg.inv(Twc0)                                    # what poses_ holds (world->camera)
    poses = []                                                    # poses_ of all frames so far
    online, gids, log = np.zeros((n, 7)), np.zeros(n, int), []
    k = 0
    for i in range(n):
        poses.append(Tcw[i].copy())
        if i in changes:
            P = np.array(poses)
            s = float(rng.uniform(0.5, 2.0))
            P[:, :3, 3] *= s
            if anchor == "poses0":
                A = P[0].copy()
            else:
                A = np.eye(4)
                A[:3, :3] = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
                A[:3, 3] = rng.normal(0, 3, 3)
            P = P @ np.linalg.inv(A)
            poses = list(P)
            k += 1
            log.append((k, i, len(poses), s, to_vec(A[None])[0]))
        online[i] = to_vec(np.linalg.inv(poses[i])[None])[0]
        gids[i] = k
    final = to_vec(np.linalg.inv(np.array(poses)))
    if noise:
        online[:, :3] += np.random.default_rng(seed + 7).normal(0, noise, (n, 3))
    g = pd.DataFrame([(kk, i, f"{i * 0.05:.6f}", nn, s, *A, "update") for kk, i, nn, s, A in log],
                     columns=GAUGE_LOG_COLUMNS)
    return online, gids, g, final


def step_ratio(a, b):
    da = np.linalg.norm(np.diff(a[:, :3], axis=0), axis=1)
    db = np.linalg.norm(np.diff(b[:, :3], axis=0), axis=1)
    ok = db > 1e-6
    return da[ok] / db[ok]


@pytest.mark.parametrize("anchor", ["poses0", "random"])
def test_recovers_final_gauge_exactly(anchor):
    online, gids, g, final = simulate(anchor=anchor)
    raw_err = np.linalg.norm(online[:, :3] - final[:, :3], axis=1)
    assert raw_err.max() > 0.1                                    # uncorrected: clearly not in the final gauge
    mapped = map_to_final_gauge(online, gids, g)
    assert np.linalg.norm(mapped[:, :3] - final[:, :3], axis=1).max() < 1e-6
    rot = Rotation.from_quat(mapped[:, 3:]).inv() * Rotation.from_quat(final[:, 3:])
    assert np.degrees(rot.magnitude()).max() < 1e-6
    np.testing.assert_allclose(step_ratio(mapped, final), 1.0, atol=1e-6)


def test_noise_stays_noise():
    """Small position noise on the online poses is only scaled by the later gauge changes; it does not grow
    into a drift (step-length ratio stays ~1 apart from the noise)."""
    noise = 1e-4
    online, gids, g, final = simulate(noise=noise)
    mapped = map_to_final_gauge(online, gids, g)
    # the noise of gauge k is multiplied by the product of the later scales
    s_after = np.array([np.prod(g["scale"].to_numpy()[k:]) for k in gids])
    err = np.linalg.norm(mapped[:, :3] - final[:, :3], axis=1) / s_after
    assert np.median(err) < 3 * noise and err.max() < 10 * noise
    assert abs(np.median(step_ratio(mapped, final)) - 1.0) < 0.05


def test_rows_in_final_gauge_and_nan_unchanged():
    online, gids, g, final = simulate()
    online[:5] = np.nan
    mapped = map_to_final_gauge(online, gids.astype(float), g)
    assert np.isnan(mapped[:5]).all()
    last = gids == g["gauge_id"].max()
    np.testing.assert_array_equal(mapped[last], online[last])
    with pytest.raises(ValueError):
        map_to_final_gauge(online, gids + 1, g)                   # a gauge after the final one


def test_runner_writes_a_log_the_eval_reads(tmp_path):
    """Records as the fork appends them -> dpvo_run.py gauge_row / write_gauge_csv -> read_gauge_log."""
    run = _runner()
    frames = [(f"{1.0 + i / 20:.6f}", f"rgb/{i:06d}.png") for i in range(40)]
    recs = [("normalize", 1, 5, 6, 1.25, [0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]),
            ("normalize", 2, 9, 9, 0.8, [-1.0, 0.5, 2.0, 0.0, 0.0, 0.7071067811865476, 0.7071067811865476])]
    rows = [run.gauge_row(r, frames, 2, "update") for r in recs]
    run.write_gauge_csv(tmp_path / "gauge_log.csv", rows)
    g = read_gauge_log(tmp_path / "gauge_log.csv")
    assert list(g.columns) == GAUGE_LOG_COLUMNS
    assert g["frame_idx"].tolist() == [10, 18] and g["timestamp"].tolist() == [frames[10][0], frames[18][0]]
    assert g["scale"].tolist() == [1.25, 0.8] and g["n_keyframes"].tolist() == [6, 9]
    assert g.loc[1, ["a_tx", "a_qz", "a_qw"]].tolist() == [-1.0, 0.7071067811865476, 0.7071067811865476]


def test_hand_written_log_and_frames(tmp_path):
    """Format: a hand-written gauge_log.csv and per-frame table; one change (scale 2, anchor = 90 deg about z,
    shift x+1) applied to a pose logged in gauge 0; a pose in gauge 1 is unchanged."""
    (tmp_path / "gauge_log.csv").write_text(
        "gauge_id,frame_idx,timestamp,n_keyframes,scale,a_tx,a_ty,a_tz,a_qx,a_qy,a_qz,a_qw,phase\n"
        "1,12,1305031102.175304,9,2.0,1.0,0.0,0.0,0.0,0.0,0.7071067811865476,0.7071067811865476,update\n")
    g = read_gauge_log(tmp_path / "gauge_log.csv")
    online = np.array([[1.0, 0.0, 0.0, 0, 0, 0, 1], [5.0, 5.0, 5.0, 0, 0, 0, 1]])
    out = map_to_final_gauge(online, np.array([0, 1]), g)
    # c2w: t <- R_A (2 t) + t_A = Rz90 (2, 0, 0) + (1, 0, 0) = (1, 2, 0); R <- R_A
    np.testing.assert_allclose(out[0, :3], [1.0, 2.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(out[0, 3:], [0, 0, 0.7071067811865476, 0.7071067811865476], atol=1e-12)
    np.testing.assert_array_equal(out[1], online[1])
    bad = tmp_path / "bad.csv"
    bad.write_text("gauge_id,frame_idx\n2,1\n")
    with pytest.raises(ValueError):
        read_gauge_log(bad)


def test_load_run_corrects_dpvo_online_poses(tmp_path):
    """End to end through eval.runs.io.load_run: the online poses of a run with gauge_log.csv come out in the
    final gauge ('corrected'); without the log they stay as written ('not_corrected')."""
    from eval.run_format import SYSTEM_EXTRA_COLUMNS, RunWriter
    from eval.runs.io import load_run
    n = 120
    online, gids, g, final = simulate(n=n, changes=(30, 31, 70, 119))
    frames = [(f"{1.0 + i / 20:.6f}", f"rgb/{i:06d}.png") for i in range(n)]
    out = tmp_path / "results" / "dpvo" / "synth" / "seq" / "run_1" / "out"
    W = RunWriter(out, frames, "dpvo", SYSTEM_EXTRA_COLUMNS["dpvo"])
    for i in range(n):
        W.add_frame(i, "OK", True, online[i], is_keyframe=True, extra={"gauge_id": int(gids[i])})
    W.write_frames()
    W.write_trajectories({i: final[i] for i in range(n)}, {i: final[i] for i in range(n)})
    (out / "meta.json").write_text(json.dumps({"system_specific": {"system": "dpvo",
                                                                    "gauge": {"final_gauge_id": len(g)}}}))
    run = _runner()
    run.write_gauge_csv(out / "gauge_log.csv",
                        [tuple(r[:4]) + (float(r[4]),) + tuple(float(x) for x in r[5:12]) + (r[12],)
                         for r in g.itertuples(index=False)])
    r = load_run(out.parent)
    assert r.online_gauge == "corrected"
    got = r.frames[POSE_COLUMNS].to_numpy(float)
    assert np.linalg.norm(got[:, :3] - final[:, :3], axis=1).max() < 1e-5    # CSV round trip (%.9g)
    (out / "gauge_log.csv").unlink()
    r = load_run(out.parent)
    assert r.online_gauge == "not_corrected"
    assert np.linalg.norm(r.frames[POSE_COLUMNS].to_numpy(float)[:, :3] - online[:, :3], axis=1).max() < 1e-5
