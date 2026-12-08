import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from eval.align import interpolate_poses, umeyama
from eval.runs import aggregate, check_outputs, postprocess
from eval.runs.episodes import detect
from eval.sequence_signals import compute
from eval.tests import orb_synthetic as syn


@pytest.fixture()
def run(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    return syn.write_run(tmp_path), prepared


def test_umeyama_recovers_sim3():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 3))
    R = Rotation.from_euler("xyz", [10, -20, 30], degrees=True).as_matrix()
    Y = 2.5 * X @ R.T + [1, 2, 3]
    R2, t2, s2 = umeyama(X, Y)
    assert s2 == pytest.approx(2.5)
    assert np.allclose(R2, R) and np.allclose(t2, [1, 2, 3])


def test_interpolation_respects_gap():
    t = np.array([0.0, 0.1, 1.0])
    xyz = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0.0]])
    q = np.tile([0, 0, 0, 1.0], (3, 1))
    p, _, v = interpolate_poses(t, xyz, q, np.array([0.05, 0.5, 1.0, 2.0]), max_gap=0.2)
    assert v.tolist() == [True, False, True, False]
    assert p[0, 0] == pytest.approx(0.5)


def test_check_outputs_ok_and_detects_errors(run):
    d, prepared = run
    assert check_outputs.check(d, prepared) == []
    f = pd.read_csv(d / "poses_per_image.csv", dtype=str, keep_default_na=False)
    f.loc[100, "qw"] = "0.5"                       # broken quaternion
    f.loc[200, "events"] = "tracking_lost"         # event without state change
    f.to_csv(d / "poses_per_image.csv", index=False)
    errors = check_outputs.check(d, prepared)
    assert any("unit norm" in e for e in errors) and any("events inconsistent" in e for e in errors)


def test_postprocess_maps_ate_rpe_episodes(run, tmp_path):
    d, prepared = run
    m = postprocess.postprocess(d, prepared, make_plots=True)
    T = pd.read_csv(d / "eval" / "frames_eval.csv")
    assert m["ok"]
    assert m["ate"]["final"]["n_maps"] == 2 and m["ate"]["final"]["n_maps_aligned"] == 2
    lm = m["ate"]["final"]["largest_map"]
    assert lm["map_id"] == 0                        # map 0: 290 poses, map 1: 279
    m0 = lm
    assert m0["rmse"] < 0.05                        # map 0 without jump: small error after its own Sim(3)
    assert m0["scale"] == pytest.approx(1 / 2.0, rel=0.05)
    # the pose jump in map 1 shows as the largest per-frame RPE, not the map change
    assert int(T["rpe_trans_m"].idxmax()) == syn.JUMP
    assert pd.isna(T.loc[syn.REINIT, "rpe_trans_m"])  # no pair across the two maps
    assert m["counts"]["new_map"] == 1 and m["counts"]["loop_closure"] == 1
    assert m["coverage"]["init_frame"] == syn.INIT_END
    assert 0.9 < np.nanmedian(T["scale_t"]) < 1.1
    E = pd.read_csv(d / "eval" / "episodes.csv")
    lost = E[(E["frame_start"] <= syn.LOST_AT) & (E["frame_end"] >= syn.LOST_AT)]
    assert len(lost) == 1 and lost.iloc[0]["recovered"]
    for name in ("timeline.png", "trajectory.png", "ate.png"):
        assert (d / "eval" / name).stat().st_size > 10_000


def test_kf_ate_next_to_final(run):
    d, prepared = run
    m = postprocess.postprocess(d, prepared, make_plots=False)
    assert m["ate"]["kf"]["largest_map"]["rmse"] is not None
    assert m["ate"]["online"]["largest_map"]["rmse"] is not None


def test_episode_detection_rules():
    t = np.arange(100) / 10.0
    state = ["NOT_INITIALIZED"] * 5 + ["OK"] * 95
    state[40:45] = ["RECENTLY_LOST"] * 5
    T = pd.DataFrame({"timestamp": t, "state": state, "events": [""] * 100, "rpe_ratio": np.ones(100)})
    T.loc[70, "rpe_ratio"] = 20                     # single spike
    eps = detect(T)
    assert [(a, b, r) for a, b, r, _ in eps] == [(40, 44, True), (70, 70, True)]
    T.loc[47, "rpe_ratio"] = 20                     # within 1 s of the first episode: merged
    eps = detect(T)
    assert eps[0][:2] == (40, 47)


def test_aggregate_and_labels_are_kept(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    for r in (1, 2):
        postprocess.postprocess(syn.write_run(tmp_path, run=r, seed=r), prepared, make_plots=False)
    root = tmp_path / "results" / "orbslam3"
    aggregate.main(["--results-root", str(root)])
    S = pd.read_csv(root / "summary.csv")
    assert S.loc[0, "successful"] == "2/2" and S.loc[0, "n_runs"] == 2
    master = tmp_path / "results" / "comparison" / "episode_labels.csv"     # the labels file
    L = pd.read_csv(master, dtype=str, keep_default_na=False)
    assert set(L["run"]) == {"1", "2"} and L["overlap_group"].str.startswith("synth/seq#").all()
    L.loc[0, "failure_type"] = "tracking_loss"
    L.to_csv(master, index=False)
    aggregate.main(["--results-root", str(root)])
    L2 = pd.read_csv(master, dtype=str, keep_default_na=False)
    assert len(L2) == len(L) and L2.loc[0, "failure_type"] == "tracking_loss"
    view = pd.read_csv(root / "episode_labels.csv", dtype=str, keep_default_na=False)   # per-system view
    assert len(view) == len(L2) and (view["failure_type"] == L2["failure_type"]).all()
    # episodes of both runs at the same frames share a group
    g = L2.groupby("frame_start")["overlap_group"].nunique()
    assert (g == 1).all()


def test_sequence_signals_images(tmp_path):
    prepared = syn.write_prepared(tmp_path, images=True)
    S = compute(prepared)
    assert len(S) == syn.N and S["gt_valid"].all()
    assert S["gt_v_mps"].median() == pytest.approx(0.9, rel=0.15)       # helix: ~0.9 m/s
    assert S["black_pct"].max() < 1                                      # black border excluded
    assert S.loc[200:209, "blur_rel_local"].max() < S["blur_rel_local"].median()
    assert S["timestamp"].iloc[1] == "1000.050000"                        # exact text kept
