import json

import numpy as np
import pandas as pd
import pytest
from scipy.spatial.transform import Rotation

from eval.align import interpolate_poses, umeyama
from eval.runs import aggregate, check_outputs, postprocess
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
    f = pd.read_csv(d / "out" / "poses_per_image.csv", dtype=str, keep_default_na=False)
    f.loc[100, "qw"] = "0.5"                       # broken quaternion
    f.loc[200, "events"] = "tracking_lost"         # event without state change
    f.to_csv(d / "out" / "poses_per_image.csv", index=False)
    errors = check_outputs.check(d, prepared)
    assert any("unit norm" in e for e in errors) and any("events inconsistent" in e for e in errors)


def test_postprocess_maps_ate_rpe(run, tmp_path):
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
    assert not (d / "eval" / "episodes.csv").exists()
    assert not (d / "eval" / "old").exists()                            # previous figures no longer drawn
    new = sorted(p.name for p in (d / "eval" / "plots").glob("*.png"))
    assert len(new) == 3
    assert new[0].startswith("timeline_") and new[1].startswith("trajectory_rot_") \
        and new[2].startswith("trajectory_trans_")
    assert all((d / "eval" / "plots" / n).stat().st_size > 10_000 for n in new)


def test_plot_segments_break_at_gaps_and_map_changes():
    from eval.plots.common import segments
    x = np.zeros((8, 3))
    x[3] = np.nan                                   # pose gap
    m = np.array([0, 0, 0, 0, 0, 1, 1, -1])         # map change at 5, no map at 7
    assert [s.tolist() for s in segments(x, m)] == [[0, 1, 2], [4], [5, 6]]


def test_plot_segments_skip_unprocessed_frames():
    """Subsample 2 (MASt3R-SLAM): poses on every 2nd image are one segment; a processed image without a pose,
    or a map change, still breaks it."""
    from eval.plots.common import segments
    x = np.full((12, 3), np.nan)
    processed = np.arange(12) % 2 == 0
    x[processed] = 0.0
    x[6] = np.nan                                   # processed, no pose
    m = np.zeros(12, int)
    m[10:] = 1                                      # map change at 10
    assert [s.tolist() for s in segments(x, m)] == [[0], [2], [4], [8], [10]]   # without processed: no line
    assert [s.tolist() for s in segments(x, m, processed)] == [[0, 2, 4], [8], [10]]


def test_plots_only_keeps_tables(run):
    d, prepared = run
    postprocess.postprocess(d, prepared)
    before = {f: (d / "eval" / f).read_bytes() for f in ("frames_eval.csv", "metrics.json")}
    (d / "eval" / "metrics.json").write_text("{}")                     # would be rewritten by a full run
    postprocess.postprocess(d, prepared, write_tables=False)
    assert (d / "eval" / "metrics.json").read_text() == "{}"
    assert (d / "eval" / "frames_eval.csv").read_bytes() == before["frames_eval.csv"]
    assert len(list((d / "eval" / "plots").glob("*.png"))) == 3


def test_kf_ate_next_to_final(run):
    d, prepared = run
    m = postprocess.postprocess(d, prepared, make_plots=False)
    assert m["ate"]["kf"]["largest_map"]["rmse"] is not None
    assert m["ate"]["online"]["largest_map"]["rmse"] is not None


def test_aggregate(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    for r in (1, 2):
        postprocess.postprocess(syn.write_run(tmp_path, run=r, seed=r), prepared, make_plots=False)
    root = tmp_path / "results" / "orbslam3"
    aggregate.main(["--results-root", str(root)])
    S = pd.read_csv(root / "summary.csv")
    assert S.loc[0, "successful"] == "2/2" and S.loc[0, "n_runs"] == 2
    status = list(root.glob("*/*/statusRuns.png"))                       # one per sequence, both runs stacked
    assert len(status) == 1 and status[0].stat().st_size > 10_000
    assert len(pd.read_csv(root / "summary_runs.csv")) == 2
    assert not (root / "episode_labels.csv").exists() and not (tmp_path / "results" / "comparison").exists()


def test_sequence_signals_images(tmp_path):
    prepared = syn.write_prepared(tmp_path, images=True)
    S = compute(prepared)
    assert len(S) == syn.N and S["gt_valid"].all()
    assert S["gt_v_mps"].median() == pytest.approx(0.9, rel=0.15)       # helix: ~0.9 m/s
    assert S["black_pct"].max() < 1                                      # black border excluded
    assert S.loc[200:209, "blur_rel_local"].max() < S["blur_rel_local"].median()
    assert S["timestamp"].iloc[1] == "1000.050000"                        # exact text kept


def _add_refinement(d):
    """Refine columns and traj_refined as mono_tum --refine writes them: traj_final rows with an online
    pose, shifted by 1 cm; status ok, the rest skipped."""
    from eval.run_format import REFINE_COLUMNS
    f = pd.read_csv(d / "out" / "poses_per_image.csv", dtype=str, keep_default_na=False)
    fin = pd.read_csv(d / "out" / "traj_final.txt", sep=" ", header=None, dtype=str)
    maps = pd.read_csv(d / "out" / "traj_final_maps.csv", dtype=str)
    pose = {ts: (row, m) for ts, row, m in zip(fin[0].astype(float).round(6), fin.values, maps["map_id"])}
    for c in REFINE_COLUMNS:
        f[c] = ""
    lines, side = [], ["timestamp,map_id"]
    for i, r in f.iterrows():
        hit = pose.get(round(float(r["timestamp"]), 6))
        if r["pose_valid"] == "1" and hit is not None:
            row, m = hit
            p = [float(v) for v in row[1:]]
            p[0] += 0.01
            for c, v in zip(REFINE_COLUMNS[:7], p):
                f.at[i, c] = f"{v:.9f}"
            f.at[i, "refined_map_id"], f.at[i, "refine_status"] = m, "ok"
            f.at[i, "refine_n_matches"], f.at[i, "refine_n_inliers"] = "120", "100"
            f.at[i, "refine_reproj_rmse_px"], f.at[i, "refine_delta_trans"], f.at[i, "refine_delta_rot_deg"] = \
                "0.9", "0.01", "0.0"
            lines.append(" ".join([row[0]] + [f"{v:.9f}" for v in p]))
            side.append(f"{row[0]},{m}")
        else:
            for c in REFINE_COLUMNS[:7]:
                f.at[i, c] = "nan"
            f.at[i, "refine_status"] = "skipped"
            for c in REFINE_COLUMNS[-3:]:
                f.at[i, c] = "nan"
    f.to_csv(d / "out" / "poses_per_image.csv", index=False)
    (d / "out" / "traj_refined.txt").write_text("\n".join(lines) + "\n")
    (d / "out" / "traj_refined_maps.csv").write_text("\n".join(side) + "\n")
    return f


def test_refined_trajectory(run):
    d, prepared = run
    f = _add_refinement(d)
    assert check_outputs.check(d, prepared) == []
    m = postprocess.postprocess(d, prepared, make_plots=True)
    T = pd.read_csv(d / "eval" / "frames_eval.csv")
    assert "refined" in m["ate"] and m["ate"]["refined"]["largest_map"]["rmse"] is not None
    assert "refined" in m["evaluated"]["trajectories"]["also"]
    assert T["in_refined"].sum() == (f["refine_status"] == "ok").sum()
    assert {"ate_refined_m", "tracking_error_m", "tracking_error_deg", "refine_status"} <= set(T.columns)
    assert m["tracking_error"]["trans_m"]["n"] > 0
    # a refined pose without online pose is an error
    g = f.copy()
    k = int(np.flatnonzero(g["refine_status"] == "ok")[0])
    g.at[k, "pose_valid"] = "0"
    g.to_csv(d / "out" / "poses_per_image.csv", index=False)
    assert any("without online pose" in e for e in check_outputs.check(d))


def test_no_refinement_no_new_columns(run):
    d, prepared = run
    m = postprocess.postprocess(d, prepared, make_plots=False)
    T = pd.read_csv(d / "eval" / "frames_eval.csv")
    assert "refined" not in m["ate"] and "tracking_error" not in m
    assert not {"ate_refined_m", "tracking_error_m", "in_refined"} & set(T.columns)


def test_aggregate_refined_ate(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    root = tmp_path / "results" / "orbslam3"
    d1, d2 = syn.write_run(tmp_path, run=1, seed=1), syn.write_run(tmp_path, run=2, seed=2)
    _add_refinement(d1)                                  # run 2 has no refinement
    m1 = postprocess.postprocess(d1, prepared, make_plots=False)
    postprocess.postprocess(d2, prepared, make_plots=False)
    aggregate.main(["--results-root", str(root)])
    R = pd.read_csv(root / "summary_runs.csv").set_index("run")
    assert R.loc[1, "ate_refined_rmse"] == pytest.approx(m1["ate"]["refined"]["largest_map"]["rmse"], rel=1e-5)
    assert R.loc[1, "tracking_error_trans_m_median"] == pytest.approx(m1["tracking_error"]["trans_m"]["median"], rel=1e-5)
    assert pd.isna(R.loc[2, "ate_refined_rmse"]) and pd.isna(R.loc[2, "tracking_error_trans_m_median"])
    S = pd.read_csv(root / "summary.csv")
    assert S.loc[0, "ate_refined_rmse"] == pytest.approx(R.loc[1, "ate_refined_rmse"], rel=1e-5)
    assert "ate_refined_rmse" in (root / "summary.md").read_text()


def test_aggregate_without_refinement_has_no_refined_md_column(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    root = tmp_path / "results" / "orbslam3"
    postprocess.postprocess(syn.write_run(tmp_path), prepared, make_plots=False)
    aggregate.main(["--results-root", str(root)])
    assert pd.read_csv(root / "summary.csv")["ate_refined_rmse"].isna().all()
    assert "ate_refined_rmse" not in (root / "summary.md").read_text()


def test_verify_refinement_checksums(run):
    from eval.runs import verify_refinement as vr
    assert vr.fnv1a64(b"a") == "af63dc4c8601ec8c"            # FNV-1a 64 reference value
    d, _ = run
    names = ["poses_per_image.csv", "traj_final.txt", "meta.json"]
    before = {n: vr.fnv1a64((d / "out" / n).read_bytes()) for n in names}
    _add_refinement(d)
    # meta.json as mono_tum extends it: block inserted before the closing brace
    text = (d / "out" / "meta.json").read_text()
    close = text.rfind("\n}")
    block = ',\n  "refinement": {\n    "counts": {"ok": 1},\n    "existing_files_fnv1a64": {' + \
        ", ".join(f'"{n}": "{h}"' for n, h in before.items()) + "}\n  }"
    (d / "out" / "meta.json").write_text(text[:close] + block + text[close:])
    r = vr.verify(d)
    assert r["checksums_ok"], r["checksums"]
    (d / "out" / "traj_final.txt").write_text((d / "out" / "traj_final.txt").read_text() + "\n")   # touched -> detected
    assert not vr.verify(d)["checksums_ok"]


def _sim3(xyz, q, R, t, s):
    from eval.align import apply_sim3, rotate_quat
    return apply_sim3(R, t, s, xyz), rotate_quat(R, q)


def test_refined_eval_known_errors():
    from eval.runs.refined_eval import refined_eval
    rng = np.random.default_rng(0)
    n = 400
    t = np.arange(n) * 0.05
    gt = np.c_[np.cos(t / 3), np.sin(t / 3), 0.1 * t]
    gq = Rotation.from_euler("z", (t / 3)[:, None]).as_quat()
    valid = np.ones(n, bool)
    R = Rotation.from_euler("xyz", [0.3, -0.2, 1.0]).as_matrix()
    ex, eq = _sim3(gt, gq, R, np.array([1.0, 2.0, 3.0]), 0.5)         # exact estimate in another frame
    kfm = np.where(np.arange(n) % 10 == 0, 0, -1)                     # every 10th frame a keyframe
    allm = np.zeros(n, int)
    noise = np.where((kfm < 0)[:, None], rng.normal(0, 0.01, (n, 3)), 0) * 0.5   # 1 cm (GT units) on non-KFs
    ox, oq = _sim3(gt, gq, R.T, np.zeros(3), 2.0)                       # online: exact, other frame and scale
    info = [{"map_id": 0, "n_poses": n, "aligned": True, "scale": 0.5}]
    info_o = [{"map_id": 0, "n_poses": n, "aligned": True, "scale": 0.5}]
    out = refined_eval(t, gt, gq, valid, (np.where(kfm[:, None] >= 0, ex, np.nan), eq, kfm), (ex, eq, allm),
                       (ex + noise, eq, allm), (ox, oq, allm), info, info, info_o)
    assert out["aligned"] and out["scale"] == pytest.approx(2.0) and not out["kf_map_differs"]
    assert out["ate_at_kf"]["kf"]["rmse"] < 1e-9 and out["ate_at_kf"]["refined"]["rmse"] < 1e-9
    assert out["ate_nonkf"]["final"]["rmse"] < 1e-9
    assert out["ate_nonkf"]["refined"]["rmse"] == pytest.approx(0.01 * np.sqrt(3), rel=0.15)
    assert out["anchored_nonkf"]["refined"]["trans_m"]["rmse"] == pytest.approx(0.01 * np.sqrt(3), rel=0.15)
    assert out["anchored_nonkf"]["final"]["trans_m"]["rmse"] < 1e-9
    assert out["anchored_nonkf"]["online"]["trans_m"]["rmse"] < 1e-9 and out["anchored_nonkf"]["online"]["rot_deg"]["rmse"] < 1e-6
    assert out["anchored_nonkf"]["interp"]["trans_m"]["rmse"] > 1e-4     # curved path: interpolation is not exact
    n_common = out["coverage"]["nonkf_common"]
    assert all(out["ate_nonkf"][k]["n"] == n_common for k in ("refined", "final", "interp"))
    assert n_common == 39 * 9                                          # non-KFs strictly between the 40 KFs


def test_refined_eval_in_pipeline_and_backfill(run, tmp_path):
    d, prepared = run
    _add_refinement(d)
    m = postprocess.postprocess(d, prepared, make_plots=False)
    re_ = m["refined_eval"]
    assert re_["aligned"] and re_["map_id"] == m["ate"]["final"]["largest_map"]["map_id"]
    assert re_["coverage"]["nonkf_common"] > 0
    # backfill: only refined_eval changes in metrics.json, nothing else is rewritten
    mp = d / "eval" / "metrics.json"
    frames_before = (d / "eval" / "frames_eval.csv").read_bytes()
    old = json.loads(mp.read_text())
    del old["refined_eval"]
    mp.write_text(json.dumps(old))
    postprocess.main(["--refined-eval-only", str(tmp_path / "results"), "--prepared", str(prepared.parent.parent)])
    new = json.loads(mp.read_text())
    assert new["refined_eval"] == json.loads(json.dumps(postprocess._clean(re_)))
    assert {k: v for k, v in new.items() if k != "refined_eval"} == old
    assert (d / "eval" / "frames_eval.csv").read_bytes() == frames_before
    aggregate.main(["--results-root", str(tmp_path / "results" / "orbslam3")])
    R = pd.read_csv(tmp_path / "results" / "orbslam3" / "summary_runs.csv")
    assert R.loc[0, "sa_ate_refined_nonkf_rmse"] == pytest.approx(re_["ate_nonkf"]["refined"]["rmse"], rel=1e-5)
    assert R.loc[0, "anch_refined_trans_rmse"] == pytest.approx(
        re_["anchored_nonkf"]["refined"]["trans_m"]["rmse"], rel=1e-5)


def test_no_refinement_no_refined_eval(run):
    d, prepared = run
    m = postprocess.postprocess(d, prepared, make_plots=False)
    assert "refined_eval" not in m
    assert not postprocess.update_refined_eval(d, prepared)


def test_trajectory_event_markers_per_system():
    """Only the events a system can produce: DPV-SLAM loop closures, MASt3R-SLAM also tracking lost."""
    from eval.plots.trajectory import EVENT_MARKERS, event_markers
    assert list(event_markers("dpvo")) == ["loop_closure"]
    assert list(event_markers("mast3r")) == ["tracking_lost", "loop_closure"]
    assert event_markers("orbslam3") == EVENT_MARKERS


def test_trajectory_estimate_label():
    from types import SimpleNamespace
    from eval.plots.trajectory import estimate_label
    kf = np.zeros((3, 3))
    no_kf = np.full((3, 3), np.nan)
    P = lambda system, k, name="final": SimpleNamespace(ids={"system": system}, kf=k, est_name=name)  # noqa: E731
    assert estimate_label(P("orbslam3", kf, "refined")) == "Estimate (refined; Sim(3) per map fitted on its keyframes ↔ GT)"
    assert estimate_label(P("mast3r", kf)) == "Estimate (final; Sim(3) fitted on its keyframes ↔ GT)"
    assert estimate_label(P("droid", no_kf)) == "Estimate (final; Sim(3) fitted ↔ GT)"


def test_alignment_text_same_words_everywhere():
    from eval.plots.common import alignment_text
    assert alignment_text("orbslam3") == "Sim(3) per map fitted on its keyframes ↔ GT"
    assert alignment_text("mast3r") == "Sim(3) fitted on its keyframes ↔ GT"
    assert alignment_text("droid", has_kf=False) == "Sim(3) fitted ↔ GT"


def test_trajectory_title_ate_per_system():
    from types import SimpleNamespace
    from eval.plots.common import title_ate
    P = lambda system, name="final": SimpleNamespace(ids={"system": system}, ate_kf=0.1, ate_est=0.2,  # noqa: E731
                                                     est_name=name)
    assert title_ate(P("orbslam3", "refined")) == "ATE_kf 0.100 m · ATE_refined 0.200 m (largest map, Sim(3))"
    assert title_ate(P("mast3r")) == "ATE_kf 0.100 m (Sim(3) on keyframes)"
    assert title_ate(P("dpvo")) == "ATE_final 0.200 m (Sim(3) on all frames)"


def test_alignment_on_all_frames_for_dpvo():
    from eval.plots.common import alignment_text
    assert alignment_text("dpvo") == "Sim(3) fitted on all frames ↔ GT"


def test_accumulated_rotation_turns_add_up_and_maps_restart_on_gt():
    from scipy.spatial.transform import Rotation as Rot
    from eval.plots.rotation import accumulated_rotation
    n = 100
    yaw = np.linspace(0, 400, n)                              # more than a full turn about z
    gt_q = Rot.from_euler("z", yaw[:, None], degrees=True).as_quat()
    off = Rot.from_euler("x", 30, degrees=True)               # estimate frame rotated against the GT frame
    drift = Rot.from_euler("z", np.where(np.arange(n) >= 50, 0.5 * (np.arange(n) - 50), 0)[:, None], degrees=True)
    est_q = (off * drift * Rot.from_quat(gt_q)).as_quat()
    est_q[20] = np.nan                                        # gap
    m = np.where(np.arange(n) < 60, 0, 1)                     # new map at 60
    g, e = accumulated_rotation(est_q, m, gt_q)
    assert g[-1, 2] == pytest.approx(400, abs=1e-6)          # no wrap at 180
    assert np.isnan(e[20]).all()
    assert np.allclose(np.delete(e[:50], 20, 0), np.delete(g[:50], 20, 0), atol=1e-6)          # aligned at the first frame, no drift before 50
    assert e[59, 2] == pytest.approx(g[59, 2] + 0.5 * 9, abs=0.2)
    assert np.allclose(e[60], g[60])                          # map 1 restarts on the GT


def test_collapsed_scale_windows_keep_their_r():
    from eval.plots.scale_drift import collapsed_r
    W = pd.DataFrame({"pose_type": ["final"] * 3, "reason": [np.nan, "static_estimate", "short_path"],
                      "s_k": [1.0, 2.0, 1.0], "s_map": [1.0, 0.05, 1.0], "valid": [1, 0, 0]})
    C = collapsed_r(W)
    assert len(C) == 1 and C["r_static"].iloc[0] == pytest.approx(40)


def test_thin_events_draws_a_burst_once():
    from eval.plots.common import thin_events
    t = [0.0, 1.0, 2.0, 3.0, 4.0, 12.0, 20.0, 24.0, 28.0]   # seconds
    ev = [(0, "relocalized"), (1, "relocalized"), (2, "new_map"), (3, "relocalized"),
          (5, "relocalized"), (6, "relocalized"), (7, "relocalized"), (8, "relocalized")]
    # 0-3 s: one burst; 12 s: new; 20, 24, 28: each within 5 s of the previous one -> one burst at 20 s;
    # new_map is counted on its own
    assert thin_events(ev, t) == [(0, "relocalized"), (2, "new_map"), (5, "relocalized"), (6, "relocalized")]
    assert thin_events([], t) == []
