import json

import numpy as np
import pandas as pd

from eval import comp_refined_vs_kf as comp
from eval.runs import aggregate, postprocess
from eval.tests import orb_synthetic as syn
from eval.tests.test_runs import _add_refinement


def _setup(tmp_path, runs=(1,)):
    prepared = syn.write_prepared(tmp_path)
    dirs = []
    for r in runs:
        d = syn.write_run(tmp_path, run=r, seed=r)
        _add_refinement(d)
        postprocess.postprocess(d, prepared, make_plots=False)
        dirs.append(d)
    root = tmp_path / "results" / "orbslam3"
    aggregate.main(["--results-root", str(root)])
    return root, prepared, dirs


def test_comp_matches_summary_and_own_table(tmp_path):
    root, prepared, (d,) = _setup(tmp_path)
    r = comp.compute_run(d, root / "summary_runs.csv", prepared.parent.parent)
    assert r["status"] == "ok", r
    m = json.loads((d / "comp" / "metrics.json").read_text())
    assert m["check"]["summary"]["ok"] and m["check"]["per_frame"]["ok"]
    ev = json.loads((d / "eval" / "metrics.json").read_text())["refined_eval"]
    assert m["sa_ate_refined_nonkf_rmse"] == ev["ate_nonkf"]["refined"]["rmse"]
    assert m["coverage"]["largest_map"] == json.loads((d / "eval" / "metrics.json").read_text())["coverage"]["largest_final_map"]
    T = pd.read_csv(d / "comp" / "frames_comp.csv")
    assert T["frame_idx"].is_unique
    for c in ("err_online_abs_t_m", "anch_err_online_t_m", "excess_t_m", "kf_band", "in_common", "dt_prev_kf_s"):
        assert c in T
    assert T.loc[T["is_kf"] == 0, "err_kf_t_m"].isna().all()
    b = m["excess"]["band"]
    assert abs(b["below"] + b["inside"] + b["above"] - 1) < 1e-9
    assert m["maps"][0]["largest"] and not m["maps"][0]["skipped"]


def test_comp_check_detects_mismatch(tmp_path):
    root, prepared, (d,) = _setup(tmp_path)
    S = pd.read_csv(root / "summary_runs.csv")
    S["sa_ate_kf_rmse"] *= 1.01
    S.to_csv(root / "summary_runs.csv", index=False)
    r = comp.compute_run(d, root / "summary_runs.csv", prepared.parent.parent)
    assert r["status"] == "check_failed" and "sa_ate_kf_rmse" in r["reason"]


def test_comp_skips_without_refinement(tmp_path):
    prepared = syn.write_prepared(tmp_path)
    d = syn.write_run(tmp_path)
    r = comp.compute_run(d, None, prepared.parent.parent)
    assert r["status"] == "skipped" and "traj_refined" in r["reason"]


def test_comp_excess_band():
    t = np.arange(5, dtype=float)
    pf = {"is_kf": np.array([1, 0, 0, 0, 1], bool), "in_map": np.ones(5, bool),
          "err_kf_t_m": np.array([0.01, np.nan, np.nan, np.nan, 0.03]),
          "err_refined_t_m": np.array([0.01, 0.005, 0.02, 0.05, 0.03])}
    exc, band, lo, hi = comp._excess(t, pf)
    assert np.allclose(exc[1:4], [0.005 - 0.015, 0.0, 0.05 - 0.025])
    assert list(band[1:4]) == ["below", "inside", "above"]
