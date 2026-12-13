"""Aggregate the evaluated runs of one system (eval/metrics.json of every run).

CLI:
    python -m eval.runs.aggregate --results-root results/orbslam3 [--comparison-root results/comparison]
Writes to the results root:
    summary_runs.csv       one row per run
    summary.csv / .md      one row per sequence: median over runs, 'x/N successful'
    episode_labels.csv     view (regenerated, do not edit) of this system's rows of the labels file
and to the comparison root (default: <results root>/../comparison):
    episode_labels.csv     THE labels file: one row per episode of every run of every system, for
                           manual labelling; rows already in it (same system, dataset, sequence, run,
                           frame_start) keep their labels. overlap_group: episodes overlapping in
                           frame_idx on the same sequence (any system, any run) share a group;
                           recomputed on every update.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval.run_format import INSTRUMENTED

RUN_FIELDS = {
    "ate_final_rmse": "ate.final.largest_map.rmse",
    "ate_final_scale": "ate.final.largest_map.scale",
    "ate_final_pooled_rmse": "ate.final.pooled_rmse",
    "ate_kf_rmse": "ate.kf.largest_map.rmse",
    "ate_online_rmse": "ate.online.largest_map.rmse",
    # refined poses (mono_tum --refine): empty for runs without refinement
    "ate_refined_rmse": "ate.refined.largest_map.rmse",
    "ate_refined_scale": "ate.refined.largest_map.scale",
    "ate_refined_pooled_rmse": "ate.refined.pooled_rmse",
    "tracking_error_trans_m_median": "tracking_error.trans_m.median",
    "tracking_error_rot_deg_median": "tracking_error.rot_deg.median",
    # like-for-like refined vs keyframes (refined_eval): one map, one Sim(3) fitted on its keyframes,
    # non-keyframes on a common frame set; anchored = error relative to the nearest keyframe
    "kf_map_differs": "refined_eval.kf_map_differs",
    "sa_scale": "refined_eval.scale",
    "sa_ate_kf_rmse": "refined_eval.ate_at_kf.kf.rmse",
    "sa_ate_refined_at_kf_rmse": "refined_eval.ate_at_kf.refined.rmse",
    "sa_ate_refined_nonkf_rmse": "refined_eval.ate_nonkf.refined.rmse",
    "sa_ate_final_nonkf_rmse": "refined_eval.ate_nonkf.final.rmse",
    "sa_ate_interp_nonkf_rmse": "refined_eval.ate_nonkf.interp.rmse",
    "anch_refined_trans_rmse": "refined_eval.anchored_nonkf.refined.trans_m.rmse",
    "anch_final_trans_rmse": "refined_eval.anchored_nonkf.final.trans_m.rmse",
    "anch_interp_trans_rmse": "refined_eval.anchored_nonkf.interp.trans_m.rmse",
    "anch_online_trans_rmse": "refined_eval.anchored_nonkf.online.trans_m.rmse",
    "anch_refined_rot_rmse": "refined_eval.anchored_nonkf.refined.rot_deg.rmse",
    "anch_final_rot_rmse": "refined_eval.anchored_nonkf.final.rot_deg.rmse",
    "anch_interp_rot_rmse": "refined_eval.anchored_nonkf.interp.rot_deg.rmse",
    "anch_online_rot_rmse": "refined_eval.anchored_nonkf.online.rot_deg.rmse",
    "anchor_dt_median_s": "refined_eval.anchor_dt_s.median",
    "refined_coverage": "refined_eval.coverage.refined_of_final",
    "nonkf_common_share": "refined_eval.coverage.common_of_nonkf",
    "coverage_online": "coverage.online_valid",
    "coverage_final": "coverage.final",
    "coverage_largest_map": "coverage.largest_final_map",
    "init_time_s": "coverage.init_time_s",
    "rpe_1s_rot_dps_median": "rpe_1s.rot_dps.median",
    "rpe_1s_trans_mpm_median": "rpe_1s.trans_mpm.median",
    "rpe_1m_trans_m_median": "rpe_1m.trans_m.median",
    "rpe_1m_rot_deg_median": "rpe_1m.rot_deg.median",
    "scale_drift": "scale_drift.max_over_min",
    "maps_final": "counts.maps_final",
    "new_maps": "counts.new_map",
    "tracking_lost": "counts.tracking_lost",
    "recently_lost": "counts.recently_lost",
    "loop_closures": "counts.loop_closure",
    "map_merges": "counts.map_merge",
    "resets": "counts.reset",
    "episodes": "counts.episodes",
    "runtime_s": "meta.runtime_s",
}
FLAG_FIELDS = {"kf_map_differs"}
LABEL_COLUMNS = ["episode_id", "system", "dataset", "sequence", "run", "frame_start", "frame_end", "t_start",
                 "t_end", "recovered", "suggested_causes", "failure_type", "primary_cause", "secondary_causes",
                 "notes"]


def _get(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def collect(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    runs, eps = [], []
    for mp in sorted(root.glob("**/eval/metrics.json")):
        m = json.loads(mp.read_text())
        row = {k: m.get(k) for k in ("system", "dataset", "sequence", "run")}
        row["ok"] = bool(m.get("ok"))
        row |= {k: _get(m, v) for k, v in RUN_FIELDS.items()}
        row["run_dir"] = str(mp.parent.parent)
        runs.append(row)
        ep = mp.parent / "episodes.csv"
        if ep.exists():
            e = pd.read_csv(ep)
            for k in ("system", "dataset", "sequence", "run"):
                e[k] = m.get(k)
            eps.append(e)
    R = pd.DataFrame(runs)
    E = pd.concat(eps, ignore_index=True) if eps else pd.DataFrame()
    return R, E


def per_sequence(R: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, seq), g in R.groupby(["dataset", "sequence"], sort=True):
        row = {"dataset": ds, "sequence": seq, "n_runs": len(g), "successful": f"{int(g['ok'].sum())}/{len(g)}"}
        ok = g[g["ok"]]
        for k in RUN_FIELDS:
            src = ok if k.startswith(("ate_", "rpe_", "scale", "tracking_error_", "sa_", "anch_")) else g  # accuracy: successful runs only
            v = pd.to_numeric(src[k].map(lambda x: float(x) if isinstance(x, bool) else x), errors="coerce").dropna()
            # flags: share of runs; everything else: median
            row[k] = (float(v.mean()) if k in FLAG_FIELDS else float(np.median(v))) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


LABEL_KEY = ["system", "dataset", "sequence", "run", "frame_start"]


def overlap_groups(L: pd.DataFrame) -> pd.Series:
    """'<dataset>/<sequence>#k': connected runs of episodes overlapping in frame_idx (inclusive ranges)."""
    g = pd.Series("", index=L.index, dtype=object)
    for (ds, seq), sub in L.groupby(["dataset", "sequence"], sort=False):
        a = pd.to_numeric(sub["frame_start"]).to_numpy()
        b = pd.to_numeric(sub["frame_end"]).to_numpy()
        order = np.lexsort((b, a))
        k, end = -1, -np.inf
        for i in order:
            if a[i] > end:
                k += 1
                end = b[i]
            else:
                end = max(end, b[i])
            g.loc[sub.index[i]] = f"{ds}/{seq}#{k}"
    return g


def update_labels(E: pd.DataFrame, path: Path, seed: Path | None = None) -> int:
    """Add the episodes of E to the labels file at path (labels of existing rows kept). seed: an old
    per-system labels file, imported once if path does not exist yet."""
    old = None
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
    elif seed is not None and seed.exists():
        old = pd.read_csv(seed, dtype=str, keep_default_na=False)
    if E.empty and old is None:
        return 0
    new = E.assign(failure_type="", primary_cause="", secondary_causes="", notes="")[LABEL_COLUMNS] \
        if not E.empty else pd.DataFrame(columns=LABEL_COLUMNS)
    if old is not None:
        old = old[[c for c in LABEL_COLUMNS if c in old.columns]]
        have = set(map(tuple, old[LABEL_KEY].astype(str).to_numpy()))
        add = new[[tuple(map(str, r)) not in have for r in new[LABEL_KEY].to_numpy()]]
        out = pd.concat([old, add.astype(str)], ignore_index=True)
    else:
        add, out = new, new.astype(str)
    out = out.sort_values(["dataset", "sequence", "system", "run", "frame_start"],
                          key=lambda c: pd.to_numeric(c, errors="coerce").fillna(0) if c.name in ("run", "frame_start")
                          else c).reset_index(drop=True)
    out["overlap_group"] = overlap_groups(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False)
    return len(add)


def write_label_view(master: Path, path: Path, system: str) -> None:
    """Per-system view of the labels file (regenerated; edit the labels file, not this)."""
    if master.exists():
        L = pd.read_csv(master, dtype=str, keep_default_na=False)
        L[L["system"] == system].to_csv(path, index=False)


NAMES = {"orbslam3": "ORB-SLAM3", "dpvo": "DPV-SLAM", "mast3r": "MASt3R-SLAM", "droid": "DROID-SLAM"}


def to_markdown(S: pd.DataFrame, system: str = "orbslam3") -> str:
    refined = "ate_refined_rmse" in S and S["ate_refined_rmse"].notna().any()
    cols = ["dataset", "sequence", "successful", "ate_final_rmse", "ate_kf_rmse"] \
        + (["ate_refined_rmse", "sa_ate_kf_rmse", "sa_ate_refined_nonkf_rmse", "sa_ate_interp_nonkf_rmse",
            "anch_refined_trans_rmse", "anch_interp_trans_rmse", "refined_coverage"] if refined else []) \
        + ["coverage_final", "coverage_largest_map", "maps_final", "tracking_lost", "loop_closures", "episodes"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in S.iterrows():
        body += "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    note = "" if system in INSTRUMENTED else " Not instrumented: final trajectory only (no states, online poses, keyframes)."
    return (f"{NAMES.get(system, system)}, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, "
            f"Sim(3), traj_final / traj_kf{' / traj_refined' if refined else ''}.{note}"
            + (" sa_*: one Sim(3) fitted on the keyframes of the largest final map, shared by all trajectories"
               " (non-keyframes on a common frame set); anch_*: non-keyframe error relative to the nearest keyframe;"
               " see eval/POSTPROCESSING.md." if refined else "") + f"\n\n" + head + body)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=Path("results/orbslam3"))
    ap.add_argument("--comparison-root", type=Path, default=None, help="default: <results root>/../comparison")
    a = ap.parse_args(argv)
    comp = a.comparison_root or a.results_root.parent / "comparison"
    R, E = collect(a.results_root)
    if R.empty:
        raise SystemExit(f"no eval/metrics.json under {a.results_root}")
    R.to_csv(a.results_root / "summary_runs.csv", index=False, float_format="%.6g")
    S = per_sequence(R)
    S.to_csv(a.results_root / "summary.csv", index=False, float_format="%.6g")
    system = str(R["system"].iloc[0]) if "system" in R else a.results_root.name
    (a.results_root / "summary.md").write_text(to_markdown(S, system))
    master, view = comp / "episode_labels.csv", a.results_root / "episode_labels.csv"
    n_new = update_labels(E, master, seed=view)
    write_label_view(master, view, system)
    print(f"[aggregate] {len(R)} runs, {len(S)} sequences, {n_new} new episodes -> {a.results_root}, {master}")


if __name__ == "__main__":
    main()
