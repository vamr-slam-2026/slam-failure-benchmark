"""Aggregate the evaluated runs of one system (eval/metrics.json of every run).

CLI:
    python -m eval.runs.aggregate --results-root results/orbslam3 [--no-status-plots]   (skips statusRuns.png and scaleRuns.png)
Writes to the results root:
    summary_runs.csv       one row per run
    summary.csv / .md      one row per sequence: median over runs, 'x/N successful'
    <dataset>/<sequence>/statusRuns.png   tracking state and map id of every run, stacked (eval.plots.status_runs)
    <dataset>/<sequence>/scaleRuns.png, scale_summary.csv   windowed scale drift of every run, stacked
                           (eval.plots.scale_runs; only sequences whose runs have eval/scale_windows.csv)
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eval.run_format import INSTRUMENTED
from eval.runs.io import raw_dir, undistortion_version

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
    "runtime_s": "meta.runtime_s",
    # DPV-SLAM: 'corrected' / 'not_corrected' (online poses in the final gauge or not); empty for other systems
    "online_gauge": "evaluated.online_gauge",
}
TEXT_FIELDS = {"online_gauge"}
FLAG_FIELDS = {"kf_map_differs"}


def _get(d, dotted):
    for k in dotted.split("."):
        if not isinstance(d, dict) or d.get(k) is None:
            return None
        d = d[k]
    return d


def _status(run_dir: Path) -> dict:
    p = run_dir / "out" / "status.txt"
    if not p.exists():
        return {}
    return dict(line.split("=", 1) for line in p.read_text().splitlines() if "=" in line)


def _failed_run(run_dir: Path) -> dict | None:
    """Row for a run that never got an eval/metrics.json (crashed, killed, no trajectory): not successful,
    no metrics; identity, version and runtime from out/status.txt. None if the folder holds no run."""
    st = _status(run_dir)
    if not st:
        return None
    row = {"system": st.get("system"), "dataset": st.get("dataset"), "sequence": st.get("sequence"),
           "run": int(run_dir.name.split("_", 1)[1]), "ok": False}
    row |= {k: None for k in RUN_FIELDS}
    row["runtime_s"] = pd.to_numeric(st.get("runtime_s"), errors="coerce")
    row["run_dir"] = str(run_dir)
    v = undistortion_version(run_dir)
    if not (raw_dir(run_dir) / "meta.json").exists() and st.get("undistortion_version", "").isdigit():
        v = int(st["undistortion_version"])           # crashed before meta.json was written
    row["undistortion_version"] = v
    return row


def collect(root: Path) -> pd.DataFrame:
    runs = []
    for mp in sorted(root.glob("**/eval/metrics.json")):
        m = json.loads(mp.read_text())
        row = {k: m.get(k) for k in ("system", "dataset", "sequence", "run")}
        row["ok"] = bool(m.get("ok"))
        row |= {k: _get(m, v) for k, v in RUN_FIELDS.items()}
        row["run_dir"] = str(mp.parent.parent)
        row["undistortion_version"] = undistortion_version(mp.parent.parent)
        runs.append(row)
    # runs without metrics count as failed (otherwise a crashed run vanishes from 'x/N successful')
    for d in sorted(p for p in root.glob("**/run_*") if p.is_dir() and re.fullmatch(r"run_\d+", p.name)):
        if not (d / "eval" / "metrics.json").exists() and (row := _failed_run(d)) is not None:
            runs.append(row)
    return pd.DataFrame(runs)


def per_sequence(R: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, seq, ver), g in R.groupby(["dataset", "sequence", "undistortion_version"], sort=True):
        row = {"dataset": ds, "sequence": seq, "undistortion_version": int(ver), "n_runs": len(g), "successful": f"{int(g['ok'].sum())}/{len(g)}"}
        ok = g[g["ok"]]
        for k in RUN_FIELDS:
            if k in TEXT_FIELDS:
                v = sorted({x for x in g[k] if isinstance(x, str)})
                row[k] = "/".join(v) if v else ""          # e.g. 'corrected/not_corrected' when mixed
                continue
            src = ok if k.startswith(("ate_", "rpe_", "scale", "tracking_error_", "sa_", "anch_")) else g  # accuracy: successful runs only
            v = pd.to_numeric(src[k].map(lambda x: float(x) if isinstance(x, bool) else x), errors="coerce").dropna()
            # flags: share of runs; everything else: median
            row[k] = (float(v.mean()) if k in FLAG_FIELDS else float(np.median(v))) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


NAMES = {"orbslam3": "ORB-SLAM3", "dpvo": "DPV-SLAM", "mast3r": "MASt3R-SLAM", "droid": "DROID-SLAM"}


def to_markdown(S: pd.DataFrame, system: str = "orbslam3", version: int | None = None) -> str:
    refined = "ate_refined_rmse" in S and S["ate_refined_rmse"].notna().any()
    cols = ["dataset", "sequence", "successful", "ate_final_rmse", "ate_kf_rmse"] \
        + (["ate_refined_rmse", "sa_ate_kf_rmse", "sa_ate_refined_nonkf_rmse", "sa_ate_interp_nonkf_rmse",
            "anch_refined_trans_rmse", "anch_interp_trans_rmse", "refined_coverage"] if refined else []) \
        + ["coverage_final", "coverage_largest_map", "maps_final", "tracking_lost", "loop_closures"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in S.iterrows():
        body += "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    note = "" if system in INSTRUMENTED else " Not instrumented: final trajectory only (no states, online poses, keyframes)."
    if "online_gauge" in S and S["online_gauge"].astype(str).str.contains("not_corrected").any():
        bad = S.loc[S["online_gauge"].astype(str).str.contains("not_corrected"), "sequence"].tolist()
        where = "all runs" if len(bad) == len(S) else f"runs without gauge_log.csv (sequences: {', '.join(bad)})"
        note += (f" Online metrics (ate_online_rmse, anch_online_*): DPV-SLAM gauge not corrected for {where};"
                 " not comparable with corrected runs.")
    vtxt = f" Input preparation: undistortion version {version}." if version is not None else ""
    return (f"{NAMES.get(system, system)}, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, "
            f"Sim(3), traj_final / traj_kf{' / traj_refined' if refined else ''}.{vtxt}{note}"
            + (" sa_*: one Sim(3) fitted on the keyframes of the largest final map, shared by all trajectories"
               " (non-keyframes on a common frame set); anch_*: non-keyframe error relative to the nearest keyframe;"
               " see eval/POSTPROCESSING.md." if refined else "") + f"\n\n" + head + body)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=Path("results/orbslam3"))
    ap.add_argument("--no-status-plots", action="store_true", help="skip <sequence>/statusRuns.png and scaleRuns.png")
    ap.add_argument("--undistortion-version", type=int, default=None,
                    help="summarise runs of this input preparation version only (default: the newest present); "
                         "versions are never mixed")
    a = ap.parse_args(argv)
    R = collect(a.results_root)
    if R.empty:
        raise SystemExit(f"no eval/metrics.json under {a.results_root}")
    present = sorted(int(v) for v in R["undistortion_version"].unique())
    ver = a.undistortion_version if a.undistortion_version is not None else max(present)
    if len(present) > 1 or ver not in present:
        print(f"[aggregate] undistortion versions present {present}: summarising version {ver} only")
    R = R[R["undistortion_version"] == ver]
    if R.empty:
        raise SystemExit(f"no runs with undistortion_version {ver} under {a.results_root}")
    R.to_csv(a.results_root / "summary_runs.csv", index=False, float_format="%.6g")
    S = per_sequence(R)
    S.to_csv(a.results_root / "summary.csv", index=False, float_format="%.6g")
    system = str(R["system"].iloc[0]) if "system" in R else a.results_root.name
    (a.results_root / "summary.md").write_text(to_markdown(S, system, ver))
    print(f"[aggregate] {len(R)} runs, {len(S)} sequences -> {a.results_root}")
    if not a.no_status_plots:
        from eval.plots import status_runs
        n = sum(status_runs.status_runs(sq, system, ver) is not None for sq in status_runs.sequences(a.results_root))
        print(f"[aggregate] {n} x <sequence>/{status_runs.NAME}")
        from eval.plots import scale_runs
        n = sum(scale_runs.scale_runs(sq, system, ver) is not None for sq in status_runs.sequences(a.results_root))
        print(f"[aggregate] {n} x <sequence>/{scale_runs.NAME}")


if __name__ == "__main__":
    main()
