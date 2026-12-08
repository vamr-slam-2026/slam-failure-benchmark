"""Aggregate the evaluated runs of one system (eval/metrics.json of every run).

CLI:
    python -m eval.runs.aggregate --results-root results/orbslam3
Writes to the results root:
    summary_runs.csv       one row per run
    summary.csv / .md      one row per sequence: median over runs, 'x/N successful'
    episode_labels.csv     one row per episode of every run, for manual labelling; rows already in the
                           file (same dataset, sequence, run, frame_start) are kept untouched
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

RUN_FIELDS = {
    "ate_final_rmse": "ate.final.largest_map.rmse",
    "ate_final_scale": "ate.final.largest_map.scale",
    "ate_final_pooled_rmse": "ate.final.pooled_rmse",
    "ate_kf_rmse": "ate.kf.largest_map.rmse",
    "ate_online_rmse": "ate.online.largest_map.rmse",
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
            src = ok if k.startswith(("ate_", "rpe_", "scale")) else g  # accuracy: successful runs only
            v = pd.to_numeric(src[k], errors="coerce").dropna()
            row[k] = float(np.median(v)) if len(v) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def update_labels(E: pd.DataFrame, path: Path) -> int:
    if E.empty:
        return 0
    new = E.assign(failure_type="", primary_cause="", secondary_causes="", notes="")[LABEL_COLUMNS]
    key = ["dataset", "sequence", "run", "frame_start"]
    if path.exists():
        old = pd.read_csv(path, dtype=str, keep_default_na=False)
        have = set(map(tuple, old[key].astype(str).to_numpy()))
        add = new[[tuple(map(str, r)) not in have for r in new[key].to_numpy()]]
        out = pd.concat([old, add.astype(str)], ignore_index=True)
    else:
        add, out = new, new
    out.to_csv(path, index=False)
    return len(add)


NAMES = {"orbslam3": "ORB-SLAM3", "dpvo": "DPV-SLAM", "mast3r": "MASt3R-SLAM"}


def to_markdown(S: pd.DataFrame, system: str = "orbslam3") -> str:
    cols = ["dataset", "sequence", "successful", "ate_final_rmse", "ate_kf_rmse", "coverage_final",
            "coverage_largest_map", "maps_final", "tracking_lost", "loop_closures", "episodes"]
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = ""
    for _, r in S.iterrows():
        body += "| " + " | ".join(f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) + " |\n"
    return (f"{NAMES.get(system, system)}, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, "
            "Sim(3), traj_final / traj_kf.\n\n" + head + body)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=Path("results/orbslam3"))
    a = ap.parse_args(argv)
    R, E = collect(a.results_root)
    if R.empty:
        raise SystemExit(f"no eval/metrics.json under {a.results_root}")
    R.to_csv(a.results_root / "summary_runs.csv", index=False, float_format="%.6g")
    S = per_sequence(R)
    S.to_csv(a.results_root / "summary.csv", index=False, float_format="%.6g")
    system = str(R["system"].iloc[0]) if "system" in R else a.results_root.name
    (a.results_root / "summary.md").write_text(to_markdown(S, system))
    n_new = update_labels(E, a.results_root / "episode_labels.csv")
    print(f"[aggregate] {len(R)} runs, {len(S)} sequences, {n_new} new episodes -> {a.results_root}")


if __name__ == "__main__":
    main()
