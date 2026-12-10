"""ATE of every test run and the mean per sequence -> ate_summary.csv, ate_summary.md (this folder).

    PYTHONPATH=. .venv/bin/python results/orbslam3/test_runs/ate_summary.py

RMSE on the largest final map, Sim(3)-aligned (eval/metrics.json, eval/frames_eval.csv); csv in m, md in mm:
- online_all:   pose returned by tracking for each frame (before any optimisation), per online map
- online_kf:    the same, only keyframe frames (keyframes BEFORE optimisation)
- kf:           traj_kf, keyframes at the end of the run (AFTER local BA / loop closing / GBA), own alignment
- final_all:    traj_final, all frames (keyframes optimised, other frames re-anchored on their keyframe)
- final_nonkf:  traj_final, frames that are not in traj_kf
- refined_all:  traj_refined, all frames after the a-posteriori refinement
- refined_kf:   traj_refined at keyframes (alignment of refined_all)
- refined_nonkf: traj_refined, frames that are not in traj_kf
The subset columns use the alignment of their trajectory (computed on all its frames of the map).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
COLS = ["online_all", "online_kf", "kf", "final_all", "final_nonkf", "refined_all", "refined_kf", "refined_nonkf"]


def rmse(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else np.nan


def main():
    rows = []
    for run in sorted(ROOT.glob("*/run_[0-9]*")):
        m = json.loads((run / "eval" / "metrics.json").read_text())
        T = pd.read_csv(run / "eval" / "frames_eval.csv")
        largest = m["ate"]["final"]["largest_map"]
        L = T[T["map_id_final"] == largest["map_id"]]
        kf = L["ate_kf_m"].notna()

        def g(k):
            return (m["ate"].get(k, {}).get("largest_map") or {}).get("rmse", np.nan)

        rows.append({"sequence": run.parent.name, "run": run.name, "n_maps_final": m["ate"]["final"]["n_maps"],
                     "online_all": g("online"), "online_kf": rmse(L.loc[kf, "ate_online_m"]), "kf": g("kf"),
                     "final_all": g("final"), "final_nonkf": rmse(L.loc[~kf, "ate_final_m"]),
                     "refined_all": g("refined"), "refined_kf": rmse(L.loc[kf, "ate_refined_m"]),
                     "refined_nonkf": rmse(L.loc[~kf, "ate_refined_m"])})
    t = pd.DataFrame(rows)
    mean = t.groupby("sequence")[["n_maps_final"] + COLS].mean().reset_index()
    mean.insert(1, "run", "mean (5 runs)")
    out = pd.concat([t, mean], ignore_index=True).sort_values(["sequence", "run"], kind="stable")
    out.to_csv(ROOT / "ate_summary.csv", index=False, float_format="%.6f")

    def md(df):
        head = "| sequence | run | maps | " + " | ".join(COLS) + " |"
        lines = [head, "|" + "---|" * (3 + len(COLS))]
        for _, r in df.iterrows():
            vals = " | ".join(f"{1000 * r[c]:.1f}" if np.isfinite(r[c]) else "–" for c in COLS)
            bold = r["run"].startswith("mean")
            lines.append(f"| {r['sequence']} | {'**' + r['run'] + '**' if bold else r['run']} | "
                         f"{r['n_maps_final']:.1f} | {vals} |" if bold else
                         f"| {r['sequence']} | {r['run']} | {r['n_maps_final']:.0f} | {vals} |")
        return "\n".join(lines)

    text = ["# ATE of the test runs [mm]", "", (__doc__.split("\n\n", 2)[2]).strip(), "",
            "## Mean per sequence", "", md(mean), "", "## Every run", "", md(out[~out["run"].str.startswith("mean")]), ""]
    (ROOT / "ate_summary.md").write_text("\n".join(text))
    print(md(mean))


if __name__ == "__main__":
    main()
