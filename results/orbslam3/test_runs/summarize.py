"""Tables for test_runs/README.md: checksums, refine_status, deltas, keyframe check, ATE, flag-off check.

    PYTHONPATH=. .venv/bin/python results/orbslam3/test_runs/summarize.py [SEQUENCE ...]
"""
import json
import sys
from pathlib import Path

import pandas as pd

from eval.run_format import FRAME_COLUMNS, REFINE_FILES

ROOT = Path(__file__).resolve().parent


def fmt(x, p=4):
    return "–" if x is None else f"{x:.{p}f}"


def main():
    only = set(sys.argv[1:])
    for seq in sorted(p for p in ROOT.iterdir() if p.is_dir() and (not only or p.name in only)):
        print(f"\n### {seq.name}\n")
        print("| run | checksums | ok | one_sided | cross_map | failed | skipped | Δ trans med / p95 [map units] | "
              "Δ rot med / p95 [deg] | inliers med | reproj RMSE med [px] | KF: refined vs traj_kf pos med "
              "(rel. extent) / rot med [deg] | ATE online | ATE final | ATE refined | ATE kf | tracking error "
              "med [m] / [deg] |")
        print("|" + "---|" * 17)
        for run in sorted(seq.glob("run_[0-9]*")):
            if not (run / "eval" / "metrics.json").exists():
                continue   # not finished
            v = json.loads((run / "verify_refinement.json").read_text())[0]
            m = json.loads((run / "eval" / "metrics.json").read_text())
            c, d, k = v["status_counts"], v["delta_vs_final"], v["keyframes_refined_vs_traj_kf"] or {}
            ate = {t: (m["ate"].get(t, {}).get("largest_map") or {}).get("rmse") for t in
                   ("online", "final", "refined", "kf")}
            te = m.get("tracking_error") or {}
            print(f"| {run.name} | {'ok' if v['checksums_ok'] else 'MISMATCH'} | {c['ok']} | {c['one_sided']} | "
                  f"{c['cross_map']} | {c['failed']} | {c['skipped']} | {fmt(d['trans_median'])} / "
                  f"{fmt(d['trans_p95'])} | {fmt(d['rot_median_deg'], 3)} / {fmt(d['rot_p95_deg'], 3)} | "
                  f"{d['inliers_median']:.0f} | {d['reproj_rmse_px_median']:.2f} | "
                  f"{fmt(k.get('pos_median'))} ({k.get('pos_median_rel_extent', 0):.1e}) / "
                  f"{fmt(k.get('rot_median_deg'), 3)} | {fmt(ate['online'])} | {fmt(ate['final'])} | "
                  f"{fmt(ate['refined'])} | {fmt(ate['kf'])} | "
                  f"{fmt(te.get('trans_m', {}).get('median'))} / {fmt(te.get('rot_deg', {}).get('median'), 2)} |")
        off = seq / "run_norefine"
        if off.exists():
            cols = list(pd.read_csv(off / "poses_per_image.csv", nrows=0).columns)
            meta = json.loads((off / "meta.json").read_text())
            m = json.loads((off / "eval" / "metrics.json").read_text())
            print(f"\nFlag off (`{off.name}`): poses_per_image.csv columns == FRAME_COLUMNS: "
                  f"{cols == FRAME_COLUMNS}; refine files present: "
                  f"{[f for f in REFINE_FILES if (off / f).exists()] or 'none'}; meta.json 'refinement' key: "
                  f"{'refinement' in meta}; metrics.json 'refined' / 'tracking_error': "
                  f"{'refined' in m['ate']} / {'tracking_error' in m}; ATE final "
                  f"{fmt((m['ate']['final']['largest_map'] or {}).get('rmse'))} m")


if __name__ == "__main__":
    main()
