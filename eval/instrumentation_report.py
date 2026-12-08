"""Checks and short summary of instrumented DPVO / MASt3R-SLAM runs (after implementing the logging).

CLI:
    python -m eval.instrumentation_report --prepared $PREPARED_ROOT/euroc/MH_04_difficult \
        RUN_DIR [RUN_DIR ...] [--reference RUN_DIR=REF_TUM ...]

Per run: output check (eval.runs.check_outputs: rows, frame_idx -> image file, timestamps,
quaternions, traj_final vs traj_kf at keyframes), the pose_valid rule of the system, states
histogram, events, valid-pose share, ATE (evo, Sim(3)) of the trajectory the system reports
itself (DPVO: traj_final, MASt3R-SLAM: traj_kf). With --reference (trajectory of the unmodified
code, e.g. dpvo_run.py / mast3r_run.py --reference on the fork's base commit, same seed and
settings), the ATE of that trajectory and the difference.

pose_valid rule: DPVO: pose_valid == 0 exactly on the NOT_INITIALIZED rows. MASt3R-SLAM: exactly
on the INIT frame, the try_reloc frames and the RELOC frames without a successful relocalisation.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from eval.runs.check_outputs import check
from eval.runs.io import read_frames_csv, split_events, system_of


def ate(est: Path, gt: Path) -> dict | None:
    from evo.core import metrics, sync
    from evo.tools import file_interface
    if not est.exists() or not gt.exists():
        return None
    e = file_interface.read_tum_trajectory_file(str(est))
    g = file_interface.read_tum_trajectory_file(str(gt))
    g, e = sync.associate_trajectories(g, e, max_diff=0.01)
    e.align(g, correct_scale=True)
    m = metrics.APE(metrics.PoseRelation.translation_part)
    m.process_data((g, e))
    return {"rmse": float(m.get_statistic(metrics.StatisticsType.rmse)), "n": int(e.num_poses)}


def pose_valid_rule(f: pd.DataFrame, system: str) -> str | None:
    v = f["pose_valid"].to_numpy()
    if system == "dpvo":
        expect = f["state"].to_numpy() != "NOT_INITIALIZED"
    elif system == "mast3r":
        mode, ok = f["raw_mode"].to_numpy(), f["state"].to_numpy() == "OK"
        tr = f["try_reloc"].astype(str).isin(["1", "True", "1.0"]).to_numpy()
        expect = ~((mode == "INIT") | tr | ((mode == "RELOC") & ~ok))
    else:
        return None
    bad = np.flatnonzero(v != expect)
    return None if bad.size == 0 else f"pose_valid differs from the rule at frames {f['frame_idx'].to_numpy()[bad][:10].tolist()}"


def report(run: Path, prepared: Path, reference: Path | None) -> dict:
    meta = json.loads((run / "meta.json").read_text())
    system = system_of(run, meta)
    f = read_frames_csv(run / "poses_per_image.csv")
    events = Counter(n for s in f["events"] for n, _ in split_events(s))
    errors = check(run, prepared)
    rule = pose_valid_rule(f, system)
    if rule:
        errors.append(rule)
    gt = prepared / "gt_tum.txt"
    own = run / ("traj_kf.txt" if system == "mast3r" else "traj_final.txt")
    r = {"run": str(run), "system": system,
         "stride": (meta.get("system_specific") or {}).get("stride") or (meta.get("system_specific") or {}).get("subsample"),
         "rows": len(f), "states": dict(Counter(f["state"])), "events": dict(events),
         "valid_share": float(f["pose_valid"].mean()), "ate_own": ate(own, gt), "ate_own_file": own.name,
         "ate_final": ate(run / "traj_final.txt", gt), "errors": errors}
    if reference is not None:
        r["ate_reference"] = ate(reference, gt)
        if r["ate_reference"] and r["ate_own"]:
            r["ate_diff"] = r["ate_own"]["rmse"] - r["ate_reference"]["rmse"]
    return r


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--reference", nargs="*", default=[], help="RUN_DIR=TUM_FILE of the unmodified code")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    refs = {Path(k).resolve(): Path(v) for k, v in (x.split("=", 1) for x in a.reference)}
    out = []
    for run in a.runs:
        r = report(run, a.prepared, refs.get(run.resolve()))
        out.append(r)
        fmt = lambda d: f"{d['rmse']:.4f} m ({d['n']} poses)" if d else "n/a"  # noqa: E731
        print(f"== {r['system']} stride {r['stride']}: {run}")
        print(f"   rows {r['rows']}, valid poses {r['valid_share']:.1%}, states {r['states']}")
        print(f"   events {r['events']}")
        print(f"   ATE {r['ate_own_file']} {fmt(r['ate_own'])}; traj_final {fmt(r['ate_final'])}")
        if "ate_reference" in r:
            print(f"   ATE unmodified code {fmt(r['ate_reference'])}, difference {r.get('ate_diff', float('nan')):+.4f} m")
        print("   checks: " + ("all OK" if not r["errors"] else "; ".join(r["errors"])))
    if a.json:
        a.json.write_text(json.dumps(out, indent=2))
    raise SystemExit(1 if any(r["errors"] for r in out) else 0)


if __name__ == "__main__":
    main()
