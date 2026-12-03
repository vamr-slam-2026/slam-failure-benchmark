"""Validate the raw outputs of one ORB-SLAM3 run (vamr mono_tum) before evaluation.

CLI:
    python -m eval.orbslam3.check_outputs <run dir> [--prepared <prepared seq dir>]
Exit code 1 if a check fails. Checks: see eval/POSTPROCESSING.md, section 7.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from eval.orbslam3.io import STATES, load_run, split_events

COLUMNS = ["frame_idx", "image_file", "timestamp", "state", "map_id", "pose_valid", "tx", "ty", "tz",
           "qx", "qy", "qz", "qw", "is_keyframe", "n_features", "n_matches", "n_inliers", "f2f_method",
           "n_matches_f2f", "n_inliers_f2f", "track_time_ms", "events"]
STATE_EVENTS = {"init_done", "recently_lost", "tracking_lost", "relocalized", "new_map"}
KF_POS_TOL = 1e-3   # relative to the map extent (a few 1e-4 seen in real runs: threading)
KF_ROT_TOL = 1e-2   # quaternion distance


def expected_events(states: list[str], map_ids: list[int]) -> list[set[str]]:
    """State-derived events as mono_tum defines them (loop/merge/reset come from counters)."""
    out, prev_s, prev_m = [], "NO_IMAGES_YET", None
    for i, (s, m) in enumerate(zip(states, map_ids)):
        ev = set()
        tracking = prev_s in ("OK", "OK_KLT", "RECENTLY_LOST")
        if s == "OK" and prev_s in ("NOT_INITIALIZED", "NO_IMAGES_YET"):
            ev.add("init_done")
        if s == "RECENTLY_LOST" and prev_s != "RECENTLY_LOST":
            ev.add("recently_lost")
        if s == "LOST" and tracking:
            ev.add("tracking_lost")
        if s == "OK" and prev_s in ("RECENTLY_LOST", "LOST") and m == prev_m:
            ev.add("relocalized")
        if i > 0 and m != prev_m:
            ev.add("new_map")
        out.append(ev)
        prev_s, prev_m = s, m
    return out


def check(run_dir: Path, prepared: Path | None = None) -> list[str]:
    """Returns a list of failed checks (empty = all fine)."""
    errors = []

    def req(cond, msg):
        if not cond:
            errors.append(msg)

    run = load_run(run_dir)
    f = run.frames
    req(list(pd.read_csv(run_dir / "poses_per_image.csv", nrows=0).columns) == COLUMNS,
        "poses_per_image.csv: unexpected columns")
    req((f["frame_idx"].to_numpy() == np.arange(len(f))).all(), "frame_idx is not 0..N-1")
    if prepared is not None:
        n_img = sum(1 for s in (prepared / "rgb.txt").read_text().splitlines() if s.strip() and not s.startswith("#"))
        req(len(f) == n_img, f"{len(f)} rows for {n_img} images")
    if run.meta:
        req(run.meta.get("n_images") == len(f), "row count != meta.n_images")
        req(run.meta.get("n_valid_poses") == int(f["pose_valid"].sum()), "valid poses != meta.n_valid_poses")
        req(run.meta.get("n_keyframes_created") == int(f["is_keyframe"].sum()),
            "is_keyframe count != meta.n_keyframes_created")
    t = f["timestamp"].to_numpy()
    req(bool(np.all(np.diff(t) > 0)), "timestamps not strictly increasing")
    req(set(f["state"]) <= set(STATES), f"unknown states {set(f['state']) - set(STATES)}")

    P = f[["tx", "ty", "tz", "qx", "qy", "qz", "qw"]].to_numpy(float)
    v = f["pose_valid"].to_numpy()
    req(bool(np.isfinite(P[v]).all()), "valid pose with NaN/inf")
    req(bool(np.isnan(P[~v]).all()), "invalid pose that is not NaN")
    if v.any():
        req(bool(np.allclose(np.linalg.norm(P[v, 3:], axis=1), 1, atol=1e-4)), "quaternion not unit norm")

    # events
    exp = expected_events(f["state"].tolist(), f["map_id"].tolist())
    bad = [i for i, (e, s) in enumerate(zip(exp, f["events"]))
           if {n for n, _ in split_events(s)} & STATE_EVENTS != e]
    req(not bad, f"state events inconsistent at frames {bad[:10]}")
    known = STATE_EVENTS | {"loop_closure", "map_merge", "reset"}
    names = {n for s in f["events"] for n, _ in split_events(s)}
    req(names <= known, f"unknown events {names - known}")

    # trajectories
    for name, tr in (("traj_final", run.final), ("traj_kf", run.kf)):
        if tr is None:
            errors.append(f"{name}.txt missing")
            continue
        req((tr.idx >= 0).all(), f"{name}: {int((tr.idx < 0).sum())} timestamps match no image")
        req((tr.map_id >= 0).all(), f"{name}: poses without map id in the sidecar")
        sidecar = pd.read_csv(run_dir / f"{name}_maps.csv")
        req(len(sidecar) == len(tr), f"{name}_maps.csv: {len(sidecar)} rows for {len(tr)} poses")
        if len(tr):
            req(bool(np.allclose(np.linalg.norm(tr.quat, axis=1), 1, atol=1e-4)), f"{name}: quaternion not unit norm")
    if run.final is not None and run.kf is not None and len(run.kf):
        pos = {i: k for k, i in enumerate(run.final.idx) if i >= 0}
        dev_p, dev_q = [], []
        for k, i in enumerate(run.kf.idx):
            if i in pos:
                j = pos[i]
                ext = np.ptp(run.final.xyz[run.final.map_id == run.final.map_id[j]], axis=0).max() or 1.0
                dev_p.append(np.linalg.norm(run.kf.xyz[k] - run.final.xyz[j]) / ext)
                qa, qb = run.kf.quat[k], run.final.quat[j]
                dev_q.append(min(np.linalg.norm(qa - qb), np.linalg.norm(qa + qb)))
        if dev_p:
            req(max(dev_p) <= KF_POS_TOL and max(dev_q) <= KF_ROT_TOL,
                f"keyframe poses differ from traj_final (max rel pos {max(dev_p):.2e}, quat {max(dev_q):.2e})")
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--prepared", type=Path, default=None)
    a = ap.parse_args(argv)
    errors = check(a.run_dir, a.prepared)
    for e in errors:
        print(f"[check] FAIL {e}")
    print(f"[check] {a.run_dir}: {'OK' if not errors else f'{len(errors)} failed'}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
