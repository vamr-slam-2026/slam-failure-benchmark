"""Validate the raw outputs of one run (ORB-SLAM3, DPVO or MASt3R-SLAM) before evaluation.

CLI:
    python -m eval.runs.check_outputs <run dir> [--prepared <prepared seq dir>]
Exit code 1 if a check fails. Checks: see eval/POSTPROCESSING.md, section 7. Format only
(columns, states, events, frame indices, poses, trajectories); the comparison of the file
layout with an ORB-SLAM3 run is eval/check_format.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from eval.run_format import (COUNTED_EVENTS, FRAME_COLUMNS, INSTRUMENTED, POSE_COLUMNS, REFINE_COLUMNS,
                             REFINE_STATUSES, REFINED_OK, STATE_EVENTS, STATES, SYSTEM_EVENTS, read_frame_list,
                             state_events)
from eval.runs.io import load_traj, read_frames_csv, split_events, system_of

COLUMNS = FRAME_COLUMNS
KF_POS_TOL = 1e-3   # relative to the map extent (a few 1e-4 seen in real runs: threading)
KF_ROT_TOL = 1e-2   # quaternion distance


def expected_events(states: list[str], map_ids: list[int]) -> list[set[str]]:
    """State-derived event names (loop/merge/reset come from counters)."""
    return [{e.split(":")[0] for e in ev} for ev in state_events(states, map_ids)]


def check(run_dir: Path, prepared: Path | None = None) -> list[str]:
    """Returns a list of failed checks (empty = all fine)."""
    errors = []

    def req(cond, msg):
        if not cond:
            errors.append(msg)

    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text()) if (run_dir / "meta.json").exists() else {}
    system = system_of(run_dir, meta)
    instrumented = system in INSTRUMENTED
    spec = meta.get("system_specific") or {}
    stride = int(spec.get("stride") or spec.get("subsample") or 1)
    f = read_frames_csv(run_dir / "poses_per_image.csv")
    cols = list(pd.read_csv(run_dir / "poses_per_image.csv", nrows=0).columns)
    req(cols[:len(COLUMNS)] == COLUMNS, "poses_per_image.csv: ORB-SLAM3 columns missing or reordered")
    idx = f["frame_idx"].to_numpy()
    req(bool(np.all(np.diff(idx) > 0)), "frame_idx not strictly increasing")
    if stride == 1:
        req((idx == np.arange(len(f))).all(), "frame_idx is not 0..N-1")
    else:
        req((idx == np.arange(len(f)) * stride).all(), f"frame_idx is not 0, {stride}, 2*{stride}, ...")
    if prepared is not None:
        fl = read_frame_list(prepared)
        n_exp = len(range(0, len(fl), stride))
        req(len(f) == n_exp, f"{len(f)} rows for {n_exp} processed images ({len(fl)} images, stride {stride})")
        ok = idx < len(fl)
        req(bool(ok.all()), "frame_idx beyond the frame list")
        files = np.array([fl[i][1] for i in idx[ok]], dtype=object)
        req(bool((f["image_file"].to_numpy()[ok] == files).all()), "image_file does not match rgb.txt at frame_idx")
        ts = np.array([fl[i][0] for i in idx[ok]], dtype=object)
        req(bool((f["timestamp_text"].to_numpy()[ok] == ts).all()), "timestamp does not match rgb.txt at frame_idx")
    if meta:
        req(meta.get("n_images") == len(f), "row count != meta.n_images")
        req(meta.get("n_valid_poses") == int(f["pose_valid"].sum()), "valid poses != meta.n_valid_poses")
        req(meta.get("n_keyframes_created") == int(f["is_keyframe"].sum()),
            "is_keyframe count != meta.n_keyframes_created")
    t = f["timestamp"].to_numpy()
    req(bool(np.all(np.diff(t) > 0)), "timestamps not strictly increasing")
    states = set(STATES) | (set() if instrumented else {""})
    req(set(f["state"]) <= states, f"unknown states {set(f['state']) - states}")

    P = f[POSE_COLUMNS].to_numpy(float)
    v = f["pose_valid"].to_numpy()
    req(bool(np.isfinite(P[v]).all()), "valid pose with NaN/inf")
    req(bool(np.isnan(P[~v]).all()), "invalid pose that is not NaN")
    if v.any():
        req(bool(np.allclose(np.linalg.norm(P[v, 3:], axis=1), 1, atol=1e-4)), "quaternion not unit norm")

    # events
    if instrumented:
        exp = expected_events(f["state"].tolist(), f["map_id"].tolist())
        bad = [i for i, (e, s) in enumerate(zip(exp, f["events"]))
               if {n for n, _ in split_events(s)} & set(STATE_EVENTS) != e]
        req(not bad, f"state events inconsistent at rows {bad[:10]}")
    known = set(STATE_EVENTS) | set(COUNTED_EVENTS) | set(SYSTEM_EVENTS.get(system, []))
    names = {n for s in f["events"] for n, _ in split_events(s)}
    req(names <= known, f"unknown events {names - known}")

    # trajectories (matched to the processed images)
    trajs = {}
    for name in ("traj_final", "traj_kf"):
        tr = load_traj(run_dir / f"{name}.txt", run_dir / f"{name}_maps.csv", t)
        trajs[name] = tr
        if tr is None:
            if instrumented or name == "traj_final":
                errors.append(f"{name}.txt missing")
            continue
        req((tr.idx >= 0).all(), f"{name}: {int((tr.idx < 0).sum())} timestamps match no processed image")
        req((tr.map_id >= 0).all(), f"{name}: poses without map id in the sidecar")
        sidecar = pd.read_csv(run_dir / f"{name}_maps.csv")
        req(len(sidecar) == len(tr), f"{name}_maps.csv: {len(sidecar)} rows for {len(tr)} poses")
        if len(tr):
            req(bool(np.allclose(np.linalg.norm(tr.quat, axis=1), 1, atol=1e-4)), f"{name}: quaternion not unit norm")
            req(bool(np.all(np.diff(tr.t) > 0)), f"{name}: timestamps not strictly increasing")
    online = load_traj(run_dir / "traj_online.txt", Path("/nonexistent"), t)
    if online is not None:
        req(len(online) == int(v.sum()), f"traj_online: {len(online)} poses for {int(v.sum())} valid rows")
    elif instrumented and system != "orbslam3":
        errors.append("traj_online.txt missing")
    # after a loop closure the final trajectory must differ from the online poses (traj_online is
    # what tracking returned at each frame, not a copy of traj_final)
    has_lc = any(n == "loop_closure" for s in f["events"] for n, _ in split_events(s))
    if has_lc and trajs["traj_final"] is not None and v.any():
        fin = trajs["traj_final"]
        row_of = {int(i): k for k, i in enumerate(fin.idx) if i >= 0}
        rows = [r for r in np.flatnonzero(v) if r in row_of and fin.map_id[row_of[r]] == f["map_id"].iloc[r]]
        if rows:
            diff = max(np.linalg.norm(P[r, :3] - fin.xyz[row_of[r]]) for r in rows)
            req(diff > 1e-6, "loop closure but the online poses equal traj_final (online copied from the final trajectory?)")
    final, kf = trajs["traj_final"], trajs["traj_kf"]
    if final is not None and kf is not None and len(kf):
        pos = {i: k for k, i in enumerate(final.idx) if i >= 0}
        dev_p, dev_q = [], []
        for k, i in enumerate(kf.idx):
            if i in pos:
                j = pos[i]
                ext = np.ptp(final.xyz[final.map_id == final.map_id[j]], axis=0).max() or 1.0
                dev_p.append(np.linalg.norm(kf.xyz[k] - final.xyz[j]) / ext)
                qa, qb = kf.quat[k], final.quat[j]
                dev_q.append(min(np.linalg.norm(qa - qb), np.linalg.norm(qa + qb)))
        if dev_p:
            req(max(dev_p) <= KF_POS_TOL and max(dev_q) <= KF_ROT_TOL,
                f"keyframe poses differ from traj_final (max rel pos {max(dev_p):.2e}, quat {max(dev_q):.2e})")
    check_refined(run_dir, f, cols, t, meta, req)
    return errors


def check_refined(run_dir: Path, f: pd.DataFrame, cols: list[str], t: np.ndarray, meta: dict, req) -> None:
    """mono_tum --refine: refine columns at the end, traj_refined = the rows with a refined pose."""
    refined = load_traj(run_dir / "traj_refined.txt", run_dir / "traj_refined_maps.csv", t)
    if refined is None and not set(REFINE_COLUMNS) & set(cols):
        return
    req(cols[-len(REFINE_COLUMNS):] == REFINE_COLUMNS, "poses_per_image.csv: refine columns missing or not at the end")
    req(refined is not None, "refine columns but no traj_refined.txt")
    if refined is None or not set(REFINE_COLUMNS) <= set(cols):
        return
    st = f["refine_status"].astype(str)
    req(set(st) <= set(REFINE_STATUSES), f"unknown refine_status {set(st) - set(REFINE_STATUSES)}")
    ok = st.isin(REFINED_OK).to_numpy()
    R = f[REFINE_COLUMNS[:7]].to_numpy(float)
    req(bool(np.isfinite(R[ok]).all()), "refined pose with NaN/inf")
    req(bool(np.isnan(R[~ok]).all()), "refined pose for a frame that was not refined")
    req(not (ok & ~f["pose_valid"].to_numpy()).any(), "refined pose for a frame without online pose")
    req(len(refined) == int(ok.sum()), f"traj_refined: {len(refined)} poses for {int(ok.sum())} refined rows")
    req((refined.idx >= 0).all() and (refined.map_id >= 0).all(), "traj_refined: unmatched timestamps or map ids")
    sidecar = pd.read_csv(run_dir / "traj_refined_maps.csv")
    req(len(sidecar) == len(refined), f"traj_refined_maps.csv: {len(sidecar)} rows for {len(refined)} poses")
    if len(refined) and len(refined) == int(ok.sum()):
        req(bool(np.all(np.diff(refined.t) > 0)), "traj_refined: timestamps not strictly increasing")
        req(bool(np.allclose(np.linalg.norm(refined.quat, axis=1), 1, atol=1e-4)), "traj_refined: quaternion not unit norm")
        req(bool((refined.idx == np.flatnonzero(ok)).all() and np.allclose(refined.xyz, R[ok, :3], atol=1e-6)),
            "traj_refined differs from the refined columns of poses_per_image.csv")
    counts = (meta.get("refinement") or {}).get("counts")
    if counts is not None:
        req({k: int(counts.get(k, 0)) for k in REFINE_STATUSES} == {k: int((st == k).sum()) for k in REFINE_STATUSES},
            "meta.json refinement counts != refine_status counts")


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
