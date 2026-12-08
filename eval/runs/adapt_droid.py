"""DROID-SLAM run (not instrumented) -> the common run format, so it goes through eval/runs.

    python -m eval.runs.adapt_droid <run dir> --prepared <prepared seq>

Input: traj.txt of jobs/scripts/droid_run.py (TUM, final pose of every processed frame, rgb.txt
timestamps). Output (eval/run_format.py): poses_per_image.csv with one row per processed frame
(frame_idx, image_file, timestamp; everything else empty / NaN: no state, no online pose, no
keyframes, no counts), traj_final.txt + traj_final_maps.csv (one map), FrameTrajectory_euroc.txt,
meta.json (shared keys null where unknown; system_specific: system droid, instrumented false,
stride). No traj_online / traj_kf: DROID-SLAM does not log them.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from eval.align import load_tum
from eval.run_format import META_RUN_KEYS, RunWriter, read_frame_list
from eval.runs.io import match_index


def _float(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def adapt(run_dir: Path, prepared: Path) -> dict:
    run_dir = Path(run_dir)
    frames = read_frame_list(prepared)
    t_img = np.array([float(t) for t, _ in frames])
    t, xyz, q = load_tum(run_dir / "traj.txt")
    idx = match_index(t, t_img)
    if (idx < 0).any():
        raise ValueError(f"{int((idx < 0).sum())} poses of traj.txt match no image of rgb.txt")
    d = np.diff(idx)
    stride = int(d[0]) if len(d) and (d == d[0]).all() else None
    W = RunWriter(run_dir, frames, "droid", [])
    final = {}
    for i, p, r in zip(idx, xyz, q):
        W.add_frame(int(i), "", False)
        final[int(i)] = np.r_[p, r]
    W.write_frames()
    W.write_trajectories(final, {})
    for f in ("traj_online.txt", "traj_kf.txt", "traj_kf_maps.csv", "KeyFrameTrajectory.txt"):
        (run_dir / f).unlink(missing_ok=True)          # nothing logged: no file rather than an empty one
    status = {}
    if (run_dir / "status.txt").exists():
        status = dict(s.split("=", 1) for s in (run_dir / "status.txt").read_text().splitlines() if "=" in s)
    tot = W.frame_totals()
    W.write_meta(dict(program="droid_run.py (not instrumented)", sequence_dir=str(prepared),
                      timestamps=str(prepared / "rgb.txt"), viewer=False, hostname=status.get("host"),
                      runtime_s=_float(status.get("runtime_s")),
                      n_images=tot["n_images"], n_valid_poses=0, n_keyframes_created=0, n_maps_created=1,
                      n_maps_final=1),
                 {"system": "droid", "instrumented": False, "stride": stride, "n_processed": len(idx),
                  "n_images_sequence": len(frames), "pose_column": "none (final poses only in traj_final.txt)"})
    m = json.loads((run_dir / "meta.json").read_text())
    spec = m.pop("system_specific")
    for k in META_RUN_KEYS:                            # run_one.sh / meta_setup.py fill them in a real run
        m.setdefault(k, status.get(k))
    m["system_specific"] = spec
    (run_dir / "meta.json").write_text(json.dumps(m, indent=2) + "\n")
    return {"n_poses": len(idx), "stride": stride}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--prepared", required=True, type=Path)
    a = ap.parse_args(argv)
    r = adapt(a.run_dir, a.prepared)
    print(f"[adapt_droid] {a.run_dir}: {r['n_poses']} poses, stride {r['stride']}")


if __name__ == "__main__":
    main()
