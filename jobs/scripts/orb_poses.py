"""Convert ORB-SLAM3 per-frame output (vamr mono_tum) to the benchmark layout.

Input : <prepared>/rgb.txt
        <run-dir>/FrameTrajectory_euroc.txt  'timestamp[ns] tx ty tz qx qy qz qw' (T_W_C)
        <run-dir>/FrameStates.txt            'timestamp[s] state'
Output: <run-dir>/traj.txt             TUM, one line per distinct frame pose saved by ORB-SLAM3
        <run-dir>/lost.txt             frames after the first initialisation that were not tracked OK
        <run-dir>/poses_per_image.csv  one row per input image; pose is nan if ORB-SLAM3 has none
                                       or the frame was not tracked OK

Timestamps are copied from rgb.txt, so they match exactly between the three files.
Standard library only: runs without any conda env.
"""
from __future__ import annotations

import argparse
import bisect
import csv
from pathlib import Path

STATES = {-1: "SYSTEM_NOT_READY", 0: "NO_IMAGES_YET", 1: "NOT_INITIALIZED", 2: "OK",
          3: "RECENTLY_LOST", 4: "LOST", 5: "OK_KLT"}
OK = 2
MAX_DIFF = 1e-3  # s; far below the frame spacing, far above the double rounding of ns timestamps


def _rows(path: Path) -> list[list[str]]:
    return [s.split() for s in path.read_text().splitlines() if s.strip() and not s.lstrip().startswith("#")]


def match(t: float, times: list[float]) -> int | None:
    """Index of the entry of the sorted list `times` closest to t, or None if none is within MAX_DIFF."""
    k = bisect.bisect_left(times, t)
    cand = [i for i in (k - 1, k) if 0 <= i < len(times)]
    best = min(cand, key=lambda i: abs(times[i] - t), default=None)
    return best if best is not None and abs(times[best] - t) <= MAX_DIFF else None


def convert(prepared: Path, run_dir: Path) -> dict:
    frames = [(r[0], r[1]) for r in _rows(prepared / "rgb.txt")]  # keep the timestamp text
    times = [float(t) for t, _ in frames]
    if times != sorted(times):
        raise ValueError("rgb.txt is not sorted by time")

    states = [int(r[1]) for r in _rows(run_dir / "FrameStates.txt")]
    if len(states) != len(frames):
        raise ValueError(f"{len(states)} states for {len(frames)} frames")

    # A frame lost without a pose estimate is stored by ORB-SLAM3 as a copy of the previous row
    # (same timestamp): keep the first row per frame.
    poses: dict[int, list[str]] = {}
    for r in _rows(run_dir / "FrameTrajectory_euroc.txt"):
        i = match(float(r[0]) * 1e-9, times)
        if i is None:
            raise ValueError(f"pose timestamp {r[0]} matches no input frame")
        poses.setdefault(i, r[1:8])

    first_ok = states.index(OK) if OK in states else len(states)
    lost = [i for i in range(first_ok, len(states)) if states[i] != OK]

    (run_dir / "traj.txt").write_text("".join(f"{frames[i][0]} {' '.join(poses[i])}\n" for i in sorted(poses)))
    (run_dir / "lost.txt").write_text("".join(f"{frames[i][0]}\n" for i in lost))
    n_pose = 0
    with open(run_dir / "poses_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "timestamp", "image", "state", "tx", "ty", "tz", "qx", "qy", "qz", "qw"])
        for i, (t, name) in enumerate(frames):
            has_pose = i in poses and states[i] == OK
            n_pose += has_pose
            w.writerow([i, t, name, STATES.get(states[i], states[i]), *(poses[i] if has_pose else ["nan"] * 7)])
    return dict(images=len(frames), traj=len(poses), csv_poses=n_pose, lost=len(lost), before_init=first_ok)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--run-dir", required=True, type=Path)
    a = ap.parse_args()
    print("[orb_poses]", " ".join(f"{k}={v}" for k, v in convert(a.prepared, a.run_dir).items()))


if __name__ == "__main__":
    main()
