"""Write traj_online.txt of an ORB-SLAM3 run from poses_per_image.csv.

mono_tum writes the online pose of every frame into poses_per_image.csv but no traj_online.txt
(the DPVO / MASt3R-SLAM runners write both). This derives the file, same format as
eval/run_format.py: the pose_valid rows, TUM, timestamps as in rgb.txt. No re-run needed.

CLI:
    python -m eval.runs.derive_online <run dir> [<run dir> ...]
    python -m eval.runs.derive_online --all results/orbslam3      (every run_* below, if missing)
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from eval.run_format import POSE_COLUMNS, normalize_quat, raw_dir, write_tum


def derive(run_dir: Path) -> int:
    raw = raw_dir(run_dir)
    rows = []
    with open(raw / "poses_per_image.csv") as f:
        for r in csv.DictReader(f):
            if r["pose_valid"] == "1":
                rows.append((float(r["timestamp"]), normalize_quat([float(r[c]) for c in POSE_COLUMNS])))
    write_tum(raw / "traj_online.txt", rows)
    return len(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--all", type=Path, default=None, help="results/<system> folder: every run without the file")
    a = ap.parse_args(argv)
    runs = list(a.runs)
    if a.all is not None:
        runs += [p.parent.parent for p in sorted(a.all.glob("*/*/run_*/out/poses_per_image.csv"))
                 if not (p.parent / "traj_online.txt").exists()]
    for r in runs:
        print(f"[derive_online] {r}: {derive(r)} poses")


if __name__ == "__main__":
    main()
