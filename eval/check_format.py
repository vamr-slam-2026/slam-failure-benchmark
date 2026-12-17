"""Compare the file layout of DPVO / MASt3R-SLAM runs with an ORB-SLAM3 run (the template).

CLI:
    python -m eval.check_format --reference results/orbslam3/euroc/MH_04_difficult/run_1 \
        results/dpvo/euroc/MH_04_difficult/run_1 results/mast3r/euroc/MH_04_difficult/run_1
Exit code 1 if any run differs from the reference beyond the documented extras
(eval/run_format.py: SYSTEM_EXTRA_COLUMNS, SYSTEM_EXTRA_FILES, meta.json "system_specific").

Compared: which files exist; poses_per_image.csv header (shared columns identical and in the same
order, then exactly the documented extras); trajectory files (8 numbers per line, TUM);
*_maps.csv header; meta.json keys (order ignored); status.txt keys and their order.
traj_online.txt is required for every system except ORB-SLAM3 runs made before it existed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from eval.run_format import (FRAME_COLUMNS, INSTRUMENTED, META_SETUP_KEYS, META_SETUP_KEYS_V3, REFINE_COLUMNS,
                             RUN_FILES, SYSTEM_EXTRA_COLUMNS, SYSTEM_EXTRA_FILES)
from eval.runs.io import raw_dir, system_of

TUM_FILES = ["traj_final.txt", "traj_online.txt", "traj_kf.txt", "KeyFrameTrajectory.txt", "FrameTrajectory_euroc.txt"]
OPTIONAL_IN_REFERENCE = {"traj_online.txt"}
# not instrumented (DROID-SLAM): only the final trajectory exists
NOT_INSTRUMENTED_FILES = {"poses_per_image.csv", "meta.json", "status.txt", "traj_final.txt", "traj_final_maps.csv",
                          "FrameTrajectory_euroc.txt"}


def _header(p: Path) -> list[str]:
    with open(p) as f:
        return f.readline().strip().split(",")


def _status_keys(p: Path) -> list[str]:
    return [s.split("=", 1)[0] for s in p.read_text().splitlines() if "=" in s]


def _tum_ok(p: Path) -> str | None:
    for k, line in enumerate(p.read_text().splitlines()):
        if line.strip() and not line.startswith("#"):
            parts = line.split()
            if len(parts) != 8:
                return f"line {k + 1}: {len(parts)} values, expected 8"
            try:
                [float(x) for x in parts]
            except ValueError:
                return f"line {k + 1}: not numeric"
    return None


def _strip_refine(cols: list[str]) -> list[str]:
    """Without the optional mono_tum --refine columns (appended at the end)."""
    k = len(REFINE_COLUMNS)
    return cols[:-k] if cols[-k:] == REFINE_COLUMNS else cols


def compare(reference: Path, run: Path) -> list[str]:
    """reference, run: run folders (their raw output in out/ is compared)."""
    reference, run = raw_dir(reference), raw_dir(run)
    diffs = []
    ref_meta = json.loads((reference / "meta.json").read_text())
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    system = system_of(run, meta)

    # files
    ref_files = {f for f in RUN_FILES + ["status.txt"] if (reference / f).exists()}
    expected = (ref_files | OPTIONAL_IN_REFERENCE) - ({"FrameTrajectory_euroc.txt"}
                                                     if not (run / "traj_final.txt").exists() else set())
    if system not in INSTRUMENTED:
        expected &= NOT_INSTRUMENTED_FILES
    for f in sorted(expected):
        if not (run / f).exists():
            diffs.append(f"missing file {f}")
    for f in SYSTEM_EXTRA_FILES.get(system, []):
        if not (run / f).exists():
            diffs.append(f"missing documented extra file {f}")

    # per-image table
    p = run / "poses_per_image.csv"
    if p.exists():
        ref_cols = _strip_refine(_header(reference / "poses_per_image.csv"))
        cols = _strip_refine(_header(p))
        if ref_cols != FRAME_COLUMNS:
            diffs.append("reference poses_per_image.csv does not have the ORB-SLAM3 columns (wrong reference?)")
        if cols[:len(ref_cols)] != ref_cols:
            for k, (a, b) in enumerate(zip(ref_cols, cols)):
                if a != b:
                    diffs.append(f"poses_per_image.csv column {k}: '{b}', reference '{a}'")
                    break
            else:
                diffs.append(f"poses_per_image.csv: {len(cols)} columns, reference has {len(ref_cols)}")
        extra = cols[len(ref_cols):]
        documented = SYSTEM_EXTRA_COLUMNS.get(system, [])
        if extra != documented:
            diffs.append(f"poses_per_image.csv extra columns {extra}, documented {documented}")

    # trajectories and sidecars
    for f in TUM_FILES:
        if (run / f).exists():
            err = _tum_ok(run / f)
            if err:
                diffs.append(f"{f}: {err}")
    for f in ("traj_final_maps.csv", "traj_kf_maps.csv"):
        if (run / f).exists() and (reference / f).exists() and _header(run / f) != _header(reference / f):
            diffs.append(f"{f} header {_header(run / f)}, reference {_header(reference / f)}")

    # meta.json
    if meta:
        ref_keys = set(ref_meta) - {"system_specific", "refinement"}   # refinement: optional (--refine)
        keys = set(meta) - {"system_specific", "refinement"}
        extra = keys - ref_keys - set(META_SETUP_KEYS) - set(META_SETUP_KEYS_V3)   # reference runs may predate them
        if extra:
            diffs.append(f"meta.json keys not in the reference (belong in system_specific): {sorted(extra)}")
        if ref_keys - keys:
            diffs.append(f"meta.json keys missing: {sorted(ref_keys - keys)}")
        if set(META_SETUP_KEYS) & ref_keys and set(META_SETUP_KEYS) - keys:
            diffs.append(f"meta.json setup keys missing: {sorted(set(META_SETUP_KEYS) - keys)}")
        if system != "orbslam3" and not isinstance(meta.get("system_specific"), dict):
            diffs.append("meta.json: no system_specific block")

    # status.txt
    if (run / "status.txt").exists() and (reference / "status.txt").exists():
        a, b = _status_keys(reference / "status.txt"), _status_keys(run / "status.txt")
        if a != b:
            diffs.append(f"status.txt keys {b}, reference {a}")
    return diffs


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--reference", required=True, type=Path, help="an ORB-SLAM3 run folder")
    ap.add_argument("runs", nargs="+", type=Path)
    a = ap.parse_args(argv)
    bad = 0
    for r in a.runs:
        d = compare(a.reference, r)
        bad += bool(d)
        print(f"[format] {r}: {'same layout as the reference (plus documented extras)' if not d else f'{len(d)} differences'}")
        for x in d:
            print(f"[format]   - {x}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
