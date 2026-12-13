"""Check a run made with mono_tum --refine: existing outputs untouched, keyframe sanity, summary.

CLI:
    python -m eval.runs.verify_refinement <run dir> [<run dir> ...] [--json out.json]

Run it on the folder as mono_tum left it (before run_one.sh's meta_setup rewrites meta.json; the
other files are not touched by run_one.sh). Checks:
- checksums: mono_tum stores FNV-1a 64 checksums of every existing output right after writing it
  (meta.json refinement.existing_files_fnv1a64), before refining. They are recomputed here on
  the files as they are now, poses_per_image.csv without the appended REFINE_COLUMNS and meta.json
  without the "refinement" block: equal = the refinement changed nothing but the appended parts.
- keyframes: refined pose of each keyframe (traj_kf) vs its traj_kf pose; it should be tiny.
- summary: refine_status counts, refine_delta_trans / refine_delta_rot_deg (refined vs traj_final),
  ATE of online / final / refined / kf from eval/metrics.json if the run is post-processed.
Exit code 1 if a checksum differs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from eval.run_format import REFINE_COLUMNS, REFINE_STATUSES
from eval.runs.analysis import quat_angle_deg
from eval.runs.io import load_traj, raw_dir, read_frames_csv, run_root

FNV_OFFSET, FNV_PRIME, MASK = 0xcbf29ce484222325, 0x100000001b3, (1 << 64) - 1


def fnv1a64(data: bytes) -> str:
    h = FNV_OFFSET
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK
    return f"{h:016x}"


def strip_refine_columns(data: bytes) -> bytes:
    """poses_per_image.csv without the last len(REFINE_COLUMNS) columns (no field contains a comma)."""
    k = len(REFINE_COLUMNS)
    lines = data.decode().split("\n")
    return "\n".join(ln.rsplit(",", k)[0] if ln else ln for ln in lines).encode()


def strip_refinement_block(text: str) -> str | None:
    """meta.json as mono_tum wrote it before refining (block inserted before the closing brace)."""
    start = text.find(',\n  "refinement": {')
    if start < 0:
        return None
    end = text.rfind("\n}")
    return text[:start] + text[end:]


def checksums(run_dir: Path, meta_text: str, meta: dict) -> dict:
    stored = (meta.get("refinement") or {}).get("existing_files_fnv1a64") or {}
    out = {}
    for name, h in stored.items():
        p = raw_dir(run_dir) / name
        if not p.exists():
            out[name] = {"ok": False, "note": "missing"}
            continue
        data = p.read_bytes()
        note = ""
        if name == "poses_per_image.csv":
            data, note = strip_refine_columns(data), "refine columns removed"
        elif name == "meta.json":
            orig = strip_refinement_block(meta_text)
            if orig is None:
                out[name] = {"ok": False, "note": "no refinement block"}
                continue
            data, note = orig.encode(), "refinement block removed"
        now = fnv1a64(data)
        out[name] = {"ok": now == h, "stored": h, "now": now, "note": note}
    return out


def keyframe_check(run_dir: Path, t_img: np.ndarray) -> dict | None:
    raw = raw_dir(run_dir)
    kf = load_traj(raw / "traj_kf.txt", raw / "traj_kf_maps.csv", t_img)
    ref = load_traj(raw / "traj_refined.txt", raw / "traj_refined_maps.csv", t_img)
    if kf is None or ref is None or not len(kf) or not len(ref):
        return None
    pos = {int(i): k for k, i in enumerate(ref.idx) if i >= 0}
    pairs = [(k, pos[int(i)]) for k, i in enumerate(kf.idx) if int(i) in pos and kf.map_id[k] == ref.map_id[pos[int(i)]]]
    if not pairs:
        return {"n": 0}
    a, b = np.array(pairs).T
    dp = np.linalg.norm(kf.xyz[a] - ref.xyz[b], axis=1)
    ext = np.ptp(kf.xyz, axis=0).max() or 1.0
    dr = quat_angle_deg(kf.quat[a], ref.quat[b])
    return {"n": int(len(a)), "n_kf": int(len(kf)), "map_extent": float(ext),
            "pos_median": float(np.median(dp)), "pos_max": float(dp.max()),
            "pos_median_rel_extent": float(np.median(dp) / ext), "rot_median_deg": float(np.median(dr)),
            "rot_max_deg": float(dr.max())}


def verify(run_dir: Path) -> dict:
    run_dir = run_root(run_dir)
    meta_text = (raw_dir(run_dir) / "meta.json").read_text()
    meta = json.loads(meta_text)
    f = read_frames_csv(raw_dir(run_dir) / "poses_per_image.csv")
    res = {"run_dir": str(run_dir), "refinement": {k: v for k, v in (meta.get("refinement") or {}).items()
                                                   if k != "existing_files_fnv1a64"}}
    res["checksums"] = checksums(run_dir, meta_text, meta)
    res["checksums_ok"] = bool(res["checksums"]) and all(v["ok"] for v in res["checksums"].values())
    if "refine_status" in f:
        st = f["refine_status"]
        res["status_counts"] = {k: int((st == k).sum()) for k in REFINE_STATUSES}
        res["status_counts_by_state"] = {s: {k: int(((st == k) & (f["state"] == s)).sum()) for k in REFINE_STATUSES
                                             if ((st == k) & (f["state"] == s)).any()}
                                         for s in sorted(set(f["state"]))}
        ok = f["refine_delta_trans"].notna()
        res["delta_vs_final"] = {
            "trans_median": float(f.loc[ok, "refine_delta_trans"].median()) if ok.any() else None,
            "trans_p95": float(f.loc[ok, "refine_delta_trans"].quantile(0.95)) if ok.any() else None,
            "rot_median_deg": float(f.loc[ok, "refine_delta_rot_deg"].median()) if ok.any() else None,
            "rot_p95_deg": float(f.loc[ok, "refine_delta_rot_deg"].quantile(0.95)) if ok.any() else None,
            "inliers_median": float(f.loc[ok, "refine_n_inliers"].median()) if ok.any() else None,
            "reproj_rmse_px_median": float(f.loc[ok, "refine_reproj_rmse_px"].median()) if ok.any() else None,
            "units": "trans in map units (monocular: arbitrary scale)"}
    res["keyframes_refined_vs_traj_kf"] = keyframe_check(run_dir, f["timestamp"].to_numpy())
    m = run_dir / "eval" / "metrics.json"
    if m.exists():
        ate = json.loads(m.read_text())["ate"]
        res["ate_largest_map_rmse_m"] = {k: (ate[k]["largest_map"] or {}).get("rmse") if k in ate else None
                                         for k in ("online", "final", "refined", "kf")}
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)
    out = [verify(r) for r in a.runs]
    text = json.dumps(out, indent=2)
    print(text)
    if a.json:
        a.json.write_text(text + "\n")
    sys.exit(0 if all(r["checksums_ok"] for r in out) else 1)


if __name__ == "__main__":
    main()
