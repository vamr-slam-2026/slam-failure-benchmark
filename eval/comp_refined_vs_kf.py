"""Keyframe poses vs refined all-frame poses, per ORB-SLAM3 run: per-frame table, metrics, figures,
and aggregates over all runs. See eval/POSTPROCESSING.md, section "Refined vs keyframes: comp/".

    python -m eval.comp_refined_vs_kf [--results-root results/orbslam3] [--dataset tum] [--sequence fr2_desk]
        [--run 3] [--force] [--jobs 8] [--only-successful] [--no-plots] [--prepared-root DIR]

Per run (results/orbslam3/<dataset>/<sequence>/run_<n>/comp/):
    frames_comp.csv, metrics.json, comp_<sequence>_run<n>.png, traj_<sequence>_run<n>.png
Aggregates (results/orbslam3/comp_summary/):
    comp_all_runs.csv, run_status.csv, scatter_kf_vs_refined.png, anchor_methods.png, excess_error_cdf.png,
    per_sequence_table.csv / .md

Alignment, anchoring and the common frame set are those of eval/runs/refined_eval.py (the sa_* / anch_*
columns of summary_runs.csv); each final map is aligned on its own keyframes (>= 10 with GT), run
metrics are those of the largest final map. Every run's sa_* / anch_* values are checked against
summary_runs.csv (and against its own per-frame table).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from eval.runs import postprocess
from eval.runs.aggregate import RUN_FIELDS, _get
from eval.runs.analysis import align_groups, per_frame_traj
from eval.runs.refined_eval import MIN_ALIGN, map_eval, refined_eval

SUCCESS_COVERAGE = 0.5            # largest final map covers >= this share of the images
DYNAMIC = re.compile(r"sitting|walking|person")
EXCESS_REF_M = 0.01               # +-1 cm reference lines
SA_FIELDS = {k: v for k, v in RUN_FIELDS.items() if v.startswith("refined_eval.")}
CHECK_REL = 1e-5                  # summary_runs.csv stores 6 significant digits


def _clean(o):
    return postprocess._clean(o)


def is_dynamic(dataset: str, sequence: str) -> bool:
    return dataset == "tum" and bool(DYNAMIC.search(sequence))


# --------------------------------------------------------------------------- per run: compute
def _excess(t, pf):
    """Excess error of the refined pose over the error interpolated linearly (in time) between the two
    bracketing keyframes' errors, and its position w.r.t. the band [min, max] of those two errors.
    Non-keyframe frames of the map with a refined error and keyframes with GT on both sides."""
    n = len(t)
    exc, band = np.full(n, np.nan), np.full(n, "", dtype=object)
    lo_b, hi_b = np.full(n, np.nan), np.full(n, np.nan)
    kg = np.flatnonzero(pf["is_kf"] & np.isfinite(pf["err_kf_t_m"]))
    if kg.size < 2:
        return exc, band, lo_b, hi_b
    e_kf = pf["err_kf_t_m"][kg]
    sel = np.flatnonzero(pf["in_map"] & ~pf["is_kf"] & np.isfinite(pf["err_refined_t_m"]))
    p = np.searchsorted(t[kg], t[sel], side="right") - 1
    ok = (p >= 0) & (p + 1 < kg.size)
    sel, p = sel[ok], p[ok]
    t0, t1 = t[kg[p]], t[kg[p + 1]]
    w = np.where(t1 > t0, (t[sel] - t0) / np.where(t1 > t0, t1 - t0, 1), 0.0)
    e0, e1 = e_kf[p], e_kf[p + 1]
    exc[sel] = pf["err_refined_t_m"][sel] - (e0 + w * (e1 - e0))
    lo, hi = np.minimum(e0, e1), np.maximum(e0, e1)
    e = pf["err_refined_t_m"][sel]
    band[sel] = np.where(e < lo, "below", np.where(e > hi, "above", "inside"))
    lo_b[sel], hi_b[sel] = lo, hi
    return exc, band, lo_b, hi_b


def _rmse(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else None


def _close(a, b) -> bool:
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return str(a).lower() == str(b).lower()
    fa = float(a) if a is not None and a != "" else math.nan
    fb = float(b) if b is not None and b != "" else math.nan
    if math.isnan(fa) or math.isnan(fb):
        return math.isnan(fa) and math.isnan(fb)
    return math.isclose(fa, fb, rel_tol=CHECK_REL, abs_tol=1e-12)


def check_against_summary(m: dict, summary_runs: Path | None) -> dict:
    """sa_* / anch_* of this run (recomputed here) vs its row of summary_runs.csv."""
    if summary_runs is None or not summary_runs.exists():
        return {"summary_runs": "missing", "ok": None}
    S = pd.read_csv(summary_runs, dtype=str, keep_default_na=False)
    row = S[(S["dataset"] == m["dataset"]) & (S["sequence"] == m["sequence"]) & (S["run"] == str(m["run"]))]
    if row.empty:
        return {"summary_runs": "no row for this run", "ok": None}
    missing = [k for k in SA_FIELDS if k not in row.columns]
    if missing:
        return {"summary_runs": f"columns missing: {missing}", "ok": None}
    bad = {k: [m[k], row.iloc[0][k]] for k in SA_FIELDS if not _close(m[k], row.iloc[0][k])}
    return {"summary_runs": str(summary_runs), "n_compared": len(SA_FIELDS), "mismatch": bad, "ok": not bad}


def compute_run(run_dir: Path, summary_runs: Path | None = None, prepared_root: Path | None = None) -> dict:
    """Write <run_dir>/comp/frames_comp.csv and metrics.json. Returns a status dict."""
    seq_dir, ds_dir = run_dir.parent, run_dir.parent.parent
    ids = {"dataset": ds_dir.name, "sequence": seq_dir.name, "run": int(run_dir.name.split("_")[1])}
    if not (run_dir / "traj_refined.txt").exists():
        return ids | {"status": "skipped", "reason": "no traj_refined.txt"}
    if not (run_dir / "traj_final.txt").exists() or (run_dir / "traj_final.txt").stat().st_size == 0:
        return ids | {"status": "skipped", "reason": "never initialised (no traj_final.txt)"}
    try:
        prepared = prepared_root / ids["dataset"] / ids["sequence"] if prepared_root else None
        run, sig, _, _ = postprocess._load(run_dir, prepared, None)
    except FileNotFoundError as e:
        return ids | {"status": "skipped", "reason": f"no GT / sequence signals ({e})"}
    gt_valid = sig["gt_valid"].astype(bool).to_numpy()
    if not gt_valid.any():
        return ids | {"status": "skipped", "reason": "no GT"}
    n = len(run.frames)
    t = run.frames["timestamp"].to_numpy(float)
    gt_xyz = sig[["gt_tx", "gt_ty", "gt_tz"]].to_numpy(float)
    gt_q = sig[["gt_qx", "gt_qy", "gt_qz", "gt_qw"]].to_numpy(float)
    kf, final, refined = (per_frame_traj(x, n) for x in (run.kf, run.final, run.refined))
    f = run.frames
    ox, oq = f[["tx", "ty", "tz"]].to_numpy(float), f[["qx", "qy", "qz", "qw"]].to_numpy(float)
    om = np.where(f["pose_valid"].to_numpy(), f["map_id"].to_numpy(), -1)
    online = (ox, oq, om)
    if not (final[2] >= 0).any():
        return ids | {"status": "skipped", "reason": "never initialised (no final poses)"}
    _, _, info_k = align_groups(*kf, gt_xyz, gt_q, gt_valid)
    _, _, info_f = align_groups(*final, gt_xyz, gt_q, gt_valid)
    _, _, info_o = align_groups(*online, gt_xyz, gt_q, gt_valid)
    re_, _ = refined_eval(t, gt_xyz, gt_q, gt_valid, kf, final, refined, online, info_k, info_f, info_o,
                          per_frame=True)
    if not re_.get("aligned"):
        return ids | {"status": "skipped",
                      "reason": f"largest final map not alignable ({re_.get('n_align', 0)} keyframes with GT "
                                f"< {MIN_ALIGN})"}
    M = re_["map_id"]
    fm, km = final[2], kf[2]

    # ---- per-frame table: every final map aligned on its own keyframes
    T = pd.DataFrame({"frame_idx": f["frame_idx"].to_numpy(), "timestamp": f["timestamp_text"].to_numpy(),
                      "is_kf": (km >= 0).astype(int), "map_id": np.where(fm >= 0, fm, km),
                      "state": f["state"].to_numpy(),
                      "refine_status": f["refine_status"].to_numpy() if "refine_status" in f else "",
                      "refine_n_inliers": f["refine_n_inliers"].to_numpy() if "refine_n_inliers" in f else np.nan})
    T.loc[T["map_id"] < 0, "map_id"] = np.nan
    cols = ["dt_prev_kf_s", "dt_next_kf_s"] + [f"err_{k}_{c}" for k in ("kf", "refined", "online_abs", "final",
                                                                       "interp") for c in ("t_m", "r_deg")] \
        + [f"anch_err_{k}_{c}" for k in ("refined", "final", "interp", "online") for c in ("t_m", "r_deg")]
    for c in cols:
        T[c] = np.nan
    T["excess_t_m"], T["kf_band_lo_m"], T["kf_band_hi_m"], T["kf_band"] = np.nan, np.nan, np.nan, ""
    for c in ("gt", "kf", "refined"):
        for a in "xyz":
            T[f"{c}_{a}"] = np.nan
    T["map_aligned"] = 0
    maps, pf_largest = [], None
    for d in sorted(info_f, key=lambda d: d["map_id"]):
        mid = d["map_id"]
        in_m = (fm == mid) | (km == mid)
        n_kf, n_kf_gt = int((km == mid).sum()), int(((km == mid) & gt_valid).sum())
        tm = t[in_m]
        entry = {"map_id": int(mid), "n_frames": int(in_m.sum()), "n_kf": n_kf, "n_kf_gt": n_kf_gt,
                 "t_start_s": float(tm.min() - t[0]) if tm.size else None,
                 "t_end_s": float(tm.max() - t[0]) if tm.size else None,
                 "span_s": float(tm.max() - tm.min()) if tm.size else None, "largest": bool(mid == M)}
        part, pf = map_eval(mid, t, gt_xyz, gt_q, gt_valid, kf, final, refined, online, info_o, per_frame=True)
        if not part.get("aligned"):
            entry |= {"skipped": True, "reason": f"{n_kf_gt} keyframes with GT < {MIN_ALIGN}"}
            maps.append(entry)
            continue
        sel = pf["in_map"]
        for c in cols:
            T.loc[sel, c] = pf[c][sel]
        exc, band, lo, hi = _excess(t, pf)
        T.loc[sel, "excess_t_m"], T.loc[sel, "kf_band"] = exc[sel], band[sel]
        T.loc[sel, "kf_band_lo_m"], T.loc[sel, "kf_band_hi_m"] = lo[sel], hi[sel]
        for c in ("gt", "kf", "refined"):
            T.loc[sel, [f"{c}_x", f"{c}_y", f"{c}_z"]] = pf[f"xyz_{c}"][sel]
        T.loc[sel, "map_aligned"] = 1
        entry |= {"skipped": False, "reason": "", "scale": part["scale"],
                  "sa_ate_kf_rmse": part["ate_at_kf"]["kf"]["rmse"],
                  "sa_ate_refined_nonkf_rmse": part["ate_nonkf"]["refined"]["rmse"],
                  "anch_refined_trans_rmse": part["anchored_nonkf"]["refined"]["trans_m"]["rmse"],
                  "excess_median_m": _q(exc, 50), "excess_p95_m": _q(exc, 95)}
        maps.append(entry)
        if mid == M:
            pf_largest = pf
    T["in_largest_map"] = (((fm == M) | (km == M))).astype(int)
    T["in_common"] = pf_largest["in_common"].astype(int)

    # ---- run metrics (largest map)
    m = {"system": "orbslam3"} | ids
    m |= {k: _get({"refined_eval": re_}, v) for k, v in SA_FIELDS.items()}
    kf_rmse, ref_rmse = m["sa_ate_kf_rmse"], m["sa_ate_refined_nonkf_rmse"]
    m["ratio_refined_nonkf_vs_kf"] = ref_rmse / kf_rmse if kf_rmse and ref_rmse is not None else None
    largest_cov = float(((fm == M)).mean())
    m["coverage"] = {"online": float(f["pose_valid"].astype(bool).mean()),
                     "refined": re_["coverage"]["refined_of_final"], "largest_map": largest_cov}
    m["ok"] = True                                     # largest final map aligned (as in eval/metrics.json)
    m["success"] = largest_cov >= SUCCESS_COVERAGE
    m["dynamic"] = is_dynamic(ids["dataset"], ids["sequence"])
    m["n_maps"] = len(info_f)
    m["n_maps_aligned"] = sum(not e["skipped"] for e in maps)
    L = T[T["in_largest_map"] == 1]
    exc = L["excess_t_m"].to_numpy(float)
    b = L.loc[L["kf_band"] != "", "kf_band"]
    nb = max(len(b), 1)
    m["excess"] = {"median_m": _q(exc, 50), "p95_m": _q(exc, 95), "n": int(np.isfinite(exc).sum()),
                   "band": {"below": float((b == "below").sum() / nb), "inside": float((b == "inside").sum() / nb),
                            "above": float((b == "above").sum() / nb),
                            "at_or_below_upper": float((b != "above").sum() / nb), "n": int(len(b))}}
    m["max_err_refined_t_m"] = _max(L["err_refined_t_m"])
    m["maps"] = maps
    # consistency: the per-frame table reproduces the sa_* values ...
    C = T[T["in_common"] == 1]
    K = T[(T["in_largest_map"] == 1) & (T["is_kf"] == 1) & T["err_refined_t_m"].notna()]
    own = {"sa_ate_refined_nonkf_rmse": _rmse(C["err_refined_t_m"]), "sa_ate_final_nonkf_rmse": _rmse(C["err_final_t_m"]),
           "sa_ate_interp_nonkf_rmse": _rmse(C["err_interp_t_m"]), "sa_ate_kf_rmse": _rmse(K["err_kf_t_m"]),
           "anch_refined_trans_rmse": _rmse(C["anch_err_refined_t_m"]),
           "anch_online_trans_rmse": _rmse(C["anch_err_online_t_m"])}
    own_bad = {k: [v, m[k]] for k, v in own.items() if not _close(v, m[k])}
    # ... and summary_runs.csv
    m["check"] = {"per_frame": {"ok": not own_bad, "mismatch": own_bad},
                  "summary": check_against_summary(m, summary_runs)}
    out = run_dir / "comp"
    out.mkdir(exist_ok=True)
    T.to_csv(out / "frames_comp.csv", index=False, float_format="%.6g")
    (out / "metrics.json").write_text(json.dumps(_clean(m), indent=2))
    ok = not own_bad and m["check"]["summary"]["ok"] is not False
    return ids | {"status": "ok" if ok else "check_failed",
                  "reason": "" if ok else json.dumps(_clean({"per_frame": own_bad,
                                                             "summary": m["check"]["summary"].get("mismatch")}))}


def _q(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if x.size else None


def _max(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(x.max()) if x.size else None


def _compute_safe(args):
    run_dir, summary_runs, prepared_root = args
    t0 = time.time()
    try:
        r = compute_run(run_dir, summary_runs, prepared_root)
    except Exception as e:                                  # one run never stops the batch
        seq_dir = run_dir.parent
        r = {"dataset": seq_dir.parent.name, "sequence": seq_dir.name, "run": int(run_dir.name.split("_")[1]),
             "status": "error", "reason": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
    r["seconds"] = round(time.time() - t0, 2)
    r["run_dir"] = str(run_dir)
    return r


# --------------------------------------------------------------------------- driver
def find_runs(root: Path, dataset=None, sequence=None, run=None) -> list[Path]:
    out = []
    for d in sorted(root.glob("*/*/run_*")):
        if not d.is_dir() or d.parent.parent.name in ("comp_summary", "comparison"):
            continue
        if dataset and d.parent.parent.name not in dataset:
            continue
        if sequence and d.parent.name not in sequence:
            continue
        if run and int(d.name.split("_")[1]) not in run:
            continue
        out.append(d)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=Path("results/orbslam3"))
    ap.add_argument("--dataset", nargs="*", help="e.g. euroc tum")
    ap.add_argument("--sequence", nargs="*")
    ap.add_argument("--run", nargs="*", type=int)
    ap.add_argument("--force", action="store_true", help="recompute runs that already have comp/metrics.json")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only-successful", action="store_true",
                    help="aggregates: anchor_methods.png and per_sequence_table over successful runs only")
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--prepared-root", type=Path, default=None,
                    help="<root>/<dataset>/<sequence>; default: GT from signals/<dataset>/<sequence>.csv in the repo")
    a = ap.parse_args(argv)
    t0 = time.time()
    root = a.results_root
    runs = find_runs(root, a.dataset, a.sequence, a.run)
    summary_runs = root / "summary_runs.csv"
    todo = [r for r in runs if a.force or not (r / "comp" / "metrics.json").exists()]
    print(f"[comp] {len(runs)} runs selected, {len(todo)} to compute ({len(runs) - len(todo)} up to date)")
    results = []
    if todo:
        with ProcessPoolExecutor(max_workers=max(a.jobs, 1)) as ex:
            for r in ex.map(_compute_safe, [(d, summary_runs, a.prepared_root) for d in todo]):
                results.append(r)
                tag = r["status"] + (f": {r['reason']}" if r["reason"] else "")
                print(f"[comp] {r['dataset']}/{r['sequence']}/run_{r['run']}: {tag}", flush=True)
    for d in runs:
        if d not in todo:
            results.append({"dataset": d.parent.parent.name, "sequence": d.parent.name,
                            "run": int(d.name.split("_")[1]), "status": "up_to_date", "reason": "",
                            "run_dir": str(d)})
    if not a.no_plots:
        plot_runs(root, [Path(r["run_dir"]) for r in results if r["status"] in ("ok", "check_failed")], a.jobs)
    agg = root / "comp_summary"
    agg.mkdir(exist_ok=True)
    status = pd.DataFrame(results).drop(columns=["traceback"], errors="ignore")
    _merge_status(agg / "run_status.csv", status)
    aggregate(root, agg, a.only_successful, plots=not a.no_plots)
    counts = status["status"].value_counts().to_dict()
    print(f"[comp] done in {time.time() - t0:.1f} s: {counts}")
    for reason, g in status[status["status"].isin(["skipped", "error", "check_failed"])].groupby("reason"):
        print(f"[comp]   {len(g)} x {reason}")
    if (status["status"].isin(["error", "check_failed"])).any():
        sys.exit(1)


def _merge_status(path: Path, new: pd.DataFrame):
    """run_status.csv keeps the last status of every run ever processed (up_to_date does not overwrite)."""
    key = ["dataset", "sequence", "run"]
    new = new[new["status"] != "up_to_date"].drop(columns=["run_dir"], errors="ignore")
    if path.exists():
        old = pd.read_csv(path, keep_default_na=False)
        old = old.merge(new[key], on=key, how="left", indicator=True)
        old = old[old["_merge"] == "left_only"].drop(columns="_merge")
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(key).to_csv(path, index=False)


# placeholders, filled in below
def plot_runs(root, run_dirs, jobs):
    pass


def aggregate(root, agg, only_successful, plots=True):
    pass


if __name__ == "__main__":
    main()
