"""Keyframe poses vs refined all-frame poses, per ORB-SLAM3 run: per-frame table, metrics, figures,
and aggregates over all runs. See eval/POSTPROCESSING.md, section "Refined vs keyframes: comp/".

    python -m eval.comp_refined_vs_kf [--results-root results/orbslam3] [--dataset tum] [--sequence fr2_desk]
        [--run 3] [--force] [--jobs 8] [--only-successful] [--no-plots] [--prepared-root DIR]

Per run (results/orbslam3/<dataset>/<sequence>/run_<n>/comp/):
    frames_comp.csv, metrics.json, comp_<sequence>_run<n>.png, traj_<sequence>_run<n>.png
Aggregates (results/orbslam3/comp_summary/):
    comp_all_runs.csv, run_status.csv, headline.json, scatter_kf_vs_refined.png, anchor_methods.png, excess_error_cdf.png,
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

from eval.run_format import raw_dir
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
    raw = raw_dir(run_dir)                                  # raw output of the run: run_<n>/out/
    st = {}
    if (raw / "status.txt").exists():
        st = dict(l.split("=", 1) for l in (raw / "status.txt").read_text().splitlines() if "=" in l)
    if st.get("status") == "failed":
        return ids | {"status": "skipped",
                      "reason": f"run aborted (status.txt: status=failed, exit_code={st.get('exit_code')})"}
    if not (raw / "traj_final.txt").exists() or (raw / "traj_final.txt").stat().st_size == 0:
        return ids | {"status": "skipped",
                      "reason": f"never initialised (empty traj_final.txt, status.txt: status={st.get('status')})"}
    if not (raw / "traj_refined.txt").exists():
        return ids | {"status": "skipped", "reason": "no traj_refined.txt"}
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


# --------------------------------------------------------------------------- per run: figures
STATE_COL = {"OK": "#4caf50", "RECENTLY_LOST": "#ff9800", "LOST": "#e53935", "NOT_INITIALIZED": "#9e9e9e",
             "NO_IMAGES_YET": "#9e9e9e"}
REFINE_COL = {"ok": "#2e7d32", "one_sided": "#9ccc65", "cross_map": "#1e88e5", "failed": "#e53935",
              "skipped": "#bdbdbd"}
SKIPPED_GREY = "#9e9e9e"


def _map_colours(maps):
    import matplotlib
    cyc = matplotlib.colormaps["tab10"].colors
    return {e["map_id"]: (SKIPPED_GREY if e["skipped"] else cyc[i % len(cyc)]) for i, e in enumerate(maps)}


def sequence_limits(run_dirs: list[Path]) -> dict:
    """y limits shared by all runs of one sequence: median over the runs of each run's 99th percentile
    (pooling all frames would let one broken run flatten every other run of a bimodal sequence)."""
    per = {"trans": [], "rot": [], "excess": []}
    cols = {"trans": ["err_refined_t_m", "err_kf_t_m", "err_online_abs_t_m"],
            "rot": ["err_refined_r_deg", "err_kf_r_deg", "err_online_abs_r_deg"], "excess": ["excess_t_m"]}
    for d in run_dirs:
        p = d / "comp" / "frames_comp.csv"
        if not p.exists():
            continue
        T = pd.read_csv(p, usecols=sum(cols.values(), []))
        for k, c in cols.items():
            x = np.abs(T[c].to_numpy(float).ravel())
            x = x[np.isfinite(x)]
            if x.size:
                per[k].append(float(np.percentile(x, 99)))
    floor = {"trans": 0.01, "rot": 0.5, "excess": 1.5 * EXCESS_REF_M}
    return {k: max(float(np.median(v)) * 1.1, floor[k]) if v else floor[k] for k, v in per.items()}


def _per_map(ax, x, y, mid, colours, **kw):
    """One line per map: never connected across maps."""
    for m_, c in colours.items():
        if c == SKIPPED_GREY:
            continue
        yy = np.where(mid == m_, y, np.nan)
        if np.isfinite(yy).any():
            ax.plot(x, yy, color=c, **kw)


def _clip_marks(ax, x, y, top, bottom=None):
    over = np.isfinite(y) & (y > top)
    if over.any():
        ax.plot(x[over], np.full(over.sum(), top), "^", ms=3, color="#d81b60", clip_on=False, zorder=5)
    if bottom is not None:
        under = np.isfinite(y) & (y < bottom)
        if under.any():
            ax.plot(x[under], np.full(under.sum(), bottom), "v", ms=3, color="#d81b60", clip_on=False, zorder=5)


def _strip(ax, x, rows: list[tuple[str, list]]):
    """Colour bands, one row per (label, colours per frame)."""
    from matplotlib.colors import to_rgba
    img = np.ones((len(rows), len(x), 4))
    for i, (_, cols) in enumerate(rows):
        img[i] = [to_rgba(c) if c else (1, 1, 1, 0) for c in cols]
    ax.imshow(img, aspect="auto", interpolation="nearest", extent=(x[0] - 0.5, x[-1] + 0.5, len(rows), 0))
    ax.set_yticks(np.arange(len(rows)) + 0.5, [r[0] for r in rows], fontsize=7)


def plot_run(run_dir: Path, lim: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out = run_dir / "comp"
    T = pd.read_csv(out / "frames_comp.csv", keep_default_na=False, na_values=[""])
    m = json.loads((out / "metrics.json").read_text())
    x = T["frame_idx"].to_numpy()
    mid = T["map_id"].to_numpy(float)
    colours = _map_colours(m["maps"])
    is_kf = T["is_kf"].to_numpy() == 1

    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(5, 2, width_ratios=[3.6, 1], height_ratios=[3, 1.3, 1.6, 0.8, 1.1],
                          hspace=0.32, wspace=0.14, top=0.94, bottom=0.05, left=0.05, right=0.98)
    axA = fig.add_subplot(gs[0, 0])
    axR = fig.add_subplot(gs[1, 0], sharex=axA)
    axB = fig.add_subplot(gs[2, 0], sharex=axA)
    axC = fig.add_subplot(gs[3, 0], sharex=axA)
    axC2 = fig.add_subplot(gs[4, 0], sharex=axA)
    axD = fig.add_subplot(gs[0:2, 1])
    axT = fig.add_subplot(gs[2:5, 1])
    axT.axis("off")

    # skipped maps: grey spans
    for e in m["maps"]:
        if e["skipped"]:
            sel = x[mid == e["map_id"]]
            if sel.size:
                for ax in (axA, axR, axB):
                    ax.axvspan(sel.min(), sel.max(), color=SKIPPED_GREY, alpha=0.2, lw=0)
                axA.text((sel.min() + sel.max()) / 2, lim["trans"] * 0.97, f"map {e['map_id']}\nskipped",
                         ha="center", va="top", fontsize=6, color="#616161")

    # A: translation error
    lo, hi = T["kf_band_lo_m"].to_numpy(float), T["kf_band_hi_m"].to_numpy(float)
    for m_, c in colours.items():
        sel = mid == m_
        if c != SKIPPED_GREY and sel.any():
            axA.fill_between(x, np.where(sel, lo, np.nan), np.where(sel, hi, np.nan), color=c, alpha=0.18, lw=0)
    _per_map(axA, x, T["err_online_abs_t_m"].to_numpy(float), mid, colours, lw=0.5, alpha=0.35, ls=":")
    _per_map(axA, x, T["err_refined_t_m"].to_numpy(float), mid, colours, lw=0.8)
    for m_, c in colours.items():
        sel = is_kf & (mid == m_)
        axA.scatter(x[sel], T["err_kf_t_m"].to_numpy(float)[sel], s=12, color=c, edgecolor="k", lw=0.4, zorder=4)
    for col in ("err_refined_t_m", "err_kf_t_m", "err_online_abs_t_m"):
        _clip_marks(axA, x, T[col].to_numpy(float), lim["trans"])
    axA.set_ylim(0, lim["trans"])
    axA.set_ylabel("translation error [m]")
    axA.legend(handles=[plt.Line2D([], [], color="k", lw=0.8, label="refined (all frames)"),
                        plt.Line2D([], [], color="k", marker="o", ls="", ms=4, label="keyframe"),
                        Patch(color="k", alpha=0.18, label="band between bracketing KF errors"),
                        plt.Line2D([], [], color="k", lw=0.5, ls=":", alpha=0.5,
                                   label="online (abs., incl. drift later removed)"),
                        plt.Line2D([], [], color="#d81b60", marker="^", ls="", ms=4, label="clipped")],
               loc="upper left", fontsize=7, ncol=5, framealpha=0.8)
    axA.set_title("A  error vs GT (one Sim(3) per map, fitted on its keyframes)", loc="left", fontsize=9)

    # A': rotation error
    _per_map(axR, x, T["err_online_abs_r_deg"].to_numpy(float), mid, colours, lw=0.5, alpha=0.35, ls=":")
    _per_map(axR, x, T["err_refined_r_deg"].to_numpy(float), mid, colours, lw=0.7)
    for m_, c in colours.items():
        sel = is_kf & (mid == m_)
        axR.scatter(x[sel], T["err_kf_r_deg"].to_numpy(float)[sel], s=8, color=c, edgecolor="k", lw=0.3, zorder=4)
    for col in ("err_refined_r_deg", "err_kf_r_deg", "err_online_abs_r_deg"):
        _clip_marks(axR, x, T[col].to_numpy(float), lim["rot"])
    axR.set_ylim(0, lim["rot"])
    axR.set_ylabel("rotation [deg]")

    # B: excess error
    exc = T["excess_t_m"].to_numpy(float)
    for m_, c in colours.items():
        sel = (mid == m_) & np.isfinite(exc)
        if c != SKIPPED_GREY and sel.any():
            axB.scatter(x[sel], exc[sel], s=2, color=c, lw=0)
    axB.axhline(0, color="k", lw=0.6)
    for v in (EXCESS_REF_M, -EXCESS_REF_M):
        axB.axhline(v, color="k", lw=0.5, ls="--", alpha=0.6)
    _clip_marks(axB, x, exc, lim["excess"], -lim["excess"])
    axB.set_ylim(-lim["excess"], lim["excess"])
    axB.set_ylabel("excess [m]")
    axB.set_title("B  refined error minus error interpolated between the bracketing keyframes (dashed: +-1 cm)",
                  loc="left", fontsize=9)

    # C: context
    map_c = [colours.get(int(v)) if np.isfinite(v) and int(v) in colours else None for v in mid]
    st_c = [STATE_COL.get(s_, "#8e24aa") if s_ else None for s_ in T["state"].fillna("")]
    rf_c = [REFINE_COL.get(s_) for s_ in T["refine_status"].fillna("")]
    _strip(axC, x, [("map", map_c), ("state", st_c), ("refine", rf_c)])
    axC.set_title("C  context", loc="left", fontsize=9)
    axC2.plot(x, T["refine_n_inliers"].to_numpy(float), color="#455a64", lw=0.6)
    axC2.set_ylabel("refine inliers", fontsize=8)
    ax2 = axC2.twinx()
    ax2.plot(x, T["dt_prev_kf_s"].to_numpy(float), color="#ef6c00", lw=0.6)
    ax2.set_ylabel("t since KF [s]", fontsize=8, color="#ef6c00")
    axC2.set_xlabel("frame index")
    for ax in (axA, axR, axB, axC):
        plt.setp(ax.get_xticklabels(), visible=False)
    axC2.set_xlim(x[0], x[-1])

    # D: CDFs (all aligned maps)
    nonkf = ~is_kf
    for lab, v, c in [("keyframes", T.loc[is_kf, "err_kf_t_m"], "k"),
                      ("refined non-KF", T.loc[nonkf, "err_refined_t_m"], "#1e88e5"),
                      ("online (abs.)", T["err_online_abs_t_m"], "#9e9e9e"),
                      ("interpolated non-KF", T.loc[nonkf, "err_interp_t_m"], "#ef6c00")]:
        v = np.sort(v.to_numpy(float)[np.isfinite(v.to_numpy(float))])
        if v.size:
            axD.plot(v, np.arange(1, v.size + 1) / v.size, color=c, lw=1.2, label=f"{lab} (n={v.size})")
    axD.set_xlim(0, lim["trans"])
    axD.set_ylim(0, 1)
    axD.set_xlabel("translation error [m]")
    axD.set_title("D  CDF of the error", loc="left", fontsize=9)
    axD.legend(fontsize=7, loc="lower right")
    axD.grid(alpha=0.3)

    f = lambda v, d=4: "n/a" if v is None else f"{v:.{d}f}"
    cov, ex = m["coverage"], m["excess"]
    lines = [f"largest map {m['maps'][[e['largest'] for e in m['maps']].index(True)]['map_id']}"
             f"  ({m['n_maps_aligned']}/{m['n_maps']} maps aligned)",
             f"ATE kf           {f(m['sa_ate_kf_rmse'])} m",
             f"ATE refined nonKF {f(m['sa_ate_refined_nonkf_rmse'])} m",
             f"ratio            {f(m['ratio_refined_nonkf_vs_kf'], 3)}",
             f"anchored refined {f(m['anch_refined_trans_rmse'])} m / {f(m['anch_refined_rot_rmse'], 2)} deg",
             f"excess median / p95  {f(ex['median_m'])} / {f(ex['p95_m'])} m",
             f"<= upper KF error  {ex['band']['at_or_below_upper']:.0%}",
             f"  below {ex['band']['below']:.0%} / inside {ex['band']['inside']:.0%} / above {ex['band']['above']:.0%}",
             f"coverage: largest map {cov['largest_map']:.0%}",
             f"  refined {cov['refined']:.0%}, online {cov['online']:.0%}",
             f"max refined error, this run: {f(m['max_err_refined_t_m'], 3)} m"
             + ("  CLIPPED" if (m['max_err_refined_t_m'] or 0) > lim["trans"] else ""),
             f"success {m['success']}, dynamic {m['dynamic']}",
             f"kf_map_differs {m['kf_map_differs']}",
             "skipped maps: " + (", ".join(f"{e['map_id']} ({e['reason']})" for e in m["maps"] if e["skipped"]) or "none"),
             f"y-limits (sequence: median of run p99):",
             f"  {lim['trans']:.3f} m, {lim['rot']:.2f} deg, excess {lim['excess']:.3f} m"]
    axT.text(0, 0.88, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=7,
             bbox=dict(boxstyle="round", fc="#fafafa", ec="#bdbdbd"))
    fig.suptitle(f"orbslam3 · {m['dataset']}/{m['sequence']} · run {m['run']} · keyframes vs refined poses",
                 fontsize=12, x=0.05, y=0.985, ha="left")
    fig.savefig(out / f"comp_{m['sequence']}_run{m['run']}.png", dpi=100)
    plt.close(fig)
    plot_traj(T, m, out / f"traj_{m['sequence']}_run{m['run']}.png")


def plot_traj(T: pd.DataFrame, m: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = _map_colours(m["maps"])
    mid = T["map_id"].to_numpy(float)
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(T["gt_x"], T["gt_y"], color="#bdbdbd", lw=2.5, label="GT (frames of aligned maps)", zorder=1)
    for m_, c in colours.items():
        if c == SKIPPED_GREY:
            continue
        sel = mid == m_
        ax.plot(np.where(sel, T["refined_x"], np.nan), np.where(sel, T["refined_y"], np.nan), color=c, lw=0.8,
                label=f"refined, map {m_}", zorder=2)
        k = sel & (T["is_kf"].to_numpy() == 1)
        ax.scatter(T.loc[k, "kf_x"], T.loc[k, "kf_y"], s=10, color=c, edgecolor="k", lw=0.3, zorder=3)
    sk = [e["map_id"] for e in m["maps"] if e["skipped"]]
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("x [m] (GT frame)")
    ax.set_ylabel("y [m]")
    ax.set_title(f"{m['dataset']}/{m['sequence']} run {m['run']}: top view, keyframes as dots"
                 + (f"\nnot shown (not alignable): maps {sk}" if sk else ""), fontsize=9)
    ax.legend(fontsize=7, loc="best")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _plot_safe(args):
    run_dir, lim = args
    try:
        plot_run(run_dir, lim)
        return None
    except Exception as e:
        return f"{run_dir}: plot failed: {type(e).__name__}: {e}"


def plot_runs(root: Path, run_dirs: list[Path], jobs: int) -> None:
    """Re-plot every run of the sequences touched (so all runs of a sequence share the y limits)."""
    seqs = sorted({(d.parent.parent.name, d.parent.name) for d in run_dirs})
    tasks = []
    for ds, seq in seqs:
        sib = [d for d in sorted((root / ds / seq).glob("run_*")) if (d / "comp" / "frames_comp.csv").exists()]
        lim = sequence_limits(sib)
        tasks += [(d, lim) for d in sib]
    if not tasks:
        return
    with ProcessPoolExecutor(max_workers=max(jobs, 1)) as ex:
        for err in ex.map(_plot_safe, tasks):
            if err:
                print(f"[comp] {err}", flush=True)
    print(f"[comp] plotted {len(tasks)} runs of {len(seqs)} sequences", flush=True)


# --------------------------------------------------------------------------- aggregates
def collect(root: Path) -> pd.DataFrame:
    rows = []
    for mp in sorted(root.glob("*/*/run_*/comp/metrics.json")):
        m = json.loads(mp.read_text())
        flat = {k: v for k, v in m.items() if k not in ("maps", "check", "coverage", "excess")}
        flat |= {f"coverage_{k}": v for k, v in m["coverage"].items()}
        flat |= {"excess_median_m": m["excess"]["median_m"], "excess_p95_m": m["excess"]["p95_m"],
                 "excess_n": m["excess"]["n"]}
        flat |= {f"kf_band_{k}": v for k, v in m["excess"]["band"].items() if k != "n"}
        flat["n_maps_skipped"] = sum(e["skipped"] for e in m["maps"])
        flat["check_per_frame_ok"] = m["check"]["per_frame"]["ok"]
        flat["check_summary_ok"] = m["check"]["summary"]["ok"]
        flat["run_dir"] = str(mp.parent.parent)
        rows.append(flat)
    R = pd.DataFrame(rows)
    if not R.empty:
        R["within_20pct"] = (R["ratio_refined_nonkf_vs_kf"] - 1).abs() <= 0.2
    return R


def headline(R: pd.DataFrame) -> dict:
    out = {}
    S = R[R["success"]]
    for name, g in (("all", S), ("static", S[~S["dynamic"]]), ("dynamic", S[S["dynamic"]])):
        r = g["ratio_refined_nonkf_vs_kf"].dropna()
        out[name] = {"n_runs": int(len(r)), "median_ratio": float(r.median()) if len(r) else None,
                     "share_within_20pct": float(((r - 1).abs() <= 0.2).mean()) if len(r) else None,
                     "median_at_or_below_upper_kf": float(g["kf_band_at_or_below_upper"].median()) if len(g) else None}
    return out


def per_sequence(R: pd.DataFrame, only_successful: bool) -> pd.DataFrame:
    rows = []
    for (ds, seq), g in R.groupby(["dataset", "sequence"], sort=True):
        ok = g[g["success"]]
        src = ok if only_successful else g
        med = lambda c: float(src[c].median()) if src[c].notna().any() else np.nan
        rows.append({"dataset": ds, "sequence": seq, "dynamic": bool(g["dynamic"].iloc[0]), "n_runs": len(g),
                     "n_successful": len(ok), "ratio_refined_nonkf_vs_kf": med("ratio_refined_nonkf_vs_kf"),
                     "share_runs_within_20pct": float(src["within_20pct"].mean()) if len(src) else np.nan,
                     "kf_band_at_or_below_upper": med("kf_band_at_or_below_upper"),
                     "sa_ate_kf_rmse": med("sa_ate_kf_rmse"), "sa_ate_refined_nonkf_rmse": med("sa_ate_refined_nonkf_rmse"),
                     "anch_refined_trans_rmse": med("anch_refined_trans_rmse"),
                     "excess_median_m": med("excess_median_m"), "excess_p95_m": med("excess_p95_m")})
    return pd.DataFrame(rows)


def _md(P: pd.DataFrame, hl: dict, only_successful: bool) -> str:
    f = lambda v, d=3: "" if v is None or (isinstance(v, float) and np.isnan(v)) else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
    lines = ["# Refined vs keyframes, per sequence (ORB-SLAM3)", "",
             f"Median over {'successful runs (largest final map covers >= 50 % of the images)' if only_successful else 'all runs'}."
             " ratio = sa_ate_refined_nonkf_rmse / sa_ate_kf_rmse (one Sim(3) fitted on the keyframes of the largest"
             " map; ~1 or below: non-keyframe poses as accurate as the keyframes). kf_band_at_or_below_upper: share of"
             " non-keyframes whose refined error is at most the higher error of their two bracketing keyframes."
             " See eval/POSTPROCESSING.md.", "",
             "Headline (successful runs): " + "; ".join(
                 f"{k}: median ratio {f(v['median_ratio'])}, within +-20 % {f(v['share_within_20pct'], 2)} (n={v['n_runs']})"
                 for k, v in hl.items()), ""]
    cols = list(P.columns)
    lines += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in P.iterrows():
        lines.append("| " + " | ".join(f(r[c], 4 if "rmse" in c or "excess" in c else 3) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def aggregate(root: Path, agg: Path, only_successful: bool, plots: bool = True) -> None:
    R = collect(root)
    if R.empty:
        print("[comp] no comp/metrics.json found, no aggregates")
        return
    R.to_csv(agg / "comp_all_runs.csv", index=False, float_format="%.6g")
    P = per_sequence(R, only_successful)
    P.to_csv(agg / "per_sequence_table.csv", index=False, float_format="%.6g")
    hl = headline(R)
    (agg / "per_sequence_table.md").write_text(_md(P, hl, only_successful))
    (agg / "headline.json").write_text(json.dumps(_clean(hl), indent=2))
    for k, v in hl.items():
        print(f"[comp] {k:8s} successful runs {v['n_runs']:3d}: median ratio {v['median_ratio']}, "
              f"within +-20 % {v['share_within_20pct']}")
    if plots:
        _plot_scatter(R, agg / "scatter_kf_vs_refined.png")
        _plot_anchor(R[R["success"]] if only_successful else R, agg / "anchor_methods.png", only_successful)
        _plot_excess_cdf(R[R["success"]], agg / "excess_error_cdf.png")


DS_COL = {"euroc": "#1e88e5", "tum": "#e53935"}


def _plot_scatter(R: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7.5, 7))
    v = R[["sa_ate_kf_rmse", "sa_ate_refined_nonkf_rmse"]].to_numpy(float)
    v = v[np.isfinite(v).all(1) & (v > 0).all(1)]
    lo, hi = v.min() / 1.5, v.max() * 1.5
    xx = np.geomspace(lo, hi, 50)
    ax.fill_between(xx, 0.8 * xx, 1.2 * xx, color="#9e9e9e", alpha=0.2, lw=0, label="+-20 %")
    ax.plot(xx, xx, color="k", lw=0.8, label="y = x")
    bad = R[~R["success"]]
    ax.scatter(bad["sa_ate_kf_rmse"], bad["sa_ate_refined_nonkf_rmse"], s=14, color="#bdbdbd", marker="x",
               label=f"not successful (n={len(bad)})")
    for ds, c in DS_COL.items():
        for dyn, mk in ((False, "o"), (True, "^")):
            g = R[R["success"] & (R["dataset"] == ds) & (R["dynamic"] == dyn)]
            if len(g):
                ax.scatter(g["sa_ate_kf_rmse"], g["sa_ate_refined_nonkf_rmse"], s=18, color=c, marker=mk,
                           edgecolor="k", lw=0.3, alpha=0.85, label=f"{ds} {'dynamic' if dyn else 'static'} (n={len(g)})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    ax.set_xlabel("ATE keyframes [m] (sa_ate_kf_rmse)")
    ax.set_ylabel("ATE refined non-keyframes [m] (sa_ate_refined_nonkf_rmse)")
    ax.set_title("One Sim(3) on the keyframes of the largest map, per run", fontsize=10)
    ax.legend(fontsize=7, loc="upper left")
    ax.grid(alpha=0.3, which="both")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_anchor(R: pd.DataFrame, path: Path, only_successful: bool) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meths = ["refined", "final", "online", "interp"]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    for ax, (q, unit) in zip(axs, (("trans", "m"), ("rot", "deg"))):
        data, pos, cols = [], [], []
        for i, mth in enumerate(meths):
            for j, (ds, c) in enumerate(DS_COL.items()):
                v = R.loc[R["dataset"] == ds, f"anch_{mth}_{q}_rmse"].to_numpy(float)
                data.append(v[np.isfinite(v) & (v > 0)])
                pos.append(i * 3 + j)
                cols.append(c)
        bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, showfliers=True,
                        flierprops=dict(ms=2, alpha=0.5))
        for b, c in zip(bp["boxes"], cols):
            b.set_facecolor(c)
            b.set_alpha(0.55)
        ax.set_xticks([i * 3 + 0.5 for i in range(len(meths))], meths)
        ax.set_yscale("log")
        ax.set_ylabel(f"RMSE [{unit}]")
        ax.set_title(f"anchored on the nearest keyframe: {'translation' if q == 'trans' else 'rotation'}", fontsize=10)
        ax.grid(alpha=0.3, axis="y", which="both")
    axs[0].legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c, alpha=0.55) for c in DS_COL.values()],
                  labels=list(DS_COL), fontsize=8)
    fig.suptitle(f"Non-keyframe pose error relative to its keyframe, per run "
                 f"({'successful runs' if only_successful else 'all runs'}, common frame set)", fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def _plot_excess_cdf(R: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pools = {False: [], True: []}
    for _, r in R.iterrows():
        p = Path(r["run_dir"]) / "comp" / "frames_comp.csv"
        if p.exists():
            e = pd.read_csv(p, usecols=["excess_t_m"])["excess_t_m"].to_numpy(float)
            pools[bool(r["dynamic"])].append(e[np.isfinite(e)])
    fig, ax = plt.subplots(figsize=(8, 5))
    for dyn, c in ((False, "#1e88e5"), (True, "#e53935")):
        if not pools[dyn]:
            continue
        v = np.sort(np.concatenate(pools[dyn]))
        ax.plot(v, np.arange(1, v.size + 1) / v.size, color=c, lw=1.4,
                label=f"{'dynamic' if dyn else 'static'}: n={v.size}, median {np.median(v) * 100:.2f} cm, "
                      f"|excess| <= 1 cm {np.mean(np.abs(v) <= EXCESS_REF_M):.0%}")
    for x_ in (-EXCESS_REF_M, 0, EXCESS_REF_M):
        ax.axvline(x_, color="k", lw=0.8 if x_ == 0 else 0.5, ls="-" if x_ == 0 else "--")
    ax.set_xlim(-0.05, 0.05)
    ax.set_ylim(0, 1)
    ax.set_xlabel("excess error [m]: refined error minus the error interpolated between the bracketing keyframes")
    ax.set_ylabel("CDF")
    ax.set_title("All non-keyframes of successful runs (all aligned maps); dashed: +-1 cm", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(alpha=0.3)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
