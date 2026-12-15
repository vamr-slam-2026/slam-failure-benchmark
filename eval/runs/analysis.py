"""Per-frame table and run metrics of one run (any system). See eval/POSTPROCESSING.md, sections 2-3."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eval.align import apply_sim3, path_length, relative_error, rotate_quat, running_median, umeyama
from eval.runs.io import Run, Traj, split_events
from eval.runs.refined_eval import refined_eval

MIN_ALIGN = 10            # poses with GT needed to align a map
MED_HALF_WINDOW = 1.0     # s, running median of the per-frame RPE
MIN_PATH_RPE = 1e-3       # m, below this the per-metre RPE is undefined
SCALE_WINDOW = 5.0        # s
SCALE_STEP = 2.5          # s (50 % overlap)
SCALE_MIN_PATH = 0.5      # m
GT_COLS = ["gt_tx", "gt_ty", "gt_tz", "gt_qx", "gt_qy", "gt_qz", "gt_qw"]


# --------------------------------------------------------------------------- alignment per map
def align_groups(xyz, quat, groups, gt_xyz, gt_q, gt_valid, min_n: int = MIN_ALIGN):
    """Sim(3)-align each group (map) on its own. Rows with group < 0 or NaN pose are ignored.
    Returns aligned xyz/quat (NaN where not aligned) and a list of per-group dicts."""
    n = len(xyz)
    out_xyz, out_q = np.full((n, 3), np.nan), np.full((n, 4), np.nan)
    info = []
    has = np.isfinite(xyz).all(1) & (groups >= 0)
    for g in np.unique(groups[has]):
        sel = has & (groups == g)
        fit = sel & gt_valid
        d = {"map_id": int(g), "n_poses": int(sel.sum()), "n_gt": int(fit.sum()), "scale": None,
             "aligned": False}
        if fit.sum() >= min_n:
            R, t, s = umeyama(xyz[fit], gt_xyz[fit])
            out_xyz[sel] = apply_sim3(R, t, s, xyz[sel])
            out_q[sel] = rotate_quat(R, quat[sel])
            d.update(scale=float(s), aligned=True, R=R, t=t)
        info.append(d)
    return out_xyz, out_q, info


def _stats(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"rmse": None, "mean": None, "median": None, "max": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean(x ** 2))), "mean": float(x.mean()), "median": float(np.median(x)),
            "max": float(x.max()), "n": int(x.size)}


def _basic(x) -> dict:
    s = _stats(x)
    s.pop("rmse")
    return s


def ate_summary(err: np.ndarray, groups: np.ndarray, info: list[dict]) -> dict:
    """Largest map (most poses) as headline, per-map stats and pooled RMSE over aligned maps."""
    maps = []
    for d in info:
        m = {k: v for k, v in d.items() if k not in ("R", "t")}
        m.update(_stats(err[groups == d["map_id"]]))
        maps.append(m)
    largest = max(maps, key=lambda m: m["n_poses"]) if maps else None
    pooled = _stats(err)
    return {"largest_map": largest, "maps": maps, "pooled_rmse": pooled["rmse"], "pooled_n": pooled["n"],
            "n_maps": len(maps), "n_maps_aligned": sum(m["aligned"] for m in maps)}


# --------------------------------------------------------------------------- per-frame table
def quat_angle_deg(qa: np.ndarray, qb: np.ndarray) -> np.ndarray:
    """Rotation angle between two quaternions per row (x, y, z, w), degrees; NaN where either is NaN."""
    d = np.abs(np.sum(qa * qb, axis=1)) / (np.linalg.norm(qa, axis=1) * np.linalg.norm(qb, axis=1))
    return np.degrees(2 * np.arccos(np.clip(d, 0, 1)))


def per_frame_traj(tr: Traj | None, n: int):
    xyz, q, m = np.full((n, 3), np.nan), np.full((n, 4), np.nan), np.full(n, -1)
    if tr is not None and len(tr):
        ok = tr.idx >= 0
        xyz[tr.idx[ok]], q[tr.idx[ok]], m[tr.idx[ok]] = tr.xyz[ok], tr.quat[ok], tr.map_id[ok]
    return xyz, q, m


def consecutive_rpe(t, a_xyz, a_q, groups, gt_xyz, gt_q, gt_valid, processed=None):
    """RPE between each valid pose and the previous valid pose (same map, both with GT). A pair spans
    a gap if a processed image lies between the two (images skipped by a stride do not count)."""
    n = len(t)
    cols = {k: np.full(n, np.nan) for k in ("rpe_trans_m", "rpe_rot_deg", "rpe_gap_frames", "rpe_dt_s",
                                            "rpe_trans_mpm", "rpe_rot_dps")}
    spans = np.zeros(n, bool)
    valid = np.isfinite(a_xyz).all(1) & gt_valid
    cum = path_length(np.where(gt_valid[:, None], gt_xyz, np.nan))
    idx = np.flatnonzero(valid)
    pairs = [(j, i) for j, i in zip(idx[:-1], idx[1:]) if groups[j] == groups[i]]
    if pairs:
        j, i = np.array(pairs).T
        tr, rot = relative_error(gt_xyz[j], gt_q[j], gt_xyz[i], gt_q[i], a_xyz[j], a_q[j], a_xyz[i], a_q[i])
        dt = t[i] - t[j]
        path = cum[i] - cum[j]
        cols["rpe_trans_m"][i], cols["rpe_rot_deg"][i] = tr, rot
        cols["rpe_gap_frames"][i], cols["rpe_dt_s"][i] = i - j, dt
        cols["rpe_trans_mpm"][i] = np.where(path >= MIN_PATH_RPE, tr / np.maximum(path, MIN_PATH_RPE), np.nan)
        cols["rpe_rot_dps"][i] = rot / dt
        if processed is None:
            spans[i] = (i - j) > 1
        else:
            cp = np.cumsum(np.asarray(processed, bool))
            spans[i] = (cp[i - 1] - cp[j]) > 0
    cols["rpe_spans_gap"] = spans
    return cols


def windowed_scale(t, xyz, groups, gt_xyz, gt_valid, map_scale: dict):
    """Local scale of the estimate relative to its map's global alignment (1 = consistent)."""
    n = len(t)
    acc = [[] for _ in range(n)]
    ok = np.isfinite(xyz).all(1) & gt_valid & (groups >= 0)
    for g, s_map in map_scale.items():
        sel = np.flatnonzero(ok & (groups == g))
        if sel.size < MIN_ALIGN:
            continue
        start = t[sel[0]]
        while start < t[sel[-1]]:
            w = sel[(t[sel] >= start) & (t[sel] < start + SCALE_WINDOW)]
            if w.size >= MIN_ALIGN and path_length(gt_xyz[w])[-1] >= SCALE_MIN_PATH:
                _, _, s_w = umeyama(xyz[w], gt_xyz[w])
                for k in range(w[0], w[-1] + 1):
                    acc[k].append(s_map / s_w)
            start += SCALE_STEP
    return np.array([np.median(a) if a else np.nan for a in acc])


def build(run: Run, signals: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    f = run.frames
    n = len(f)
    if len(signals) != n:
        raise ValueError(f"sequence signals have {len(signals)} rows for {n} images")
    t = f["timestamp"].to_numpy()
    gt_valid = signals["gt_valid"].astype(bool).to_numpy()
    gt_xyz = signals[GT_COLS[:3]].to_numpy(float)
    gt_q = signals[GT_COLS[3:]].to_numpy(float)

    T = pd.DataFrame({"frame_idx": f["frame_idx"], "timestamp": f["timestamp_text"], "image_file": f["image_file"],
                      "state": f["state"], "map_id_online": f["map_id"], "pose_valid": f["pose_valid"].astype(int),
                      "is_keyframe": f["is_keyframe"].astype(int), "events": f["events"]})

    # final trajectory, aligned per final map
    fx, fq, fm = per_frame_traj(run.final, n)
    T["map_id_final"] = np.where(fm >= 0, fm, np.nan)
    T["in_final"] = (fm >= 0).astype(int)
    a_fx, a_fq, info_f = align_groups(fx, fq, fm, gt_xyz, gt_q, gt_valid)
    T["ate_final_m"] = np.where(gt_valid, np.linalg.norm(a_fx - gt_xyz, axis=1), np.nan)
    T[["al_tx", "al_ty", "al_tz"]] = a_fx

    # keyframes, own alignment
    kx, kq, km = per_frame_traj(run.kf, n)
    a_kx, _, info_k = align_groups(kx, kq, km, gt_xyz, gt_q, gt_valid)
    T["ate_kf_m"] = np.where(gt_valid, np.linalg.norm(a_kx - gt_xyz, axis=1), np.nan)

    # online poses, aligned per online map
    ox = f[["tx", "ty", "tz"]].to_numpy(float)
    oq = f[["qx", "qy", "qz", "qw"]].to_numpy(float)
    om = np.where(f["pose_valid"].to_numpy(), f["map_id"].to_numpy(), -1)
    a_ox, a_oq, info_o = align_groups(ox, oq, om, gt_xyz, gt_q, gt_valid)
    T["ate_online_m"] = np.where(gt_valid, np.linalg.norm(a_ox - gt_xyz, axis=1), np.nan)
    T["online_final_diff_m"] = np.linalg.norm(a_ox - a_fx, axis=1)

    # refined poses (mono_tum --refine), aligned per final map like traj_final. Tracking error: aligned
    # online pose (what tracking returned) vs aligned refined pose (same frame against the final map).
    rm, info_r = None, None
    if run.refined is not None:
        rx, rq, rm = per_frame_traj(run.refined, n)
        a_rx, a_rq, info_r = align_groups(rx, rq, rm, gt_xyz, gt_q, gt_valid)
        T["in_refined"] = (rm >= 0).astype(int)
        T["ate_refined_m"] = np.where(gt_valid, np.linalg.norm(a_rx - gt_xyz, axis=1), np.nan)
        T["tracking_error_m"] = np.linalg.norm(a_ox - a_rx, axis=1)
        T["tracking_error_deg"] = quat_angle_deg(a_oq, a_rq)

    # consecutive RPE on the aligned final trajectory
    for k, v in consecutive_rpe(t, a_fx, a_fq, fm, gt_xyz, gt_q, gt_valid, f["processed"].to_numpy()).items():
        T[k] = v
    T["rpe_spans_gap"] = T["rpe_spans_gap"].astype(int)
    T["rpe_trans_mpm_med"] = running_median(T["rpe_trans_mpm"].to_numpy(), t, MED_HALF_WINDOW)
    T["rpe_rot_dps_med"] = running_median(T["rpe_rot_dps"].to_numpy(), t, MED_HALF_WINDOW)
    med_t, med_r = np.nanmedian(T["rpe_trans_mpm"]) if T["rpe_trans_mpm"].notna().any() else np.nan, \
        np.nanmedian(T["rpe_rot_dps"]) if T["rpe_rot_dps"].notna().any() else np.nan
    T["rpe_ratio"] = np.fmax(T["rpe_trans_mpm"] / med_t, T["rpe_rot_dps"] / med_r)

    # windowed scale
    scales = {d["map_id"]: d["scale"] for d in info_f if d["aligned"]}
    T["scale_t"] = windowed_scale(t, fx, fm, gt_xyz, gt_valid, scales)

    for c in ("n_features", "n_matches", "n_inliers", "f2f_method", "n_matches_f2f", "n_inliers_f2f",
              "track_time_ms"):
        T[c] = f[c]
    sig = signals.drop(columns=[c for c in ("frame_idx", "timestamp", "image_file", *GT_COLS[3:]) if c in signals])
    T = pd.concat([T, sig.reset_index(drop=True)], axis=1)
    # after the ORB-SLAM3 columns: processed flag (0 = image skipped by stride/subsample), system extras
    T["processed"] = f["processed"].astype(int).to_numpy()
    for c in run.extra_columns:
        if c not in T:
            T[c] = f[c].to_numpy()

    metrics = run_metrics(run, T, a_fx, fm, gt_xyz, gt_q, a_fq, gt_valid, info_f, info_k, info_o, km, om,
                          info_r, rm)
    if run.refined is not None:     # like-for-like comparison of refined poses and keyframes
        metrics["refined_eval"] = refined_eval(t, gt_xyz, gt_q, gt_valid, (kx, kq, km), (fx, fq, fm), (rx, rq, rm),
                                               (ox, oq, om), info_k, info_f, info_o)
    return T, metrics


# --------------------------------------------------------------------------- run metrics
def delta_rpe(t, a_xyz, a_q, groups, gt_xyz, gt_q, gt_valid, delta: float, by: str):
    """RPE over pairs `delta` apart (by='time' [s] or 'path' [m of GT path]), same map. Pairs whose
    actual separation exceeds 1.5 x delta (gaps) are skipped."""
    ok = np.isfinite(a_xyz).all(1) & gt_valid & (groups >= 0)
    cum = path_length(np.where(gt_valid[:, None], gt_xyz, np.nan))  # GT path along all frames
    I, J = [], []
    for g in np.unique(groups[ok]):
        sel = np.flatnonzero(ok & (groups == g))
        key = t[sel] if by == "time" else cum[sel]
        k = np.searchsorted(key, key + delta, side="left")
        good = (k < sel.size)
        kk = np.clip(k, 0, sel.size - 1)
        good &= (key[kk] - key) <= 1.5 * delta
        I.extend(sel[good])
        J.extend(sel[kk[good]])
    if not I:
        return None
    I, J = np.array(I), np.array(J)
    tr, rot = relative_error(gt_xyz[I], gt_q[I], gt_xyz[J], gt_q[J], a_xyz[I], a_q[I], a_xyz[J], a_q[J])
    if by == "time":
        path = cum[J] - cum[I]
        dt = t[J] - t[I]
        return {"trans_mpm": _basic(np.where(path >= MIN_PATH_RPE, tr / np.maximum(path, MIN_PATH_RPE), np.nan)),
                "rot_dps": _basic(rot / dt)}
    return {"trans_m": _basic(tr), "rot_deg": _basic(rot)}


def run_metrics(run, T, a_fx, fm, gt_xyz, gt_q, a_fq, gt_valid, info_f, info_k, info_o, km, om,
                info_r=None, rm=None) -> dict:
    n = len(T)
    t = run.frames["timestamp"].to_numpy()
    ate = {"final": ate_summary(T["ate_final_m"].to_numpy(), fm, info_f),
           "kf": ate_summary(T["ate_kf_m"].to_numpy(), km, info_k),
           "online": ate_summary(T["ate_online_m"].to_numpy(), om, info_o)}
    extra = {}
    if info_r is not None:
        ate["refined"] = ate_summary(T["ate_refined_m"].to_numpy(), rm, info_r)
        extra["tracking_error"] = {"trans_m": _basic(T["tracking_error_m"]), "rot_deg": _basic(T["tracking_error_deg"])}
    largest = ate["final"]["largest_map"]
    init = T.index[T["events"].str.contains("init_done", regex=False)]
    counts = {k: 0 for k in ("recently_lost", "tracking_lost", "new_map", "loop_closure", "map_merge", "reset",
                             "init_done", "relocalized")}
    for s in T["events"]:
        for name, detail in split_events(s):     # system-specific events are counted too
            counts[name] = counts.get(name, 0) + (int(detail) if detail.isdigit() else 1)
    sc = T["scale_t"].to_numpy()
    sc = sc[np.isfinite(sc)]
    in_largest = (fm == largest["map_id"]) if largest else np.zeros(n, bool)
    return {
        "evaluated": {"headline": "final", "alignment": "sim3 per final map", "min_poses_per_map": MIN_ALIGN,
                      "online_gauge": run.online_gauge},
        "ok": bool(largest and largest["aligned"]),
        "ate": ate,
        "coverage": {
            "n_images": n,
            "processed": float(T["processed"].mean()),
            "online_valid": float(T["pose_valid"].mean()),
            "final": float(T["in_final"].mean()),
            "largest_final_map": float(in_largest.mean()),
            "gt": float(gt_valid.mean()),
            "init_frame": int(T.loc[init[0], "frame_idx"]) if len(init) else None,
            "init_time_s": float(t[init[0]] - t[0]) if len(init) else None,
        },
        "rpe_consecutive": {"trans_mpm": _basic(T["rpe_trans_mpm"]), "rot_dps": _basic(T["rpe_rot_dps"]),
                            "n_spanning_gaps": int(T["rpe_spans_gap"].sum())},
        "rpe_1s": delta_rpe(t, a_fx, a_fq, fm, gt_xyz, gt_q, gt_valid, 1.0, "time"),
        "rpe_1m": delta_rpe(t, a_fx, a_fq, fm, gt_xyz, gt_q, gt_valid, 1.0, "path"),
        "scale_drift": {"min": float(sc.min()), "max": float(sc.max()), "max_over_min": float(sc.max() / sc.min())}
        if sc.size else None,
        "counts": counts | {"maps_final": ate["final"]["n_maps"], "keyframes": int(T["is_keyframe"].sum())},
        "meta": {k: v for k, v in run.meta.items() if k not in ("argv",)},
    } | extra


def load_signals(prepared: Path | None, signals_csv: Path | None, n_frames: int) -> pd.DataFrame:
    """Sequence signals: explicit CSV, <prepared>/sequence_signals.csv, or GT-only computed on the fly."""
    from eval.sequence_signals import compute
    for p in (signals_csv, prepared / "sequence_signals.csv" if prepared else None):
        if p is not None and Path(p).exists():
            return pd.read_csv(p, dtype={"timestamp": str})
    if prepared is None:
        raise FileNotFoundError("no sequence signals: give --signals or --prepared")
    return compute(prepared, images=False)
