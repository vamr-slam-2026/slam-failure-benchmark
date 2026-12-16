"""Windowed scale drift of one run (eval/POSTPROCESSING.md, section 5, "Scale drift").

Windows of WINDOW_S seconds (WINDOW_BY_SEQUENCE overrides it per sequence) with 60 % overlap on the image
timestamps. A window never spans a frame without a pose or a map boundary: the poses are first cut into segments
(consecutive frames with a pose in the same map) and the windows are laid out inside each segment, the last one cut
at the segment end. The online poses are also cut at map_merge and loop_closure events: both move the active map by
a Sim(3), so the online poses before and after are not in one frame although the map id does not change. The
correction reaches the online poses 0-2 frames after the logged event (loop closing runs in its own thread), so the
cut is placed at the largest online pose step among the event frame and the BREAK_SEARCH frames after it.

Per window: Sim(3) (Umeyama, positions) estimate -> GT on the poses with GT, scale s_k (GT = s_k * R * est + t,
so s_k > s_map means the estimate is locally smaller than on average in its map). r_k = s_k / s_map, s_map =
scale of the map's global Sim(3) fitted on its keyframes <-> GT (the alignment of the figures; fitted on all poses
for the systems of common.ALIGN_ON, DPV-SLAM).

  refined poses: segments and s_map by their final map (merged or not).
  online poses:  segments by their online map; s_map of the final map that the online map's frames end up in
                 (majority of the frames with a refined pose). For a map that was never merged this is the map
                 itself; an online map merged into another one keeps its pre-merge scale, so it shows as a step.

A window is valid if it has >= MIN_POSES poses with GT, a GT path >= MIN_PATH_M, an aligned final map and an
estimate that moves: its path, in metres via s_map, at least MIN_EST_FRAC of the GT path (else static_estimate:
a collapsed map, r_k of 10-100 that is not a scale drift).
Per run: S_run = p95 of |log2 r_k| over the valid refined windows (traj_final for runs without refined poses).

Writes <run>/eval/scale_windows.csv and scale_drift.json (next to frames_eval.csv). Does not touch metrics.json or
frames_eval.csv (the older per-frame column scale_t stays as it is).
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from eval.align import path_length, umeyama
from eval.plots.common import EVENTS, GRID, MUTED, align_on, segments
from eval.runs.analysis import align_groups, per_frame_traj
from eval.runs.io import split_events

WINDOW_S = 4.0               # default window length [s]
OVERLAP = 0.6                # step = window * (1 - overlap)
STEP_S = round(WINDOW_S * (1 - OVERLAP), 6)
WINDOW_BY_SEQUENCE: dict[str, float] = {}   # per-sequence window length, e.g. {"fr2_360_hemisphere": 3.0}
MIN_PATH_M = 0.5
MIN_POSES = 10
MIN_EST_FRAC = 0.2           # estimate path (metres, via s_map) < MIN_EST_FRAC * GT path: collapsed map, invalid
BAND = 0.10                  # |r - 1| > BAND counts as drift
ONLINE_BREAKS = ("map_merge", "loop_closure")   # events that move the active map: new online segment
BREAK_SEARCH = 3             # frames after the event in which the online pose jump is searched
CSV_NAME, JSON_NAME = "scale_windows.csv", "scale_drift.json"
COLUMNS = ["pose_type", "segment", "map_online", "map_final", "merged", "t_start", "t_end", "t_center",
           "frame_start", "frame_end", "n_poses", "n_gt", "gt_path_m", "est_path_m", "s_k", "s_map", "r_k", "valid", "reason"]
REFINED_COLOUR, ONLINE_COLOUR = "#2f5f98", "#8db3db"


# ----------------------------------------------------------------------------------------------- computation
def window_for(sequence: str | None) -> tuple[float, float]:
    """(window, step) in seconds for a sequence: WINDOW_BY_SEQUENCE or WINDOW_S, step from OVERLAP."""
    w = WINDOW_BY_SEQUENCE.get(sequence, WINDOW_S)
    return w, round(w * (1 - OVERLAP), 6)


def window_text(window_s: float = WINDOW_S, step_s: float = STEP_S) -> str:
    """'4 s windows, 60 % overlap'."""
    return f"{window_s:g} s windows, {1 - step_s / window_s:.0%} overlap"


def online_to_final(om: np.ndarray, fm: np.ndarray) -> dict[int, int]:
    """Final map of each online map: the most frequent final map id among its frames that have one (-1: none)."""
    out = {}
    for m in np.unique(om[om >= 0]):
        f = fm[(om == m) & (fm >= 0)]
        out[int(m)] = int(Counter(f.tolist()).most_common(1)[0][0]) if f.size else -1
    return out


def _split(segs: list[np.ndarray], breaks: np.ndarray | None) -> list[np.ndarray]:
    """Cut segments before every frame with breaks[i] (the frame of the event starts the new segment)."""
    if breaks is None:
        return segs
    out = []
    for idx in segs:
        cut = np.flatnonzero(breaks[idx[1:]]) + 1
        out += [p for p in np.split(idx, cut) if p.size]
    return out


def online_breaks(events, ox: np.ndarray) -> np.ndarray:
    """breaks[j]: an online segment starts at frame j. j = the frame with the largest step |x_j - x_(j-1)| among
    the event frame i of a map_merge / loop_closure and the BREAK_SEARCH frames after it."""
    n = len(ox)
    step = np.r_[np.nan, np.linalg.norm(np.diff(ox, axis=0), axis=1)]
    breaks = np.zeros(n, bool)
    for i, e in enumerate(events):
        if any(nm in ONLINE_BREAKS for nm, _ in split_events(e)):
            w = step[i:min(i + BREAK_SEARCH + 1, n)]
            breaks[i + (int(np.nanargmax(w)) if np.isfinite(w).any() else 0)] = True
    return breaks


def _windows(pose_type, t, frame, xyz, seg_map, final_map, online_map, gt, gt_valid, s_map, merged, seg0=0,
             breaks=None, window_s: float = WINDOW_S, step_s: float = STEP_S, processed=None):
    rows, segs = [], _split(segments(xyz, seg_map, processed), breaks)
    for si, idx in enumerate(segs):
        ts = t[idx]
        k = 0
        while True:
            start = ts[0] + k * step_s
            if k and start > ts[-1]:
                break
            end = start + window_s
            last = end >= ts[-1]
            w = idx[(ts >= start) & ((ts <= ts[-1]) if last else (ts < end))]
            k += 1
            if w.size:
                g = w[gt_valid[w]]
                fmap = int(final_map[w[0]])
                om = online_map[w][online_map[w] >= 0]
                r = {"pose_type": pose_type, "segment": seg0 + si,
                     "map_online": int(Counter(om.tolist()).most_common(1)[0][0]) if om.size else -1,
                     "map_final": fmap, "merged": int(fmap in merged), "t_start": start,
                     "t_end": min(end, ts[-1]), "frame_start": int(frame[w[0]]), "frame_end": int(frame[w[-1]]),
                     "n_poses": int(w.size), "n_gt": int(g.size),
                     "gt_path_m": float(path_length(gt[g])[-1]) if g.size > 1 else 0.0,
                     "est_path_m": float(path_length(xyz[g])[-1] * s_map.get(fmap, np.nan)) if g.size > 1
                     else np.nan,
                     "s_k": np.nan, "s_map": s_map.get(fmap, np.nan), "r_k": np.nan, "valid": 0, "reason": ""}
                r["t_center"] = (r["t_start"] + r["t_end"]) / 2
                if g.size < MIN_POSES:
                    r["reason"] = "few_poses"
                elif r["gt_path_m"] < MIN_PATH_M:
                    r["reason"] = "short_path"
                else:
                    r["s_k"] = umeyama(xyz[g], gt[g])[2]
                    if not np.isfinite(r["s_map"]):
                        r["reason"] = "map_not_aligned"
                    elif not (np.isfinite(r["s_k"]) and r["s_k"] > 0):
                        r["reason"] = "degenerate"
                    elif r["est_path_m"] < MIN_EST_FRAC * r["gt_path_m"]:
                        r["reason"] = "static_estimate"
                    else:
                        r["r_k"] = r["s_k"] / r["s_map"]
                        r["valid"] = 1
                rows.append(r)
            if last:
                break
    return rows, seg0 + len(segs)


def scalars(W: pd.DataFrame) -> dict:
    """S_run and companions over the windows of one pose type."""
    v = W[W["valid"] == 1]
    a = np.abs(np.log2(v["r_k"].to_numpy(float)))
    n = len(W)
    return {"n_windows": n, "n_valid": int(len(v)), "valid_share": len(v) / n if n else None,
            "S_run": float(np.percentile(a, 95)) if a.size else None,
            "max_abs_log2_r": float(a.max()) if a.size else None,
            "drift_share": float(np.mean(np.abs(v["r_k"] - 1) > BAND)) if a.size else None,
            "invalid_reasons": dict(Counter(W.loc[W["valid"] == 0, "reason"]))}


def compute(run, signals, sequence: str | None = None) -> tuple[pd.DataFrame, dict]:
    """Windows and scalars of one run; sequence selects the window length (window_for)."""
    window_s, step_s = window_for(sequence)
    f = run.frames
    n = len(f)
    t = f["timestamp"].to_numpy(float)
    frame = f["frame_idx"].to_numpy()
    gt_valid = signals["gt_valid"].astype(bool).to_numpy()
    gt = signals[["gt_tx", "gt_ty", "gt_tz"]].to_numpy(float)
    gt_q = signals[["gt_qx", "gt_qy", "gt_qz", "gt_qw"]].to_numpy(float)

    if run.refined is not None and len(run.refined):
        rx, rq, rm = per_frame_traj(run.refined, n)
        est = "refined"
    else:
        rx, rq, rm = per_frame_traj(run.final, n)
        est = "final"
    if align_on(getattr(run, "system", None)) == "all":   # s_map = scale of the figures' alignment (ALIGN_ON)
        _, _, info_a = align_groups(rx, rq, rm, gt, gt_q, gt_valid)
    else:
        kx, kq, km = per_frame_traj(run.kf, n)
        _, _, info_a = align_groups(kx, kq, km, gt, gt_q, gt_valid)
    s_map = {d["map_id"]: d["scale"] for d in info_a if d["aligned"]}
    ox = f[["tx", "ty", "tz"]].to_numpy(float)
    om = np.where(f["pose_valid"].to_numpy(bool) & np.isfinite(ox).all(1), f["map_id"].to_numpy(), -1)
    o2f = online_to_final(om, rm)
    merged = {m for m, c in Counter(v for v in o2f.values() if v >= 0).items() if c > 1}
    om_final = np.array([o2f.get(int(m), -1) if m >= 0 else -1 for m in om])

    processed = f["processed"].astype(bool).to_numpy() if "processed" in f else None   # stride / subsample
    rows_r, nseg = _windows(est, t, frame, rx, rm, rm, om, gt, gt_valid, s_map, merged,
                            window_s=window_s, step_s=step_s, processed=processed)
    breaks = online_breaks(f["events"], ox)
    rows_o, _ = _windows("online", t, frame, ox, om, om_final, om, gt, gt_valid, s_map, merged, nseg, breaks,
                         window_s=window_s, step_s=step_s, processed=processed)
    W = pd.DataFrame(rows_r + rows_o, columns=COLUMNS)
    info = {"est": est, "t_first_image": float(t[0]), "window_s": window_s, "step_s": step_s,
            "min_path_m": MIN_PATH_M, "min_poses": MIN_POSES, "min_est_frac": MIN_EST_FRAC,
            "band": BAND, "map_scale": {str(k): v for k, v in s_map.items()},
            "online_to_final": {str(k): v for k, v in o2f.items()}, "merged_final_maps": sorted(merged),
            est: scalars(W[W["pose_type"] == est]), "online": scalars(W[W["pose_type"] == "online"])}
    info["S_run"] = info[est]["S_run"]
    return W, info


def write(W: pd.DataFrame, info: dict, eval_dir: Path) -> list[Path]:
    """<run>/eval/scale_windows.csv and scale_drift.json."""
    eval_dir.mkdir(parents=True, exist_ok=True)
    p_csv, p_json = eval_dir / CSV_NAME, eval_dir / JSON_NAME
    W.to_csv(p_csv, index=False, float_format="%.6f")
    p_json.write_text(json.dumps(info, indent=2))
    return [p_csv, p_json]


def read(eval_dir: Path) -> tuple[pd.DataFrame | None, dict | None]:
    """The tables of one run from <run>/eval/."""
    p_csv, p_json = eval_dir / CSV_NAME, eval_dir / JSON_NAME
    W = pd.read_csv(p_csv, keep_default_na=True).fillna({"reason": ""}) if p_csv.exists() else None
    return W, (json.loads(p_json.read_text()) if p_json.exists() else None)


# ----------------------------------------------------------------------------------------------- drawing
def y_limits(rs) -> tuple[float, float]:
    """(low, high) of the log axis, symmetric around r = 1 (1 in the middle): the larger of |1st| and |99th|
    percentile of log2 r plus 8 %, at least log2 1.25 and at most log2 8. Values outside are drawn clipped."""
    a = np.log2(np.asarray([x for x in rs if np.isfinite(x) and x > 0], float))
    h = max(abs(np.percentile(a, 1)), abs(np.percentile(a, 99))) * 1.08 if a.size else 0.0
    h = float(np.clip(h, np.log2(1.25), 3))
    return 2 ** -h, 2 ** h


def r_axis(ax, lim: tuple[float, float], label: bool = True):
    """Log y-axis, reference line at 1 and the shaded +-BAND band."""
    from matplotlib.ticker import FixedLocator, NullLocator
    ax.set_yscale("log", base=2)
    ax.set_ylim(*lim)
    wide = np.log2(lim[1] / lim[0]) > 1.6           # wide axis: octaves only, the band shows +-10 %
    if np.log2(lim[1] / lim[0]) > 7:                 # very wide (collapsed map): every 2nd octave
        cand = tuple(2.0 ** k for k in range(-10, 12, 2))
    elif wide:
        cand = (0.125, 0.25, 0.5, 0.75, 1.0, 1.5, 2, 4, 8, 16, 32, 64)
    else:
        cand = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 2)
    ticks = [t for t in cand if lim[0] <= t <= lim[1]]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([f"{t:g}" for t in ticks])
    ax.axhspan(1 - BAND, 1 + BAND, color="#d9d9d9", alpha=0.6, lw=0, zorder=0)
    ax.axhline(1, color="#7f7f7f", lw=0.7, zorder=1)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(labelsize=7)
    if label:
        ax.set_ylabel("r = s_window / s_map", fontsize=7)


def draw_r(ax, W: pd.DataFrame | None, t0: float, lim: tuple[float, float], est: str = "refined") -> bool:
    """r_k at window centres: est (refined) thick, online thin, one colour each; a line only between
    consecutive windows of one segment; invalid windows break the line. Values beyond the axis are drawn at
    the edge with a triangle. Returns True if something was clipped."""
    if W is None or W.empty:
        return False
    lo, hi = lim
    clipped = False
    for ptype, c, lw, ms, z in ((est, REFINED_COLOUR, 1.8, 2.6, 3), ("online", ONLINE_COLOUR, 0.9, 0, 2)):
        for _, g in W[W["pose_type"] == ptype].groupby("segment", sort=False):
            g = g.sort_values("t_center")
            x = g["t_center"].to_numpy(float) - t0
            r = np.where(g["valid"].to_numpy(bool), g["r_k"].to_numpy(float), np.nan)
            rc = np.clip(r, lo, hi)
            iso = np.isfinite(r) & ~np.isfinite(np.r_[np.nan, r[:-1]]) & ~np.isfinite(np.r_[r[1:], np.nan])
            ax.plot(x, rc, color=c, lw=lw, marker="o" if ms else None, ms=ms, solid_capstyle="butt", zorder=z)
            if iso.any() and not ms:                   # single online windows would be invisible as a line
                ax.plot(x[iso], rc[iso], "o", color=c, ms=1.8, zorder=z)
            for side, sel, mk in ((hi, r > hi, "^"), (lo, r < lo, "v")):
                if sel.any():
                    clipped = True
                    ax.plot(x[sel], np.full(sel.sum(), side), mk, color=c, ms=6, mec="#191919", mew=0.6,
                            clip_on=False, zorder=z + 2)
    return clipped


def collapsed_r(W: pd.DataFrame) -> pd.DataFrame:
    """The static_estimate windows with the r they would have (s_k / s_map; 10-100+ for a collapsed map)."""
    if W is None or W.empty:
        return pd.DataFrame(columns=list(getattr(W, "columns", [])) + ["r_static"])
    C = W[(W["reason"] == "static_estimate") & np.isfinite(W["s_k"]) & (W["s_map"] > 0)].copy()
    C["r_static"] = C["s_k"] / C["s_map"]
    return C


def with_static_r(W: pd.DataFrame | None) -> pd.DataFrame | None:
    """Copy of W for drawing only: static_estimate windows (collapsed map) get their r (s_k / s_map) and count as
    valid, so the curve shows the whole scale change. The tables and the statistics keep them invalid."""
    C = collapsed_r(W)
    if C.empty:
        return W
    W = W.copy()
    W.loc[C.index, "r_k"] = C["r_static"]
    W.loc[C.index, "valid"] = 1
    return W


def collapsed_limits(lim: tuple[float, float], W: pd.DataFrame | None) -> tuple[float, float]:
    """lim widened upwards / downwards to the r of the static_estimate windows (plus 60 % headroom)."""
    C = collapsed_r(W)
    r = C["r_static"].to_numpy(float) if not C.empty else np.array([])
    r = r[np.isfinite(r) & (r > 0)]
    if not r.size:
        return lim
    return min(lim[0], r.min() / 1.6), max(lim[1], r.max() * 1.6)


def legend_handles(clipped: bool, est: str = "refined", events=(), window: tuple[float, float] | None = None):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    wtxt = window_text(*(window or (WINDOW_S, STEP_S)))
    h = [Line2D([], [], color=REFINED_COLOUR, lw=1.8, marker="o", ms=2.6, label=f"{est} ({wtxt})"),
         Line2D([], [], color=ONLINE_COLOUR, lw=0.9, label="online"),
         Patch(color="#d9d9d9", label=f"±{BAND:.0%}")]
    if clipped:
        h.append(Line2D([], [], color=REFINED_COLOUR, marker="^", lw=0, ms=6, mec="#191919", mew=0.6,
                        label="clipped (beyond axis)"))
    h += [Line2D([], [], color=EVENTS[n][2], marker=EVENTS[n][1], lw=0.8, ms=5, label=EVENTS[n][0])
          for n in EVENTS if n in events]
    return h


def fmt_s(v) -> str:
    return f"{v:.3f}" if v is not None and np.isfinite(v) else "n/a"
