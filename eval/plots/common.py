"""Shared data and helpers of the per-run figures.

Alignment: one Sim(3) per map fitted on its keyframes <-> GT (eval.runs.analysis.align_groups on traj_kf, the
alignment of the sa_* columns), applied to the keyframes and to the plotted per-frame trajectory (refined, or
traj_final for runs without refined poses) of the same map id. Lines are never drawn across a map change or a
frame without a pose.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eval.align import apply_sim3
from eval.runs.analysis import align_groups, per_frame_traj
from eval.runs.io import raw_dir, split_events

DEFAULT_N_FEATURES = 2000
TRACK_MIN_INLIERS = 30                      # ORB-SLAM3 Tracking::TrackLocalMap: >= 30 inliers to stay OK
STATE_COLOURS = {"OK": "#59a14f", "RECENTLY_LOST": "#f28e2b", "LOST": "#e15759", "NOT_INITIALIZED": "#9d9d9d"}
OTHER_STATE = "#d9d4c7"
STATE_ALIASES = {"NO_IMAGES_YET": "NOT_INITIALIZED"}   # drawn as: before the first image, nothing is initialised


EVENT_MIN_GAP_S = 5.0   # an event repeated within this many seconds of the previous one of its kind is drawn once


def thin_events(events, t, gap: float = EVENT_MIN_GAP_S) -> list:
    """Events as drawn: [(frame row, name)] without the repeats of a burst. An event is dropped when the previous
    event of the same name (drawn or not) is less than `gap` seconds earlier, so a burst of triggers, each within
    `gap` of the last, is drawn once at its start. Display only: the metrics use every logged event."""
    t = np.asarray(t, float)
    last: dict = {}
    out = []
    for i, nm in sorted(events, key=lambda e: e[0]):
        prev = last.get(nm)
        last[nm] = t[i]
        if prev is None or not (t[i] - prev < gap):
            out.append((i, nm))
    return out


def plot_states(states) -> np.ndarray:
    """Tracking states as drawn in the strips (STATE_ALIASES applied)."""
    return np.array([STATE_ALIASES.get(s, s) for s in np.asarray(states).astype(str)])
EVENTS = {   # name in poses_per_image.csv: (label, marker, colour)
    "new_map": ("new map", "D", "#7b3294"), "loop_closure": ("loop closure", "o", "#1f78b4"),
    "map_merge": ("map merge", "P", "#2b59c3"), "reset": ("reset", "X", "#191919"),
    "relocalized": ("relocalization", "^", "#e7298a")}
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
# system columns the timeline plots (eval/run_format.py SYSTEM_EXTRA_COLUMNS)
EXTRA_COLUMNS = ("motion_mag", "conf_mean", "conf_median", "n_edges",                     # DPV-SLAM
                 "match_frac", "kf_overlap", "mean_C", "mean_Q", "cholesky_failed")      # MASt3R-SLAM


@dataclass
class PlotData:
    ids: dict
    t: np.ndarray                 # seconds since the first image
    frame: np.ndarray             # frame index
    gt: np.ndarray                # [n,3], NaN without GT
    est: np.ndarray               # [n,3] aligned per-frame poses (refined, else final), NaN where none / not aligned
    est_map: np.ndarray           # map id of est (-1 none)
    est_name: str                 # "refined" or "final"
    ape: np.ndarray               # |est - gt| [m]
    kf: np.ndarray                # [n,3] aligned keyframes, NaN elsewhere
    kf_map: np.ndarray
    online: np.ndarray            # bool: online pose present
    refined_any: np.ndarray       # bool: refined pose present (any map)
    state: np.ndarray
    online_map: np.ndarray
    events: list = field(default_factory=list)      # [(frame row, name)] of EVENTS (timeline)
    event_frames: list = field(default_factory=list)  # [(frame row, name)] of the logged events (thin_events)
    counts: dict = field(default_factory=dict)      # n_features / n_matches / n_inliers arrays
    n_features_cfg: int = DEFAULT_N_FEATURES
    n_features_src: str = "default"
    ate_kf: float | None = None
    ate_est: float | None = None
    coverage: float | None = None
    n_maps: int = 0
    largest_map: int | None = None
    aligned_maps: list = field(default_factory=list)
    processed: np.ndarray | None = None   # bool: image processed by the system (False: skipped by stride / subsample)
    extra: dict = field(default_factory=dict)   # system columns of poses_per_image.csv (EXTRA_COLUMNS), float arrays
    est_q: np.ndarray | None = None       # [n,4] qx qy qz qw of est (system frame, not aligned), NaN where none
    gt_q: np.ndarray | None = None        # [n,4] GT orientation, NaN without GT


def gauge_scale(run) -> dict:
    """DPV-SLAM: {'gauge_scale': per frame, the product of the scale factors of the PatchGraph.normalize() calls
    at that frame (every global BA; NaN at frames without one)} from out/gauge_log.csv; {} without the file.
    normalize() sets the mean inverse depth to 1: the factor is the mean inverse depth after the BA, so a factor
    of 6.8 means the BA had shrunk the map (its depths) about 6.8 times. Calls of terminate() left out."""
    try:
        p = raw_dir(run.path) / "gauge_log.csv"
    except (FileNotFoundError, AttributeError):
        return {}
    if not p.exists():
        return {}
    g = pd.read_csv(p)
    g = g[g.get("phase", "update") != "terminate"]
    out = np.full(len(run.frames), np.nan)
    row = {int(fi): i for i, fi in enumerate(run.frames["frame_idx"].to_numpy())}
    for fi, s in g.groupby("frame_idx")["scale"].prod().items():
        if int(fi) in row:
            out[row[int(fi)]] = float(s)
    return {"gauge_scale": out}


def read_n_features(run, prepared: Path | None) -> tuple[int, str]:
    """ORBextractor.nFeatures of the config the run used: the settings file from meta.json, else the
    prepared sequence's orbslam3.yaml, else 'Features per image' in stdout.log; fallback 2000."""
    cands = []
    if run.meta.get("settings"):
        cands.append(Path(run.meta["settings"]))
    if prepared is not None:
        cands.append(Path(prepared) / "orbslam3.yaml")
    for p in cands:
        if p.exists():
            m = re.search(r"^\s*ORBextractor\.nFeatures\s*:\s*(\d+)", p.read_text(errors="replace"), re.M)
            if m:
                return int(m.group(1)), str(p.name)
    try:
        log = raw_dir(run.path) / "stdout.log"
    except FileNotFoundError:
        log = Path(run.path) / "stdout.log"
    if log.exists():
        m = re.search(r"Features per image:\s*(\d+)", log.read_text(errors="replace"))
        if m:
            return int(m.group(1)), "stdout.log"
    return DEFAULT_N_FEATURES, "default"


def _rmse(x):
    x = x[np.isfinite(x)]
    return float(np.sqrt(np.mean(x ** 2))) if x.size else None


def plot_data(run, signals, metrics: dict, ids: dict, prepared: Path | None = None) -> PlotData:
    f = run.frames
    n = len(f)
    ts = f["timestamp"].to_numpy(float)
    gt_valid = signals["gt_valid"].astype(bool).to_numpy()
    gt = signals[["gt_tx", "gt_ty", "gt_tz"]].to_numpy(float)
    gt_q = signals[["gt_qx", "gt_qy", "gt_qz", "gt_qw"]].to_numpy(float)
    gt_plot = np.where(gt_valid[:, None], gt, np.nan)
    gt_q_plot = np.where(gt_valid[:, None], gt_q, np.nan)

    kx, kq, km = per_frame_traj(run.kf, n)
    if run.refined is not None and len(run.refined):
        ex, eq, em = per_frame_traj(run.refined, n)
        name = "refined"
    else:
        ex, eq, em = per_frame_traj(run.final, n)
        name = "final"
    if align_on(ids.get("system")) == "all":              # Sim(3) per map on every plotted pose (ALIGN_ON)
        _, _, info_a = align_groups(ex, eq, em, gt, gt_q, gt_valid)
    else:                                                 # Sim(3) per map on its keyframes
        _, _, info_a = align_groups(kx, kq, km, gt, gt_q, gt_valid)
    sim3 = {d["map_id"]: (d["R"], d["t"], d["scale"]) for d in info_a if d["aligned"]}

    def aligned(x, m):
        out = np.full_like(x, np.nan)
        for mid, (R, tt, s) in sim3.items():
            sel = (m == mid) & np.isfinite(x).all(1)
            if sel.any():
                out[sel] = apply_sim3(R, tt, s, x[sel])
        return out

    est = aligned(ex, em)
    ape = np.where(gt_valid, np.linalg.norm(est - gt, axis=1), np.nan)
    rx = per_frame_traj(run.refined, n)[2] if run.refined is not None else np.full(n, -1)

    fin = metrics.get("ate", {}).get("final", {})
    lm = fin.get("largest_map") or {}
    M = lm.get("map_id")
    kf_lm = (metrics.get("ate", {}).get("kf", {}) or {}).get("largest_map") or {}
    all_events = thin_events([(i, nm) for i, s in enumerate(f["events"]) for nm, _ in split_events(s)], ts)
    events = [(i, nm) for i, nm in all_events if nm in EVENTS]
    counts = {c: f[c].to_numpy(float) for c in ("n_features", "n_matches", "n_inliers") if c in f}
    nf, src = read_n_features(run, prepared)
    return PlotData(
        ids=ids, t=ts - ts[0], frame=f["frame_idx"].to_numpy(), gt=gt_plot, est=est, est_map=em, est_name=name,
        ape=ape, kf=aligned(kx, km), kf_map=km, online=f["pose_valid"].astype(bool).to_numpy(),
        refined_any=rx >= 0, state=plot_states(f["state"]), online_map=f["map_id"].to_numpy(),
        events=events, event_frames=all_events, counts=counts, n_features_cfg=nf, n_features_src=src, ate_kf=kf_lm.get("rmse"),
        ate_est=_rmse(ape[em == M]) if M is not None else None,
        coverage=(metrics.get("coverage") or {}).get("largest_final_map"), n_maps=int(fin.get("n_maps") or 0),
        largest_map=M, aligned_maps=sorted(sim3),
        processed=f["processed"].astype(bool).to_numpy() if "processed" in f else None,
        extra={c: pd.to_numeric(f[c], errors="coerce").to_numpy(float) for c in EXTRA_COLUMNS if c in f}
        | gauge_scale(run),
        est_q=eq, gt_q=gt_q_plot)




# ----------------------------------------------------------------------------------------------- drawing
def mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 10, "axes.labelsize": 8, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    return plt


def style(ax, ylabel=""):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)
    if ylabel:
        ax.set_ylabel(ylabel)


def frame_axis(ax, P: PlotData, pad: float = 2):
    """Frame index on the top axis of a time-based (seconds) axes."""
    t, fr = P.t, P.frame.astype(float)
    if len(t) > 1:                                  # extend linearly: np.interp clamps, which stacks ticks at the edge
        a, b = (fr[-1] - fr[0]) / max(t[-1] - t[0], 1e-9), 10 * max(t[-1] - t[0], 1.0)
        t, fr = np.r_[t[0] - b, t, t[-1] + b], np.r_[fr[0] - a * b, fr, fr[-1] + a * b]
    sec = ax.secondary_xaxis("top", functions=(lambda x: np.interp(x, t, fr), lambda v: np.interp(v, fr, t)))
    sec.set_xlabel("frame index", color=MUTED)
    sec.tick_params(colors=MUTED, labelsize=7, pad=pad)


def runs_of(values) -> list[tuple[int, int, object]]:
    """[(start, end inclusive, value)] of consecutive equal values."""
    out, s = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[s]:
            out.append((s, i - 1, values[s]))
            s = i
    return out


def segments(x: np.ndarray, m: np.ndarray, processed: np.ndarray | None = None) -> list[np.ndarray]:
    """Index arrays of consecutive frames with a pose (finite x) in the same map; breaks at gaps and map changes.
    processed (bool per frame, run.frames['processed']): frames the system did not process (stride / subsample,
    e.g. MASt3R-SLAM's every 2nd frame) are no gap; only a processed frame without a pose breaks a segment.
    Without it every frame counts as processed."""
    ok = np.isfinite(x).all(1) & (m >= 0) if x.ndim == 2 else np.isfinite(x) & (m >= 0)
    proc = np.ones(len(ok), bool) if processed is None else np.asarray(processed, bool)
    cp = np.cumsum(proc)
    out, cur = [], []
    for i in range(len(ok)):
        if not ok[i] and not proc[i]:               # skipped image: neither a pose nor a gap
            continue
        if ok[i] and cur and m[i] == m[cur[-1]] and cp[i - 1] == cp[cur[-1]]:   # no processed frame in between
            cur.append(i)
        else:
            if len(cur) > 0:
                out.append(np.array(cur))
            cur = [i] if ok[i] else []
    if cur:
        out.append(np.array(cur))
    return out


def edges(t: np.ndarray) -> np.ndarray:
    """Cell edges around each frame time (for spans)."""
    if len(t) == 1:
        return np.array([t[0] - 0.5, t[0] + 0.5])
    mid = (t[1:] + t[:-1]) / 2
    return np.r_[t[0] - (mid[0] - t[0]), mid, t[-1] + (t[-1] - mid[-1])]


def label_maps(ax, state, online_map, e: np.ndarray, width_px: float):
    """Map id inside OK segments wide enough for the text; never two labels overlapping."""
    span = e[-1] - e[0]
    key = [(s, int(m) if s == "OK" else None) for s, m in zip(state, online_map)]
    last_right = -np.inf
    for a, b, (s, m) in runs_of(key):
        if s != "OK" or m is None or m < 0:
            continue
        x0, x1 = e[a], e[b + 1]
        w = (x1 - x0) / span * width_px
        txt = f"map {m}"
        need = len(txt) * 6.0 + 8
        if w < need:
            txt, need = f"{m}", 12
            if w < need:
                continue
        cx = (x0 + x1) / 2
        left = (cx - e[0]) / span * width_px - need / 2
        if left < last_right + 4:
            continue
        ax.text(cx, 0.5, txt, ha="center", va="center", fontsize=7, color="white", fontweight="bold",
                transform=ax.get_xaxis_transform(), clip_on=True)
        last_right = left + need


def merge_label(i: int, online_map: np.ndarray, final_of: dict | None) -> str:
    """'0→1' for a map_merge logged at frame row i: the online maps seen before i that end up in the same final
    map as the active map (online_map: -1 without a pose), then that final map. '' if unknown."""
    if not final_of:
        return ""
    v = np.flatnonzero(np.asarray(online_map)[: i + 1] >= 0)
    if not v.size:
        return ""
    f = final_of.get(int(online_map[v[-1]]), -1)
    src = sorted({int(m) for m in np.asarray(online_map)[v] if final_of.get(int(m), -1) == f and int(m) != f})
    return f"{','.join(map(str, src))}→{f}" if f >= 0 and src else ""


def stack_level(placed: list, x: float, tol: float) -> int:
    """Stacking level of an event marker at x: one above every marker already placed closer than tol
    (events on neighbouring frames, e.g. tracking_lost then reset, would hide each other)."""
    n = sum(1 for xp in placed if abs(xp - x) < tol)
    placed.append(x)
    return n


def fmt_m(v) -> str:
    return f"{v:.3f} m" if v is not None and np.isfinite(v) else "n/a"


# Poses the Sim(3) to GT is fitted on in the figures (and the s_map of the scale figures): "kf" (default) or
# "all" = every pose of the plotted trajectory. DPV-SLAM: all frames, as the ATE of the DPVO / DPV-SLAM papers
# (= metrics.json ate.final, which is always fitted on all final poses).
ALIGN_ON = {"dpvo": "all"}


def align_on(system: str | None) -> str:
    return ALIGN_ON.get(system or "", "kf")


def alignment_text(system: str | None, has_kf: bool = True) -> str:
    """How the poses are aligned to GT, the same words in every figure (trajectory, timeline, scaleRuns):
    'per map' only for ORB-SLAM3 (the only system with several maps); fitted 'on all frames' (ALIGN_ON), else
    'on its keyframes' when the run has keyframes (not DROID-SLAM)."""
    on = " on all frames" if align_on(system) == "all" else (" on its keyframes" if has_kf else "")
    return f"Sim(3){' per map' if system == 'orbslam3' else ''} fitted{on} ↔ GT"


def has_keyframes(P: PlotData) -> bool:
    return bool(np.isfinite(P.kf).all(1).any())


def title_ate(P: PlotData) -> str:
    """ATE part of the trajectory and timeline titles, as each system is evaluated in its paper: ORB-SLAM3 keyframes and the refined
    all-frame poses (largest map); MASt3R-SLAM keyframes; DPV-SLAM all frames (common.ALIGN_ON)."""
    system = P.ids.get("system")
    if system == "mast3r":
        return f"ATE_kf {fmt_m(P.ate_kf)} (Sim(3) on keyframes)"
    if system == "dpvo":
        return f"ATE_{P.est_name} {fmt_m(P.ate_est)} (Sim(3) on all frames)"
    return f"ATE_kf {fmt_m(P.ate_kf)} · ATE_{P.est_name} {fmt_m(P.ate_est)} (largest map, Sim(3))"


def title(P: PlotData) -> str:
    return f"{P.ids['system']} · {P.ids['dataset']}/{P.ids['sequence']} · run {P.ids['run']}"
