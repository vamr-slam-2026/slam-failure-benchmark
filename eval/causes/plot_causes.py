"""Per-run failure-cause figures from the cached sequence signals (eval/causes/sequence_signals.py).

Writes into <run>/eval/plots/:
  cause_<sequence>_run<n>.png          the five cause categories on one time axis (seconds; frame index on top),
                                       panels grouped by a coloured bar left: ORB (tracking state, ORB-SLAM3 only),
                                       Episodes (pose available, episode bars with IDs), Lighting, Pure rotation,
                                       Fast / jerky motion, Blur, Texture, ORB support (ORB-SLAM3 only). Every
                                       signal panel: pre-episode window grey, episode light red, threshold dashed
                                       and filled where exceeded inside the pre-episode window (thresholds.yaml)
  causes_<sequence>_run<n>.csv         classification of every tracking-loss episode (eval/causes/classify.py)
  cause_heatmap_<sequence>_run<n>.png  status strip, one row per signal coloured by the signed robust z-score
                                       (only the "worse" side: 0 white .. >= 3 dark red, NaN grey)
  cause_profile_<sequence>_run<n>.png  per episode: median z of every signal in the PRE_S before the episode
  cause_profile_<sequence>_run<n>.csv  start and during the episode (input for the cause annotation)
Missing signals (no GT, epipolar gate failed, no depth, no system log) are drawn as empty panels / grey rows with
a note: every figure has the same layout. Title ATE: ATE_kf (ORB-SLAM3, MASt3R-SLAM), ATE_final (DPV-SLAM).
The cause figure and the classification show tracking-loss episodes only; the scale-drift episodes below are in the
heatmap and the profile.

Episodes of two kinds (both in every figure and in the profile, column 'kind'):
  tracking loss  from the episode table <sequence dir>/episodes/episodes.csv (eval/episodes/extract_episodes.py)
                 if it exists (IDs ep01, ...), otherwise detected here with the same definitions: no online pose
                 (state OK and pose_valid) after the first valid pose, gaps joined while the OK phase between them
                 is < MERGE_OK_S, episodes with < BLIP_S without pose that recover are dropped; the
                 initialisation is never an episode. IDs e1, e2, ... when detected here.
  scale drift    from <run>/eval/scale_windows.csv (eval/plots/scale_drift.py; refined poses, else final):
                 consecutive valid windows of one segment with |r - 1| > SCALE_BAND, at least SCALE_MIN_WINDOWS
                 of them or one with |r - 1| > SCALE_STRONG. Start / end = first / last window centre -+ half a
                 window step: the onset is known to about +-half a window only (windows are 4 s long). IDs s1,
                 s2, ...; r > 1: the estimate is locally smaller than its map ("shrunk"), r < 1: larger ("grown").

The signals must come from the same preparation as the run (undistortion_version of the signals meta.json ==
the run's meta.json); --allow-version-mismatch only for local tests.

CLI:
    python -m eval.causes.plot_causes --run-dir R/orbslam3/euroc/V2_02_medium/run_1 [--signals S.csv]
    python -m eval.causes.plot_causes --sequence-dir R/orbslam3/euroc/V2_02_medium [--signals-root R/signals_v2]
Default signals: <results root>/signals_v2/<dataset>/<sequence>.csv, results root = run dir / ../../../..
Also called by eval.runs.postprocess (skipped with a note when the signals do not exist yet).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from eval.causes import classify, thresholds
from eval.plots.common import GRID, INK, MUTED, edges, fmt_m, mpl, plot_states, runs_of
from eval.runs.io import frame_list_from_signals, load_run, needs_frame_list, raw_dir, read_frames_csv, run_root, \
    undistortion_version

MERGE_OK_S, BLIP_S = 2.0, 0.5           # as eval/episodes/extract_episodes.py
MATCH_TOL_S, MATCH_START_S = 0.0, 1.0   # episode table: same episode if intervals overlap or starts within 1 s
PRE_S = 2.0                             # profile window before the episode start
Z_MAX = 3.0
SCALE_BAND, SCALE_STRONG, SCALE_MIN_WINDOWS = 0.10, 0.25, 2
TRACK_MIN_INLIERS = 30
OK_COLOUR, NOPOSE_COLOUR, INIT_COLOUR = "#59a14f", "#e15759", "#bdbdbd"
EP_SHADE, SCALE_SHADE, NAN_GREY = "#e15759", "#8f5fb0", "#c8c8c8"
C = ["#4e79a7", "#f28e2b", "#59a14f", "#b07aa1", "#9c755f"]   # fixed categorical order

# heatmap / profile rows: (label, z column)
Z_ROWS = [
    ("angular speed", "z_gt_w_dps"), ("linear speed", "z_gt_v_mps"), ("low parallax", "z_parallax_deg"),
    ("rotation / parallax", "z_rot_parallax_ratio"), ("angular accel.", "z_gt_alpha_radps2"),
    ("shake index", "z_shake_index"), ("blur (seq.)", "z_sharpness"), ("blur (local)", "z_sharpness_rel"),
    ("darkness", "z_brightness"), ("brightness change", "z_brightness_change"), ("saturated", "z_saturated_pct"),
    ("black", "z_black_pct"), ("few corners", "z_fast_count"), ("low gradient", "z_grad_mean"),
    ("low coverage", "z_feature_coverage"), ("dynamic share", "z_dynamic_share"),
    ("low system support", "z_support"),
]
GT_COLS = {"z_gt_w_dps", "z_gt_v_mps", "z_parallax_deg", "z_rot_parallax_ratio", "z_gt_alpha_radps2",
           "z_shake_index", "z_dynamic_share"}

# system support panel: (left-axis counts, right-axis ratio columns, note); first available column -> z_support
SUPPORT = {
    "orbslam3": (["n_features", "n_matches", "n_inliers"], ["inlier_ratio"], "z_support: n_inliers"),
    "dpvo": (["n_edges"], ["conf_median"], "z_support: conf_median"),
    "mast3r": ([], ["match_frac", "kf_overlap"], "z_support: match_frac"),
}
SUPPORT_Z = {"orbslam3": ("n_inliers", "log1p"), "dpvo": ("conf_median", "lin"), "mast3r": ("match_frac", "lin")}


# --------------------------------------------------------------------------- data
def results_root_of(run_dir: Path) -> Path:
    return run_root(run_dir).resolve().parents[3]          # <root>/<system>/<dataset>/<sequence>/run_n


def default_signals(run_dir: Path, dataset: str, sequence: str, signals_root: Path | None = None) -> Path:
    root = signals_root or results_root_of(run_dir) / "signals_v2"
    return Path(root) / dataset / f"{sequence}.csv"


def load(run_dir: Path, signals_csv: Path, allow_mismatch: bool = False):
    run_dir = run_root(run_dir)
    meta_p = signals_csv.with_suffix(".meta.json")
    smeta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    sig = pd.read_csv(signals_csv, dtype={"timestamp": str})
    rv, sv = undistortion_version(run_dir), smeta.get("undistortion_version")
    warn = ""
    if sv is not None and rv != sv:
        if not allow_mismatch:
            raise ValueError(f"{run_dir}: run on undistortion_version {rv}, signals on {sv}: not comparable "
                             f"(--allow-version-mismatch for local tests only)")
        warn = f"WARNING: run version {rv} vs signals version {sv}"
    raw = raw_dir(run_dir)
    meta = json.loads((raw / "meta.json").read_text()) if (raw / "meta.json").exists() else {}
    fl = None
    if needs_frame_list(read_frames_csv(raw / "poses_per_image.csv"), meta):
        fl = frame_list_from_signals(signals_csv)
    run = load_run(run_dir, fl)
    f = run.frames
    if len(f) != len(sig) or not np.allclose(f["timestamp"].to_numpy(float), sig["timestamp"].astype(float),
                                             atol=1e-4, rtol=0):
        raise ValueError(f"{run_dir}: {len(f)} run frames vs {len(sig)} signal rows (or timestamps differ)")
    mp = run_dir / "eval" / "metrics.json"
    metrics = json.loads(mp.read_text()) if mp.exists() else {}
    return run, sig, smeta, metrics, warn


def run_number(run_dir: Path) -> int:
    m = re.fullmatch(r"run_(\d+)", run_root(run_dir).name)
    return int(m.group(1)) if m else 1


def status(frames: pd.DataFrame) -> np.ndarray:
    """0 = before the first valid pose (initialisation), 1 = online pose, 2 = no pose. Images the system skips
    (column 'processed' False: MASt3R-SLAM's subsample, a stride) are not 'no pose': they take the status of the
    last processed image."""
    valid = (frames["state"].to_numpy() == "OK") & frames["pose_valid"].to_numpy(bool)
    if "processed" in frames:
        proc = frames["processed"].to_numpy(bool)
        idx = np.where(proc, np.arange(len(proc)), -1)
        last = np.maximum.accumulate(idx)
        valid = np.where(last >= 0, valid[np.maximum(last, 0)], False)
    st = np.where(valid, 1, 2)
    v = np.flatnonzero(valid)
    st[: v[0] if v.size else len(st)] = 0
    return st


def detect_episodes(st: np.ndarray, t: np.ndarray) -> list[dict]:
    """Episodes as in eval/episodes/extract_episodes.py (start = first frame without pose, end = recovery frame
    or n)."""
    n = len(st)
    gaps = [(a, b + 1) for a, b, v in runs_of(list(st)) if v == 2]
    groups: list[list[tuple[int, int]]] = []
    for g in gaps:
        if groups and groups[-1][-1][1] < n and t[g[0]] - t[groups[-1][-1][1]] < MERGE_OK_S:
            groups[-1].append(g)
        else:
            groups.append([g])
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0
    eps = []
    for gs in groups:
        s, e = gs[0][0], gs[-1][1]
        recovered = e < n
        no_pose = sum((t[b] if b < n else t[-1] + dt) - t[a] for a, b in gs)
        if recovered and no_pose < BLIP_S:
            continue
        eps.append({"kind": "tracking_loss", "start": s, "end": e, "t_start": t[s],
                    "t_end": t[e] if recovered else t[-1] + dt, "recovered": recovered})
    return eps


def assign_ids(eps: list[dict], table: Path | None, run_no: int) -> str:
    """Episode IDs from the episode table (matched by run, overlap or start within MATCH_START_S), else e1, e2..."""
    src = "detected here (no episode table)"
    T = None
    if table is not None and table.exists():
        T = pd.read_csv(table)
        src = f"episode table {table}"
    for k, e in enumerate(eps, 1):
        e["id"] = f"e{k}"
        if T is None:
            continue
        best, score = None, -np.inf
        for _, r in T.iterrows():
            runs = {int(x) for x in str(r["runs"]).split(",") if x.strip().isdigit()}
            if run_no not in runs:
                continue
            ov = min(e["t_end"], r["median_end_s"]) - max(e["t_start"], r["median_start_s"])
            ds = abs(e["t_start"] - r["median_start_s"])
            if ov > MATCH_TOL_S or ds <= MATCH_START_S:
                sc = ov - ds
                if sc > score:
                    best, score = r["episode"], sc
        if best is not None:
            e["id"] = str(best)
    return src


def scale_episodes(run_dir: Path, t0_abs: float, t: np.ndarray, sequence: str) -> tuple[list[dict], str]:
    """Scale-drift episodes from <run>/eval/scale_windows.csv (see the module docstring); (episodes, note)."""
    from eval.plots import scale_drift
    W, _ = scale_drift.read(run_dir / "eval")
    if W is None or W.empty:
        return [], "no scale_windows.csv"
    est = "refined" if (W["pose_type"] == "refined").any() else "final"
    W = W[W["pose_type"] == est].sort_values("t_center").reset_index(drop=True)
    window, step = scale_drift.window_for(sequence)
    r = W["r_k"].to_numpy(float)
    drift = W["valid"].to_numpy(bool) & np.isfinite(r) & (np.abs(r - 1) > SCALE_BAND)
    groups, cur = [], []
    for i in range(len(W)):
        if drift[i] and cur and W.at[i, "segment"] == W.at[cur[-1], "segment"] \
                and W.at[i, "t_center"] - W.at[cur[-1], "t_center"] <= 1.5 * step:
            cur.append(i)
            continue
        if cur:
            groups.append(cur)
        cur = [i] if drift[i] else []
    if cur:
        groups.append(cur)
    eps = []
    for g in groups:
        rg = r[g]
        if len(g) < SCALE_MIN_WINDOWS and np.max(np.abs(rg - 1)) <= SCALE_STRONG:
            continue
        a = max(float(W.at[g[0], "t_center"]) - t0_abs - step / 2, 0.0)
        b = min(float(W.at[g[-1], "t_center"]) - t0_abs + step / 2, float(t[-1]))
        rm = float(np.exp(np.median(np.log(rg))))
        eps.append({"kind": "scale_drift", "id": f"s{len(eps) + 1}", "t_start": a, "t_end": b,
                    "start": int(np.searchsorted(t, a)), "end": int(np.searchsorted(t, b)), "recovered": b < t[-1],
                    "r_median": rm, "n_windows": len(g), "direction": "shrunk" if rm > 1 else "grown",
                    "onset_tol": window / 2})
    return eps, f"scale drift: {est} poses, |r - 1| > {SCALE_BAND:.0%} in >= {SCALE_MIN_WINDOWS} windows " \
                f"(or > {SCALE_STRONG:.0%} in one)"


def support_columns(run, sig: pd.DataFrame) -> pd.DataFrame:
    f = run.frames
    out = pd.DataFrame(index=range(len(f)))
    for c in ("n_features", "n_matches", "n_inliers", "n_edges", "conf_median", "match_frac", "kf_overlap"):
        if c in f:
            out[c] = pd.to_numeric(f[c], errors="coerce").to_numpy()
    if "n_inliers" in out and "n_matches" in out:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["inlier_ratio"] = np.where(out["n_matches"] > 0, out["n_inliers"] / out["n_matches"], np.nan)
    from eval.causes.sequence_signals import robust_z
    col, tf = SUPPORT_Z.get(run.system, (None, "lin"))
    if col in out and np.isfinite(out[col]).sum() > 3:
        out["z_support"] = robust_z(out[col].to_numpy(float), -1, tf, 0.05)
    else:
        out["z_support"] = np.nan
    return out


def gt_note(smeta: dict) -> str | None:
    if not smeta.get("gt_available", True):
        return "no GT for this sequence"
    return None


def epi_note(smeta: dict) -> str | None:
    ep = smeta.get("epipolar") or {}
    if ep.get("status") == "FAIL":
        return f"epipolar gate failed ({ep.get('median_px_slow_half', float('nan')):.1f} px): GT frame not verified"
    if ep.get("status") in ("no GT", "no pairs"):
        return f"no epipolar signal ({ep.get('status')})"
    return None


# --------------------------------------------------------------------------- drawing helpers
def empty(ax, note: str):
    ax.text(0.5, 0.5, note, transform=ax.transAxes, ha="center", va="center", color=MUTED, fontsize=8,
            style="italic")


def has(df, cols) -> bool:
    return any(c in df and np.isfinite(df[c].to_numpy(float)).any() for c in cols)


def style(ax, ylabel=""):
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=7)
    ax.set_ylabel(ylabel, fontsize=7.5, color=INK)


def line(ax, t, y, c, label, lw=0.9, **kw):
    return ax.plot(t, y, color=c, lw=lw, label=label, **kw)[0]


def legend(ax, handles):
    """One row above the panel, outside the axes: never on top of the data."""
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize=6.5, frameon=False,
              ncol=len(handles), handlelength=1.4, borderaxespad=0.15, columnspacing=1.2)


def twin(ax, ylabel):
    a2 = ax.twinx()
    a2.spines["right"].set_visible(True)
    a2.tick_params(labelsize=7)
    a2.set_ylabel(ylabel, fontsize=7.5, color=INK)
    return a2


def status_strip(ax, t, st, eps, e_t):
    """Top row: online pose / no pose / initialising, tracking-loss IDs. Bottom row: scale-drift episodes."""
    cols = {0: INIT_COLOUR, 1: OK_COLOUR, 2: NOPOSE_COLOUR}
    for a, b, v in runs_of(list(st)):
        ax.axvspan(e_t[a], e_t[b + 1], ymin=0.45, ymax=1.0, color=cols[v], lw=0)
    ax.axvspan(e_t[0], e_t[-1], ymin=0.0, ymax=0.38, color="#f2f2f2", lw=0)
    for e in eps:
        x = (e["t_start"] + e["t_end"]) / 2
        if e["kind"] == "scale_drift":
            ax.axvspan(e["t_start"], e["t_end"], ymin=0.0, ymax=0.38, color=SCALE_SHADE, lw=0)
            ax.text(x, 0.19, e["id"], ha="center", va="center", fontsize=6.5, color="white", fontweight="bold",
                    clip_on=True)
        else:
            ax.text(x, 0.725, e["id"], ha="center", va="center", fontsize=7, color="white", fontweight="bold",
                    clip_on=True)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.19, 0.725])
    ax.set_yticklabels(["scale", "pose"], fontsize=6.5, color=MUTED)
    ax.tick_params(axis="y", length=0)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)


def shade(axes, eps):
    for ax in axes:
        for e in eps:
            scale = e["kind"] == "scale_drift"
            ax.axvspan(e["t_start"], e["t_end"], color=SCALE_SHADE if scale else EP_SHADE,
                       alpha=0.09 if scale else 0.13, lw=0, zorder=0)


def frame_axis(ax, t, frame):
    sec = ax.secondary_xaxis("top", functions=(lambda x: np.interp(x, t, frame), lambda v: np.interp(v, frame, t)))
    sec.set_xlabel("frame index", color=MUTED, fontsize=7.5)
    sec.tick_params(colors=MUTED, labelsize=7)


def title_text(ids: dict, metrics: dict) -> str:
    kf = (((metrics.get("ate") or {}).get("kf") or {}).get("largest_map") or {}).get("rmse")
    cov = (metrics.get("coverage") or {}).get("largest_final_map")
    nm = ((metrics.get("ate") or {}).get("final") or {}).get("n_maps")
    cov_s = f"{cov:.0%}" if cov is not None else "n/a"
    nm_s = f"{nm} map{'s' if nm != 1 else ''}" if nm is not None else "maps n/a"
    return (f"{ids['system']} · {ids['dataset']}/{ids['sequence']} · run {ids['run']} · ATE_kf {fmt_m(kf)} · "
            f"coverage {cov_s} · {nm_s}")


# --------------------------------------------------------------------------- the cause figure
# Rows (group, kind, signal): cause groups as in thresholds.yaml 'causes'; ORB rows for ORB-SLAM3 runs only.
GROUP_COLOURS = {"ORB": "#4e79a7", "Episodes": "#c0392b", "Lighting": "#d39b00", "Pure rotation": "#7b3294",
                 "Fast / jerky motion": "#e8601c", "Blur": "#1b9e77", "Texture": "#8c564b",
                 "ORB support": "#4e79a7"}
SIGNAL_ROWS = [("Lighting", "brightness"), ("Lighting", "brightness_change"), ("Lighting", "exposure"),
               ("Pure rotation", "angular_speed"), ("Pure rotation", "parallax"),
               ("Fast / jerky motion", "image_motion"), ("Fast / jerky motion", "angular_accel"),
               ("Blur", "sharpness"),
               ("Texture", "fast_corners"), ("Texture", "coverage")]
# signal -> (y label, description above the panel, log y, needs GT, needs the epipolar depth)
SIGNAL_STYLE = {
    "brightness": ("brightness\n[grey]", "mean brightness [grey 0–255]", False, False, False),
    "brightness_change": ("Δ brightness\n[grey]", "brightness change over 0.2 s (smoothed) [grey]", False, False,
                          False),
    "exposure": ("exposure\n[%]", "under- / overexposed pixels (< 5 or > 250) [%]", False, False, False),
    "angular_speed": ("ω\n[°/s]", "GT angular speed [°/s]", False, True, False),
    "parallax": ("parallax\n[°] (log)", "parallax angle over 1 s at the median scene depth [°]", True, True, True),
    "image_motion": ("image motion\n[px/frame]", "expected image motion f·ω·Δt + f·v·Δt/d [px/frame]", False, True,
                     True),
    "angular_accel": ("α\n[rad/s²]", "GT angular acceleration [rad/s²]", False, True, False),
    "sharpness": ("sharpness\n(rel., log)", "sharpness (Laplacian variance) / local running median (±1 s)", True,
                  False, False),
    "fast_corners": ("FAST corners\n(rel.)", "FAST corners / sequence median", False, False, False),
    "coverage": ("coverage\n[share]", "feature coverage: share of 8×6 grid cells with ≥ 1 corner", False, False,
                 False),
}
PRE_SHADE, EP_LIGHT = "#8c8c8c", "#e15759"
YLABEL_X = -0.065                     # y labels of every panel at the same x (axes fraction): the group bars sit left


def ate_text(system: str, metrics: dict) -> str:
    """ATE_kf for ORB-SLAM3 and MASt3R-SLAM, ATE_final for DPV-SLAM (statusRuns.png ATE_SHOWN)."""
    from eval.plots.status_runs import ATE_SHOWN
    key = ATE_SHOWN.get(system or "", "kf")
    v = (((metrics.get("ate") or {}).get(key) or {}).get("largest_map") or {}).get("rmse")
    return f"ATE_{key} {fmt_m(v)}"


def cause_title(ids: dict, metrics: dict) -> str:
    cov = (metrics.get("coverage") or {}).get("largest_final_map")
    return (f"{ids['system']} · {ids['dataset']}/{ids['sequence']} · run {ids['run']} · "
            f"{ate_text(ids['system'], metrics)} · coverage {f'{cov:.0%}' if cov is not None else 'n/a'}")


def _log_axis(ax, ticks=(0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100)):
    from matplotlib.ticker import FixedLocator, NullFormatter
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator(list(ticks)))
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.yaxis.set_minor_formatter(NullFormatter())


def _strip_axis(ax, label):
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_ylabel(label, fontsize=7.5, color=INK, rotation=0, ha="right", va="center")
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)


def _side_legend(ax, handles):
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.003, 0.5), fontsize=6.5, frameon=False,
              handlelength=1.2, borderaxespad=0.0, labelspacing=0.25)


def _signal_panel(ax, name, spec, t, sig, wins, colour, smeta):
    ylab, desc, logy, need_gt, need_epi = SIGNAL_STYLE[name]
    style(ax, ylab)
    lines = [f"{spec['low']:g}" if "low" in spec else None, f"{spec['high']:g}" if "high" in spec else None]
    ax.set_title(f"{desc} · threshold {' / '.join(x for x in lines if x)}", loc="left", fontsize=7, color=INK,
                 pad=2)
    col = spec["column"]
    if not has(sig, [col]):
        note = (gt_note(smeta) if need_gt else None) or (epi_note(smeta) if need_epi else None) or \
            (f"{col} not in the signals (recompute them)" if col not in sig else "no values for this sequence")
        empty(ax, note)
        ax.set_yticks([])
        return
    y = sig[col].to_numpy(float)
    ax.plot(t, y, color=INK, lw=0.7, zorder=3)
    if logy:
        _log_axis(ax)
    for side in ("low", "high"):
        if side not in spec:
            continue
        v = spec[side]
        ax.axhline(v, color=colour, lw=1.0, ls="--", zorder=4)
        beyond = (y > v) if side == "high" else (y < v)
        where = np.nan_to_num(beyond & wins, nan=0).astype(bool)
        if where.any():
            ax.fill_between(t, v, y, where=where, color=colour, alpha=0.55, lw=0, zorder=2, interpolate=False)


def cause_figure(path, t, frame, states, st, eps, sig, sup, system, smeta, ids, metrics, ep_src, warn, cfg):
    """The reduced cause figure (module docstring): group bars left, one y axis per panel."""
    plt = mpl()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from eval.causes.classify import pre_window
    from eval.plots.common import STATE_COLOURS, OTHER_STATE
    orb = system == "orbslam3"
    rows = ([("ORB", "state", None)] if orb else []) + [("Episodes", "pose", None), ("Episodes", "episodes", None)]
    rows += [(g, "signal", n) for g, n in SIGNAL_ROWS]
    if orb:
        rows.append(("ORB support", "support", None))
    hr = {"state": 0.42, "pose": 0.42, "episodes": 0.42, "signal": 1.0, "support": 1.4}
    heights = [hr[k] for _, k, _ in rows]
    fig, axes = plt.subplots(len(rows), 1, figsize=(14, 1.12 * sum(heights) + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.55})
    fig.subplots_adjust(left=0.125, right=0.86, top=1 - 0.95 / (1.12 * sum(heights) + 1.6), bottom=0.04)
    e_t = edges(t)
    tl_eps = [e for e in eps if e["kind"] == "tracking_loss"]
    wins = np.zeros(len(t), bool)
    spans = []
    for e in tl_eps:
        _, a, b = pre_window(t, e, cfg)
        wins |= (t >= a) & (t <= b)
        spans.append((a, b))
    for ax, (g, kind, name) in zip(axes, rows):
        colour = GROUP_COLOURS[g]
        if kind == "state":
            ps = plot_states(states)
            for a, b, v in runs_of(list(ps)):
                ax.axvspan(e_t[a], e_t[b + 1], color=STATE_COLOURS.get(v, OTHER_STATE), lw=0)
            _strip_axis(ax, "tracking\nstate")
            _side_legend(ax, [Patch(color=STATE_COLOURS[s], label=s) for s in
                              ("OK", "RECENTLY_LOST", "LOST", "NOT_INITIALIZED") if s in STATE_COLOURS])
        elif kind == "pose":
            cols = {0: INIT_COLOUR, 1: OK_COLOUR, 2: NOPOSE_COLOUR}
            for a, b, v in runs_of(list(st)):
                ax.axvspan(e_t[a], e_t[b + 1], color=cols[v], lw=0)
            _strip_axis(ax, "pose")
            _side_legend(ax, [Patch(color=OK_COLOUR, label="valid online pose"),
                              Patch(color=NOPOSE_COLOUR, label="no pose"),
                              Patch(color=INIT_COLOUR, label="initialising")])
        elif kind == "episodes":
            ax.axvspan(e_t[0], e_t[-1], color="#f4f4f4", lw=0)
            for a, b in spans:
                ax.axvspan(a, b, color=PRE_SHADE, alpha=0.35, lw=0)
            span = e_t[-1] - e_t[0]
            for e in tl_eps:
                ax.axvspan(e["t_start"], e["t_end"], ymin=0.12, ymax=0.88, color=colour, lw=0)
                if e["t_end"] - e["t_start"] > 0.025 * span:     # label inside the bar, else right of it
                    ax.text((e["t_start"] + e["t_end"]) / 2, 0.5, e["id"], ha="center", va="center", fontsize=7,
                            color="white", fontweight="bold", clip_on=True)
                else:
                    ax.text(e["t_end"] + 0.003 * span, 0.5, e["id"], ha="left", va="center", fontsize=7,
                            color=colour, fontweight="bold", clip_on=True)
            if not tl_eps:
                ax.text(0.5, 0.5, "no tracking-loss episode", transform=ax.transAxes, ha="center", va="center",
                        fontsize=7, color=MUTED, style="italic")
            _strip_axis(ax, "episodes")
        elif kind == "signal":
            _signal_panel(ax, name, cfg["signals"][name], t, sig, wins, colour, smeta)
        else:   # ORB support
            style(ax, "per frame\n(log)")
            ax.set_title("ORB-SLAM3 features, matches and inliers per frame", loc="left", fontsize=7, color=INK,
                         pad=2)
            hs = []
            for c, (lab, lc) in {"n_features": ("features", "#9d9d9d"), "n_matches": ("matches", "#4c78a8"),
                                 "n_inliers": ("inliers", "#2e7d32")}.items():
                if has(sup, [c]):
                    hs.append(ax.plot(t, sup[c], color=lc, lw=0.8, label=lab)[0])
            if hs:
                thr_in = cfg.get("orb_tracking_min_inliers", TRACK_MIN_INLIERS)
                ax.axhline(thr_in, color=colour, lw=1.0, ls="--")
                hs.append(Line2D([], [], color=colour, lw=1.0, ls="--",
                                 label=f"ORB tracking threshold ({thr_in} inliers)"))
                ax.set_yscale("symlog", linthresh=10, linscale=0.4)
                from matplotlib.ticker import FixedLocator, NullFormatter
                top = max(float(np.nanmax(sup[c])) for c in ("n_features", "n_matches", "n_inliers")
                          if has(sup, [c]))
                ax.set_ylim(0, max(top, 100) * 1.4)
                ax.yaxis.set_major_locator(FixedLocator([0, 10, 30, 100, 300, 1000, 3000]))
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
                ax.yaxis.set_minor_formatter(NullFormatter())
                _side_legend(ax, hs)
            else:
                empty(ax, "no per-frame counts in poses_per_image.csv")
        if kind in ("signal", "support"):
            for a, b in spans:
                ax.axvspan(a, b, color=PRE_SHADE, alpha=0.18, lw=0, zorder=0)
            for e in tl_eps:
                ax.axvspan(e["t_start"], e["t_end"], color=EP_LIGHT, alpha=0.13, lw=0, zorder=0)
            ax.yaxis.set_label_coords(YLABEL_X, 0.5)
        else:
            ax.yaxis.set_label_coords(-0.012, 0.5)        # strips: no y ticks, label right next to the axis
    axes[-1].set_xlabel("time [s]", fontsize=8)
    axes[-1].set_xlim(e_t[0], e_t[-1])
    axes[-1].tick_params(axis="x", labelsize=7.5)
    frame_axis(axes[0], t, frame)
    # group bars + vertical names, left of the y labels; one bar per run of rows of the same group
    k = 0
    while k < len(rows):
        g = rows[k][0]
        j = k
        while j + 1 < len(rows) and rows[j + 1][0] == g:
            j += 1
        top, bot = axes[k].get_position().y1, axes[j].get_position().y0
        x0 = axes[k].get_position().x0
        fig.add_artist(Rectangle((x0 - 0.083, bot), 0.005, top - bot, transform=fig.transFigure,
                                 color=GROUP_COLOURS[g], lw=0))
        fig.text(x0 - 0.090, (top + bot) / 2, g, rotation=90, ha="center", va="center", fontsize=8,
                 fontweight="bold", color=GROUP_COLOURS[g])
        k = j + 1
    w = cfg["pre_episode_window"]
    y_top = axes[0].get_position().y1
    fig.text(0.125, y_top + 0.62 / fig.get_figheight(), cause_title(ids, metrics), fontsize=11, ha="left",
             va="bottom", color=INK)
    fig.text(0.125, y_top + 0.42 / fig.get_figheight(),
             f"Grey: pre-episode window ({w['before_last_pose_s']:g} s before the last valid pose to "
             f"{w['after_last_pose_s']:g} s after it); light red: episode (no pose). Dashed lines: thresholds "
             f"(eval/causes/thresholds.yaml); filled: threshold exceeded inside the pre-episode window.",
             fontsize=7.5, ha="left", va="bottom", color=MUTED)
    foot = f"episodes: {ep_src}. Signals: {smeta.get('code_version', '?')}, GT time offset " \
           f"{round(1e3 * (smeta.get('gt_time_offset_s') or 0)) + 0:+d} ms, epipolar check " \
           f"{(smeta.get('epipolar') or {}).get('status', '?')}." + (f" {warn}" if warn else "")
    fig.text(0.125, 0.04 - 0.55 / fig.get_figheight(), foot, fontsize=6.5, color=MUTED, va="top")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- heatmap, profile
def heat_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("worse", ["#ffffff", "#fcbba1", "#ef3b2c", "#99000d"])
    cm.set_bad(NAN_GREY)
    return cm


def row_note(col: str, smeta: dict) -> str:
    if col in GT_COLS or col in ("z_parallax_deg",):
        n = gt_note(smeta)
        if n:
            return n
        if col in ("z_dynamic_share", "z_parallax_deg", "z_rot_parallax_ratio"):
            return epi_note(smeta) or ""
    return ""


def heatmap_figure(path, t, frame, st, eps, Z: pd.DataFrame, smeta, ids, metrics, ep_src):
    plt = mpl()
    n = len(Z_ROWS)
    fig, axes = plt.subplots(2, 1, figsize=(14, 0.32 * n + 1.6), sharex=True,
                             gridspec_kw={"height_ratios": [0.5, 0.32 * n], "hspace": 0.05})
    e_t = edges(t)
    status_strip(axes[0], t, st, eps, e_t)
    ax = axes[1]
    M = np.vstack([np.clip(Z[c].to_numpy(float), 0, Z_MAX) if c in Z else np.full(len(t), np.nan)
                   for _, c in Z_ROWS])
    im = ax.pcolormesh(e_t, np.arange(n + 1), np.ma.masked_invalid(M), cmap=heat_cmap(), vmin=0, vmax=Z_MAX,
                       shading="flat")
    ax.set_facecolor(NAN_GREY)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels([lab for lab, _ in Z_ROWS], fontsize=7)
    ax.invert_yaxis()
    for k, (_, c) in enumerate(Z_ROWS):
        note = row_note(c, smeta) if (c not in Z or not np.isfinite(Z[c]).any()) else ""
        if c == "z_support" and not np.isfinite(Z[c]).any():
            note = "no logged support signal"
        if note:
            ax.text(e_t[0] + 0.01 * (e_t[-1] - e_t[0]), k + 0.5, note, fontsize=6.5, va="center", color=INK,
                    style="italic")
        ax.axhline(k, color="white", lw=0.6)
    for e in eps:
        scale = e["kind"] == "scale_drift"
        for x in (e["t_start"], e["t_end"]):
            for a in axes:
                a.axvline(x, color=SCALE_SHADE if scale else INK, lw=0.8, ls="--" if scale else "-")
    ax.set_xlabel("time [s]")
    ax.set_xlim(e_t[0], e_t[-1])
    frame_axis(axes[0], t, frame)
    cb = fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01)
    cb.set_label("robust z, worse side (median / MAD of the sequence)", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.suptitle(title_text(ids, metrics), fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.0, f"grey = not available; z clipped to [0, {Z_MAX:g}]; vertical lines = episode start / end: "
             f"tracking loss solid ({ep_src}), scale drift dashed", fontsize=6.5, color=MUTED)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def profile_table(t, eps, Z: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for e in eps:
        for win, (a, b) in (("before", (e["t_start"] - PRE_S, e["t_start"])), ("during", (e["t_start"], e["t_end"]))):
            sel = (t >= a) & (t < b)
            for lab, c in Z_ROWS:
                v = Z[c].to_numpy(float)[sel] if c in Z else np.array([])
                v = v[np.isfinite(v)]
                rows.append({"episode": e["id"], "kind": e["kind"], "r_median": e.get("r_median"),
                             "t_start_s": round(float(e["t_start"]), 3),
                             "t_end_s": round(float(e["t_end"]), 3), "recovered": e["recovered"], "window": win,
                             "signal": c.removeprefix("z_"), "label": lab,
                             "median_z": float(np.median(v)) if v.size else np.nan, "n_frames": int(v.size)})
    cols = ["episode", "kind", "r_median", "t_start_s", "t_end_s", "recovered", "window", "signal", "label",
            "median_z", "n_frames"]
    return pd.DataFrame(rows, columns=cols)


def profile_figure(path, P: pd.DataFrame, eps, ids, metrics, ep_src):
    plt = mpl()
    k = max(len(eps), 1)
    fig, axes = plt.subplots(k, 1, figsize=(14, 2.3 * k + 0.9), squeeze=False)
    x = np.arange(len(Z_ROWS))
    labels = [lab for lab, _ in Z_ROWS]
    if not eps:
        ax = axes[0, 0]
        empty(ax, "no tracking-loss or scale-drift episode in this run")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
        style(ax, "median z")
    for i, e in enumerate(eps):
        ax = axes[i, 0]
        style(ax, "median z")
        for j, (win, c, dx) in enumerate((("before", C[0], -0.2), ("during", C[1], 0.2))):
            q = P[(P["episode"] == e["id"]) & (P["window"] == win)].set_index("signal").reindex(
                [c_.removeprefix("z_") for _, c_ in Z_ROWS])
            v = q["median_z"].to_numpy(float)
            ax.bar(x + dx, np.nan_to_num(v), width=0.38, color=c, label=f"{PRE_S:g} s before start" if win ==
                   "before" else "during the episode", edgecolor="white", linewidth=0.8)
            for xx in x[~np.isfinite(v)]:
                ax.text(xx + dx, 0.05, "n/a", ha="center", va="bottom", fontsize=5.5, color=MUTED, rotation=90)
        ax.axhline(0, color=INK, lw=0.7)
        for yv in (2, 3):
            ax.axhline(yv, color=MUTED, lw=0.5, ls=":")
        ax.set_xticks(x)
        ax.set_xticklabels(labels if i == len(eps) - 1 else [], rotation=30, ha="right", fontsize=7)
        if e["kind"] == "scale_drift":
            what = (f"scale drift, r median {e['r_median']:.2f} ({e['direction']}), {e['n_windows']} window{'s' if e['n_windows'] != 1 else ''}; "
                    f"onset ±{e.get('onset_tol', 2):g} s")
        else:
            what = "tracking loss, " + ("recovered" if e["recovered"] else "not recovered")
        ax.set_title(f"{e['id']}: {e['t_start']:.1f}-{e['t_end']:.1f} s ({what})", fontsize=8.5, loc="left",
                     color=SCALE_SHADE if e["kind"] == "scale_drift" else INK)
        lim = np.nanmax(np.abs(P["median_z"].to_numpy(float))) if P["median_z"].notna().any() else 3
        ax.set_ylim(min(-1.5, -lim * 1.05), max(3.5, lim * 1.05))
        if i == 0:
            ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, ncol=2,
                      borderaxespad=0.15)
    fig.suptitle(title_text(ids, metrics) + " · cause profile (positive = worse)", fontsize=10, x=0.01, ha="left")
    fig.text(0.01, 0.0, f"episodes: {ep_src}", fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.02, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- entry points
def plot_run(run_dir: Path, signals_csv: Path | None = None, episodes_csv: Path | None = None,
             signals_root: Path | None = None, allow_mismatch: bool = False) -> list[Path]:
    run_dir = run_root(Path(run_dir))
    seq_dir = run_dir.parent
    meta_p = raw_dir(run_dir) / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    dataset = meta.get("dataset") or seq_dir.parent.name
    sequence = meta.get("sequence") or seq_dir.name
    signals_csv = Path(signals_csv) if signals_csv else default_signals(run_dir, dataset, sequence, signals_root)
    if not signals_csv.exists():
        raise FileNotFoundError(f"no cause signals {signals_csv} (run eval.causes.sequence_signals first)")
    run, sig, smeta, metrics, warn = load(run_dir, signals_csv, allow_mismatch)
    n_run = run_number(run_dir)
    ids = {"system": run.system, "dataset": dataset, "sequence": sequence, "run": n_run}
    ts = run.frames["timestamp"].to_numpy(float)
    t = ts - ts[0]
    frame = np.arange(len(t), dtype=float)
    st = status(run.frames)
    eps = detect_episodes(st, t)
    episodes_csv = episodes_csv or seq_dir / "episodes" / "episodes.csv"
    ep_src = assign_ids(eps, episodes_csv, n_run)
    tl_src = f"tracking loss: {ep_src}"
    s_eps, s_note = scale_episodes(run_dir, float(ts[0]), t, sequence)
    eps = sorted(eps + s_eps, key=lambda e: e["t_start"])
    ep_src = f"tracking loss: {ep_src}; {s_note}"
    sup = support_columns(run, sig)
    Z = sig[[c for c in sig if c.startswith("z_")]].copy()
    Z["z_support"] = sup["z_support"].to_numpy()

    out = run_dir / "eval" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{sequence}_run{n_run}"
    p1, p2 = out / f"cause_{stem}.png", out / f"cause_heatmap_{stem}.png"
    p3, p4 = out / f"cause_profile_{stem}.png", out / f"cause_profile_{stem}.csv"
    cfg = thresholds.load()
    cause_figure(p1, t, frame, run.frames["state"].to_numpy(), st, eps, sig, sup, run.system, smeta, ids, metrics,
                 tl_src, warn, cfg)
    R = classify.classify(sig, t, st, eps, cfg)
    p5 = out / f"causes_{stem}.csv"
    R.to_csv(p5, index=False, float_format="%.4g")
    heatmap_figure(p2, t, frame, st, eps, Z, smeta, ids, metrics, ep_src)
    P = profile_table(t, eps, Z)
    P.to_csv(p4, index=False, float_format="%.4g")
    profile_figure(p3, P, eps, ids, metrics, ep_src)
    n_s = sum(e["kind"] == "scale_drift" for e in eps)
    print(f"[causes] {run_dir}: {len(eps) - n_s} tracking-loss + {n_s} scale-drift episode(s) -> "
          f"{out}/cause_*_{stem}.*")
    return [p1, p2, p3, p4, p5]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path)
    g.add_argument("--sequence-dir", type=Path, help="every run_* of one <system>/<dataset>/<sequence>")
    ap.add_argument("--signals", type=Path, default=None)
    ap.add_argument("--signals-root", type=Path, default=None, help="default <results root>/signals_v2")
    ap.add_argument("--episodes", type=Path, default=None, help="default <sequence dir>/episodes/episodes.csv")
    ap.add_argument("--allow-version-mismatch", action="store_true", help="local tests only")
    a = ap.parse_args(argv)
    runs = [a.run_dir] if a.run_dir else sorted(p for p in a.sequence_dir.glob("run_*") if p.is_dir())
    failed = []
    for r in runs:
        try:
            plot_run(r, a.signals, a.episodes, a.signals_root, a.allow_version_mismatch)
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"[causes] {r}: skipped: {e}")
            failed.append(r)
    if failed and a.run_dir:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
