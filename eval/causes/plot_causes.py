"""Per-run failure-cause figures from the cached sequence signals (eval/causes/sequence_signals.py).

Writes into <run>/eval/plots/:
  cause_<sequence>_run<n>.png          the five cause categories on one time axis (seconds; frame index on top),
                                       panels grouped by a coloured bar left: ORB (tracking state, ORB-SLAM3 only),
                                       Episodes (pose available, episode bars with IDs; DPV-SLAM / MASt3R-SLAM: pose
                                       available only, group "Pose"), Lighting, Pure rotation,
                                       Fast / jerky motion, Blur, Texture, ORB support (ORB-SLAM3 only). Every
                                       signal panel: pre-episode window grey, episode light red, threshold dashed
                                       and filled where exceeded inside the pre-episode window (thresholds.yaml)
  causes_<sequence>_run<n>.csv         classification of every tracking-loss episode (eval/causes/classify.py)
  cause_heatmap_<sequence>_run<n>.png  same strips and group bars, one row per signal of thresholds.yaml coloured by
                                       its robust z on the worse side against the run's baseline (the z of the
                                       classification; 0 white .. >= z_min dark red, NaN grey)
  cause_profile_<sequence>_run<n>.png  per episode: z of every signal in the pre-episode window (bar in its group
  cause_profile_<sequence>_run<n>.csv  colour: flagged / beyond threshold / within) and the median z during it
--figures (cause,heatmap,profile) chooses the figures; causes_<sequence>_run<n>.csv is always written.
Missing signals (no GT, epipolar gate failed, no depth, no system log) are drawn as empty panels / grey rows with
a note: every figure has the same layout. Title ATE: ATE_kf (ORB-SLAM3, MASt3R-SLAM), ATE_final (DPV-SLAM).


Episodes (tracking loss only): from the episode table <sequence dir>/episodes/episodes.csv
(eval/episodes/extract_episodes.py) if it exists (IDs ep01, ...), otherwise detected here with the same definitions:
no online pose (state OK and pose_valid; images the system skips count as their last processed image) after the first
valid pose, gaps joined while the OK phase between them is < MERGE_OK_S, episodes with < BLIP_S without pose that
recover are dropped; the initialisation is never an episode. IDs e1, e2, ... when detected here. Scale drift is in the
timeline and scaleRuns.png (eval/plots), not in these figures.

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
TRACK_MIN_INLIERS = 30
OK_COLOUR, NOPOSE_COLOUR, INIT_COLOUR = "#59a14f", "#e15759", "#bdbdbd"
NAN_GREY = "#c8c8c8"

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


def support_columns(run, sig: pd.DataFrame) -> pd.DataFrame:
    f = run.frames
    out = pd.DataFrame(index=range(len(f)))
    for c in ("n_features", "n_matches", "n_inliers", "n_edges", "conf_median", "match_frac", "kf_overlap"):
        if c in f:
            out[c] = pd.to_numeric(f[c], errors="coerce").to_numpy()
    if "n_inliers" in out and "n_matches" in out:
        with np.errstate(divide="ignore", invalid="ignore"):
            out["inlier_ratio"] = np.where(out["n_matches"] > 0, out["n_inliers"] / out["n_matches"], np.nan)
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


def frame_axis(ax, t, frame):
    sec = ax.secondary_xaxis("top", functions=(lambda x: np.interp(x, t, frame), lambda v: np.interp(v, frame, t)))
    sec.set_xlabel("frame index", color=MUTED, fontsize=7.5)
    sec.tick_params(colors=MUTED, labelsize=7)


# --------------------------------------------------------------------------- the cause figure
# Rows (group, kind, signal): cause groups as in thresholds.yaml 'causes'; ORB rows for ORB-SLAM3 runs only.
GROUP_COLOURS = {"ORB": "#4e79a7", "Episodes": "#c0392b", "Pose": "#c0392b", "Lighting": "#d39b00", "Pure rotation": "#7b3294",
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
    "image_motion": ("image motion\n[px/frame]", "expected image motion f·ω·Δt + f·v·Δt/d [px/frame] "
                     "(translation term 0 where the scene depth d is missing)", False, True, False),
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


def _signal_panel(ax, name, spec, t, sig, colour, smeta, base):
    ylab, desc, logy, need_gt, need_epi = SIGNAL_STYLE[name]
    style(ax, ylab)
    ax.set_title(desc, loc="left", fontsize=7, color=INK, pad=2)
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
    yb = y[base & np.isfinite(y)]
    if yb.size:                                          # median of the run's baseline (reference of the z)
        ax.axhline(float(np.median(yb)), color=colour, lw=1.1, ls="--", zorder=4)


def group_bar(fig, x0: float, top: float, bot: float, group: str, dx: float = 0.083, fontsize: float = 8):
    """Coloured bar + vertical group name left of the panels (figure coordinates)."""
    from matplotlib.patches import Rectangle
    fig.add_artist(Rectangle((x0 - dx, bot), 0.005, top - bot, transform=fig.transFigure, color=GROUP_COLOURS[group],
                             lw=0))
    fig.text(x0 - dx - 0.007, (top + bot) / 2, group, rotation=90, ha="center", va="center", fontsize=fontsize,
             fontweight="bold", color=GROUP_COLOURS[group])


def top_strips(axes, t, e_t, states, st, tl_eps, spans, system):
    """Strips of every cause figure: ORB tracking state, pose available, episode bars (ORB-SLAM3); pose available
    only (DPV-SLAM, MASt3R-SLAM). Returns the number of strips."""
    from matplotlib.patches import Patch
    from eval.plots.common import STATE_COLOURS, OTHER_STATE
    k = 0
    if system == "orbslam3":
        ax = axes[k]
        for a, b, v in runs_of(list(plot_states(states))):
            ax.axvspan(e_t[a], e_t[b + 1], color=STATE_COLOURS.get(v, OTHER_STATE), lw=0)
        _strip_axis(ax, "tracking\nstate")
        _side_legend(ax, [Patch(color=STATE_COLOURS[s], label=s) for s in
                          ("OK", "RECENTLY_LOST", "LOST", "NOT_INITIALIZED") if s in STATE_COLOURS])
        k += 1
    ax = axes[k]
    cols = {0: INIT_COLOUR, 1: OK_COLOUR, 2: NOPOSE_COLOUR}
    for a, b, v in runs_of(list(st)):
        ax.axvspan(e_t[a], e_t[b + 1], color=cols[v], lw=0)
    _strip_axis(ax, "pose")
    _side_legend(ax, [Patch(color=OK_COLOUR, label="valid online pose"), Patch(color=NOPOSE_COLOUR, label="no pose"),
                      Patch(color=INIT_COLOUR, label="initialising")])
    if system != "orbslam3":
        axes[k].yaxis.set_label_coords(-0.012, 0.5)
        return k + 1
    ax = axes[k + 1]
    colour = GROUP_COLOURS["Episodes"]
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
            ax.text(e["t_end"] + 0.003 * span, 0.5, e["id"], ha="left", va="center", fontsize=7, color=colour,
                    fontweight="bold", clip_on=True)
    if not tl_eps:
        ax.text(0.5, 0.5, "no tracking-loss episode", transform=ax.transAxes, ha="center", va="center", fontsize=7,
                color=MUTED, style="italic")
    _strip_axis(ax, "episodes")
    for a in axes[: k + 2]:
        a.yaxis.set_label_coords(-0.012, 0.5)
    return k + 2


def cause_figure(path, t, frame, states, st, eps, sig, sup, system, smeta, ids, metrics, ep_src, warn, cfg):
    """The reduced cause figure (module docstring): group bars left, one y axis per panel."""
    plt = mpl()
    from matplotlib.lines import Line2D
    from eval.causes.classify import pre_window
    orb = system == "orbslam3"
    rows = ([("ORB", "state", None), ("Episodes", "pose", None), ("Episodes", "episodes", None)] if orb
            else [("Pose", "pose", None)])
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
    spans = [pre_window(t, e, cfg)[1:] for e in tl_eps]
    base = classify.baseline_mask(st, t, tl_eps)
    n_top = top_strips(axes, t, e_t, states, st, tl_eps, spans, system)
    for ax, (g, kind, name) in list(zip(axes, rows))[n_top:]:
        colour = GROUP_COLOURS[g]
        if kind == "signal":
            _signal_panel(ax, name, cfg["signals"][name], t, sig, colour, smeta, base)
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
                ax.axhline(thr_in, color=colour, lw=1.0)
                hs.append(Line2D([], [], color=colour, lw=1.0,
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
        group_bar(fig, axes[k].get_position().x0, axes[k].get_position().y1, axes[j].get_position().y0, g)
        k = j + 1
    w = cfg["pre_episode_window"]
    y_top = axes[0].get_position().y1
    fig.text(0.125, y_top + 0.62 / fig.get_figheight(), cause_title(ids, metrics), fontsize=11, ha="left",
             va="bottom", color=INK)
    fig.text(0.125, y_top + 0.42 / fig.get_figheight(),
             f"Grey: pre-episode window ({w['before_last_pose_s']:g} s before the last valid pose to "
             f"{w['after_last_pose_s']:g} s after it); light red: episode (no pose). Dashed lines: median of the "
             f"signal over the run's baseline (online pose, outside episodes), the reference of the z-scores.",
             fontsize=7.5, ha="left", va="bottom", color=MUTED)
    foot = f"episodes: {ep_src}. Signals: {smeta.get('code_version', '?')}, GT time offset " \
           f"{round(1e3 * (smeta.get('gt_time_offset_s') or 0)) + 0:+d} ms, epipolar check " \
           f"{(smeta.get('epipolar') or {}).get('status', '?')}." + (f" {warn}" if warn else "")
    fig.text(0.125, 0.04 - 0.55 / fig.get_figheight(), foot, fontsize=6.5, color=MUTED, va="top")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- heatmap, profile (same format)
SHORT = {"brightness": "brightness", "brightness_change": "Δ brightness 0.2 s", "exposure": "under/overexposed",
         "angular_speed": "angular speed", "parallax": "low parallax", "image_motion": "image motion",
         "angular_accel": "angular accel.", "sharpness": "blur (sharpness)", "fast_corners": "few corners",
         "coverage": "low coverage"}


def heat_cmap():
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("worse", ["#ffffff", "#fcbba1", "#ef3b2c", "#99000d"])
    cm.set_bad(NAN_GREY)
    return cm


def z_matrix(sig: pd.DataFrame, t: np.ndarray, st: np.ndarray, tl_eps: list[dict], cfg: dict) -> np.ndarray:
    """[signal rows (SIGNAL_ROWS order), frames]: robust z on the worse side against the run's baseline (frames with
    an online pose outside the episodes), the z of the classification (classify.z_series)."""
    base = classify.baseline_mask(st, t, tl_eps)
    rows = []
    for _, n in SIGNAL_ROWS:
        spec = cfg["signals"][n]
        x = sig[spec["column"]].to_numpy(float) if spec["column"] in sig else np.full(len(t), np.nan)
        rows.append(classify.z_series(x, base, spec))
    return np.vstack(rows)


def heatmap_figure(path, t, frame, states, st, eps, sig, system, smeta, ids, metrics, ep_src, warn, cfg):
    """Strips as in the cause figure, then one row per signal coloured by its z (worse side, 0 white .. >= z_min
    dark red, NaN grey), rows grouped by cause with the group bars."""
    plt = mpl()
    tl_eps = [e for e in eps if e["kind"] == "tracking_loss"]
    spans = [classify.pre_window(t, e, cfg)[1:] for e in tl_eps]
    n_strips = 3 if system == "orbslam3" else 1
    n = len(SIGNAL_ROWS)
    heights = [0.42] * n_strips + [0.62 * n]            # rows tall enough for the vertical group names
    H = 1.12 * sum(heights) + 1.6
    fig, axes = plt.subplots(len(heights), 1, figsize=(14, H), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.12})
    fig.subplots_adjust(left=0.125, right=0.86, top=1 - 0.95 / H, bottom=0.1)
    e_t = edges(t)
    top_strips(axes, t, e_t, states, st, tl_eps, spans, system)
    ax = axes[-1]
    zmax = cfg["classification"]["z_min"]
    M = z_matrix(sig, t, st, tl_eps, cfg)
    im = ax.pcolormesh(e_t, np.arange(n + 1), np.ma.masked_invalid(np.clip(M, 0, zmax)), cmap=heat_cmap(), vmin=0,
                       vmax=zmax, shading="flat")
    ax.set_facecolor(NAN_GREY)
    ax.set_yticks(np.arange(n) + 0.5)
    ax.set_yticklabels([SHORT[nm] for _, nm in SIGNAL_ROWS], fontsize=7)
    ax.set_ylim(n, 0)
    for k, (g, nm) in enumerate(SIGNAL_ROWS):
        ax.axhline(k, color="white", lw=0.8)
        if not np.isfinite(M[k]).any():
            _, _, _, need_gt, need_epi = SIGNAL_STYLE[nm]
            note = (gt_note(smeta) if need_gt else None) or (epi_note(smeta) if need_epi else None) or "no values"
            ax.text(e_t[0] + 0.01 * (e_t[-1] - e_t[0]), k + 0.5, note, fontsize=6.5, va="center", color=INK,
                    style="italic")
    for a, b in spans:                                   # pre-episode window and episode: outlines over the rows
        ax.axvspan(a, b, fill=False, ec=PRE_SHADE, lw=1.0)
    for e in tl_eps:
        for x in (e["t_start"], e["t_end"]):
            ax.axvline(x, color=GROUP_COLOURS["Episodes"], lw=0.9)
    ax.set_xlim(e_t[0], e_t[-1])
    ax.set_xlabel("time [s]", fontsize=8)
    ax.tick_params(axis="x", labelsize=7.5)
    frame_axis(axes[0], t, frame)
    fig.canvas.draw()
    pos = ax.get_position()
    k = 0
    while k < n:                                          # group bars over the heatmap rows
        g = SIGNAL_ROWS[k][0]
        j = k
        while j + 1 < n and SIGNAL_ROWS[j + 1][0] == g:
            j += 1
        top, bot = pos.y1 - pos.height * k / n, pos.y1 - pos.height * (j + 1) / n
        group_bar(fig, pos.x0, top - 0.002, bot + 0.002, g, dx=0.093, fontsize=7)
        k = j + 1
    for a in axes[:n_strips]:
        p = a.get_position()
        if a is axes[0] and system == "orbslam3":
            group_bar(fig, p.x0, p.y1, p.y0, "ORB", dx=0.093)
    if system == "orbslam3":
        p0, p1 = axes[1].get_position(), axes[2].get_position()
        group_bar(fig, p0.x0, p0.y1, p1.y0, "Episodes", dx=0.093)
    else:
        p0 = axes[0].get_position()
        group_bar(fig, p0.x0, p0.y1, p0.y0, "Pose", dx=0.093)
    cax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.01, pos.height])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(f"robust z, worse side (0 .. ≥ {zmax:g})", fontsize=7)
    cb.ax.tick_params(labelsize=7)
    y_top = axes[0].get_position().y1
    fig.text(0.125, y_top + 0.62 / H, cause_title(ids, metrics) + " · cause heatmap", fontsize=11, ha="left",
             va="bottom", color=INK)
    w = cfg["pre_episode_window"]
    fig.text(0.125, y_top + 0.42 / H,
             f"z against this run's baseline (online pose, outside episodes; median / MAD), the z of the "
             f"classification. Grey outline: pre-episode window ({w['before_last_pose_s']:g} s before the last valid "
             f"pose to {w['after_last_pose_s']:g} s after it); red lines: episode start / end; grey cells: not "
             f"available.", fontsize=7.5, ha="left", va="bottom", color=MUTED)
    fig.text(0.125, pos.y0 - 0.75 / H, f"episodes: {ep_src}." + (f" {warn}" if warn else ""), fontsize=6.5,
             color=MUTED, va="top")
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


PROFILE_COLUMNS = ["episode", "t_start_s", "t_end_s", "recovered", "window", "group", "signal", "value", "z",
                   "beyond_threshold", "flagged", "n_frames"]


def profile_table(sig, t, st, eps, cfg) -> pd.DataFrame:
    """Per tracking-loss episode and signal: the classification in the pre-episode window ('pre': value = 90th
    percentile on the worse side, its z, beyond threshold, flagged) and the median z during the episode ('during')."""
    tl_eps = [e for e in eps if e["kind"] == "tracking_loss"]
    base = classify.baseline_mask(st, t, tl_eps)
    rows = []
    for e in tl_eps:
        _, a, b = classify.pre_window(t, e, cfg)
        win = (t >= a) & (t <= b)
        dur = (t >= e["t_start"]) & (t < e["t_end"])
        for g, nm in SIGNAL_ROWS:
            spec = cfg["signals"][nm]
            x = sig[spec["column"]].to_numpy(float) if spec["column"] in sig else np.full(len(t), np.nan)
            r = classify.evaluate_signal(x, win, base, spec, cfg)
            beyond = bool(np.isfinite(r["value"]) and ((("high" in spec) and r["value"] > spec["high"]) or
                                                     (("low" in spec) and r["value"] < spec["low"])))
            common = {"episode": e["id"], "t_start_s": round(float(e["t_start"]), 3),
                      "t_end_s": round(float(e["t_end"]), 3), "recovered": e["recovered"], "group": g, "signal": nm}
            rows.append(common | {"window": "pre", "value": r["value"], "z": r["z"], "beyond_threshold": beyond,
                                  "flagged": r["flag"], "n_frames": int((win & np.isfinite(x)).sum())})
            zd = classify.z_series(x, base, spec)[dur]
            zd = zd[np.isfinite(zd)]
            rows.append(common | {"window": "during", "value": np.nan, "z": float(np.median(zd)) if zd.size else np.nan,
                                  "beyond_threshold": np.nan, "flagged": np.nan, "n_frames": int(zd.size)})
    return pd.DataFrame(rows, columns=PROFILE_COLUMNS)


def profile_figure(path, P: pd.DataFrame, R: pd.DataFrame, eps, ids, metrics, ep_src, warn, cfg):
    """Per tracking-loss episode: z of every signal in the pre-episode window (bar in its group colour: solid =
    flagged, light = beyond threshold but z < z_min, outline = within threshold) and the median z during the episode
    (grey dot); z_min dashed. Title per episode: causes and primary cause of the classification."""
    plt = mpl()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    tl_eps = [e for e in eps if e["kind"] == "tracking_loss"]
    k = max(len(tl_eps), 1)
    fig, axes = plt.subplots(k, 1, figsize=(14, 2.5 * k + 1.4), squeeze=False)
    names = [nm for _, nm in SIGNAL_ROWS]
    x = np.arange(len(names))
    zmin = cfg["classification"]["z_min"]
    lim = np.nanmax(np.abs(P["z"].to_numpy(float))) if len(P) and P["z"].notna().any() else zmin
    for i in range(k):
        ax = axes[i, 0]
        style(ax, "z (worse side)")
        ax.set_xticks(x)
        ax.set_xticklabels([SHORT[nm] for nm in names] if i == k - 1 else [], rotation=30, ha="right", fontsize=7)
        if i == k - 1:
            for lab, (g, _) in zip(ax.get_xticklabels(), SIGNAL_ROWS):
                lab.set_color(GROUP_COLOURS[g])
        if not tl_eps:
            empty(ax, "no tracking-loss episode in this run")
            continue
        e = tl_eps[i]
        q = P[P["episode"] == e["id"]]
        pre = q[q["window"] == "pre"].set_index("signal").reindex(names)
        dur = q[q["window"] == "during"].set_index("signal").reindex(names)
        for j, (g, nm) in enumerate(SIGNAL_ROWS):
            z = pre.at[nm, "z"]
            c = GROUP_COLOURS[g]
            if not np.isfinite(z):
                ax.text(j, 0.05, "n/a", ha="center", va="bottom", fontsize=6, color=MUTED, rotation=90)
                continue
            if pre.at[nm, "flagged"] is True or pre.at[nm, "flagged"] == 1:
                ax.bar(j, z, width=0.6, color=c, edgecolor=c)
            elif pre.at[nm, "beyond_threshold"] is True or pre.at[nm, "beyond_threshold"] == 1:
                ax.bar(j, z, width=0.6, color=c, alpha=0.35, edgecolor=c)
            else:
                ax.bar(j, z, width=0.6, fill=False, edgecolor=c, lw=1.0)
        ax.plot(x, dur["z"].to_numpy(float), "o", color=MUTED, ms=4, ls="", zorder=5)
        ax.axhline(0, color=INK, lw=0.7)
        ax.axhline(zmin, color=INK, lw=0.8)
        lo = np.nanmin(q["z"].to_numpy(float)) if q["z"].notna().any() else 0.0
        ax.set_ylim(min(-2.0, lo * 1.1), max(zmin + 1, lim * 1.05))
        ax.set_xlim(-0.6, len(names) - 0.4)
        r = R[R["episode"] == e["id"]]
        cz = f"{r['causes'].iloc[0]} · primary {r['primary_cause'].iloc[0]}" if len(r) else ""
        if len(r) and r["blur_subtype"].iloc[0]:
            cz += f" ({r['blur_subtype'].iloc[0]})"
        ax.set_title(f"{e['id']}: {e['t_start']:.1f}–{e['t_end']:.1f} s, "
                     f"{'recovered' if e['recovered'] else 'not recovered'} · causes: {cz}", loc="left", fontsize=8.5,
                     color=INK)
    hs = [Patch(color=INK, label="pre-episode window: flagged (beyond threshold and z ≥ "
                f"{zmin:g})"),
          Patch(color=INK, alpha=0.35, label="beyond threshold, z too small"),
          Patch(fill=False, ec=INK, label="within threshold"),
          Line2D([], [], marker="o", ls="", color=MUTED, label="median z during the episode"),
          Line2D([], [], color=INK, label=f"z_min = {zmin:g}")]
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.06, 1 - 0.75 / (2.5 * k + 1.4)), ncol=5, fontsize=7,
               frameon=False)
    fig.suptitle(cause_title(ids, metrics) + " · cause profile (bar colours: cause groups)", fontsize=11, x=0.06,
                 ha="left", y=1 - 0.2 / (2.5 * k + 1.4))
    fig.text(0.06, 0.005, f"episodes: {ep_src}." + (f" {warn}" if warn else ""), fontsize=6.5, color=MUTED)
    fig.tight_layout(rect=(0.03, 0.03, 1, 1 - 1.0 / (2.5 * k + 1.4)))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- entry points
FIGURES = ("cause", "heatmap", "profile")
def plot_run(run_dir: Path, signals_csv: Path | None = None, episodes_csv: Path | None = None,
             signals_root: Path | None = None, allow_mismatch: bool = False,
             figures: tuple = FIGURES) -> list[Path]:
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
    tl_src = f"tracking loss: {assign_ids(eps, episodes_csv, n_run)}"
    sup = support_columns(run, sig)
    out = run_dir / "eval" / "plots"
    out.mkdir(parents=True, exist_ok=True)
    stem = f"{sequence}_run{n_run}"
    cfg = thresholds.load()
    states = run.frames["state"].to_numpy()
    written = []
    R = classify.classify(sig, t, st, eps, cfg)
    p = out / f"causes_{stem}.csv"
    R.to_csv(p, index=False, float_format="%.4g")
    written.append(p)
    if "cause" in figures:
        p = out / f"cause_{stem}.png"
        cause_figure(p, t, frame, states, st, eps, sig, sup, run.system, smeta, ids, metrics, tl_src, warn, cfg)
        written.append(p)
    if "heatmap" in figures:
        p = out / f"cause_heatmap_{stem}.png"
        heatmap_figure(p, t, frame, states, st, eps, sig, run.system, smeta, ids, metrics, tl_src, warn, cfg)
        written.append(p)
    if "profile" in figures:
        P = profile_table(sig, t, st, eps, cfg)
        p = out / f"cause_profile_{stem}.csv"
        P.to_csv(p, index=False, float_format="%.4g")
        written.append(p)
        p = out / f"cause_profile_{stem}.png"
        profile_figure(p, P, R, eps, ids, metrics, tl_src, warn, cfg)
        written.append(p)
    print(f"[causes] {run_dir}: {len(eps)} tracking-loss episode(s) -> {', '.join(x.name for x in written)} in {out}")
    return written


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-dir", type=Path)
    g.add_argument("--sequence-dir", type=Path, help="every run_* of one <system>/<dataset>/<sequence>")
    ap.add_argument("--signals", type=Path, default=None)
    ap.add_argument("--signals-root", type=Path, default=None, help="default <results root>/signals_v2")
    ap.add_argument("--episodes", type=Path, default=None, help="default <sequence dir>/episodes/episodes.csv")
    ap.add_argument("--allow-version-mismatch", action="store_true", help="local tests only")
    ap.add_argument("--figures", default=",".join(FIGURES),
                    help="comma-separated subset of cause,heatmap,profile (causes_*.csv is always written)")
    a = ap.parse_args(argv)
    runs = [a.run_dir] if a.run_dir else sorted(p for p in a.sequence_dir.glob("run_*") if p.is_dir())
    failed = []
    for r in runs:
        try:
            plot_run(r, a.signals, a.episodes, a.signals_root, a.allow_version_mismatch,
                     tuple(f.strip() for f in a.figures.split(",") if f.strip()))
        except (FileNotFoundError, ValueError, KeyError) as e:
            print(f"[causes] {r}: skipped: {e}")
            failed.append(r)
    if failed and a.run_dir:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
