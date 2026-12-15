"""Per-run failure-cause figures from the cached sequence signals (eval/causes/sequence_signals.py).

Writes into <run>/eval/plots/:
  cause_<sequence>_run<n>.png          stacked panels on one time axis (seconds; frame index on top):
                                       status strip + episode shading, GT motion, parallax, shake, sharpness,
                                       brightness, saturation, texture, system support, dynamic share, scale r(t)
  cause_heatmap_<sequence>_run<n>.png  status strip, one row per signal coloured by the signed robust z-score
                                       (only the "worse" side: 0 white .. >= 3 dark red, NaN grey)
  cause_profile_<sequence>_run<n>.png  per episode: median z of every signal in the PRE_S before the episode
  cause_profile_<sequence>_run<n>.csv  start and during the episode (input for the cause annotation)
Missing signals (no GT, epipolar gate failed, no depth, no system log) are drawn as empty panels / grey rows with
a note: every figure has the same layout.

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

from eval.plots.common import GRID, INK, MUTED, edges, fmt_m, mpl, runs_of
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
    """0 = before the first valid pose (initialisation), 1 = online pose, 2 = no pose."""
    valid = (frames["state"].to_numpy() == "OK") & frames["pose_valid"].to_numpy(bool)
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


# --------------------------------------------------------------------------- figures
def cause_figure(path, t, frame, st, eps, sig, sup, system, smeta, run_dir, ids, metrics, ep_src, warn):
    plt = mpl()
    from eval.plots import scale_drift
    heights = [0.5] + [1.0] * 10
    fig, axes = plt.subplots(len(heights), 1, figsize=(14, 19), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.32})
    e_t = edges(t)
    status_strip(axes[0], t, st, eps, e_t)
    gnote, enote = gt_note(smeta), epi_note(smeta)
    S = sig

    def rel(c):
        m = np.nanmedian(S[c]) if c in S and np.isfinite(S[c]).any() else np.nan
        return S[c] / m if np.isfinite(m) and m > 0 else S[c] * np.nan

    # 1 GT speeds
    ax = axes[1]
    style(ax, "angular speed\n[°/s]")
    if has(S, ["gt_w_dps"]):
        h1 = line(ax, t, S["gt_w_dps"], C[1], "GT angular speed [°/s]")
        a2 = twin(ax, "linear speed\n[m/s]")
        h2 = line(a2, t, S["gt_v_mps"], C[0], "GT linear speed [m/s] (right)")
        legend(ax, [h1, h2])
    else:
        empty(ax, gnote or "no GT at the image times")
    # 2 parallax + rotation dominance
    ax = axes[2]
    style(ax, "parallax 1 s\n[°] (log)")
    if has(S, ["parallax_deg"]):
        h1 = line(ax, t, S["parallax_deg"], C[0], f"parallax over {smeta.get('settings', {}).get('parallax_window_s', 1)} s "
                  "at median scene depth [°]")
        ax.set_yscale("log")
        a2 = twin(ax, "rotation / parallax\n(log)")
        h2 = line(a2, t, S["rot_parallax_ratio"], C[1], "rotation angle / parallax angle (right)", lw=0.7)
        a2.set_yscale("log")
        a2.axhline(1, color=MUTED, lw=0.6, ls=":")
        from matplotlib.ticker import NullFormatter
        for a_ in (ax, a2):
            a_.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
            a_.yaxis.set_minor_formatter(NullFormatter())
        legend(ax, [h1, h2])
    else:
        empty(ax, gnote or enote or "no parallax (no triangulated depth)")
    # 3 angular acceleration / shake
    ax = axes[3]
    style(ax, "angular accel.\n[rad/s²]")
    if has(S, ["gt_alpha_radps2"]):
        h1 = line(ax, t, S["gt_alpha_radps2"], C[0], "GT angular acceleration [rad/s²]", lw=0.7)
        a2 = twin(ax, "shake index")
        h2 = line(a2, t, S["shake_index"], C[1], "shake index (right)", lw=0.9)
        legend(ax, [h1, h2])
    else:
        empty(ax, gnote or "no GT at the image times")
    # 4 sharpness
    ax = axes[4]
    style(ax, "sharpness\n(relative, log)")
    if has(S, ["sharpness_rel"]):
        h1 = line(ax, t, S["sharpness_rel"], C[0], "sharpness / local running median (±1 s)", lw=0.7)
        h2 = line(ax, t, rel("sharpness"), C[1], "sharpness / sequence median", lw=0.9)
        ax.set_yscale("log")
        from matplotlib.ticker import FixedLocator, NullFormatter
        ax.yaxis.set_major_locator(FixedLocator([0.125, 0.25, 0.5, 1, 2, 4, 8, 16]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axhline(1, color=MUTED, lw=0.6, ls=":")
        legend(ax, [h1, h2])
    else:
        empty(ax, "no image signals")
    # 5 brightness
    ax = axes[5]
    style(ax, "brightness\n[grey 0-255]")
    if has(S, ["brightness"]):
        h1 = line(ax, t, S["brightness"], C[0], "mean grey")
        a2 = twin(ax, "|Δ brightness|")
        h2 = line(a2, t, S["brightness_change"], C[1], "|Δ| to previous frame (right)", lw=0.6)
        legend(ax, [h1, h2])
    else:
        empty(ax, "no image signals")
    # 6 saturation
    ax = axes[6]
    style(ax, "pixels [%]")
    if has(S, ["saturated_pct"]):
        h1 = line(ax, t, S["saturated_pct"], C[1], "saturated (> 250) %")
        h2 = line(ax, t, S["black_pct"], C[0], "black (< 5) %")
        legend(ax, [h1, h2])
    else:
        empty(ax, "no image signals")
    # 7 texture
    ax = axes[7]
    style(ax, "texture\n(relative)")
    if has(S, ["fast_count"]):
        h1 = line(ax, t, rel("fast_count"), C[0], "FAST corners / sequence median")
        h2 = line(ax, t, rel("grad_mean"), C[1], "gradient mean / sequence median")
        h3 = line(ax, t, S["feature_coverage"], C[2], "feature coverage (share of 8×6 cells)")
        legend(ax, [h1, h2, h3])
    else:
        empty(ax, "no image signals")
    # 8 system support
    ax = axes[8]
    left, right, _ = SUPPORT.get(system, ([], [], ""))
    left = [c for c in left if has(sup, [c])]
    right = [c for c in right if has(sup, [c])]
    style(ax, "system support")
    if left or right:
        hs = []
        for k, c in enumerate(left):
            hs.append(line(ax, t, sup[c], C[k], c, lw=0.8))
        if system == "orbslam3" and left:
            ax.axhline(TRACK_MIN_INLIERS, color=INK, lw=0.7, ls="--")
            hs.append(ax.plot([], [], color=INK, lw=0.7, ls="--", label=f"{TRACK_MIN_INLIERS} inliers")[0])
            ax.set_yscale("symlog", linthresh=10)
        a2 = twin(ax, "ratio") if left else ax
        for k, c in enumerate(right):
            hs.append(line(a2, t, sup[c], C[3 + k], c + (" (right)" if left else ""), lw=0.6, alpha=0.8))
        if right:
            a2.set_ylim(0, 1.05)
        legend(ax, hs)
    else:
        empty(ax, f"no logged support signal for {system} (poses_per_image.csv)")
    # 9 dynamic share
    ax = axes[9]
    style(ax, "dynamic share")
    if has(S, ["dynamic_share"]):
        st_ = smeta.get("settings", {})
        thr, rel_ = st_.get("epi_thresh_px", 3), st_.get("epi_rel")
        what = f"max({thr:g} px, {rel_:g} × pair median)" if rel_ else f"{thr:g} px"
        h1 = line(ax, t, S["dynamic_share"], C[3], f"share of matches > {what} from the GT epipolar line")
        ax.set_ylim(0, max(0.2, float(np.nanmax(S["dynamic_share"])) * 1.1))
        legend(ax, [h1])
    else:
        empty(ax, gnote or enote or "no dynamic share")
    # 10 scale r(t)
    ax = axes[10]
    W, _ = scale_drift.read(run_dir / "eval")
    if W is not None and not W.empty and W["valid"].any():
        t0 = float(S["timestamp"].astype(float).iloc[0])
        lim = scale_drift.y_limits(W.loc[W["valid"], "r_k"])
        scale_drift.r_axis(ax, lim)
        est = "refined" if (W["pose_type"] == "refined").any() else "final"
        clipped = scale_drift.draw_r(ax, W, t0, lim, est=est)
        legend(ax, scale_drift.legend_handles(clipped, est))
    else:
        style(ax, "r = s_window / s_map")
        empty(ax, "no windowed scale (eval/scale_windows.csv missing or no valid window)")
    shade(axes[1:], eps)
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(e_t[0], e_t[-1])
    frame_axis(axes[0], t, frame)
    from matplotlib.patches import Patch
    hs = [Patch(color=OK_COLOUR, label="online pose"), Patch(color=NOPOSE_COLOUR, label="no pose"),
          Patch(color=INIT_COLOUR, label="initialising"), Patch(color=EP_SHADE, alpha=0.25, label="tracking loss"),
          Patch(color=SCALE_SHADE, alpha=0.4, label=f"scale drift (|r-1| > {SCALE_BAND:.0%})")]
    fig.suptitle(title_text(ids, metrics), fontsize=10.5, x=0.125, ha="left", y=0.94)
    fig.legend(handles=hs, loc="upper left", bbox_to_anchor=(0.125, 0.928), ncol=5, fontsize=7, frameon=False)
    foot = f"episodes: {ep_src}. Signals: {smeta.get('code_version', '?')}, GT time offset " \
           f"{round(1e3 * (smeta.get('gt_time_offset_s') or 0)) + 0:+d} ms, epipolar check " \
           f"{(smeta.get('epipolar') or {}).get('status', '?')}." + (f" {warn}" if warn else "")
    fig.text(0.125, 0.085, foot, fontsize=6.5, color=MUTED)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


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
    cause_figure(p1, t, frame, st, eps, sig, sup, run.system, smeta, run_dir, ids, metrics, ep_src, warn)
    heatmap_figure(p2, t, frame, st, eps, Z, smeta, ids, metrics, ep_src)
    P = profile_table(t, eps, Z)
    P.to_csv(p4, index=False, float_format="%.4g")
    profile_figure(p3, P, eps, ids, metrics, ep_src)
    n_s = sum(e["kind"] == "scale_drift" for e in eps)
    print(f"[causes] {run_dir}: {len(eps) - n_s} tracking-loss + {n_s} scale-drift episode(s) -> "
          f"{out}/cause_*_{stem}.*")
    return [p1, p2, p3, p4]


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
