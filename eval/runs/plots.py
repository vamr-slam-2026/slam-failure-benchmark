"""Figures of one ORB-SLAM3 run: timeline, trajectory, ATE. See eval/POSTPROCESSING.md, section 5."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from eval.runs.io import split_events

INK, MUTED, GRID, GT = "#191919", "#666666", "#e7e7e7", "#9a9a9a"
C1, C2, C3 = "#f47230", "#257de0", "#2a9d8f"
STATE_COLORS = {"OK": "#8fd19e", "RECENTLY_LOST": "#f6c85f", "LOST": "#e15759", "NOT_INITIALIZED": "#c7c7c7",
                "NO_IMAGES_YET": "#e7e7e7", "SYSTEM_NOT_READY": "#e7e7e7", "OK_KLT": "#b5e3c0"}
EVENT_STYLE = {"tracking_lost": ("#e15759", "-"), "new_map": ("#7b3294", "-"), "loop_closure": ("#2a9d8f", "--"),
               "map_merge": ("#2a9d8f", ":"), "reset": ("#191919", ":")}


def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax, ylabel=""):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=8)


def _state_runs(states):
    runs, start = [], 0
    for i in range(1, len(states) + 1):
        if i == len(states) or states[i] != states[start]:
            runs.append((start, i - 1, states[start]))
            start = i
    return runs


def _events(T):
    out = []
    for i, s in zip(T["frame_idx"], T["events"]):
        for name, _ in split_events(s):
            if name in EVENT_STYLE:
                out.append((int(i), name))
    return out


def _seconds_axis(ax, frames, t):
    t0 = t - t[0]
    sec = ax.secondary_xaxis("top", functions=(lambda x: np.interp(x, frames, t0),
                                                lambda s: np.interp(s, t0, frames)))
    sec.tick_params(colors=MUTED, labelsize=8)
    sec.set_xlabel("time [s]", color=MUTED, fontsize=8)


def _state_band(ax, T, label=True):
    for a, b, s in _state_runs(T["state"].tolist()):
        ax.axvspan(a - 0.5, b + 0.5, color=STATE_COLORS.get(s, "#e7e7e7"), lw=0)
    m = T["map_id_online"].to_numpy()
    for i in np.flatnonzero(np.diff(m) != 0) + 1:
        ax.axvline(i, color=INK, lw=1.2)
    ax.set_yticks([])
    if label:
        ax.set_ylabel("state", color=MUTED, fontsize=8)


def timeline(T: pd.DataFrame, episodes: pd.DataFrame, path: Path, title: str) -> None:
    plt = _mpl()
    x = T["frame_idx"].to_numpy()
    t = T["timestamp"].astype(float).to_numpy()
    panels = ["rot", "trans", "motion", "image", "tracking", "scale", "state"]
    heights = [1.2, 1.2, 1, 1, 1, 0.8, 0.35]
    refined = "tracking_error_m" in T and T["tracking_error_m"].notna().any()
    if refined:   # mono_tum --refine: online vs refined pose
        panels.insert(5, "trackerr")
        heights.insert(5, 0.9)
    fig, axes = plt.subplots(len(panels), 1, figsize=(13, 13 + (1.3 if refined else 0)), sharex=True,
                             gridspec_kw={"height_ratios": heights, "hspace": 0.12})
    ax = dict(zip(panels, axes))

    def line(a, col, color, label, lw=0.6, alpha=0.6):
        if col in T and T[col].notna().any():
            a.plot(x, T[col], color=color, lw=lw, alpha=alpha, label=label)

    line(ax["rot"], "rpe_rot_dps", C1, "per frame")
    line(ax["rot"], "rpe_rot_dps_med", INK, "running median (±1 s)", 1.4, 1)
    ax["rot"].set_yscale("log")
    _style(ax["rot"], "RPE rot [deg/s]")
    line(ax["trans"], "rpe_trans_mpm", C2, "per frame")
    line(ax["trans"], "rpe_trans_mpm_med", INK, "running median (±1 s)", 1.4, 1)
    ax["trans"].set_yscale("log")
    _style(ax["trans"], "RPE trans [m/m]")
    gaps = T["rpe_spans_gap"].to_numpy(bool) if "rpe_spans_gap" in T else np.zeros(len(T), bool)
    if gaps.any():
        ax["rot"].plot(x[gaps], T["rpe_rot_dps"][gaps], "x", color=MUTED, ms=4, label="pair spans a gap")

    line(ax["motion"], "gt_w_dps", C1, "GT angular speed [deg/s]", 0.9, 1)
    _style(ax["motion"], "deg/s")
    if "gt_v_mps" in T:
        a2 = ax["motion"].twinx()
        a2.plot(x, T["gt_v_mps"], color=C2, lw=0.9, label="GT linear speed [m/s]")
        a2.tick_params(colors=MUTED, labelsize=8)
        a2.set_ylabel("m/s", color=MUTED, fontsize=8)
        a2.legend(loc="upper right", fontsize=7, framealpha=0.85, edgecolor="none")

    line(ax["image"], "blur_rel_local", C1, "blur (rel. ±1 s)", 0.8, 1)
    line(ax["image"], "fast_rel_seq", C3, "texture (FAST, rel. seq.)", 0.8, 1)
    _style(ax["image"], "relative")
    if "brightness_change" in T and T["brightness_change"].notna().any():
        a2 = ax["image"].twinx()
        a2.plot(x, T["brightness_change"], color=C2, lw=0.6, alpha=0.7, label="brightness change")
        a2.tick_params(colors=MUTED, labelsize=8)
        a2.set_ylabel("Δ brightness", color=MUTED, fontsize=8)
        a2.legend(loc="upper right", fontsize=7, framealpha=0.85, edgecolor="none")

    line(ax["tracking"], "n_features", MUTED, "features", 0.8, 1)
    line(ax["tracking"], "n_matches", C2, "matches", 0.8, 1)
    line(ax["tracking"], "n_inliers", C1, "inliers", 0.8, 1)
    _style(ax["tracking"], "count")

    if refined:
        line(ax["trackerr"], "tracking_error_m", C2, "tracking error: online vs refined position [m]", 0.8, 1)
        _style(ax["trackerr"], "m")
        if T["tracking_error_deg"].notna().any():
            a2 = ax["trackerr"].twinx()
            a2.plot(x, T["tracking_error_deg"], color=C1, lw=0.6, alpha=0.7, label="rotation [deg]")
            a2.tick_params(colors=MUTED, labelsize=8)
            a2.set_ylabel("deg", color=MUTED, fontsize=8)
            a2.legend(loc="upper right", fontsize=7, framealpha=0.85, edgecolor="none")

    line(ax["scale"], "scale_t", INK, "scale (5 s windows)", 1.2, 1)
    ax["scale"].axhline(1, color=MUTED, lw=0.8, ls="--")
    _style(ax["scale"], "scale")

    _state_band(ax["state"], T)
    ax["state"].set_xlabel("frame index", color=MUTED, fontsize=8)
    ax["state"].tick_params(colors=MUTED, labelsize=8)

    for i, name in _events(T):
        c, ls = EVENT_STYLE[name]
        for a in axes[:-1]:
            a.axvline(i, color=c, lw=0.8, ls=ls, alpha=0.8)
    for _, e in episodes.iterrows():
        for a in axes[:-1]:
            a.axvspan(e["frame_start"] - 0.5, e["frame_end"] + 0.5, color="#e15759", alpha=0.08, lw=0)
    for k in ("rot", "trans", "motion", "image", "tracking", "trackerr", "scale"):
        if k not in ax:
            continue
        handles, labels = ax[k].get_legend_handles_labels()
        if handles:
            ax[k].legend(loc="upper left", fontsize=7, framealpha=0.85, edgecolor="none", ncol=3)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    present = list(dict.fromkeys(T["state"]))
    leg = [Patch(color=STATE_COLORS.get(s, "#e7e7e7"), label=s) for s in present]
    leg += [Line2D([], [], color=c, ls=ls, label=n) for n, (c, ls) in EVENT_STYLE.items()]
    leg += [Line2D([], [], color=INK, lw=1.2, label="map change")]
    fig.legend(handles=leg, loc="lower center", ncol=min(len(leg), 6), fontsize=7, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    _seconds_axis(axes[0], x, t)
    axes[0].set_title(title, loc="left", color=INK, fontsize=10, pad=24)
    ax["state"].set_xlim(x[0] - 0.5, x[-1] + 0.5)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def trajectory(T: pd.DataFrame, path: Path, title: str) -> None:
    plt = _mpl()
    from matplotlib.lines import Line2D
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    gx, gy = T["gt_tx"].to_numpy(float), T["gt_ty"].to_numpy(float)
    ex, ey = T["al_tx"].to_numpy(float), T["al_ty"].to_numpy(float)
    ate = T["ate_final_m"].to_numpy(float)
    ok = np.isfinite(ex)
    for k, ax in enumerate(axes):
        ax.plot(gx, gy, color=GT, lw=3, alpha=0.35, label="ground truth")
        if k == 0:
            sc = ax.scatter(ex[ok], ey[ok], c=ate[ok], s=3, cmap="viridis")
            fig.colorbar(sc, ax=ax, shrink=0.8, label="ATE [m]")
            ax.set_title("coloured by ATE (each final map aligned on its own)", loc="left", fontsize=9, color=INK)
        else:
            cols = [STATE_COLORS.get(s, "#e7e7e7") for s in T["state"]]
            ax.scatter(ex[ok], ey[ok], c=np.array(cols)[ok], s=3)
            ax.set_title("coloured by tracking state", loc="left", fontsize=9, color=INK)
        start = np.flatnonzero(ok)
        if start.size:
            ax.plot(ex[start[0]], ey[start[0]], "o", ms=8, mfc="white", mec=INK)
        for i, name in _events(T):
            px, py = (ex[i], ey[i]) if ok[i] else (gx[i], gy[i])
            if np.isfinite(px):
                c, _ = EVENT_STYLE[name]
                ax.plot(px, py, marker={"tracking_lost": "X", "new_map": "s", "loop_closure": "*",
                                        "map_merge": "D", "reset": "P"}[name], color=c, ms=8, mec=INK, mew=0.5)
        ax.set_aspect("equal", adjustable="datalim")
        _style(ax, "y [m]")
        ax.set_xlabel("x [m]", color=MUTED, fontsize=8)
    leg = [Line2D([], [], color=GT, lw=3, alpha=0.35, label="ground truth"),
           Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="start")]
    leg += [Line2D([], [], marker=m, ls="", color=EVENT_STYLE[n][0], mec=INK, label=n)
            for n, m in (("tracking_lost", "X"), ("new_map", "s"), ("loop_closure", "*"), ("map_merge", "D"),
                         ("reset", "P"))]
    fig.legend(handles=leg, loc="lower center", ncol=7, fontsize=8, frameon=False)
    fig.suptitle(title, x=0.01, ha="left", color=INK, fontsize=10)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def ate(T: pd.DataFrame, metrics: dict, path: Path, title: str) -> None:
    plt = _mpl()
    fig, ax = plt.subplots(figsize=(13, 4))
    x = T["frame_idx"].to_numpy()
    for a, b, s in _state_runs(T["state"].tolist()):
        ax.axvspan(a - 0.5, b + 0.5, color=STATE_COLORS.get(s, "#e7e7e7"), alpha=0.35, lw=0)
    ax.plot(x, T["ate_final_m"], color=C1, lw=1, label="final")
    ax.plot(x, T["ate_online_m"], color=C2, lw=0.8, alpha=0.8, label="online")
    keys = [("final", C1), ("online", C2)]
    if "ate_refined_m" in T and "refined" in metrics["ate"]:
        ax.plot(x, T["ate_refined_m"], color=C3, lw=0.8, alpha=0.9, label="refined")
        keys.append(("refined", C3))
    for key, color in keys:
        lm = metrics["ate"][key]["largest_map"]
        if lm and lm.get("rmse") is not None:
            ax.axhline(lm["rmse"], color=color, ls="--", lw=1, label=f"RMSE {key}, largest map: {lm['rmse']:.3f} m")
    _style(ax, "ATE [m]")
    ax.set_xlabel("frame index", color=MUTED, fontsize=8)
    ax.set_xlim(x[0] - 0.5, x[-1] + 0.5)
    _seconds_axis(ax, x, T["timestamp"].astype(float).to_numpy())
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_title(title, loc="left", color=INK, fontsize=10, pad=24)
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)
