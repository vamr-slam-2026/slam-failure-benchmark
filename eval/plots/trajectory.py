"""trajectory_trans_<sequence>_run<n>.png (positions; rotation: eval.plots.rotation, trajectory_rot_).

Top: top view: GT as a
wide light-grey line, the per-frame poses as dots coloured by APE (viridis, colour bar), start and event markers.
Below: x, y and z over the image index in the format of eval/plot_run.py (GT wide light blue, estimate thin orange
drawn in front of it; image index = frame index, the top axis of the timeline figure).
Poses: refined (else traj_final), one Sim(3) per map on its keyframes <-> GT; no line across a gap or map change.
Images a system skips (stride / subsample, e.g. MASt3R-SLAM's every 2nd image) are no gap (segments(processed)).
Title: common.title, then the ATE each system is usually reported with (title_ate).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.plots.common import (PlotData, alignment_text, fmt_m, has_keyframes, segments, stack_level, title,
                               title_ate)
# colours of the previous top view and of eval/plot_run.py (x / y / z panels)
# eval.runs.plots (old top view) and eval/plot_run.py (x / y / z panels)
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
GT_TOP = "#9a9a9a"
GT_LINE, EST_LINE = "#5a9fe6", "#f47230"   # GT a bit lighter than in eval/plot_run.py: the estimate is drawn in front
GT_LW, EST_LW = 3.0, 1.3
MAX_STACK = 1      # event markers above an x / y / z panel: at most 2 rows (0, 1)
EVENT_MARKERS = {"tracking_lost": ("X", "#e15759"), "new_map": ("s", "#7b3294"), "loop_closure": ("*", "#2a9d8f"),
                 "map_merge": ("D", "#2a9d8f"), "reset": ("P", "#191919")}
# events a system can produce (markers and legend entries); systems not listed: all of EVENT_MARKERS.
# DPV-SLAM: one map, no lost state, no merge / reset. MASt3R-SLAM: one map, no merge / reset, but it loses
# tracking (relocalisation mode).
SYSTEM_EVENT_MARKERS = {"dpvo": ("loop_closure",), "mast3r": ("tracking_lost", "loop_closure")}


def event_markers(system: str | None) -> dict:
    keep = SYSTEM_EVENT_MARKERS.get(system or "")
    return EVENT_MARKERS if keep is None else {n: v for n, v in EVENT_MARKERS.items() if n in keep}


def estimate_label(P: PlotData) -> str:
    """Legend of the estimate in the x/y/z panels (alignment wording: common.alignment_text)."""
    return f"Estimate ({P.est_name}; {alignment_text(P.ids.get('system'), has_keyframes(P))})"


def top_plane(P: PlotData):
    """(project(xyz) -> [n,2], xlabel, ylabel, plane text). EuRoC: x-y (z up). Otherwise the plane of the two
    largest-variance directions of the GT positions (PCA), named by their x/y/z weights."""
    g = P.gt[np.isfinite(P.gt).all(1)]
    if P.ids.get("dataset") == "euroc" or len(g) < 3:
        return (lambda x: x[:, :2]), "x [m]", "y [m]", "the x–y plane" + (
            " (z up)" if P.ids.get("dataset") == "euroc" else " (no GT for a PCA plane)")
    c = g.mean(0)
    _, _, vt = np.linalg.svd(g - c, full_matrices=False)
    e1, e2 = vt[0].copy(), vt[1].copy()
    for e in (e1, e2):                                  # sign: largest weight positive
        if e[np.argmax(np.abs(e))] < 0:
            e *= -1

    def name(e):
        return " ".join(f"{w:+.2f}{a}" for w, a in zip(e, "xyz") if abs(w) >= 0.05)
    return ((lambda x: (x - c) @ np.c_[e1, e2]), f"PC1 = {name(e1)} [m]", f"PC2 = {name(e2)} [m]",
            "the PCA plane of the GT: PC1 and PC2 are the two principal axes of the GT positions")


def _style(ax, xlabel="", ylabel="", size=8):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=size)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=size)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=size)


def trajectory(P: PlotData, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig = plt.figure(figsize=(12, 13.5))
    outer = fig.add_gridspec(2, 1, height_ratios=[4.6, 3.4], hspace=0.27, top=0.93, bottom=0.05)
    ax = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(3, 1, hspace=0.5)
    proj, xl, yl, note = top_plane(P)
    markers = event_markers(P.ids.get("system"))

    # ---- top view
    g2 = proj(np.nan_to_num(P.gt, nan=0.0))
    for seg in segments(P.gt, np.zeros(len(P.gt), int)):
        ax.plot(g2[seg, 0], g2[seg, 1], color=GT_TOP, lw=3, alpha=0.35)
    ok = np.isfinite(P.est).all(1)
    e2 = proj(np.nan_to_num(P.est, nan=0.0))
    if ok.any():
        sc = ax.scatter(e2[ok, 0], e2[ok, 1], c=P.ape[ok], s=3, cmap="viridis")
        fig.colorbar(sc, ax=ax, shrink=0.8, label="APE [m]")
        i0 = np.flatnonzero(ok)[0]
        ax.plot(e2[i0, 0], e2[i0, 1], "o", ms=8, mfc="white", mec=INK)
    else:
        ax.text(0.5, 0.97, "no aligned poses (never initialised, or no map with ≥ 10 keyframes with GT)",
                transform=ax.transAxes, ha="center", va="top", color=MUTED, fontsize=9)
    gfin = np.isfinite(P.gt).all(1)
    for i, name in P.event_frames:
        if name not in markers:
            continue
        src = e2 if ok[i] else (g2 if gfin[i] else None)
        if src is None:
            continue
        mk, c = markers[name]
        ax.plot(src[i, 0], src[i, 1], marker=mk, color=c, ms=8, mec=INK, mew=0.5, ls="")
    ax.set_aspect("equal", adjustable="datalim")
    _style(ax, xl, yl)
    ax.set_title(f"Top view onto {note}.\n{P.est_name.capitalize()} poses coloured by APE "
                 f"({alignment_text(P.ids.get('system'), has_keyframes(P))}).", loc="left", fontsize=9, color=INK)
    leg = [Line2D([], [], color=GT_TOP, lw=3, alpha=0.35, label="ground truth"),
           Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="start")]
    leg += [Line2D([], [], marker=m, ls="", color=c, mec=INK, label=n) for n, (m, c) in markers.items()]
    ax.legend(handles=leg, loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=7, fontsize=8, frameon=False)

    # ---- x, y, z over the image index (format of eval/plot_run.py)
    axs = [fig.add_subplot(inner[k]) for k in range(3)]
    x = P.frame
    for k, a in enumerate(axs):
        for seg in segments(P.gt, np.zeros(len(P.gt), int)):
            a.plot(x[seg], P.gt[seg, k], color=GT_LINE, lw=GT_LW, zorder=2)
        for seg in segments(P.est, P.est_map, P.processed):
            a.plot(x[seg], P.est[seg, k], color=EST_LINE, lw=EST_LW, zorder=3)
        placed: list = []
        tol = 0.01 * (x[-1] - x[0])
        for i, name in P.event_frames:                 # vertical line + marker on the top edge, as in the top view
            if name not in markers:
                continue
            mk, c = markers[name]
            a.axvline(x[i], color=c, lw=0.9, alpha=0.75, zorder=1)
            n = min(stack_level(placed, x[i], tol), MAX_STACK)   # dense events (MASt3R): no climb into the legend
            a.plot([x[i]], [1.0 + 0.17 * n], marker=mk, color=c, ms=6, mec=INK, mew=0.4, ls="",
                   transform=a.get_xaxis_transform(), clip_on=False, zorder=5)
        a.set_xlim(x[0], x[-1])
        _style(a, "image index" if k == 2 else "", f"{'xyz'[k]} [m]", size=9)
    axs[0].legend(handles=[Line2D([], [], color=GT_LINE, lw=GT_LW, label="Ground truth"),
                           Line2D([], [], color=EST_LINE, lw=EST_LW, label=estimate_label(P))],
                  loc="lower center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.3), ncol=2)   # above 2 marker rows

    fig.suptitle(f"{title(P)} · trajectory vs. ground truth · {title_ate(P)}", color=INK, fontsize=13, y=0.975)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
