"""trajectory_<sequence>_run<n>.png: top view coloured by per-frame APE class, and x / y / z over time."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.plots.common import (APE_CLASSES, INK, MAP_STYLES, MUTED, NO_GT_COLOUR, PlotData, fmt_m, frame_axis, mpl,
                               segments, style, title)

MAP_COLOURS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b", "#17becf", "#e377c2"]


def ape_colour(e: float) -> str:
    if not np.isfinite(e):
        return NO_GT_COLOUR
    for lo, hi, _, c in APE_CLASSES:
        if lo <= e < hi:
            return c
    return APE_CLASSES[-1][3]


def top_plane(P: PlotData):
    """(project(xyz) -> [n,2], xlabel, ylabel, note). EuRoC: x-y (z up). Otherwise the plane of the two
    largest-variance directions of the GT positions (PCA), named by their x/y/z weights."""
    g = P.gt[np.isfinite(P.gt).all(1)]
    if P.ids.get("dataset") == "euroc" or len(g) < 3:
        return (lambda x: x[:, :2]), "x [m]", "y [m]", "plane x–y" + (" (z up)" if P.ids.get("dataset") == "euroc"
                                                                       else " (no GT for PCA)")
    c = g.mean(0)
    _, sv, vt = np.linalg.svd(g - c, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    for e in (e1, e2):                                  # sign: largest weight positive
        if e[np.argmax(np.abs(e))] < 0:
            e *= -1

    def name(e):
        return " ".join(f"{w:+.2f}{a}" for w, a in zip(e, "xyz") if abs(w) >= 0.05)
    share = (sv[:2] ** 2).sum() / (sv ** 2).sum()
    return ((lambda x: (x - c) @ np.c_[e1, e2]), f"PC1 = {name(e1)} [m]", f"PC2 = {name(e2)} [m]",
            f"PCA plane of the GT positions ({share:.0%} of the variance)")


def _map_index(P: PlotData) -> dict:
    return {m: k for k, m in enumerate(sorted(set(P.est_map[P.est_map >= 0]) | set(P.kf_map[P.kf_map >= 0])))}


def trajectory(P: PlotData, path: Path) -> None:
    plt = mpl()
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    fig = plt.figure(figsize=(10, 13))
    outer = fig.add_gridspec(2, 1, height_ratios=[6.2, 4.9], hspace=0.16, top=0.93, bottom=0.05)
    ax = fig.add_subplot(outer[0])
    inner = outer[1].subgridspec(3, 1, hspace=0.12)
    axs = [fig.add_subplot(inner[i]) for i in range(3)]
    for a in axs[1:]:
        a.sharex(axs[0])
    proj, xl, yl, note = top_plane(P)
    midx = _map_index(P)

    # ---- top view
    g2 = proj(np.nan_to_num(P.gt, nan=0.0))
    for seg in segments(P.gt, np.zeros(len(P.gt), int)):
        ax.plot(g2[seg, 0], g2[seg, 1], color=INK, lw=1.3, zorder=2)
    e2 = proj(np.nan_to_num(P.est, nan=0.0))
    has_est = np.isfinite(P.est).all(1).any()
    for seg in segments(P.est, P.est_map):
        if len(seg) < 2:
            continue
        pts = e2[seg]
        lc = LineCollection(np.stack([pts[:-1], pts[1:]], axis=1), colors=[ape_colour(P.ape[i]) for i in seg[1:]],
                            linewidths=2.0, linestyles=MAP_STYLES[midx[P.est_map[seg[0]]] % 4], zorder=3)
        ax.add_collection(lc)
    kfs = np.isfinite(P.kf).all(1)
    k2 = proj(np.nan_to_num(P.kf, nan=0.0))
    ax.plot(k2[kfs, 0], k2[kfs, 1], ".", color=INK, ms=2.5, zorder=4)
    if has_est:
        idx = np.flatnonzero(np.isfinite(P.est).all(1))
        ax.plot(*e2[idx[0]], "o", ms=8, mfc="white", mec=INK, mew=1.5, zorder=5)
        ax.plot(*e2[idx[-1]], "s", ms=7, mfc=INK, mec=INK, zorder=5)
    else:
        ax.text(0.5, 0.97, "no aligned poses (never initialised, or no map with ≥ 10 keyframes with GT)",
                transform=ax.transAxes, ha="center", va="top", color=MUTED, fontsize=9,
                bbox={"fc": "white", "ec": "none", "alpha": 0.9})
    ax.set_aspect("equal", adjustable="datalim")
    ax.autoscale_view()
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    style(ax)
    ax.set_title(f"top view: {note}; {P.est_name} poses coloured by APE (Sim(3) per map on its keyframes ↔ GT)",
                 fontsize=8, color=MUTED)
    leg = [Line2D([], [], color=INK, lw=1.3, label="GT")]
    leg += [Patch(color=c, label=f"APE {lab}") for _, _, lab, c in APE_CLASSES]
    leg += [Patch(color=NO_GT_COLOUR, label="no GT")]
    leg += [Line2D([], [], color=INK, ls="", marker=".", ms=5, label="keyframes"),
            Line2D([], [], color=INK, ls="", marker="o", mfc="white", ms=7, label=f"start ({P.est_name})"),
            Line2D([], [], color=INK, ls="", marker="s", ms=6, label=f"end ({P.est_name})")]
    for m, k in midx.items():
        lab = f"map {m}" + (" (largest)" if m == P.largest_map else "") \
            + ("" if m in P.aligned_maps else " – not aligned, not drawn")
        leg.append(Line2D([], [], color=MUTED, ls=MAP_STYLES[k % 4], lw=1.5, label=lab))
    ax.legend(handles=leg, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)

    # ---- x, y, z over time
    for a, d in zip(axs, range(3)):
        a.plot(P.t, P.gt[:, d], color=INK, lw=1.0, label="GT")
        for seg in segments(P.est, P.est_map):
            m = P.est_map[seg[0]]
            a.plot(P.t[seg], P.est[seg, d], color=MAP_COLOURS[midx[m] % len(MAP_COLOURS)], lw=1.0,
                   ls=MAP_STYLES[midx[m] % 4])
        a.plot(P.t[kfs], P.kf[kfs, d], ".", color=INK, ms=2)
        style(a, f"{'xyz'[d]} [m]")
        if d < 2:
            a.tick_params(labelbottom=False)
    axs[-1].set_xlabel("time [s]")
    axs[0].set_xlim(P.t[0], P.t[-1])
    frame_axis(axs[0], P)
    h = [Line2D([], [], color=INK, lw=1, label="GT"), Line2D([], [], color=INK, ls="", marker=".", label="keyframes")]
    h += [Line2D([], [], color=MAP_COLOURS[k % len(MAP_COLOURS)], ls=MAP_STYLES[k % 4], label=f"{P.est_name}, map {m}")
          for m, k in midx.items() if m in P.aligned_maps]
    axs[0].legend(handles=h, loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    fig.suptitle(f"{title(P)} · ATE_kf {fmt_m(P.ate_kf)} (largest map, Sim(3))", y=0.985, fontsize=11)
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)
