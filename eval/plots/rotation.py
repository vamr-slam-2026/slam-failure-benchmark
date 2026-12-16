"""trajectory_rot_<sequence>_run<n>.png: the rotation counterpart of trajectory_trans_ (eval.plots.trajectory).

Three panels, rotation about the GT world x, y and z axes over the image index, in the format of the x / y / z
panels of trajectory_trans_ (GT wide blue, estimate thin orange in front of it, events as vertical lines).
Angles are accumulated: the sum of the frame-to-frame rotation increments, each as a rotation vector in the
world frame (dR = R_i R_prev^T), so full turns add up instead of wrapping at ±180°.
The estimate (refined, else final) is rotated onto the GT orientation at the first frame of each map that has
GT (rotation only, no Sim(3) fit: on rotation-dominated sequences such as fr1_360 the position fit leaves the
rotation of the alignment poorly determined and leaks the large yaw into the other axes). From there it
accumulates its own increments. After a gap within the map (lost / relocalised) it continues at the GT value plus
its orientation error there (an increment across the gap could exceed 180° and wrap). A new map (ORB-SLAM3)
restarts on the GT.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.plots.common import PlotData, stack_level, title
from eval.plots.trajectory import EST_LINE, EST_LW, GT_LINE, GT_LW, INK, MAX_STACK, MUTED, _style, event_markers

MULTI_MAP_SYSTEMS = {"orbslam3"}


def _valid(q: np.ndarray) -> np.ndarray:
    return np.isfinite(q).all(1) & (np.linalg.norm(np.nan_to_num(q), axis=1) > 0)


def _accumulate(R, idx: np.ndarray, start: np.ndarray) -> np.ndarray:
    """[len(idx), 3] start + cumulative sum of the world-frame rotation vectors [deg] between consecutive idx."""
    from scipy.spatial.transform import Rotation as Rot
    out = np.empty((len(idx), 3))
    out[0] = start
    if len(idx) > 1:
        d = (R[idx[1:]] * R[idx[:-1]].inv()).as_rotvec(degrees=True)
        out[1:] = start + np.cumsum(d, axis=0)
    return out


def accumulated_rotation(est_q, est_map, gt_q, processed=None):
    """(gt [n,3], est [n,3]) accumulated rotation about world x / y / z [deg], NaN where none. est: per map,
    rotated onto the GT at the map's first frame with GT, starting at the GT's accumulated value there."""
    from scipy.spatial.transform import Rotation as Rot
    n = len(gt_q)
    g = np.full((n, 3), np.nan)
    e = np.full((n, 3), np.nan)
    gv = _valid(gt_q)
    if gv.sum() < 2:
        return g, e
    Rg = Rot.from_quat(np.where(gv[:, None], gt_q, [0, 0, 0, 1]))
    gi = np.flatnonzero(gv)
    g[gi] = _accumulate(Rg, gi, np.zeros(3))
    ev = _valid(est_q) & (est_map >= 0)
    if processed is not None:
        ev &= np.asarray(processed, bool)
    Re = Rot.from_quat(np.where(ev[:, None], est_q, [0, 0, 0, 1]))
    from eval.plots.common import segments
    runs = segments(np.where(ev[:, None], 0.0, np.nan), np.where(ev, est_map, -1), processed)
    for m in np.unique(est_map[ev]):
        A = None
        for idx in (r for r in runs if est_map[r[0]] == m):
            idx = idx[np.argmax(gv[idx]):] if gv[idx].any() else idx[:0]    # from the run's first frame with GT
            if len(idx) == 0:
                continue
            i0 = idx[0]
            if A is None:                                             # map's first frame with GT: onto the GT
                A = Rg[i0] * Re[i0].inv()                             # estimate frame -> GT frame
            # after a gap: GT + the orientation error there (|err| < 180°), no increment across the gap (it could
            # be > 180° and wrap)
            err = ((A * Re[i0]) * Rg[i0].inv()).as_rotvec(degrees=True)
            e[idx] = _accumulate(A * Re, idx, g[i0] + err)
    return g, e


def rotation(P: PlotData, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    system = P.ids.get("system")
    g, e = accumulated_rotation(P.est_q, P.est_map, P.gt_q, P.processed)
    markers = event_markers(system)
    fig, axs = plt.subplots(3, 1, figsize=(12, 8.2), sharex=True, gridspec_kw={"hspace": 0.32})
    fig.subplots_adjust(top=0.84, bottom=0.07)
    x = P.frame
    zeros = np.zeros(len(x), int)
    for k, a in enumerate(axs):
        for seg in _runs(np.isfinite(g[:, k]), zeros):
            a.plot(x[seg], g[seg, k], color=GT_LINE, lw=GT_LW, zorder=2)
        for seg in _runs(np.isfinite(e[:, k]), P.est_map, P.processed):
            a.plot(x[seg], e[seg, k], color=EST_LINE, lw=EST_LW, zorder=3)
        placed: list = []
        tol = 0.01 * (x[-1] - x[0])
        for i, name in P.event_frames:
            if name not in markers:
                continue
            mk, c = markers[name]
            a.axvline(x[i], color=c, lw=0.9, alpha=0.75, zorder=1)
            n = min(stack_level(placed, x[i], tol), MAX_STACK)   # dense events (MASt3R): no climb into the legend
            a.plot([x[i]], [1.0 + 0.17 * n], marker=mk, color=c, ms=6, mec=INK, mew=0.4, ls="",
                   transform=a.get_xaxis_transform(), clip_on=False, zorder=5)
        a.set_xlim(x[0], x[-1])
        _style(a, "image index" if k == 2 else "", f"about {'xyz'[k]} [deg]", size=9)
        if not np.isfinite(e[:, k]).any() and k == 0:
            a.text(0.5, 0.5, "no estimated rotation with GT", transform=a.transAxes, ha="center", color=MUTED)
    est = f"Estimate ({P.est_name}; rotated onto the GT at its first frame)"
    axs[0].legend(handles=[Line2D([], [], color=GT_LINE, lw=GT_LW, label="Ground truth"),
                           Line2D([], [], color=EST_LINE, lw=EST_LW, label=est)],
                  loc="lower center", fontsize=8, frameon=False, bbox_to_anchor=(0.5, 1.12), ncol=2)
    if markers:                     # event labels: the markers and colours of the trajectory_trans top view
        axs[-1].legend(handles=[Line2D([], [], marker=m, ls="-", lw=0.9, color=c, mec=INK, label=n.replace("_", " "))
                                for n, (m, c) in markers.items()],
                       title="events (vertical lines, marker on the top edge)", title_fontsize=8,
                       loc="upper center", bbox_to_anchor=(0.5, -0.32), ncol=len(markers), fontsize=8, frameon=False)
    note = ("Rotation about the GT world axes, accumulated: sum of the frame-to-frame rotation increments "
            "(world frame), so full turns add up.\nAfter a gap the estimate continues at the GT value plus its "
            "orientation error there (no increment across the gap).")
    if system in MULTI_MAP_SYSTEMS:
        note += "\nFor every map the rotation restarts on the GT (at the map's first frame with GT)."
    fig.suptitle(f"{title(P)} · rotation vs. ground truth", color=INK, fontsize=13, y=0.985)
    fig.text(0.5, 0.945, note, ha="center", va="top", fontsize=9, color=MUTED)
    fig.subplots_adjust(top=0.865 - 0.022 * (note.count("\n") + 1))   # room for the subtitle and the legend
    fig.savefig(path, dpi=110, bbox_inches="tight")
    plt.close(fig)


def _runs(ok: np.ndarray, m: np.ndarray, processed=None) -> list:
    """Index runs to draw as one line: break at a missing value or map change, skipped images are no gap."""
    from eval.plots.common import segments
    x = np.where(ok[:, None], 0.0, np.nan)
    return segments(x, m, processed)
