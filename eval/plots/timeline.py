"""timeline_<sequence>_run<n>.png: ORB status strip with map ids and events, pose presence, features /
matches / inliers per frame and, with the windows of eval.plots.scale_drift, the windowed scale ratio r."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from eval.plots import scale_drift as sd
from eval.plots.common import (EVENTS, INK, MUTED, OTHER_STATE, STATE_COLOURS, TRACK_MIN_INLIERS, PlotData, edges,
                               fmt_m, frame_axis, label_maps, merge_label, mpl, runs_of, stack_level, style, title)

PRESENCE = {"online": ("tracking pose", "#4c78a8"), "none": ("no tracking pose", "#e8e8e8")}
COUNT_STYLE = {"n_features": ("features", "#9d9d9d", 0.8), "n_matches": ("matches", "#4c78a8", 0.8),
               "n_inliers": ("inliers", "#2e7d32", 1.0)}
DPI = 110


def _events(P: PlotData, axes, strip, final_of: dict | None = None):
    """Vertical lines on every panel, a marker per event above the strip (stacked when several share a frame).
    A map merge marker is labelled with the maps it joined ('0→1': online map 0 merged into final map 1)."""
    om = np.where(P.online, P.online_map, -1)
    seen, placed = set(), []
    tol = 0.006 * (P.t[-1] - P.t[0])
    for i, name in P.events:
        lab, mk, c = EVENTS[name]
        x = P.t[i]
        for a in axes:
            a.axvline(x, color=c, lw=0.8, alpha=0.8, zorder=4)
        k = stack_level(placed, x, tol)
        strip.plot([x], [1.16 + 0.3 * k], marker=mk, color=c, ms=5.5, mec="white", mew=0.4,
                   transform=strip.get_xaxis_transform(), clip_on=False, zorder=6)
        txt = merge_label(i, om, final_of) if name == "map_merge" else ""
        if txt:
            strip.text(x, 1.16 + 0.3 * k, f"  {txt}", color=INK, fontsize=7, fontweight="bold", va="center",
                       ha="left", transform=strip.get_xaxis_transform(), clip_on=False, zorder=6)
        seen.add(name)
    return seen


def timeline(P: PlotData, path: Path, scale: tuple | None = None) -> None:
    """scale: (windows, info) of eval.plots.scale_drift.compute; adds the r panel at the bottom."""
    plt = mpl()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    W = 14.0
    H = 5.8 + (1.9 if scale else 0.0)
    ratios = [0.55, 0.2, 2.6] + ([1.75] if scale else [])
    axes = plt.subplots(len(ratios), 1, figsize=(W, H), sharex=True,
                        gridspec_kw={"height_ratios": ratios, "hspace": 0.08})[1]
    st, pr, fc = axes[:3]
    fig = st.figure
    fig.subplots_adjust(left=0.07, right=0.84, top=1 - 1.45 / H, bottom=0.55 / H)
    e = edges(P.t)

    # ---- status strip
    present_states = []
    for a, b, s in runs_of(list(P.state)):
        st.axvspan(e[a], e[b + 1], color=STATE_COLOURS.get(s, OTHER_STATE), lw=0)
        present_states.append(s)
    width_px = st.get_position().width * W * DPI
    final_of = {int(k): v for k, v in scale[1]["online_to_final"].items()} if scale else None
    label_maps(st, P.state, P.online_map, e, width_px)
    st.set_yticks([])
    st.set_ylabel("ORB state", rotation=0, ha="right", va="center")
    for s in ("left", "right", "top", "bottom"):
        st.spines[s].set_visible(False)

    # ---- pose presence
    cat = np.where(P.online, "online", "none")
    for a, b, c in runs_of(list(cat)):
        pr.axvspan(e[a], e[b + 1], color=PRESENCE[c][1], lw=0)
    pr.set_yticks([])
    pr.set_ylabel("pose", rotation=0, ha="right", va="center")
    for s in ("left", "right", "top", "bottom"):
        pr.spines[s].set_visible(False)

    # ---- features / matches / inliers
    for c, (lab, col, lw) in COUNT_STYLE.items():
        if c in P.counts:
            fc.plot(P.t, P.counts[c], color=col, lw=lw, label=lab)
    fc.axhline(TRACK_MIN_INLIERS, color="#c62828", ls="--", lw=0.9)
    fc.text(P.t[0], TRACK_MIN_INLIERS + 0.01 * P.n_features_cfg,
            f" ORB tracking threshold ({TRACK_MIN_INLIERS} inliers)", color="#c62828", fontsize=7, va="bottom",
            ha="left", bbox={"fc": "white", "ec": "none", "alpha": 0.8, "pad": 0.5}, zorder=5)
    fc.axhline(P.n_features_cfg, color=MUTED, ls=":", lw=0.8)
    fc.text(P.t[0], P.n_features_cfg, f" nFeatures = {P.n_features_cfg}", color=MUTED, fontsize=7, va="bottom")
    fc.set_ylim(0, 1.08 * P.n_features_cfg)            # headroom: the feature count sits at about nFeatures
    style(fc, "feature count")
    r2 = fc.twinx()
    m, i = P.counts.get("n_matches"), P.counts.get("n_inliers")
    if m is not None and i is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            r2.plot(P.t, np.where(m > 0, i / m, np.nan), color="#8e44ad", lw=0.5, alpha=0.8)
    r2.set_ylim(0, 1.05)
    r2.set_ylabel("inlier ratio (inliers / matches)", color="#8e44ad")
    r2.tick_params(colors="#8e44ad", labelsize=7)
    r2.spines["right"].set_visible(True)
    fc.set_xlim(e[0], e[-1])
    if not any(np.isfinite(v).any() for v in P.counts.values()):
        fc.text(0.5, 0.5, "no feature counts", transform=fc.transAxes, ha="center", color=MUTED)

    # ---- windowed scale ratio
    if scale:
        SW, info = scale
        sc = axes[3]
        t0 = info["t_first_image"]
        lim = sd.y_limits(SW.loc[SW["valid"] == 1, "r_k"])
        sd.r_axis(sc, lim)
        clipped = sd.draw_r(sc, SW, t0, lim, info["est"])
        if not (SW["valid"] == 1).any():
            sc.text(0.5, 0.5, "no valid scale window", transform=sc.transAxes, ha="center", color=MUTED)
        hs = sd.legend_handles(clipped, info["est"], window=(info["window_s"], info["step_s"]))
        sc.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.01, 1.02),
                  frameon=False, fontsize=6.5)
    axes[-1].set_xlabel("time [s]")

    seen = _events(P, list(axes), st, final_of)
    frame_axis(st, P, pad=12)

    # ---- legends (right)
    states = [s for s in STATE_COLOURS if s in present_states]
    others = sorted({s for s in present_states if s not in STATE_COLOURS})
    h = [Patch(color=STATE_COLOURS[s], label=s) for s in states]
    if others:
        h.append(Patch(color=OTHER_STATE, label=" / ".join(others)))
    h += [Patch(color=c, label=lab) for lab, c in PRESENCE.values()]
    h += [Line2D([], [], color=EVENTS[n][2], marker=EVENTS[n][1], lw=0.8, ms=5, label=EVENTS[n][0])
          for n in EVENTS if n in seen]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1 - 0.42 / H), ncol=min(len(h), 12),
               frameon=False, fontsize=7, columnspacing=1.2, handlelength=1.4)
    fc.legend(loc="upper left", bbox_to_anchor=(1.06, 0.62), frameon=False, title="per frame", title_fontsize=7)

    cov = f"{P.coverage:.0%}" if P.coverage is not None else "n/a"
    fig.suptitle(f"{title(P)} · ATE_kf {fmt_m(P.ate_kf)} · ATE_{P.est_name} {fmt_m(P.ate_est)} · largest-map "
                 f"coverage {cov} · {P.n_maps} map{'s' if P.n_maps != 1 else ''}", y=1 - 0.08 / H, x=0.07,
                 ha="left", fontsize=11)
    fig.text(0.07, 1 - 0.36 / H, "ATE: largest final map, Sim(3) on its keyframes ↔ GT" + (
        " (also the map scale of r = window scale / map scale)" if scale else ""),
        fontsize=7, color=MUTED)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
