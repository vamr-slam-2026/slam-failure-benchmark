"""timeline_<sequence>_run<n>.png: ORB-SLAM3 status strip with map ids and events, pose presence, features /
matches / inliers per frame (ORB-SLAM3), the system panels of DPV-SLAM (flow confidence, motion) and MASt3R-SLAM
(matching, confidence) and, with the windows of
eval.plots.scale_drift, the windowed scale ratio r. Title: the ATE of the trajectory figure (common.title_ate)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.lines import Line2D

from eval.plots import scale_drift as sd
from eval.plots.common import (EVENTS, INK, MUTED, OTHER_STATE, STATE_COLOURS, TRACK_MIN_INLIERS, PlotData,
                               alignment_text, edges, has_keyframes,
                               frame_axis, label_maps, merge_label, mpl, runs_of, stack_level,
                               style, title, title_ate)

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


def _features(P: PlotData, fc, e) -> None:
    """Features / matches / inliers per frame, ORB-SLAM3's tracking threshold, inlier ratio (right axis)."""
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


# ---------------------------------------------------------------- system panels (DPV-SLAM, MASt3R-SLAM)
# Each panel: f(P, ax) draws it; f(P, None) only says whether the run has its data.
NO_STATE_STRIP = {"dpvo", "mast3r"}
DPVO_KEYFRAME_THRESH = 15.0                # px, systems/DPVO/config/default.yaml: mean flow below -> no keyframe
MAST3R_MIN_MATCH_FRAC = 0.05               # config/base.yaml tracking.min_match_frac: below -> frame skipped (lost)
MAST3R_KF_THRESH = 0.333                   # tracking.match_frac_thresh: kf_overlap below -> new keyframe
MAST3R_Q_CONF = 1.5                        # tracking.Q_conf: matches with a lower confidence are not used
SMOOTH_S = 0.5                             # rolling median window [s] of the thick lines (raw values thin)


def _series(P: PlotData, name: str):
    """(t, values) on the frames with a finite value (skipped images and frames without data left out)."""
    v = P.extra.get(name)
    if v is None:
        return None
    ok = np.isfinite(v)
    return (P.t[ok], v[ok]) if ok.any() else None


def _smooth(t, v):
    import pandas as pd
    if len(t) < 3:
        return v
    dt = float(np.median(np.diff(t))) or 1.0
    w = max(int(round(SMOOTH_S / dt)), 1)
    return pd.Series(v).rolling(w, center=True, min_periods=1).median().to_numpy()


def _line(ax, P, name, colour, label, raw=True):
    tv = _series(P, name)
    if tv is None:
        return False
    t, v = tv
    if raw:
        ax.plot(t, v, color=colour, lw=0.4, alpha=0.35)
    ax.plot(t, _smooth(t, v), color=colour, lw=1.1, label=label)
    return True


def _legend(ax, title_txt):
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.02), frameon=False, fontsize=6.5, title=title_txt,
              title_fontsize=7)


def _dpvo_confidence(P: PlotData, ax) -> bool:
    """DPV-SLAM's learned flow confidence (the update operator's weights) of the edges of each frame: its
    per-frame uncertainty; low = the network does not trust the flow."""
    if ax is None:
        return _series(P, "conf_mean") is not None
    _line(ax, P, "conf_mean", "#2e7d32", "mean confidence")
    _line(ax, P, "conf_median", "#8e44ad", "median confidence")
    ax.set_yscale("log")
    style(ax, "flow confidence")
    _legend(ax, f"edge confidence\n(thin raw, thick {SMOOTH_S:g} s median)")
    return True


def _dpvo_motion(P: PlotData, ax) -> bool:
    """Mean optical flow between the neighbours of the keyframe candidate; below KEYFRAME_THRESH the candidate
    is removed (not a keyframe)."""
    if ax is None:
        return _series(P, "motion_mag") is not None
    _line(ax, P, "motion_mag", "#4c78a8", "mean flow")
    ax.axhline(DPVO_KEYFRAME_THRESH, color="#c62828", ls="--", lw=0.9)
    ax.text(P.t[0], DPVO_KEYFRAME_THRESH, f" keyframe threshold ({DPVO_KEYFRAME_THRESH:g} px)", color="#c62828",
            fontsize=7, va="bottom")
    ax.set_ylim(bottom=0)
    style(ax, "flow [px]")
    _legend(ax, f"motion\n(thin raw, thick {SMOOTH_S:g} s median)")
    return True


def _mast3r_matching(P: PlotData, ax) -> bool:
    """Share of the pixels matched to the keyframe: match_frac (valid for tracking; below MIN_MATCH_FRAC the frame
    is skipped and tracking is lost) and kf_overlap (below KF_THRESH a new keyframe is made). Cholesky failures
    of the pose solve as red crosses."""
    if ax is None:
        return _series(P, "match_frac") is not None
    _line(ax, P, "match_frac", "#4c78a8", "match_frac")
    _line(ax, P, "kf_overlap", "#2e7d32", "kf_overlap")
    for y, c, txt in ((MAST3R_KF_THRESH, "#c62828", "new keyframe below"),
                      (MAST3R_MIN_MATCH_FRAC, "#7f0000", "frame skipped (lost) below")):
        ax.axhline(y, color=c, ls="--", lw=0.9)
        ax.text(P.t[0], y, f" {txt} {y:g}", color=c, fontsize=7, va="bottom")
    ch = P.extra.get("cholesky_failed")
    if ch is not None and (ch > 0).any():
        sel = ch > 0
        ax.plot(P.t[sel], np.full(sel.sum(), 0.97), "x", color="#c62828", ms=6, mew=1.5, ls="",
                transform=ax.get_xaxis_transform(), label="Cholesky failed")
    ax.set_ylim(0, 1.02)
    style(ax, "share of pixels")
    _legend(ax, "matching to the keyframe")
    return True


def _mast3r_confidence(P: PlotData, ax) -> bool:
    """MASt3R's own confidences of the used matches: mean_Q (match confidence; matches below Q_conf are not used)
    and mean_C (point-map confidence)."""
    if ax is None:
        return _series(P, "mean_Q") is not None
    _line(ax, P, "mean_Q", "#8e44ad", "mean_Q (matches)")
    _line(ax, P, "mean_C", "#e07b00", "mean_C (point map)")
    ax.axhline(MAST3R_Q_CONF, color="#8e44ad", ls=":", lw=0.9)
    ax.text(P.t[0], MAST3R_Q_CONF, f" Q_conf {MAST3R_Q_CONF:g}", color="#8e44ad", fontsize=7, va="bottom")
    ax.set_yscale("log")
    style(ax, "confidence")
    _legend(ax, f"confidence\n(thin raw, thick {SMOOTH_S:g} s median)")
    return True


def _dpvo_rescale(P: PlotData, ax) -> bool:
    """Map rescale of every global BA (loop closure): PatchGraph.normalize() sets the mean inverse depth back to 1,
    its factor is how much the BA had shrunk (> 1) or grown (< 1) the map. One marker per BA frame, the running
    product as a step line; log axis. A large factor right after a loop closure = the loop constraint collapsed
    the scale of the map."""
    if ax is None:
        return "gauge_scale" in P.extra
    s = P.extra["gauge_scale"]
    ok = np.isfinite(s)
    ax.axhline(1, color=MUTED, lw=0.6)
    if ok.any():
        ax.vlines(P.t[ok], 1, s[ok], color="#b2182b", lw=1.2)
        ax.plot(P.t[ok], s[ok], "o", color="#b2182b", ms=3.5, ls="", label="factor of one global BA")
        cum = np.cumprod(np.where(ok, s, 1.0))
        ax.step(P.t, cum, where="post", color=INK, lw=1.0, label="running product")
        for i in np.flatnonzero(ok & (np.abs(np.log2(np.where(ok, s, 1.0))) >= 1)):    # label factors >= x2
            ax.annotate(f"×{s[i]:.1f}", (P.t[i], s[i]), xytext=(3, 2), textcoords="offset points", fontsize=7,
                        color="#b2182b")
    else:
        ax.text(0.5, 0.5, "no global BA", transform=ax.transAxes, ha="center", va="center", color=MUTED)
    ax.set_yscale("log", base=2)
    style(ax, "map rescale")
    _legend(ax, "global BA (normalize):\nmean inverse depth → 1")
    return True


SYSTEM_PANELS = {"dpvo": (_dpvo_confidence, _dpvo_motion, _dpvo_rescale), "mast3r": (_mast3r_matching, _mast3r_confidence)}


def timeline(P: PlotData, path: Path, scale: tuple | None = None) -> None:
    """scale: (windows, info) of eval.plots.scale_drift.compute; adds the r panel at the bottom. The state strip
    only for ORB-SLAM3 (STATE_SYSTEMS), the feature panel only for runs with feature counts; DPV-SLAM and
    MASt3R-SLAM get their own panels instead (SYSTEM_PANELS)."""
    plt = mpl()
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    W = 14.0
    system = P.ids.get("system")
    states = system not in NO_STATE_STRIP
    feats = any(np.isfinite(v).any() for v in P.counts.values())
    panels = [f for f in SYSTEM_PANELS.get(system, ()) if f(P, None)]     # panels with data
    ratios = ([0.55] if states else []) + [0.2] + ([2.6] if feats else []) + [1.5] * len(panels) + \
        ([1.75] if scale else [])
    H = 2.0 + 1.15 * sum(ratios)
    axes = list(np.atleast_1d(plt.subplots(len(ratios), 1, figsize=(W, H), sharex=True,
                                           gridspec_kw={"height_ratios": ratios, "hspace": 0.08})[1]))
    st = axes[0] if states else None
    pr = axes[1] if states else axes[0]
    k = 2 if states else 1
    fc = axes[k] if feats else None
    k += int(feats)
    sys_axes = axes[k:k + len(panels)]
    k += len(panels)
    top = st if states else pr                      # event markers and the frame index axis above it
    fig = top.figure
    fig.subplots_adjust(left=0.07, right=0.84, top=1 - 1.45 / H, bottom=0.55 / H)
    e = edges(P.t)
    final_of = {int(kk): v for kk, v in scale[1]["online_to_final"].items()} if scale else None

    # ---- status strip (ORB-SLAM3)
    present_states = []
    if states:
        for a, b, s in runs_of(list(P.state)):
            st.axvspan(e[a], e[b + 1], color=STATE_COLOURS.get(s, OTHER_STATE), lw=0)
            present_states.append(s)
        width_px = st.get_position().width * W * DPI
        label_maps(st, P.state, P.online_map, e, width_px)
        st.set_yticks([])
        st.set_ylabel(f"{system or ''} state".strip(), rotation=0, ha="right", va="center")
        for s in ("left", "right", "top", "bottom"):
            st.spines[s].set_visible(False)

    # ---- pose presence; an image the system skipped (stride / subsample) takes the previous processed image's
    online = P.online.copy()
    if P.processed is not None and not P.processed.all():
        idx = np.maximum.accumulate(np.where(P.processed, np.arange(len(online)), 0))
        online = online[idx]
    cat = np.where(online, "online", "none")
    for a, b, c in runs_of(list(cat)):
        pr.axvspan(e[a], e[b + 1], color=PRESENCE[c][1], lw=0)
    pr.set_yticks([])
    pr.set_ylabel("pose", rotation=0, ha="right", va="center")
    for s in ("left", "right", "top", "bottom"):
        pr.spines[s].set_visible(False)

    # ---- system panels (DPV-SLAM, MASt3R-SLAM)
    for f, ax in zip(panels, sys_axes):
        f(P, ax)
        ax.set_xlim(e[0], e[-1])

    # ---- features / matches / inliers (runs with feature counts only)
    if feats:
        _features(P, fc, e)

    # ---- windowed scale ratio
    if scale:
        SW, info = scale
        sc = axes[-1]
        t0 = info["t_first_image"]
        SW = sd.with_static_r(SW)                   # collapsed-map windows drawn at their r, the axis follows
        lim = sd.collapsed_limits(sd.y_limits(SW.loc[SW["valid"] == 1, "r_k"]), SW)
        sd.r_axis(sc, lim)
        clipped = sd.draw_r(sc, SW, t0, lim, info["est"])
        if not (SW["valid"] == 1).any():
            sc.text(0.5, 0.5, "no valid scale window", transform=sc.transAxes, ha="center", color=MUTED)
        hs = sd.legend_handles(clipped, info["est"], window=(info["window_s"], info["step_s"]))
        sc.legend(handles=hs, loc="upper left", bbox_to_anchor=(1.01, 1.02),
                  frameon=False, fontsize=6.5)
    axes[-1].set_xlabel("time [s]")

    seen = _events(P, list(axes), top, final_of)
    frame_axis(top, P, pad=12)

    # ---- legends (right)
    shown = [s for s in STATE_COLOURS if s in present_states]
    others = sorted({s for s in present_states if s not in STATE_COLOURS})
    h = [Patch(color=STATE_COLOURS[s], label=s) for s in shown]
    if others:
        h.append(Patch(color=OTHER_STATE, label=" / ".join(others)))
    h += [Patch(color=c, label=lab) for lab, c in PRESENCE.values()]
    h += [Line2D([], [], color=EVENTS[n][2], marker=EVENTS[n][1], lw=0.8, ms=5, label=EVENTS[n][0])
          for n in EVENTS if n in seen]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 1 - 0.42 / H), ncol=min(len(h), 12),
               frameon=False, fontsize=7, columnspacing=1.2, handlelength=1.4)
    if feats:
        fc.legend(loc="upper left", bbox_to_anchor=(1.06, 0.62), frameon=False, title="per frame", title_fontsize=7)
    axes[0].set_xlim(e[0], e[-1])

    cov = f"{P.coverage:.0%}" if P.coverage is not None else "n/a"
    fig.suptitle(f"{title(P)} · {title_ate(P)} · largest-map "
                 f"coverage {cov} · {P.n_maps} map{'s' if P.n_maps != 1 else ''}", y=1 - 0.08 / H, x=0.07,
                 ha="left", fontsize=11)
    orb = P.ids.get("system") == "orbslam3"            # the only system with several maps
    fig.text(0.07, 1 - 0.36 / H, f"ATE: {'largest final map, ' if orb else ''}"
             f"{alignment_text(P.ids.get('system'), has_keyframes(P))}" + (
        " (its scale is s_map in r = s_window / s_map)" if scale else ""),
        fontsize=7, color=MUTED)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
