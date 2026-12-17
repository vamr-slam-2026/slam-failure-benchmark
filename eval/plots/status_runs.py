"""<results-root>/<dataset>/<sequence>/statusRuns.png: the ORB status strip of every run of a sequence, stacked.

One row per run (run_1, run_2, ...): tracking state as colour (as in the timeline figure), the online map id
inside OK segments wide enough to read it, a thin black line where the online map changes, and a blue line at
each map merge labelled with the maps it joined ('merge 0→1': online map 0 merged into final map 1, from the
run's eval/scale_drift.json). Right of each row:
ATE_kf, largest-map coverage and number of maps (eval/metrics.json), or the run status if it was not
evaluated. Time in seconds at the bottom, frame index at the top.

    python -m eval.plots.status_runs --results-root results/orbslam3 [--dataset tum] [--sequence fr2_desk]
Also called by eval.runs.aggregate (unless --no-status-plots).
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from eval.plots.common import (EVENTS, INK, MUTED, OTHER_STATE, STATE_COLOURS, edges, fmt_m, label_maps,
                               merge_label, mpl, plot_states, runs_of, thin_events)
from eval.runs.io import raw_dir, read_frames_csv

NAME = "statusRuns.png"
MERGE_COLOUR = EVENTS["map_merge"][2]   # blue, as in the timeline (green would vanish in the OK segments)
W, ROW_H, DPI = 14.0, 0.42, 110


def _run_no(p: Path) -> int:
    m = re.fullmatch(r"run_(\d+)", p.name)
    return int(m.group(1)) if m else 10 ** 6


def _status(raw: Path) -> dict:
    p = raw / "status.txt"
    return dict(line.split("=", 1) for line in p.read_text().splitlines() if "=" in line) if p.exists() else {}


# one map per run (no map changes or merges to draw); the ATE on the right as the trajectory title (title_ate):
# DPV-SLAM ATE_final (Sim(3) on all frames), MASt3R-SLAM ATE_kf, ORB-SLAM3 ATE_kf
SINGLE_MAP_SYSTEMS = {"dpvo", "mast3r"}
ATE_SHOWN = {"dpvo": "final"}            # metrics.json ate.<key>; default "kf"


def _run_info(run_dir: Path, system: str | None = None) -> dict:
    """Frames (state, map, time, frame index) and the summary text of one run; frames None if unreadable."""
    try:
        raw = raw_dir(run_dir)
    except FileNotFoundError:
        raw = run_dir
    info = {"name": run_dir.name, "frames": None, "text": "", "final_of": None, "merges": []}
    sp = run_dir / "eval" / "scale_drift.json"
    if sp.exists():
        info["final_of"] = {int(k): v for k, v in json.loads(sp.read_text()).get("online_to_final", {}).items()}
    st = _status(raw)
    try:
        f = read_frames_csv(raw / "poses_per_image.csv")
        info["frames"] = (f["timestamp"].to_numpy(float), f["frame_idx"].to_numpy(), plot_states(f["state"]),
                          np.where(f["pose_valid"].to_numpy(bool), f["map_id"].to_numpy(), -1))
        info["merges"] = [i for i, _ in thin_events([(i, "map_merge") for i, s in enumerate(f["events"])
                                                     if "map_merge" in str(s)], info["frames"][0])]
    except (FileNotFoundError, KeyError, ValueError) as e:
        info["text"] = f"no poses_per_image.csv ({type(e).__name__})"
    mp = run_dir / "eval" / "metrics.json"
    if mp.exists():
        m = json.loads(mp.read_text())
        key = ATE_SHOWN.get(system or "", "kf")
        ate = ((m.get("ate") or {}).get(key) or {}).get("largest_map") or {}
        cov = (m.get("coverage") or {}).get("largest_final_map")
        n = ((m.get("ate") or {}).get("final") or {}).get("n_maps") or 0
        parts = [f"ATE_{key} {fmt_m(ate.get('rmse'))}"] + ([f"cov {cov:.0%}"] if cov is not None else [])
        if system not in SINGLE_MAP_SYSTEMS:
            parts.append(f"{n} map{'s' if n != 1 else ''}")
        info["text"] = " · ".join(parts)
    if st.get("status") and st["status"] != "ok":
        info["text"] = f"status {st['status']}" + (f" (exit {st.get('exit_code')})" if st.get("exit_code") not in
                                                   (None, "", "0") else "") + (" · " + info["text"] if info["text"]
                                                                               else "")
    return info


def status_runs(seq_dir: Path, system: str | None = None, version: int | None = None) -> Path | None:
    """Write <seq_dir>/statusRuns.png; None if the sequence has no run folders. Runs of one undistortion
    version only (`version`, default the newest present; eval.runs.io.one_version)."""
    from eval.runs.io import one_version
    runs, _ = one_version(sorted((p for p in seq_dir.glob("run_*") if p.is_dir()), key=_run_no), version)
    if not runs:
        return None
    system = system or seq_dir.parent.parent.name
    single = system in SINGLE_MAP_SYSTEMS
    infos = [_run_info(r, system) for r in runs]
    ref = next((i["frames"] for i in infos if i["frames"] is not None), None)
    plt = mpl()
    from matplotlib.patches import Patch

    H = 1.55 + ROW_H * len(infos) + 0.6
    fig, axes = plt.subplots(len(infos), 1, figsize=(W, H), sharex=True, squeeze=False)
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.06, right=0.78, top=1 - 1.25 / H, bottom=0.6 / H, hspace=0.25)
    t0 = ref[0][0] if ref is not None else 0.0
    present, has_merge = [], False
    width_px = axes[0].get_position().width * W * DPI
    for ax, info in zip(axes, infos):
        ax.set_yticks([])
        ax.tick_params(bottom=False)
        for s in ("left", "right", "top", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set_ylabel(info["name"], rotation=0, ha="right", va="center")
        ax.text(1.01, 0.5, info["text"], transform=ax.transAxes, va="center", ha="left", fontsize=7.5, color=INK)
        if info["frames"] is None:
            ax.set_facecolor("#f5f5f5")
            continue
        t, _, state, omap = info["frames"]
        e = edges(t - t0)
        for a, b, s in runs_of(list(state)):
            ax.axvspan(e[a], e[b + 1], color=STATE_COLOURS.get(s, OTHER_STATE), lw=0)
            present.append(s)
        if not single:
            v = np.flatnonzero(omap >= 0)               # map change between consecutive frames with a map
            for i in v[1:][np.diff(omap[v]) != 0]:
                ax.axvline(e[i], color=INK, lw=0.8)
            label_maps(ax, state, omap, e, width_px)
        for i in info["merges"]:                        # map merge: blue line, joined maps above the row
            ax.axvline(e[i], color=MERGE_COLOUR, lw=1.4, zorder=5)
            txt = merge_label(i, omap, info["final_of"])
            ax.text(e[i], 1.02, f"merge {txt}".strip(), color=INK, fontsize=6.5, fontweight="bold",
                    ha="center", va="bottom", transform=ax.get_xaxis_transform(), clip_on=False)
            has_merge = True
    if ref is not None:
        t, fr = ref[0] - t0, ref[1].astype(float)
        axes[-1].set_xlim(t[0], t[-1])
        sec = axes[0].secondary_xaxis("top", functions=(lambda x: np.interp(x, t, fr),
                                                        lambda v: np.interp(v, fr, t)))
        sec.set_xlabel("frame index", color=MUTED)
        sec.tick_params(colors=MUTED, labelsize=7)
    axes[-1].set_xlabel("time [s]")
    axes[-1].tick_params(labelsize=7, bottom=True)
    states = [s for s in STATE_COLOURS if s in present]
    others = sorted({s for s in present if s not in STATE_COLOURS})
    h = [Patch(color=STATE_COLOURS[s], label=s) for s in states]
    if others:
        h.append(Patch(color=OTHER_STATE, label=" / ".join(others)))
    from matplotlib.lines import Line2D
    if not single:
        h.append(Line2D([], [], color=INK, lw=0.8, label="online map change (white text: map id)"))
    if has_merge:
        h.append(Line2D([], [], color=MERGE_COLOUR, lw=1.4, label="map merge"))
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1 - 0.42 / H), ncol=len(h), frameon=False,
               fontsize=7)
    state_name = "ORB tracking state" if system == "orbslam3" else "tracking state"
    fig.suptitle(f"{system} · {seq_dir.parent.name}/{seq_dir.name} · {state_name} of {len(infos)} runs",
                 x=0.06, ha="left", y=1 - 0.08 / H, fontsize=11)
    out = seq_dir / NAME
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def sequences(root: Path, dataset: str | None = None, sequence: str | None = None) -> list[Path]:
    """Sequence folders (<root>/<dataset>/<sequence>) that contain run_* folders."""
    out = []
    for ds in sorted(p for p in root.iterdir() if p.is_dir() and (dataset is None or p.name == dataset)):
        for sq in sorted(p for p in ds.iterdir() if p.is_dir() and (sequence is None or p.name == sequence)):
            if any(sq.glob("run_*/")):
                out.append(sq)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=Path("results/orbslam3"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--sequence", default=None)
    a = ap.parse_args(argv)
    n = 0
    for sq in sequences(a.results_root, a.dataset, a.sequence):
        if status_runs(sq):
            n += 1
    print(f"[status_runs] {n} sequences -> <sequence>/{NAME}")


if __name__ == "__main__":
    main()
