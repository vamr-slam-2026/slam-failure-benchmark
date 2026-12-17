"""<results-root>/<dataset>/<sequence>/scaleRuns.png and scale_summary.csv: the windowed scale drift of every run
of a sequence, stacked, read from each run's eval/scale_windows.csv and scale_drift.json (eval.plots.scale_drift,
written by eval.runs.postprocess). Same run order, time origin and width as statusRuns.png.
One panel per run: r = s_window / s_map of the refined windows (thick) and online windows (thin), log y-axis with
the same limits for every run, symmetric around 1 (the larger of the 1st / 99th percentile of |log2 r| over all
runs; values beyond are drawn at the edge with a triangle), +-10 % band and event lines. Right of each panel:
the ATE of statusRuns.png (largest map, eval/metrics.json: ATE_final for DPV-SLAM, ATE_kf otherwise; ATE_SHOWN)
and the share of valid refined windows. The other
per-run scalars (S_run, max |log2 r|, ...) are in scale_summary.csv.

    python -m eval.plots.scale_runs --results-root results/orbslam3 [--dataset tum] [--sequence fr2_desk]
Also called by eval.runs.aggregate (unless --no-status-plots), for sequences whose runs have eval/scale_windows.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from eval.plots import scale_drift as sd
from eval.plots.common import (EVENTS, INK, MUTED, alignment_text, fmt_m, merge_label, mpl, stack_level,
                               thin_events)
from eval.plots.status_runs import ATE_SHOWN, _run_no, _status, sequences
from eval.runs.io import raw_dir, read_frames_csv, split_events

NAME, CSV = "scaleRuns.png", "scale_summary.csv"
W_IN, ROW_H, DPI = 14.0, 1.05, 110
SUMMARY_COLS = ["n_windows", "n_valid", "valid_share", "S_run", "max_abs_log2_r", "drift_share"]


def _run(run_dir: Path, system: str | None = None) -> dict:
    W, info = sd.read(run_dir / "eval")
    d = {"name": run_dir.name, "W": W, "info": info, "t": None, "frame": None, "events": [], "status": "",
         "ate_kf": _ate(run_dir, "kf"), "ate_key": ATE_SHOWN.get(system or "", "kf")}
    d["ate"] = _ate(run_dir, d["ate_key"])
    try:
        raw = raw_dir(run_dir)
    except FileNotFoundError:
        raw = run_dir
    st = _status(raw)
    if st.get("status") and st["status"] != "ok":
        d["status"] = f"status {st['status']}" + (f" (exit {st['exit_code']})" if st.get("exit_code") not in
                                                  (None, "", "0") else "")
    try:
        f = read_frames_csv(raw / "poses_per_image.csv")
        d["t"], d["frame"] = f["timestamp"].to_numpy(float), f["frame_idx"].to_numpy()
        om = np.where(f["pose_valid"].to_numpy(bool), f["map_id"].to_numpy(), -1)
        final_of = {int(k): v for k, v in (info or {}).get("online_to_final", {}).items()}
        ev = thin_events([(i, nm) for i, s in enumerate(f["events"]) for nm, _ in split_events(s) if nm in EVENTS],
                         d["t"])
        d["events"] = [(d["t"][i], nm, merge_label(i, om, final_of) if nm == "map_merge" else "") for i, nm in ev]
    except (FileNotFoundError, KeyError, ValueError):
        pass
    return d


def _ate(run_dir: Path, key: str = "kf") -> float | None:
    """ATE_<key> (metrics.json ate.<key>) of the largest map, as in statusRuns.png."""
    p = run_dir / "eval" / "metrics.json"
    if not p.exists():
        return None
    m = json.loads(p.read_text())
    return (((m.get("ate") or {}).get(key) or {}).get("largest_map") or {}).get("rmse")


def _text(info: dict | None, W: pd.DataFrame | None) -> str:
    """Share of valid refined windows of a run, or why there is none."""
    if info is None or W is None:
        return "no scale_windows.csv"
    e = info[info["est"]]
    if not e["n_windows"]:
        return f"no {info['est']} windows"
    if not e["n_valid"]:
        return "no valid window (" + ", ".join(f"{k} {v}" for k, v in e["invalid_reasons"].items()) + ")"
    return f"valid windows {e['valid_share']:.0%}"


def summary(runs: list[dict]) -> pd.DataFrame:
    rows = []
    for d in runs:
        info = d["info"]
        r = {"run": d["name"], "est": info["est"] if info else None}
        e = info[info["est"]] if info else {}
        o = info["online"] if info else {}
        r.update({c: e.get(c) for c in SUMMARY_COLS})
        r.update({f"online_{c}": o.get(c) for c in SUMMARY_COLS})
        r["merged_final_maps"] = " ".join(map(str, info["merged_final_maps"])) if info else None
        rows.append(r)
    S = pd.DataFrame(rows)
    num = [c for c in S.columns if c not in ("run", "est", "merged_final_maps")]
    agg = [{"run": k, **{c: getattr(pd.to_numeric(S[c], errors="coerce"), k)() for c in num}}
           for k in ("median", "min", "max")]
    return pd.concat([S, pd.DataFrame(agg)], ignore_index=True)


def scale_runs(seq_dir: Path, system: str | None = None, version: int | None = None) -> Path | None:
    """Write <seq_dir>/scaleRuns.png and scale_summary.csv; None if no run has scale_windows.csv. Runs of one
    undistortion version only (`version`, default the newest present; eval.runs.io.one_version)."""
    from eval.runs.io import one_version
    dirs, _ = one_version(sorted((p for p in seq_dir.glob("run_*") if p.is_dir()), key=_run_no), version)
    system = system or seq_dir.parent.parent.name
    runs = [_run(r, system) for r in dirs]
    if not any(d["W"] is not None for d in runs):
        return None
    S = summary(runs)
    S.to_csv(seq_dir / CSV, index=False, float_format="%.6g")

    ref = next((d for d in runs if d["t"] is not None), None)
    t0 = ref["t"][0] if ref is not None else min(d["W"]["t_start"].min() for d in runs if d["W"] is not None)
    all_r = pd.concat([d["W"].loc[d["W"]["valid"] == 1, "r_k"] for d in runs if d["W"] is not None])
    # collapsed-map windows (static_estimate) drawn at their r and the axis widened to show them, as in the
    # timeline; scale_summary.csv and the text keep them invalid
    lim = sd.collapsed_limits(sd.y_limits(all_r), pd.concat([d["W"] for d in runs if d["W"] is not None]))
    i0 = next((d["info"] for d in runs if d["info"]), None)   # window of the runs (same for every run of a sequence)
    window = (i0["window_s"], i0["step_s"]) if i0 else sd.window_for(seq_dir.name)

    plt = mpl()
    n = len(runs)
    H = 1.75 + ROW_H * n + 0.75
    fig, axes = plt.subplots(n, 1, figsize=(W_IN, H), sharex=True, squeeze=False)
    axes = axes[:, 0]
    fig.subplots_adjust(left=0.06, right=0.78, top=1 - 1.45 / H, bottom=0.6 / H, hspace=0.42)
    clipped, seen = False, set()
    xmax_all = max((d["t"][-1] - t0 for d in runs if d["t"] is not None), default=1.0)
    xmax = 0.0
    for ax, d in zip(axes, runs):
        sd.r_axis(ax, lim, label=False)
        ax.set_ylabel(d["name"], rotation=0, ha="right", va="center")
        ate = f"ATE_{d['ate_key']} {fmt_m(d['ate'])}" if d["ate"] is not None else ""
        ax.text(1.01, 0.5, " · ".join(x for x in (d["status"], ate, _text(d["info"], d["W"])) if x),
                transform=ax.transAxes, va="center", ha="left", fontsize=7.5, color=INK)
        placed, tol = [], 0.006 * max(xmax_all, 1e-9)
        for x, nm, txt in d["events"]:          # line in the panel, marker above it (stacked), as in the timeline
            lab, mk, c = EVENTS[nm]
            ax.axvline(x - t0, color=c, lw=0.8, alpha=0.8, zorder=4)
            y = 1.08 + 0.16 * stack_level(placed, x - t0, tol)
            ax.plot([x - t0], [y], marker=mk, color=c, ms=5, mec="white", mew=0.4,
                    transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)
            if txt:
                ax.text(x - t0, y, f"  {txt}", color=INK, fontsize=6.5, fontweight="bold", va="center", ha="left",
                        transform=ax.get_xaxis_transform(), clip_on=False, zorder=6)
            seen.add(nm)
        if d["t"] is not None:
            xmax = max(xmax, d["t"][-1] - t0)
        if d["W"] is None:
            ax.set_facecolor("#f5f5f5")
            continue
        clipped |= sd.draw_r(ax, sd.with_static_r(d["W"]), t0, lim, d["info"]["est"] if d["info"] else "refined")
    axes[-1].set_xlabel("time [s]")
    axes[-1].set_xlim(0, xmax)

    if ref is not None:
        t, fr = ref["t"] - t0, ref["frame"].astype(float)
        sec = axes[0].secondary_xaxis("top", functions=(lambda v: np.interp(v, t, fr), lambda v: np.interp(v, fr, t)))
        sec.set_xlabel("frame index", color=MUTED)
        sec.tick_params(colors=MUTED, labelsize=7, pad=12)      # room for the event markers of the first run

    est = next((d["info"]["est"] for d in runs if d["info"]), "refined")   # "final" for runs without refined poses
    h = sd.legend_handles(clipped, est, seen, window)
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 1 - 0.42 / H), ncol=min(len(h), 11),
               frameon=False, fontsize=7, columnspacing=1.2, handlelength=1.6)
    has_kf = any(d["ate_kf"] is not None for d in runs)          # ATE_kf exists only with aligned keyframes
    maps = "; online poses use the final map their frames end up in" if system == "orbslam3" else ""
    fig.text(0.06, 1 - 0.30 / H, f"r = s_window / s_map ({sd.window_text(*window)}; s_map: scale of the "
             f"{alignment_text(system, has_kf)}{maps})", fontsize=7, color=MUTED)
    fig.suptitle(f"{system} · {seq_dir.parent.name}/{seq_dir.name} · scale drift of {n} runs",
                 x=0.06, ha="left", y=1 - 0.08 / H, fontsize=11)
    out = seq_dir / NAME
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, default=Path("results/orbslam3"))
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--sequence", default=None)
    a = ap.parse_args(argv)
    n = sum(scale_runs(sq) is not None for sq in sequences(a.results_root, a.dataset, a.sequence))
    print(f"[scale_runs] {n} sequences -> <sequence>/{NAME}, {CSV}")


if __name__ == "__main__":
    main()
