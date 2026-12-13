"""Evaluate one run of any system (ORB-SLAM3, DPVO, MASt3R-SLAM): per-frame table, run metrics, episodes, figures.

CLI:
    python -m eval.runs.postprocess --run-dir results/orbslam3/euroc/MH_04_difficult/run_1 \
        --prepared $PREPARED_ROOT/euroc/MH_04_difficult [--signals signals/euroc/MH_04_difficult.csv] [--no-plots]
        [--plots-only]
Writes <run-dir>/eval/: frames_eval.csv, metrics.json, episodes.csv; figures in eval/plots/
(trajectory_<sequence>_run<n>.png, timeline_<sequence>_run<n>.png, eval.plots) and the previous figures
(timeline.png, trajectory.png, ate.png, eval.runs.plots) in eval/old/.
Sequence signals: --signals, else <prepared>/sequence_signals.csv, else signals/<dataset>/<sequence>.csv
in the repo, else GT-only signals computed from <prepared>.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np

from eval import plots as failure_plots
from eval.runs import analysis, episodes as ep, plots
from eval.run_format import read_frame_list
from eval.runs.io import MATCH_TOL, frame_list_from_signals, load_run, needs_frame_list, raw_dir, read_frames_csv, run_root

REPO = Path(__file__).resolve().parents[2]


def run_ids(run_dir: Path, meta: dict, system: str = "orbslam3") -> dict:
    """dataset / sequence / run from meta.json (run_one.sh) or the path .../<dataset>/<sequence>[/run_N]."""
    parts = run_dir.resolve().parts
    m = re.fullmatch(r"run_(\d+)", parts[-1])
    seq_i = -2 if m else -1
    return {"system": system,
            "dataset": meta.get("dataset") or parts[seq_i - 1],
            "sequence": meta.get("sequence") or parts[seq_i],
            "run": int(m.group(1)) if m else 1}


def run_block(run, metrics: dict) -> dict:
    """Keys shared by all systems (null where a system has no value), from the run files."""
    spec = run.meta.get("system_specific") or {}
    f = run.frames
    return {
        "system": run.system,
        "instrumented": spec.get("instrumented", True),
        "stride": spec.get("stride") or spec.get("subsample") or 1,
        "n_processed": int(f["processed"].sum()),
        "n_images_sequence": int(len(f)),
        "init_frame_idx": metrics["coverage"]["init_frame"],
        "init_time_s": metrics["coverage"]["init_time_s"],
        "n_keyframes_final": len(run.kf) if run.kf is not None else None,
        "seed": spec.get("seed"),
        "gpu_peak_mem_mb": spec.get("gpu_peak_mem_mb"),
    }


def evaluation_info(metrics: dict, prepared: Path | None, signals: Path | None) -> dict:
    """How the run was evaluated (added to metrics['evaluated'])."""
    if signals is not None:
        gt = f"signals file {signals}"
    elif prepared is not None and (prepared / "sequence_signals.csv").exists():
        gt = f"signals file {prepared / 'sequence_signals.csv'}"
    else:
        gt = f"computed from {prepared / 'gt_tum.txt'}" if prepared else None
    largest = metrics["ate"]["final"]["largest_map"] or {}
    return {
        "trajectories": {"headline": "final",
                         "also": ["kf", "online"] + (["refined"] if "refined" in metrics["ate"] else [])},
        "scale": largest.get("scale"),
        "gt_source": gt,
        "gt_at_images": "interpolated (position linear, rotation slerp) between GT samples <= gt_max_gap apart "
                        "(sequence_signals --gt-max-gap, default 0.1 s)",
        "association_tolerance_s": MATCH_TOL,
        "filtering": "none",
    }


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def postprocess(run_dir: Path, prepared: Path | None = None, signals: Path | None = None,
                make_plots: bool = True, write_tables: bool = True) -> dict:
    """write_tables=False (--plots-only): figures only; frames_eval.csv, episodes.csv, metrics.json stay as they are."""
    run_dir = run_root(run_dir)
    raw = raw_dir(run_dir)
    meta = json.loads((raw / "meta.json").read_text()) if (raw / "meta.json").exists() else {}
    ids = run_ids(run_dir, meta)
    if signals is None and not (prepared and (prepared / "sequence_signals.csv").exists()):
        repo_copy = REPO / "signals" / ids["dataset"] / f"{ids['sequence']}.csv"
        signals = repo_copy if repo_copy.exists() else None
    frame_list = None
    if needs_frame_list(read_frames_csv(raw / "poses_per_image.csv"), meta):   # stride / subsample
        if prepared is not None and (prepared / "rgb.txt").exists():
            frame_list = read_frame_list(prepared)
        else:
            frame_list = frame_list_from_signals(signals or (prepared / "sequence_signals.csv" if prepared else None))
    run = load_run(run_dir, frame_list)
    ids = run_ids(run_dir, meta, run.system)
    sig = analysis.load_signals(prepared, signals, len(run.frames))
    T, metrics = analysis.build(run, sig)
    E = ep.episodes(T)
    metrics = ids | metrics
    metrics["counts"]["episodes"] = int(len(E))
    metrics["run_info"] = run_block(run, metrics)
    metrics["evaluated"].update(evaluation_info(metrics, prepared, signals))

    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    if write_tables:
        T.to_csv(out / "frames_eval.csv", index=False, float_format="%.6g")
        E.to_csv(out / "episodes.csv", index=False, float_format="%.6f")
        (out / "metrics.json").write_text(json.dumps(_clean(metrics), indent=2))

    if make_plots:
        def fmt(key):
            lm = metrics["ate"][key]["largest_map"]
            return f"{lm['rmse']:.3f} m" if lm and lm.get("rmse") is not None else "n/a"
        name = f"{ids['system']} · {ids['dataset']}/{ids['sequence']} · run {ids['run']}"
        refined = f" · ATE refined {fmt('refined')}" if "refined" in metrics["ate"] else ""
        head = f"{name} · traj final · ATE final {fmt('final')} · ATE kf {fmt('kf')}{refined} (largest map, Sim(3))"
        old = out / "old"                       # the previous figures, unchanged
        old.mkdir(exist_ok=True)
        plots.timeline(T, E, old / "timeline.png", head)
        plots.trajectory(T, old / "trajectory.png", head)
        plots.ate(T, metrics, old / "ate.png", head)
        failure_plots.make_all(run, sig, metrics, ids, out / "plots", prepared)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--prepared", type=Path, default=None)
    ap.add_argument("--signals", type=Path, default=None)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--plots-only", action="store_true",
                    help="redraw the figures (eval/plots/, eval/old/) without rewriting the CSVs and metrics.json")
    a = ap.parse_args(argv)
    m = postprocess(a.run_dir, a.prepared, a.signals, not a.no_plots, write_tables=not a.plots_only)
    lm = m["ate"]["final"]["largest_map"] or {}
    print(f"[postprocess] {a.run_dir}: ATE final {lm.get('rmse')} (map {lm.get('map_id')}, "
          f"{m['ate']['final']['n_maps']} maps), coverage {m['coverage']['final']:.2f}, "
          f"episodes {m['counts']['episodes']}")


if __name__ == "__main__":
    main()
