"""Evaluate one run of any system (ORB-SLAM3, DPVO, MASt3R-SLAM): per-frame table, run metrics, figures.

CLI:
    python -m eval.runs.postprocess --run-dir results/orbslam3/euroc/MH_04_difficult/run_1 \
        --prepared $PREPARED_ROOT/euroc/MH_04_difficult [--signals signals/euroc/MH_04_difficult.csv] [--no-plots]
        [--plots-only] [--cause-signals results/signals_v2/euroc/MH_04_difficult.csv] [--no-cause-plots]
    python -m eval.runs.postprocess --refined-eval-only results/orbslam3 [--prepared $PREPARED_ROOT]
        (only adds/refreshes the refined_eval block of metrics.json in every evaluated run)
Writes <run-dir>/eval/: frames_eval.csv, metrics.json, scale_windows.csv, scale_drift.json; figures in
eval/plots/ (trajectory_trans_ / trajectory_rot_ / timeline_<sequence>_run<n>.png, eval.plots).
Cause figures (eval/causes/plot_causes.py, eval/plots/cause_*): from the cached cause signals, --cause-signals or
<results root>/signals_v2/<dataset>/<sequence>.csv; skipped with a note if they do not exist yet.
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
from eval.runs import analysis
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


def _load(run_dir: Path, prepared: Path | None, signals: Path | None):
    """Run, sequence signals, ids and the signals path actually used."""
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
    return run, sig, ids, signals


def update_refined_eval(run_dir: Path, prepared: Path | None = None, signals: Path | None = None) -> bool:
    """Recompute only the refined_eval block of an evaluated run and insert it into its eval/metrics.json;
    every other file and value stays as it is. False if the run has no refined poses or no metrics."""
    mp = run_dir / "eval" / "metrics.json"
    if not mp.exists() or not (raw_dir(run_dir) / "traj_refined.txt").exists():
        return False
    run, sig, _, _ = _load(run_dir, prepared, signals)
    _, metrics = analysis.build(run, sig)
    if "refined_eval" not in metrics:
        return False
    m = json.loads(mp.read_text())
    m["refined_eval"] = metrics["refined_eval"]
    mp.write_text(json.dumps(_clean(m), indent=2))
    return True


def cause_plots(run_dir: Path, cause_signals: Path | None = None) -> None:
    """Per-run cause figures; never fails the post-processing (the signals are made by a separate job)."""
    from eval.causes import plot_causes
    try:
        plot_causes.plot_run(run_dir, cause_signals)
    except FileNotFoundError as e:
        print(f"[postprocess] cause figures skipped: {e}")
    except Exception as e:  # noqa: BLE001 - figures only
        print(f"[postprocess] cause figures failed: {type(e).__name__}: {e}")


def postprocess(run_dir: Path, prepared: Path | None = None, signals: Path | None = None,
                make_plots: bool = True, write_tables: bool = True, cause_signals: Path | None = None,
                causes: bool = True) -> dict:
    """write_tables=False (--plots-only): figures only; frames_eval.csv and metrics.json stay as they are."""
    run_dir = run_root(run_dir)
    run, sig, ids, signals = _load(run_dir, prepared, signals)
    T, metrics = analysis.build(run, sig)
    metrics = ids | metrics
    metrics["run_info"] = run_block(run, metrics)
    metrics["evaluated"].update(evaluation_info(metrics, prepared, signals))

    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    if write_tables:
        T.to_csv(out / "frames_eval.csv", index=False, float_format="%.6g")
        (out / "metrics.json").write_text(json.dumps(_clean(metrics), indent=2))

    if make_plots:
        failure_plots.make_all(run, sig, metrics, ids, out / "plots", prepared)
        if causes:
            cause_plots(run_dir, cause_signals)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", type=Path, help="one run")
    ap.add_argument("--refined-eval-only", type=Path, metavar="RESULTS_ROOT",
                    help="instead: add/refresh only the refined_eval block of every evaluated run with refined "
                         "poses under RESULTS_ROOT (signals: --signals is ignored, per-run lookup as above)")
    ap.add_argument("--prepared", type=Path, default=None)
    ap.add_argument("--signals", type=Path, default=None)
    ap.add_argument("--no-plots", action="store_true")
    ap.add_argument("--cause-signals", type=Path, default=None,
                    help="cause signals CSV (default <results root>/signals_v2/<dataset>/<sequence>.csv)")
    ap.add_argument("--no-cause-plots", action="store_true")
    ap.add_argument("--plots-only", action="store_true",
                    help="redraw the figures (eval/plots/) without rewriting frames_eval.csv and metrics.json")
    a = ap.parse_args(argv)
    if a.refined_eval_only:
        n = 0
        for mp in sorted(a.refined_eval_only.glob("**/eval/metrics.json")):
            prep = a.prepared / mp.parent.parent.parent.parent.name / mp.parent.parent.parent.name \
                if a.prepared else None          # <prepared root>/<dataset>/<sequence>
            n += update_refined_eval(mp.parent.parent, prep)
        print(f"[postprocess] refined_eval updated in {n} runs under {a.refined_eval_only}")
        return
    if a.run_dir is None:
        ap.error("--run-dir or --refined-eval-only is required")
    m = postprocess(a.run_dir, a.prepared, a.signals, not a.no_plots, write_tables=not a.plots_only,
                    cause_signals=a.cause_signals, causes=not a.no_cause_plots)
    lm = m["ate"]["final"]["largest_map"] or {}
    print(f"[postprocess] {a.run_dir}: ATE final {lm.get('rmse')} (map {lm.get('map_id')}, "
          f"{m['ate']['final']['n_maps']} maps), coverage {m['coverage']['final']:.2f}")


if __name__ == "__main__":
    main()
