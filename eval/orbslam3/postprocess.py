"""Evaluate one ORB-SLAM3 run: per-frame table, run metrics, episodes and figures.

CLI:
    python -m eval.orbslam3.postprocess --run-dir results/orbslam3/euroc/MH_04_difficult/run_1 \
        --prepared $PREPARED_ROOT/euroc/MH_04_difficult [--signals signals/euroc/MH_04_difficult.csv] [--no-plots]
Writes <run-dir>/eval/: frames_eval.csv, metrics.json, episodes.csv, timeline.png, trajectory.png, ate.png.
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

from eval.orbslam3 import analysis, episodes as ep, plots
from eval.orbslam3.io import load_run

REPO = Path(__file__).resolve().parents[2]


def run_ids(run_dir: Path, meta: dict) -> dict:
    """dataset / sequence / run from meta.json (run_one.sh) or the path .../<dataset>/<sequence>[/run_N]."""
    parts = run_dir.resolve().parts
    m = re.fullmatch(r"run_(\d+)", parts[-1])
    seq_i = -2 if m else -1
    return {"system": "orbslam3",
            "dataset": meta.get("dataset") or parts[seq_i - 1],
            "sequence": meta.get("sequence") or parts[seq_i],
            "run": int(m.group(1)) if m else 1}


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
                make_plots: bool = True) -> dict:
    run = load_run(run_dir)
    ids = run_ids(run_dir, run.meta)
    if signals is None and not (prepared and (prepared / "sequence_signals.csv").exists()):
        repo_copy = REPO / "signals" / ids["dataset"] / f"{ids['sequence']}.csv"
        signals = repo_copy if repo_copy.exists() else None
    sig = analysis.load_signals(prepared, signals, len(run.frames))
    T, metrics = analysis.build(run, sig)
    E = ep.episodes(T)
    metrics = ids | metrics
    metrics["counts"]["episodes"] = int(len(E))

    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    T.to_csv(out / "frames_eval.csv", index=False, float_format="%.6g")
    E.to_csv(out / "episodes.csv", index=False, float_format="%.6f")
    (out / "metrics.json").write_text(json.dumps(_clean(metrics), indent=2))

    if make_plots:
        def fmt(key):
            lm = metrics["ate"][key]["largest_map"]
            return f"{lm['rmse']:.3f} m" if lm and lm.get("rmse") is not None else "n/a"
        name = f"orbslam3 · {ids['dataset']}/{ids['sequence']} · run {ids['run']}"
        head = f"{name} · traj final · ATE final {fmt('final')} · ATE kf {fmt('kf')} (largest map, Sim(3))"
        plots.timeline(T, E, out / "timeline.png", head)
        plots.trajectory(T, out / "trajectory.png", head)
        plots.ate(T, metrics, out / "ate.png", head)
    return metrics


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--prepared", type=Path, default=None)
    ap.add_argument("--signals", type=Path, default=None)
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args(argv)
    m = postprocess(a.run_dir, a.prepared, a.signals, not a.no_plots)
    lm = m["ate"]["final"]["largest_map"] or {}
    print(f"[postprocess] {a.run_dir}: ATE final {lm.get('rmse')} (map {lm.get('map_id')}, "
          f"{m['ate']['final']['n_maps']} maps), coverage {m['coverage']['final']:.2f}, "
          f"episodes {m['counts']['episodes']}")


if __name__ == "__main__":
    main()
