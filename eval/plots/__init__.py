"""Per-run failure figures (eval/POSTPROCESSING.md, section 5): trajectory_trans_<sequence>_run<n>.png
(positions), trajectory_rot_<sequence>_run<n>.png (accumulated rotation) and timeline_<sequence>_run<n>.png in
<run-dir>/eval/plots/, with the windowed scale drift (eval.plots.scale_drift;
tables scale_windows.csv, scale_drift.json in <run-dir>/eval/). Called from eval.runs.postprocess."""
from __future__ import annotations

from pathlib import Path

from eval.plots import scale_drift
from eval.plots.common import plot_data
from eval.plots.rotation import rotation
from eval.plots.timeline import timeline
from eval.plots.trajectory import trajectory


def make_all(run, signals, metrics: dict, ids: dict, out_dir: Path, prepared: Path | None = None) -> list[Path]:
    """Both figures and the scale-drift tables of one run; returns the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    P = plot_data(run, signals, metrics, ids, prepared)
    stem = f"{ids['sequence']}_run{ids['run']}"
    paths = [out_dir / f"trajectory_trans_{stem}.png", out_dir / f"trajectory_rot_{stem}.png",
             out_dir / f"timeline_{stem}.png"]
    (out_dir / f"trajectory_{stem}.png").unlink(missing_ok=True)    # old name of trajectory_trans_
    trajectory(P, paths[0])
    rotation(P, paths[1])
    W, info = scale_drift.compute(run, signals, ids.get("sequence"))
    timeline(P, paths[2], (W, info))
    return paths + scale_drift.write(W, info, out_dir.parent)
