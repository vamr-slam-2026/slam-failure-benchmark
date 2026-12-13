"""Per-run failure figures (eval/POSTPROCESSING.md, section 5): trajectory_<sequence>_run<n>.png and
timeline_<sequence>_run<n>.png in <run-dir>/eval/plots/. Called from eval.runs.postprocess."""
from __future__ import annotations

from pathlib import Path

from eval.plots.common import plot_data
from eval.plots.timeline import timeline
from eval.plots.trajectory import trajectory


def make_all(run, signals, metrics: dict, ids: dict, out_dir: Path, prepared: Path | None = None) -> list[Path]:
    """Both figures of one run; returns the written paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    P = plot_data(run, signals, metrics, ids, prepared)
    stem = f"{ids['sequence']}_run{ids['run']}"
    paths = [out_dir / f"trajectory_{stem}.png", out_dir / f"timeline_{stem}.png"]
    trajectory(P, paths[0])
    timeline(P, paths[1])
    return paths
