"""Measured columns of <results-root>/failure_notes.csv, one row per sequence. The other columns (failure_mode,
map_merging, run_variability, paper_failure_disputed, notes) are written by hand and kept as they are.

  runs_failed, runs_no_trajectory    out/status.txt of every run dir (failed: crash; no_trajectory: never initialised)
  ate_kf_min/median/max_m             ate_kf_rmse over the runs in summary_runs.csv (largest map, as in statusRuns.png)
  new_maps_max                        max new_maps over the runs (both without the no_trajectory runs)
  scale_drift                         yes if the median S_run over the runs > log2(1 + BAND) (10 %), else no;
                                      n/a if no run has a valid refined window (<sequence>/scale_summary.csv)
  scale_drift_variability             high if max - min of S_run over the runs with one > SPREAD, else low;
                                      n/a with fewer than 2 such runs
  S_run_min/median/max                the range behind both (S_run = p95 |log2 r| of one run, eval.plots.scale_drift)

    python -m eval.runs.failure_notes --results-root results/orbslam3 [--add eth3d uzhfpv]
--add appends a row for every sequence of those datasets that has none yet (hand-written columns empty).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from eval.plots.scale_drift import BAND

NAME = "failure_notes.csv"
SPREAD = 0.2                    # S_run range over runs above which the scale drift is "high" variability
HAND = ["failure_mode", "map_merging", "run_variability", "paper_failure_disputed"]
MEASURED = ["runs_failed", "runs_no_trajectory", "ate_kf_min_m", "ate_kf_median_m", "ate_kf_max_m", "new_maps_max",
            "scale_drift", "scale_drift_variability", "S_run_min", "S_run_median", "S_run_max"]
COLUMNS = ["dataset", "sequence"] + HAND + MEASURED + ["notes", "figure"]


def _status(run_dir: Path) -> str:
    p = run_dir / "out" / "status.txt"
    if not p.exists():
        return ""
    kv = dict(line.split("=", 1) for line in p.read_text().splitlines() if "=" in line)
    return kv.get("status", "")


def _r(v, nd=3):
    return round(float(v), nd) if v is not None and np.isfinite(v) else np.nan


def measured(root: Path, dataset: str, sequence: str, R: pd.DataFrame) -> dict:
    seq_dir = root / dataset / sequence
    runs = {int(d.name.split("_")[1]): _status(d) for d in sorted(seq_dir.glob("run_*")) if d.is_dir()}
    st = list(runs.values())
    r = R[(R["dataset"] == dataset) & (R["sequence"] == sequence)]
    r = r[r["run"].map(lambda n: runs.get(int(n)) != "no_trajectory")]     # never initialised: no maps, no ATE
    ate = r["ate_kf_rmse"].dropna()
    nm = r["new_maps"].dropna()
    p = seq_dir / "scale_summary.csv"
    S = pd.Series(dtype=float)
    if p.exists():
        s = pd.read_csv(p)
        S = s.loc[s["run"].astype(str).str.startswith("run_"), "S_run"].dropna()
    drift = "n/a" if S.empty else ("yes" if S.median() > np.log2(1 + BAND) else "no")
    var = "n/a" if len(S) < 2 else ("high" if S.max() - S.min() > SPREAD else "low")
    return {"runs_failed": st.count("failed"), "runs_no_trajectory": st.count("no_trajectory"),
            "ate_kf_min_m": _r(ate.min()) if len(ate) else np.nan,
            "ate_kf_median_m": _r(ate.median()) if len(ate) else np.nan,
            "ate_kf_max_m": _r(ate.max()) if len(ate) else np.nan,
            "new_maps_max": int(nm.max()) if len(nm) else np.nan,
            "scale_drift": drift, "scale_drift_variability": var,
            "S_run_min": _r(S.min()) if len(S) else np.nan, "S_run_median": _r(S.median()) if len(S) else np.nan,
            "S_run_max": _r(S.max()) if len(S) else np.nan}


def update(root: Path, add: list[str] = ()) -> pd.DataFrame:
    path = root / NAME
    F = pd.read_csv(path, dtype={"paper_failure_disputed": str}) if path.exists() else pd.DataFrame(columns=COLUMNS)
    R = pd.read_csv(root / "summary_runs.csv")
    have = set(zip(F["dataset"], F["sequence"]))
    new = [{"dataset": ds, "sequence": d.name, "figure": f"{ds}/{d.name}/statusRuns.png"}
           for ds in add for d in sorted((root / ds).iterdir())
           if d.is_dir() and any(d.glob("run_*")) and (ds, d.name) not in have]
    F = pd.concat([F, pd.DataFrame(new)], ignore_index=True).reindex(columns=COLUMNS)
    M = pd.DataFrame([measured(root, ds, sq, R) for ds, sq in zip(F["dataset"], F["sequence"])], index=F.index)
    F[MEASURED] = M[MEASURED]
    for c in ("runs_failed", "runs_no_trajectory", "new_maps_max"):
        F[c] = F[c].astype("Int64")
    F = F.sort_values(["dataset", "sequence"], key=lambda c: c.str.lower()).reset_index(drop=True)
    F.to_csv(path, index=False)
    return F


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", type=Path, required=True)
    ap.add_argument("--add", nargs="*", default=[], help="datasets whose sequences get a row if they have none")
    a = ap.parse_args(argv)
    F = update(a.results_root, a.add)
    print(f"{a.results_root / NAME}: {len(F)} rows")


if __name__ == "__main__":
    main()
