"""Summarise repeated runs into one CSV per system: <results-root>/<system>/summary.csv.

One row per sequence; for every metric one column per run (<metric>_run<i>) and its median/min/max.

Layouts under <results-root>/<system>/<dataset>/<sequence>/:
    run_1/ ... run_N/   repeated runs, each with results.json (eval/evaluate.py)
    results.json        a single run stored directly in the sequence dir (reported as run 1)

Metrics (raw block of results.json: all poses, no lost/spike filtering):
    ate          ATE RMSE after Sim(3) alignment [m]
    rpe_t        RPE translation, frame to frame, RMSE [m]
    rpe_r        RPE rotation, frame to frame, RMSE [deg]
    coverage     fraction of input frames with an estimated pose
Read from the run folder when present (ORB-SLAM3):
    n_maps       maps with at least one keyframe ('Map k has N KFs' in log.txt); > 1 means a reset
    lost         frames not tracked OK after the first initialisation ('[orb_poses] ... lost=')
    before_init  frames before the first successful initialisation ('before_init=')
    runtime_s    from status.txt

CLI:
    python -m eval.run_summary --results-root results     -> results/<system>/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
from pathlib import Path

METRICS = {  # column name -> dotted key in results.json
    "ate": "raw.ate_rmse",
    "rpe_t": "raw.rpe_trans_frame_rmse",
    "rpe_r": "raw.rpe_rot_frame_deg_rmse",
    "coverage": "coverage.frames",
    "sim3_scale": "raw.sim3_scale",
}
COLUMNS = ["ate", "rpe_t", "rpe_r", "coverage", "n_maps", "lost", "before_init", "sim3_scale", "runtime_s"]


def _get(d: dict, dotted: str):
    for k in dotted.split("."):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def _log_stats(run_dir: Path) -> dict:
    out = {}
    raw = run_dir / "out"                      # raw output of the run (eval.run_format.OUT_DIR)
    log = raw / "log.txt"
    if log.exists():
        text = log.read_text(errors="replace")
        kfs = [int(n) for n in re.findall(r"Map \d+ has (\d+) KFs", text)]
        if kfs:
            out["n_maps"] = sum(n > 0 for n in kfs)
        m = re.search(r"\[orb_poses\].*?lost=(\d+) before_init=(\d+)", text)
        if m:
            out["lost"], out["before_init"] = int(m.group(1)), int(m.group(2))
    status = raw / "status.txt"
    if status.exists():
        kv = dict(line.split("=", 1) for line in status.read_text().splitlines() if "=" in line)
        out["status"] = kv.get("status")
        if kv.get("runtime_s", "").isdigit():
            out["runtime_s"] = int(kv["runtime_s"])
    return out


def _run_dirs(seq_dir: Path) -> list[tuple[int, Path]]:
    runs = []
    for d in seq_dir.glob("run_*"):
        m = re.fullmatch(r"run_(\d+)", d.name)
        if m and d.is_dir():
            runs.append((int(m.group(1)), d))
    if not runs and ((seq_dir / "results.json").exists() or (seq_dir / "out" / "status.txt").exists()):
        runs.append((1, seq_dir))
    return sorted(runs)


def collect(root: Path) -> list[dict]:
    rows = []
    for seq_dir in sorted(p for p in root.glob("*/*/*") if p.is_dir()):
        system, dataset, sequence = seq_dir.parts[-3:]
        for run, d in _run_dirs(seq_dir):
            row = {"system": system, "dataset": dataset, "sequence": sequence, "run": run}
            res = d / "results.json"
            if res.exists():
                r = json.loads(res.read_text())
                row.update({k: _get(r, key) for k, key in METRICS.items()})
                row["status"] = r.get("status")
            row.update(_log_stats(d))
            rows.append(row)
    return rows


def _stats(vals):
    v = [x for x in vals if isinstance(x, (int, float))]
    if not v:
        return None, None, None
    return statistics.median(v), min(v), max(v)


def summarise(rows: list[dict]) -> tuple[list[dict], int]:
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["system"], r["dataset"], r["sequence"]), []).append(r)
    max_runs = max((r["run"] for r in rows), default=0)
    out = []
    for (system, dataset, sequence), runs in groups.items():
        s = {"system": system, "dataset": dataset, "sequence": sequence, "n_runs": len(runs),
             "n_ok": sum(r.get("status") == "ok" for r in runs)}
        by_run = {r["run"]: r for r in runs}
        s["status_runs"] = " ".join(f"{i}:{by_run[i].get('status') or '-'}" for i in sorted(by_run))
        for m in COLUMNS:
            for i in range(1, max_runs + 1):
                s[f"{m}_run{i}"] = by_run.get(i, {}).get(m)
            s[f"{m}_median"], s[f"{m}_min"], s[f"{m}_max"] = _stats(r.get(m) for r in runs)
        out.append(s)
    return out, max_runs


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return "" if v is None else v


def write_csv(rows: list[dict], path: Path, fields: list[str]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: _fmt(r.get(k)) for k in fields})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results-root", default="results", type=Path)
    a = ap.parse_args(argv)
    rows = collect(a.results_root)
    if not rows:
        raise SystemExit(f"no runs found under {a.results_root}")
    for system in sorted({r["system"] for r in rows}):
        seq_rows, max_runs = summarise([r for r in rows if r["system"] == system])
        fields = ["system", "dataset", "sequence", "n_runs", "n_ok", "status_runs"]
        for m in COLUMNS:
            fields += [f"{m}_run{i}" for i in range(1, max_runs + 1)] + [f"{m}_{s}" for s in ("median", "min", "max")]
        out = a.results_root / system / "summary.csv"
        write_csv(seq_rows, out, fields)
        print(f"{system}: {sum(r['n_runs'] for r in seq_rows)} runs, {len(seq_rows)} sequences -> {out}")


if __name__ == "__main__":
    main()
