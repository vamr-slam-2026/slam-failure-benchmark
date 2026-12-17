"""Failure episodes of ORB-SLAM3 runs: detection per run, grouping across the runs of a sequence, tables.

Needs only the runs' out/poses_per_image.csv (online state + online pose) and out/traj_final*.txt (for
"merged later"); no images.

Definitions (online tracking state and online pose only, never refined poses):
  valid pose     state == OK and pose_valid == 1 (ORB-SLAM3 keeps a predicted pose on the first RECENTLY_LOST
                 frame; it counts as no pose)
  gap            maximal run of frames without a valid pose after the first valid pose of the run (the
                 initialisation at the start of the sequence is never an episode; a re-initialisation
                 after a loss is part of the gap)
  episode        gaps joined while the OK phase between them is shorter than MERGE_OK_S (2 s)
  blip           recovered episode whose no-pose time (sum of its gaps) is shorter than BLIP_S (0.5 s): no
                 video, not in the episode table, only counted per run in the summary. An episode that never
                 recovers is never a blip (its length is cut by the end of the sequence)
  start / end    start = first frame without a pose; end = first frame with a valid pose again (recovery),
                 or the last frame of the sequence if the run never recovers; duration = end - start
                 (+ one frame interval without recovery)
  outcome        map of the last valid pose before the episode vs map of the recovery pose:
                 relocalized (same map) / new map / new map, merged later (both online maps end in the
                 same final map of traj_final) / not recovered
Grouping: episodes of different runs are the same episode if their [start, end] intervals overlap with
IoU >= IOU_MIN or their starts are within START_TOL_S; at most one episode per run per group (best match).
Groups get IDs ep01, ep02, ... ordered by median start. Representative run: start closest to the
group's median start (ties: lowest run number).
Causes (representative run): the classification of eval/causes/classify.py, read from
<run>/eval/plots/causes_<sequence>_run<n>.csv (written with the cause figure, step 2 of run_all.sh) and matched by
the episode start (same definition, within CAUSE_MATCH_S): columns causes, primary_cause, primary_z, blur_subtype,
texture_suppressed, z_<signal>; empty (cause_note says why) if the run has no classification yet.
Clip (representative run): from CLIP_PRE_S before the last valid pose before the episode to CLIP_POST_S
after the recovery, but at most CLIP_MAX_S after the episode start (truncated = yes); clamped to the sequence.

Only runs on the current preparation (meta.json undistortion_version == prepare_sequence.UNDISTORTION_VERSION).
--allow-version-mismatch (local tests only) takes every run and writes a warning into every output.

CLI:
  python -m eval.episodes.extract_episodes sequence --results-root R --dataset euroc --sequence V2_02_medium
         [--out-root O] [--allow-version-mismatch]
      -> O/orbslam3/<dataset>/<sequence>/episodes/{episodes.csv, summary.csv, episodes_runs.csv}
  python -m eval.episodes.extract_episodes aggregate --results-root R [--out-root O]
      -> O/orbslam3/episodes_orbslam3.{xlsx,csv} (+ episodes_orbslam3_summary.csv)
  python -m eval.episodes.extract_episodes list --results-root R [--allow-version-mismatch]
      -> 'dataset sequence' per line: every sequence with at least one usable run
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eval.runs.io import load_traj, read_frames_csv, undistortion_version
from eval.run_format import raw_dir

SYSTEM = "orbslam3"
MERGE_OK_S = 2.0      # OK phase shorter than this between two gaps: one episode
BLIP_S = 0.5          # no-pose time below this: blip
IOU_MIN = 0.3         # grouping across runs
START_TOL_S = 1.0
CLIP_PRE_S = 2.0      # before the last valid pose before the episode
CLIP_POST_S = 1.0     # after the recovery
CLIP_MAX_S = 8.0      # clip never ends later than this after the episode start
MAJOR_FRAC = 0.8      # "occurs in >= 4/5 runs"
CAUSE_MATCH_S = 0.05  # classification row of the representative run: same episode start within this

VERSION_WARNING = "WARNING: --allow-version-mismatch: runs of any undistortion_version are used (local test only)"
EPISODE_DIR = "episodes"


def current_version() -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "convert"))
    import prepare_sequence as prep   # noqa: E402
    return int(prep.UNDISTORTION_VERSION)


# --------------------------------------------------------------------------- per run
@dataclass
class Episode:
    run: int
    start: int               # first frame without a valid pose
    end: int                 # recovery frame (first valid pose again); last frame if not recovered
    t_start: float           # s since the first frame of the sequence
    t_end: float
    duration: float
    no_pose: float           # sum of the gaps' durations (s)
    n_gaps: int
    recovered: bool
    outcome: str
    last_valid: int          # last frame with a valid pose before the episode
    gaps: list = field(default_factory=list)   # [(start, end)] frames per gap, end = recovery frame

    @property
    def merged(self) -> bool:
        return self.n_gaps > 1


def valid_pose(frames: pd.DataFrame) -> np.ndarray:
    return (frames["state"].to_numpy() == "OK") & frames["pose_valid"].to_numpy(bool)


def gaps_of(valid: np.ndarray) -> list[tuple[int, int]]:
    """[(first frame without pose, first frame with pose again or n)] after the first valid pose."""
    n = len(valid)
    v = np.flatnonzero(valid)
    if not v.size:
        return []
    out, i = [], int(v[0])
    while i < n:
        if valid[i]:
            i += 1
            continue
        j = i
        while j < n and not valid[j]:
            j += 1
        out.append((i, j))
        i = j
    return out


def merge_gaps(gaps: list[tuple[int, int]], t: np.ndarray, n: int) -> list[list[tuple[int, int]]]:
    """Join gaps while the OK phase between them (recovery of one to the start of the next) is < MERGE_OK_S."""
    groups: list[list[tuple[int, int]]] = []
    for g in gaps:
        if groups:
            prev_end = groups[-1][-1][1]
            if prev_end < n and t[g[0]] - t[prev_end] < MERGE_OK_S:
                groups[-1].append(g)
                continue
        groups.append([g])
    return groups


def online_to_final(map_id: np.ndarray, valid: np.ndarray, final_map: np.ndarray) -> dict[int, int]:
    """Final map of each online map: the most frequent final map id among its valid frames (-1: none)."""
    out = {}
    for m in np.unique(map_id[valid]):
        f = final_map[(map_id == m) & valid & (final_map >= 0)]
        out[int(m)] = int(np.bincount(f).argmax()) if f.size else -1
    return out


def outcome_of(before: int, after: int | None, o2f: dict[int, int]) -> str:
    if after is None:
        return "not recovered"
    if after == before:
        return "relocalized"
    fb, fa = o2f.get(before, -1), o2f.get(after, -1)
    return "new map, merged later" if fb >= 0 and fb == fa else "new map"


def run_episodes(frames: pd.DataFrame, run: int, t: np.ndarray, final_map: np.ndarray) -> list[Episode]:
    """Every episode of one run, blips included (no_pose < BLIP_S)."""
    n = len(frames)
    valid = valid_pose(frames)
    map_id = frames["map_id"].to_numpy(int)
    o2f = online_to_final(map_id, valid, final_map)
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0
    out = []
    for grp in merge_gaps(gaps_of(valid), t, n):
        a, b = grp[0][0], grp[-1][1]
        rec = b < n
        t_end = t[b] if rec else t[-1] + dt
        no_pose = sum((t[e] if e < n else t[-1] + dt) - t[s] for s, e in grp)
        out.append(Episode(run=run, start=a, end=b if rec else n - 1, t_start=float(t[a]), t_end=float(t_end),
                           duration=float(t_end - t[a]), no_pose=float(no_pose), n_gaps=len(grp), recovered=rec,
                           outcome=outcome_of(int(map_id[a - 1]), int(map_id[b]) if rec else None, o2f),
                           last_valid=a - 1, gaps=[(int(s), int(e)) for s, e in grp]))
    return out


def is_blip(ep: Episode) -> bool:
    return ep.recovered and ep.no_pose < BLIP_S


def clip_window(ep: Episode, t: np.ndarray) -> tuple[int, int, bool]:
    """(first frame, last frame, truncated) of the clip of an episode, frames of its own run."""
    t0 = max(t[ep.last_valid] - CLIP_PRE_S, t[0])
    want = t[ep.end] + CLIP_POST_S if ep.recovered else np.inf
    cap = ep.t_start + CLIP_MAX_S
    t1 = min(want, cap, t[-1])
    truncated = bool(cap < want and cap < t[-1])
    f0 = int(np.searchsorted(t, t0 - 1e-9, side="left"))
    f1 = int(np.searchsorted(t, t1 + 1e-9, side="right") - 1)
    return f0, f1, truncated


# --------------------------------------------------------------------------- per sequence
def seq_out_dir(out_root: Path, dataset: str, sequence: str) -> Path:
    return Path(out_root) / SYSTEM / dataset / sequence / EPISODE_DIR


def video_relpath(dataset: str, sequence: str, ep_id: str) -> str:
    return f"{SYSTEM}/{dataset}/{sequence}/{EPISODE_DIR}/{sequence}_{ep_id}.mp4"


def run_dirs(seq_dir: Path) -> list[Path]:
    return sorted((d for d in seq_dir.glob("run_*") if d.is_dir() and (d / "out" / "poses_per_image.csv").exists()),
                  key=lambda d: int(d.name.split("_")[1]))


def usable_runs(seq_dir: Path, allow_mismatch: bool) -> tuple[list[Path], dict[int, int]]:
    dirs = run_dirs(seq_dir)
    vers = {int(d.name.split("_")[1]): undistortion_version(d) for d in dirs}
    if allow_mismatch:
        return dirs, vers
    v = current_version()
    return [d for d in dirs if vers[int(d.name.split("_")[1])] == v], vers


def load_run_frames(run_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """poses_per_image.csv and the final map id per frame (-1: no final pose)."""
    raw = raw_dir(run_dir)
    f = read_frames_csv(raw / "poses_per_image.csv")
    if (f["frame_idx"].to_numpy() != np.arange(len(f))).any():
        raise ValueError(f"{run_dir}: poses_per_image.csv does not have one row per image")
    fin = load_traj(raw / "traj_final.txt", raw / "traj_final_maps.csv", f["timestamp"].to_numpy())
    fm = np.full(len(f), -1)
    if fin is not None:
        ok = fin.idx >= 0
        fm[fin.idx[ok]] = fin.map_id[ok]
    return f, fm


def iou(a: Episode, b: Episode) -> float:
    inter = max(0.0, min(a.t_end, b.t_end) - max(a.t_start, b.t_start))
    union = max(a.t_end, b.t_end) - min(a.t_start, b.t_start)
    return inter / union if union > 0 else 0.0


def same_episode(a: Episode, b: Episode) -> bool:
    return iou(a, b) >= IOU_MIN or abs(a.t_start - b.t_start) <= START_TOL_S


def group_episodes(eps: list[Episode]) -> list[list[Episode]]:
    """Greedy in time order: each episode joins the best matching group without an episode of its run."""
    groups: list[list[Episode]] = []
    for e in sorted(eps, key=lambda e: (e.t_start, e.run)):
        best, key = None, None
        for g in groups:
            if any(x.run == e.run for x in g) or not any(same_episode(e, x) for x in g):
                continue
            k = (max(iou(e, x) for x in g), -min(abs(e.t_start - x.t_start) for x in g))
            if key is None or k > key:
                best, key = g, k
        if best is None:
            groups.append([e])
        else:
            best.append(e)
    groups.sort(key=lambda g: (float(np.median([e.t_start for e in g])), min(e.run for e in g)))
    return groups


def representative(g: list[Episode]) -> Episode:
    med = float(np.median([e.t_start for e in g]))
    return min(g, key=lambda e: (abs(e.t_start - med), e.run))


def cause_columns() -> list[str]:
    from eval.causes import classify
    return (["causes", "primary_cause", "primary_z", "blur_subtype", "texture_suppressed"]
            + [c for c in classify.signal_columns() if c.startswith("z_")] + ["cause_note"])


def causes_of(run_dir: Path, sequence: str, run: int, t_start: float) -> dict:
    """Classification of one episode of one run (eval/causes/classify.py), from causes_<sequence>_run<n>.csv."""
    p = run_dir / "eval" / "plots" / f"causes_{sequence}_run{run}.csv"
    if not p.exists():
        return {"cause_note": f"no {p.name} (cause step not run)"}
    C = pd.read_csv(p, keep_default_na=False)
    if C.empty:
        return {"cause_note": f"{p.name}: no episode"}
    d = (pd.to_numeric(C["t_start_s"], errors="coerce") - t_start).abs()
    if d.min() > CAUSE_MATCH_S:
        return {"cause_note": f"{p.name}: no episode starting at {t_start:.2f} s"}
    r = C.loc[d.idxmin()]
    return {c: r[c] for c in cause_columns() if c in r} | {"cause_note": ""}


def extract_sequence(results_root: Path, dataset: str, sequence: str, allow_mismatch: bool = False) -> dict:
    """Episodes of one sequence. Returns {'rows': episode-group rows, 'summary': row, 'runs': per-run rows,
    'clips': render info per group, 'warning': str}."""
    seq_dir = Path(results_root) / SYSTEM / dataset / sequence
    dirs, vers = usable_runs(seq_dir, allow_mismatch)
    warning = VERSION_WARNING if allow_mismatch else ""
    if allow_mismatch:
        print(f"[extract_episodes] {VERSION_WARNING}", file=sys.stderr)
    if not dirs:
        raise FileNotFoundError(f"{seq_dir}: no usable run (version {current_version()})")
    t0 = None
    all_eps, blips, per_run, frames_of = [], {}, [], {}
    for d in dirs:
        run = int(d.name.split("_")[1])
        f, fm = load_run_frames(d)
        ts = f["timestamp"].to_numpy(float)
        t0 = ts[0] if t0 is None else t0
        if abs(ts[0] - t0) > 1e-6:
            raise ValueError(f"{d}: first timestamp differs from the other runs")
        t = ts - t0
        frames_of[run] = (f, t)
        eps = run_episodes(f, run, t, fm)
        real = [e for e in eps if not is_blip(e)]
        blips[run] = len(eps) - len(real)
        all_eps += real
        per_run.append({"run": run, "undistortion_version": vers[run], "n_episodes": len(real), "n_blips": blips[run],
                        "no_pose_s": round(sum(e.no_pose for e in eps), 3),
                        "episodes": [asdict(e) | {"blip": is_blip(e)} for e in eps]})
    groups = group_episodes(all_eps)
    n_runs = len(dirs)
    rows, clips = [], []
    id_of = {(e.run, e.start): f"ep{k:02d}" for k, g in enumerate(groups, 1) for e in g}
    for r in per_run:                                   # group ID per run episode; blips: ''
        for e in r["episodes"]:
            e["episode"] = id_of.get((r["run"], e["start"]), "")
    for k, g in enumerate(groups, 1):
        ep_id = f"ep{k:02d}"
        rep = representative(g)
        f, t = frames_of[rep.run]
        c0, c1, trunc = clip_window(rep, t)
        g = sorted(g, key=lambda e: e.run)
        rows.append({
            "dataset": dataset, "sequence": sequence, "episode": ep_id,
            "occurrence": f"{len(g)}/{n_runs} runs", "n_runs_with": len(g), "n_runs": n_runs,
            "runs": ",".join(str(e.run) for e in g), "representative_run": rep.run,
            "start_frame": rep.start, "end_frame": rep.end,
            "start_s": round(rep.t_start, 3), "end_s": round(rep.t_end, 3), "duration_s": round(rep.duration, 3),
            "no_pose_s": round(rep.no_pose, 3),
            "median_start_s": round(float(np.median([e.t_start for e in g])), 3),
            "median_end_s": round(float(np.median([e.t_end for e in g])), 3),
            "median_duration_s": round(float(np.median([e.duration for e in g])), 3),
            "outcome_per_run": "; ".join(f"run{e.run}: {e.outcome}" for e in g),
            "merged": "yes" if rep.merged else "no", "truncated": "yes" if trunc else "no",
            "clip_start_frame": c0, "clip_end_frame": c1,
            "clip_start_s": round(float(t[c0]), 3), "clip_end_s": round(float(t[c1]), 3),
            "video": video_relpath(dataset, sequence, ep_id),
            **causes_of(seq_dir / f"run_{rep.run}", sequence, rep.run, rep.t_start), "warning": warning})
        clips.append({"episode": ep_id, "run": rep.run, "first": c0, "last": c1})
    no_pose = [r["no_pose_s"] for r in per_run]
    summary = {"dataset": dataset, "sequence": sequence, "n_runs": n_runs, "runs": ",".join(str(r["run"]) for r in per_run),
               "n_episodes": len(groups),
               "n_episodes_major": sum(1 for g in groups if len(g) >= MAJOR_FRAC * n_runs),
               "no_pose_s_median": round(float(np.median(no_pose)), 3),
               "blips_per_run": "; ".join(f"run{r}: {b}" for r, b in sorted(blips.items())),
               "runs_without_episode": ",".join(str(r["run"]) for r in per_run if r["n_episodes"] == 0) or "-",
               "warning": warning}
    return {"rows": rows, "summary": summary, "runs": per_run, "clips": clips, "warning": warning}


EPISODE_COLUMNS = ["dataset", "sequence", "episode", "occurrence", "runs", "representative_run", "start_frame",
                   "end_frame", "start_s", "end_s", "duration_s", "no_pose_s", "median_start_s", "median_end_s",
                   "median_duration_s", "outcome_per_run", "merged", "truncated", "clip_start_frame",
                   "clip_end_frame", "clip_start_s", "clip_end_s", "video"] + cause_columns() + ["warning"]
SUMMARY_COLUMNS = ["dataset", "sequence", "n_runs", "runs", "n_episodes", "n_episodes_major", "no_pose_s_median",
                   "blips_per_run", "runs_without_episode", "warning"]


def write_sequence(res: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(res["rows"]).reindex(columns=EPISODE_COLUMNS).to_csv(out_dir / "episodes.csv", index=False)
    pd.DataFrame([res["summary"]]).reindex(columns=SUMMARY_COLUMNS).to_csv(out_dir / "summary.csv", index=False)
    rows = [{"run": r["run"], "undistortion_version": r["undistortion_version"], **e}
            for r in res["runs"] for e in r["episodes"]]
    cols = ["run", "episode", "undistortion_version", "start", "end", "t_start", "t_end", "duration", "no_pose", "n_gaps",
            "recovered", "outcome", "last_valid", "gaps", "blip"]
    er = pd.DataFrame(rows).reindex(columns=cols)
    er[["t_start", "t_end", "duration", "no_pose"]] = er[["t_start", "t_end", "duration", "no_pose"]].round(3)
    er["warning"] = res["warning"]
    er.to_csv(out_dir / "episodes_runs.csv", index=False)
    (out_dir / "clips.json").write_text(json.dumps({"clips": res["clips"], "warning": res["warning"]}, indent=1))


# --------------------------------------------------------------------------- all sequences
def sequences(results_root: Path, allow_mismatch: bool = False) -> list[tuple[str, str]]:
    out = []
    for seq_dir in sorted((Path(results_root) / SYSTEM).glob("*/*")):
        if seq_dir.is_dir() and usable_runs(seq_dir, allow_mismatch)[0]:
            out.append((seq_dir.parent.name, seq_dir.name))
    return out


def aggregate(out_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = Path(out_root) / SYSTEM
    E = [pd.read_csv(p, keep_default_na=False) for p in sorted(base.glob(f"*/*/{EPISODE_DIR}/episodes.csv"))]
    S = [pd.read_csv(p, keep_default_na=False) for p in sorted(base.glob(f"*/*/{EPISODE_DIR}/summary.csv"))]
    E = pd.concat(E, ignore_index=True) if E else pd.DataFrame(columns=EPISODE_COLUMNS)
    S = pd.concat(S, ignore_index=True) if S else pd.DataFrame(columns=SUMMARY_COLUMNS)
    if len(E):
        E["video_exists"] = ["yes" if (Path(out_root) / v).exists() else "no" for v in E["video"]]
        E["video_MB"] = [round((Path(out_root) / v).stat().st_size / 1e6, 2) if (Path(out_root) / v).exists() else ""
                         for v in E["video"]]
    E = E.sort_values(["dataset", "sequence", "episode"]).reset_index(drop=True)
    S = S.sort_values(["dataset", "sequence"]).reset_index(drop=True)
    E.to_csv(base / "episodes_orbslam3.csv", index=False)
    S.to_csv(base / "episodes_orbslam3_summary.csv", index=False)
    with pd.ExcelWriter(base / "episodes_orbslam3.xlsx", engine="openpyxl") as xw:
        E.to_excel(xw, sheet_name="episodes", index=False)
        S.to_excel(xw, sheet_name="summary", index=False)
        for ws in xw.book.worksheets:
            ws.freeze_panes = "A2"
            for col in ws.columns:
                w = max(len(str(c.value)) if c.value is not None else 0 for c in col)
                ws.column_dimensions[col[0].column_letter].width = min(max(w + 2, 8), 60)
    if (E.get("warning", pd.Series(dtype=str)).astype(str) != "").any():
        print(f"[extract_episodes] {VERSION_WARNING} (in some sequences)", file=sys.stderr)
    return E, S


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("sequence", "aggregate", "list"):
        p = sub.add_parser(name)
        p.add_argument("--results-root", type=Path, required=True, help="folder with orbslam3/<dataset>/<sequence>/run_*")
        p.add_argument("--out-root", type=Path, default=None, help="default: --results-root")
        p.add_argument("--allow-version-mismatch", action="store_true", help="local tests only")
        if name == "sequence":
            p.add_argument("--dataset", required=True)
            p.add_argument("--sequence", required=True)
    a = ap.parse_args(argv)
    out_root = a.out_root or a.results_root
    if a.cmd == "list":
        for ds, sq in sequences(a.results_root, a.allow_version_mismatch):
            print(ds, sq)
    elif a.cmd == "sequence":
        res = extract_sequence(a.results_root, a.dataset, a.sequence, a.allow_version_mismatch)
        d = seq_out_dir(out_root, a.dataset, a.sequence)
        write_sequence(res, d)
        s = res["summary"]
        print(f"[extract_episodes] {a.dataset}/{a.sequence}: {s['n_runs']} runs, {s['n_episodes']} episodes "
              f"({s['n_episodes_major']} in >= {MAJOR_FRAC:.0%} of runs), blips {s['blips_per_run']} -> {d}")
    else:
        E, S = aggregate(out_root)
        print(f"[extract_episodes] {len(E)} episodes, {len(S)} sequences -> {out_root / SYSTEM / 'episodes_orbslam3.xlsx'}")


if __name__ == "__main__":
    main()
