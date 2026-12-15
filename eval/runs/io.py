"""Load one run folder of any system (format: eval/run_format.py, template: ORB-SLAM3 mono_tum).

Systems with a stride / subsample write poses_per_image.csv for the processed images only
(frame_idx = index in rgb.txt). With the sequence's frame list, load_run expands the table to
one row per image: images the system did not process get processed=0, no state, NaN pose.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eval.align import load_tum
from eval.run_format import FRAME_COLUMNS, POSE_COLUMNS, REFINE_COLUMNS, STATES, raw_dir, run_root  # noqa: F401  (re-exported)

MATCH_TOL = 1e-4  # s, trajectory timestamp -> image timestamp


@dataclass
class Traj:
    """A trajectory mapped to image indices. idx[i] = frame index of pose i (-1 if no image matches)."""
    t: np.ndarray
    xyz: np.ndarray
    quat: np.ndarray
    map_id: np.ndarray
    idx: np.ndarray = field(default_factory=lambda: np.zeros(0, int))

    def __len__(self):
        return len(self.t)


@dataclass
class Run:
    path: Path
    frames: pd.DataFrame          # poses_per_image.csv, one row per image of the sequence after expansion
    final: Traj | None
    kf: Traj | None
    meta: dict
    system: str = "orbslam3"
    extra_columns: list[str] = field(default_factory=list)   # system extras, then REFINE_COLUMNS if present
    refined: Traj | None = None   # traj_refined.txt (mono_tum --refine), None if the run has none
    online_gauge: str | None = None   # DPV-SLAM: 'corrected' (online poses mapped into the final gauge,
                                      # eval/runs/dpvo_gauge.py) or 'not_corrected' (no gauge log); else None


def read_frames_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"timestamp": str, "events": str, "f2f_method": str, "image_file": str,
                                  "state": str, "refine_status": str}, keep_default_na=True)
    df["timestamp_text"] = df["timestamp"]
    df["timestamp"] = df["timestamp"].astype(float)
    for c in ("events", "f2f_method", "state", "refine_status"):
        if c in df:
            df[c] = df[c].fillna("")
    for c in ("pose_valid", "is_keyframe"):
        df[c] = df[c].astype(bool)
    df["processed"] = True
    return df


def expand_frames(df: pd.DataFrame, frame_list: list[tuple[str, str]]) -> pd.DataFrame:
    """One row per image of frame_list [(timestamp text, image file)]; rows of unprocessed images
    have processed=False, empty state/events, NaN pose and counts."""
    n = len(frame_list)
    idx = df["frame_idx"].to_numpy()
    if len(idx) and (idx.min() < 0 or idx.max() >= n):
        raise ValueError(f"frame_idx outside the frame list (0..{n - 1})")
    full = pd.DataFrame({"frame_idx": np.arange(n)})
    full = full.merge(df, on="frame_idx", how="left")
    ts = [t for t, _ in frame_list]
    miss = full["processed"].isna().to_numpy()
    full.loc[miss, "timestamp_text"] = np.array(ts, dtype=object)[miss]
    full.loc[miss, "image_file"] = np.array([f for _, f in frame_list], dtype=object)[miss]
    full["timestamp"] = full["timestamp_text"].astype(float)
    full["processed"] = ~miss
    for c in ("pose_valid", "is_keyframe"):
        full[c] = full[c].fillna(False).astype(bool)
    for c in ("events", "f2f_method", "state", "refine_status"):
        if c in full:
            full[c] = full[c].astype(object).fillna("")
    full["map_id"] = full["map_id"].fillna(-1).astype(int)
    return full


def match_index(t: np.ndarray, t_img: np.ndarray, tol: float = MATCH_TOL) -> np.ndarray:
    """Index of the image with the closest timestamp, -1 if none within tol."""
    if len(t) == 0:
        return np.zeros(0, int)
    k = np.clip(np.searchsorted(t_img, t), 1, len(t_img) - 1)
    k = np.where(np.abs(t_img[k - 1] - t) <= np.abs(t_img[k] - t), k - 1, k)
    return np.where(np.abs(t_img[k] - t) <= tol, k, -1)


def load_traj(traj: Path, maps: Path, t_img: np.ndarray) -> Traj | None:
    if not traj.exists():
        return None
    t, xyz, q = load_tum(traj)
    map_id = np.zeros(len(t), int)
    if maps.exists() and len(t):
        m = pd.read_csv(maps, dtype={"timestamp": float, "map_id": int})
        mi = match_index(t, np.sort(m["timestamp"].to_numpy()), 1e-6)
        order = np.argsort(m["timestamp"].to_numpy())
        map_id = np.where(mi >= 0, m["map_id"].to_numpy()[order][np.clip(mi, 0, None)], -1)
    return Traj(t, xyz, q, map_id, match_index(t, t_img))


def system_of(run_dir: Path, meta: dict) -> str:
    """meta.json system_specific.system (dpvo, mast3r), else ORB-SLAM3 / the results/<system>/ folder."""
    s = (meta.get("system_specific") or {}).get("system")
    if s:
        return s
    if str(meta.get("program", "")).startswith("mono_tum"):
        return "orbslam3"
    parts = run_root(run_dir).resolve().parts
    return parts[-4] if parts[-1].startswith("run_") and len(parts) >= 4 else "orbslam3"


def needs_frame_list(df: pd.DataFrame, meta: dict) -> bool:
    n_seq = (meta.get("system_specific") or {}).get("n_images_sequence")
    contiguous = (df["frame_idx"].to_numpy() == np.arange(len(df))).all()
    return not contiguous or (n_seq is not None and n_seq != len(df))


def load_run(run_dir, frame_list: list[tuple[str, str]] | None = None) -> Run:
    """frame_list (eval.run_format.read_frame_list of the prepared sequence) is needed when the
    system did not process every image."""
    run_dir = run_root(run_dir)
    raw = raw_dir(run_dir)
    frames = read_frames_csv(raw / "poses_per_image.csv")
    extra = [c for c in pd.read_csv(raw / "poses_per_image.csv", nrows=0).columns if c not in FRAME_COLUMNS]
    meta_p = raw / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    system = system_of(run_dir, meta)
    online_gauge = None
    if system == "dpvo":
        from eval.runs.dpvo_gauge import correct_online
        online_gauge = correct_online(frames, raw, meta)
    if frame_list is not None and (needs_frame_list(frames, meta) or len(frame_list) != len(frames)):
        frames = expand_frames(frames, frame_list)
    elif needs_frame_list(frames, meta):
        raise ValueError(f"{run_dir}: not every image was processed; pass the sequence's frame list")
    t_img = frames["timestamp"].to_numpy()
    return Run(run_dir, frames,
               load_traj(raw / "traj_final.txt", raw / "traj_final_maps.csv", t_img),
               load_traj(raw / "traj_kf.txt", raw / "traj_kf_maps.csv", t_img),
               meta, system, extra,
               load_traj(raw / "traj_refined.txt", raw / "traj_refined_maps.csv", t_img), online_gauge)


def undistortion_version(run_dir) -> int:
    """Preparation version of a run's input (meta.json undistortion_version, written by meta_setup.py from
    the prepared meta.yaml); runs without the key were made on version-1 input."""
    from eval.run_format import UNDISTORTION_VERSION_DEFAULT
    p = raw_dir(run_root(run_dir)) / "meta.json"
    try:
        v = json.loads(p.read_text()).get("undistortion_version") if p.exists() else None
    except json.JSONDecodeError:
        v = None
    return int(v) if v is not None else UNDISTORTION_VERSION_DEFAULT


def one_version(run_dirs, version: int | None = None) -> tuple[list, int | None]:
    """Runs of one preparation version only (never mix inputs in a summary or a per-sequence figure):
    `version`, or the newest version among run_dirs. Returns (runs, version)."""
    run_dirs = list(run_dirs)
    if not run_dirs:
        return [], version
    vs = [undistortion_version(d) for d in run_dirs]
    v = max(vs) if version is None else version
    return [d for d, x in zip(run_dirs, vs) if x == v], v


def frame_list_from_signals(path: Path) -> list[tuple[str, str]] | None:
    """(timestamp text, image file) per image from a sequence_signals.csv, if it has them."""
    if path is None or not Path(path).exists():
        return None
    s = pd.read_csv(path, dtype={"timestamp": str, "image_file": str}, usecols=lambda c: c in ("timestamp", "image_file"))
    if "image_file" not in s or "timestamp" not in s:
        return None
    return list(zip(s["timestamp"], s["image_file"]))


def split_events(s: str) -> list[tuple[str, str]]:
    """'tracking_lost;new_map:0->1' -> [('tracking_lost', ''), ('new_map', '0->1')]."""
    out = []
    for e in str(s).split(";"):
        e = e.strip()
        if e:
            name, _, detail = e.partition(":")
            out.append((name, detail))
    return out
