"""Load one ORB-SLAM3 run folder (vamr mono_tum outputs)."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eval.align import load_tum

STATES = ["SYSTEM_NOT_READY", "NO_IMAGES_YET", "NOT_INITIALIZED", "OK", "RECENTLY_LOST", "LOST", "OK_KLT"]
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
    frames: pd.DataFrame          # poses_per_image.csv
    final: Traj | None
    kf: Traj | None
    meta: dict


def read_frames_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"timestamp": str, "events": str, "f2f_method": str, "image_file": str},
                     keep_default_na=True)
    df["timestamp_text"] = df["timestamp"]
    df["timestamp"] = df["timestamp"].astype(float)
    for c in ("events", "f2f_method"):
        df[c] = df[c].fillna("")
    for c in ("pose_valid", "is_keyframe"):
        df[c] = df[c].astype(bool)
    return df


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


def load_run(run_dir) -> Run:
    run_dir = Path(run_dir)
    frames = read_frames_csv(run_dir / "poses_per_image.csv")
    t_img = frames["timestamp"].to_numpy()
    meta_p = run_dir / "meta.json"
    meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
    return Run(run_dir, frames,
               load_traj(run_dir / "traj_final.txt", run_dir / "traj_final_maps.csv", t_img),
               load_traj(run_dir / "traj_kf.txt", run_dir / "traj_kf_maps.csv", t_img),
               meta)


def split_events(s: str) -> list[tuple[str, str]]:
    """'tracking_lost;new_map:0->1' -> [('tracking_lost', ''), ('new_map', '0->1')]."""
    out = []
    for e in str(s).split(";"):
        e = e.strip()
        if e:
            name, _, detail = e.partition(":")
            out.append((name, detail))
    return out
