"""ORB-SLAM3 keypoint records of a run (mono_tum --dump_keypoints -> out/keypoints.bin).

Format (little-endian, written by systems/ORB_SLAM3/Examples/Monocular/mono_tum.cc):
    header     char[4] "VKP1", int32 coordinate scale S (8: coordinates in 1/8 px)
    per image  int32 frame_idx (row of rgb.txt), int32 n (-1: no record for this image),
               n x uint16 round(x*S), n x uint16 round(y*S), n x uint8 octave, n x uint8 status
Status (Tracking::KeypointStatus), recorded just before ORB-SLAM3's FrameDrawer update, i.e. what its own
viewer shows (outliers not yet removed):
    0 unmatched, 1 map-point inlier, 2 outlier (rejected by the pose optimisation), 3 temporary point
    (map point without observations), 4 initialisation match (monocular initialisation)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

FILE = "keypoints.bin"
UNMATCHED, INLIER, OUTLIER, TEMPORARY, INIT_MATCH = range(5)
STATUS_NAMES = ["unmatched", "inlier", "outlier", "temporary", "init_match"]


@dataclass
class FrameKeypoints:
    x: np.ndarray        # float32, px in the input image
    y: np.ndarray
    octave: np.ndarray   # uint8
    status: np.ndarray   # uint8, see module docstring

    def counts(self) -> dict[str, int]:
        c = np.bincount(self.status, minlength=len(STATUS_NAMES))
        return {n: int(c[i]) for i, n in enumerate(STATUS_NAMES)}


def path_of(run_dir) -> Path:
    from eval.run_format import raw_dir
    return raw_dir(run_dir) / FILE


def read_keypoints(path) -> dict[int, FrameKeypoints | None]:
    """frame_idx -> keypoints of that image, None where the run wrote no record (n = -1)."""
    b = Path(path).read_bytes()
    if b[:4] != b"VKP1":
        raise ValueError(f"{path}: not a keypoints file (magic {b[:4]!r})")
    scale = float(np.frombuffer(b, "<i4", 1, 4)[0])
    out, o = {}, 8
    while o < len(b):
        idx, n = np.frombuffer(b, "<i4", 2, o)
        o += 8
        if n < 0:
            out[int(idx)] = None
            continue
        x = np.frombuffer(b, "<u2", n, o).astype(np.float32) / scale
        o += 2 * n
        y = np.frombuffer(b, "<u2", n, o).astype(np.float32) / scale
        o += 2 * n
        octave = np.frombuffer(b, "u1", n, o).copy()
        o += n
        status = np.frombuffer(b, "u1", n, o).copy()
        o += n
        out[int(idx)] = FrameKeypoints(x, y, octave, status)
    if o != len(b):
        raise ValueError(f"{path}: truncated record at byte {o}")
    return out


def load_for_run(run_dir) -> dict[int, FrameKeypoints | None] | None:
    """The run's keypoint records, None if it has no keypoints.bin."""
    p = path_of(run_dir)
    return read_keypoints(p) if p.exists() else None
