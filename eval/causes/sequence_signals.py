"""Per-sequence failure-cause signals from the prepared (raw distorted, version-3) images and the prepared GT.

One row per image of <prepared>/rgb.txt (frame_idx, timestamp, image_file), computed once per sequence and
shared by every run of every system. GT comes from <prepared>/gt_tum.txt, which the preparation already wrote in
the camera frame of the images (scripts/convert/prepare_sequence.py, T_body_cam of configs/sequences.yaml); the
frame used per dataset and an epipolar check of it are written to the meta.json.

Signals (NaN where they cannot be computed; z_<signal> = robust z-score, positive = worse, see Z_SPEC):
  motion (GT)   gt_w_dps, gt_v_mps            angular / linear speed (GT resampled at GT_GRID_HZ, Savitzky-Golay)
                gt_alpha_radps2, gt_acc_mps2  angular / linear acceleration (same filter, 2nd derivative)
                shake_index                   hypot(max(z(acc), 0), max(z(alpha), 0))  (as in the old script)
                gt_rot_1s_deg                 rotation angle over PARALLAX_WINDOW_S (centred)
                gt_trans_1s_m                 translation over PARALLAX_WINDOW_S (centred)
                parallax_deg                  2 atan(gt_trans_1s_m / (2 scene_depth_m))
                rot_parallax_ratio            gt_rot_1s_deg / parallax_deg (> 1: rotation dominates)
  depth         scene_depth_m                 median depth of feature matches triangulated with the GT relative
                                              pose (sampled frames, interpolated)
                depth_img_m, depth_img_feat_m median of the dataset depth image (TUM, Bonn, ETH3D: depth.txt in
                                              the raw sequence): whole image / at the triangulated features
  image         brightness, brightness_change (|diff| to the previous frame), saturated_pct, black_pct,
                brightness_change_02s         |change over brightness_dt_s (0.2 s)| of the brightness smoothed
                                              with a running mean of +-brightness_smooth_half_s
                exposure_bad_pct              under- or overexposed pixels: black_pct + saturated_pct
                sharpness (Laplacian variance), sharpness_rel (/ running median +-LOCAL_HALF_S)
  texture       fast_count, grad_mean, feature_coverage (share of the GRID cells with >= 1 FAST corner),
                fast_rel                      fast_count / its sequence median
  motion (GT)   image_motion_px               expected image motion per frame f w dt + f v dt / d (f = fx [px],
                                              w [rad/s], v [m/s] of the GT, d = scene_depth_m, dt = median frame
                                              interval); where the scene depth is missing the translation term
                                              is 0 (rotation only); NaN without GT
  dynamics      dynamic_share                 share of matches farther than max(epi_thresh_px, epi_rel x the
                                              pair's median distance) from the epipolar line of the GT relative
                                              pose (sampled frames with >= min_matches_dyn matches, interpolated).
                                              Relative to the pair's own median because on Kinect data (TUM, Bonn)
                                              GT sync / rolling shutter puts static points several px off their
                                              lines at fast rotation (fixed 3 px: 22 % "dynamic" on static fr1_desk)

Sampled frames: every k-th frame, k = round(SAMPLE_DT_S * fps) (meta.json 'sample_step'); SIFT once per sampled
frame, pairs (s_i, s_i+m) for m in PAIR_GAPS. Per anchor: dynamic_share on the smallest gap with a GT baseline
>= MIN_BASELINE_M; scene depth on the gap with the most triangulated points (angle >= TRI_MIN_ANGLE_DEG, positive
depth, reprojection < TRI_MAX_REPROJ_PX). A GT-camera time offset is estimated once (grid search on the median
epipolar error) and applied to every GT query. Epipolar gate: if the median epipolar error (slower-rotating half of
the pairs) exceeds EPI_GATE_PX the GT is not the camera pose of the images (wrong frame / sync): the epipolar
signals (dynamic_share, scene depth, parallax) are set to NaN and meta.json says why.

Images are the raw distorted ones: image, texture and FAST signals are computed on them as the systems see
them; the SIFT keypoints are undistorted (eval/prep/camera.undistort_points with the camera of meta.yaml /
camera.json, same K) before the epipolar and triangulation geometry; depth-image lookups use the raw coordinates
(the dataset depth is registered to the raw RGB image).
Only current preparations (meta.yaml undistortion_version == prepare_sequence.UNDISTORTION_VERSION).
Up to date (skipped unless --force): same input fingerprint (rgb.txt, meta.yaml, gt_tum.txt, name+size of every
image) and same code version (hash of this file + SETTINGS).

CLI:
    python -m eval.causes.sequence_signals --prepared $PREPARED_ROOT/euroc/V2_02_medium \
        --out-root $RESULTS_ROOT/signals_v2 [--raw <raw sequence dir>] [--force] [--workers 4]
    -> <out-root>/<dataset>/<sequence>.csv and <sequence>.meta.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

from eval.align import interpolate_poses, load_tum, running_median
from eval.prep import camera as camera_mod
from eval.sequence_signals import read_frames, valid_mask

REPO = Path(__file__).resolve().parents[2]

SETTINGS = {
    "saturated_level": 250, "black_level": 5,
    "fast_threshold": 20,                 # FAST corners, fixed threshold, non-max suppression
    "grid": [8, 6],                       # feature_coverage cells (x, y)
    "local_half_s": 1.0,                  # sharpness_rel: running median +- this
    "brightness_dt_s": 0.2,               # brightness_change_02s: change over this time
    "brightness_smooth_half_s": 0.05,     # of the brightness smoothed with a running mean +- this
    "sample_dt_s": 0.25,                  # sampled frames for matching / triangulation
    "pair_gaps": [1, 2, 4],               # in sampled frames
    "sift_features": 1500, "ratio": 0.6, "mutual": True, "max_matches": 600,   # 0.75 / no mutual: ~9 % mismatches
    "epi_thresh_px": 3.0,                 # dynamic_share threshold: max(epi_thresh_px, epi_rel * pair median)
    "epi_rel": 3.0,                       # (the pair median is the GT / sync / rolling-shutter noise of the pair)
    "min_matches_dyn": 40,
    "min_baseline_m": 0.02,
    "min_matches": 20,
    "tri_min_angle_deg": 1.0, "tri_max_reproj_px": 2.0, "tri_min_points": 20,
    "interp_max_gap_samples": 3,          # sampled -> per frame: no interpolation across longer holes
    "parallax_window_s": 1.0,
    "gt_max_gap_s": 0.1, "gt_grid_hz": 100.0, "gt_smooth_s": 0.11,
    "time_offset_grid_s": [-0.05, 0.05, 0.005], "time_offset_pairs": 150,
    "epi_gate_px": 3.0,
    "depth_factor": 5000.0, "depth_max_dt_s": 0.02, "depth_max_m": 20.0,
}

# robust z-score: (x - median) / max(1.4826 MAD, min_scale) on transform(x), times sign (+1: high is worse,
# -1: low is worse). min_scale (units of the transformed signal) keeps signals that are almost constant (black %
# is 0 on most frames: MAD 0) from turning noise into z of several hundred.
Z_SPEC = {
    "gt_w_dps": (+1, "lin", 1.0), "gt_v_mps": (+1, "lin", 0.02), "gt_alpha_radps2": (+1, "lin", 0.1),
    "gt_acc_mps2": (+1, "lin", 0.1), "shake_index": (+1, "lin", 0.25), "parallax_deg": (-1, "log", 0.05),
    "rot_parallax_ratio": (+1, "log", 0.05), "brightness": (-1, "lin", 2.0), "brightness_change": (+1, "lin", 1.0),
    "saturated_pct": (+1, "lin", 0.5), "black_pct": (+1, "lin", 0.5), "sharpness": (-1, "log", 0.05),
    "sharpness_rel": (-1, "log", 0.05), "fast_count": (-1, "log1p", 0.05), "grad_mean": (-1, "lin", 0.5),
    "feature_coverage": (-1, "lin", 0.03), "dynamic_share": (+1, "lin", 0.02),
    "brightness_change_02s": (+1, "lin", 1.0), "exposure_bad_pct": (+1, "lin", 0.5),
    "fast_rel": (-1, "log", 0.05), "image_motion_px": (+1, "lin", 0.5),
}
EPIPOLAR_SIGNALS = ["dynamic_share", "scene_depth_m", "parallax_deg", "rot_parallax_ratio",
                    "depth_img_feat_m"]

# Which frame gt_tum.txt is in, per dataset (preparation: eval/gt_convert.py + configs/sequences.yaml).
GT_FRAME = {
    "euroc": "cam0: GT body (Vicon/Leica on the IMU body) moved to cam0 with T_BS of mav0/cam0/sensor.yaml "
             "(T_W_C = T_W_B T_BS, eval/gt_convert.read_euroc)",
    "tum": "RGB camera: groundtruth.txt is the RGB optical-centre pose (TUM RGB-D file formats); no transform",
    "eth3d": "RGB camera: groundtruth.txt is the pose of the RGB (left) camera (ETH3D SLAM, TUM format); "
             "no transform",
    "uzhfpv": "cam0 (left): GT is the IMU pose, moved with inv(cam0.T_cam_imu) of the Kalibr camchain-imucam "
              "(T_body_cam: auto)",
    "lamaria": "cam0 (left): pseudo-GT is world_from_body with body = left SLAM camera (LaMAria documentation); "
               "no transform",
    "bonn": "RGB camera: groundtruth.txt is the pose of the mocap markers; converted at preparation with "
            "T_W_C = T_ROS T_gt T_ROS T_m (dataset page / compute_global_transformation.py, T_m projected to the "
            "nearest rotation; eval/gt_convert.read_bonn, meta.yaml gt_version 2). Older preparations (gt_version 1) "
            "are the marker poses: the epipolar gate fails on them",
}


# --------------------------------------------------------------------------- helpers
def robust_z(x: np.ndarray, sign: int = 1, transform: str = "lin", min_scale: float = 0.0) -> np.ndarray:
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        if transform == "log":
            x = np.where(x > 0, np.log(x), np.nan)
        elif transform == "log1p":
            x = np.log1p(np.where(x >= 0, x, np.nan))
    f = x[np.isfinite(x)]
    if f.size < 3:
        return np.full(x.shape, np.nan)
    med = np.median(f)
    s = max(1.4826 * np.median(np.abs(f - med)), min_scale)
    if s <= 1e-12:
        s = np.std(f)
    if s <= 1e-12:
        return np.where(np.isfinite(x), 0.0, np.nan)
    return sign * (x - med) / s


def running_mean(x: np.ndarray, t: np.ndarray, half: float) -> np.ndarray:
    """Mean of the finite values within +-half seconds of every frame (NaN where there is none)."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    c = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    k = np.concatenate([[0], np.cumsum(ok)])
    lo, hi = np.searchsorted(t, t - half, "left"), np.searchsorted(t, t + half, "right")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(k[hi] - k[lo] > 0, (c[hi] - c[lo]) / (k[hi] - k[lo]), np.nan)


def change_over(x: np.ndarray, t: np.ndarray, dt: float) -> np.ndarray:
    """|x(t) - x(t - dt)| with x(t - dt) interpolated in time; NaN for the first dt seconds."""
    x = np.asarray(x, float)
    ok = np.isfinite(x)
    out = np.full(len(x), np.nan)
    if ok.sum() < 2:
        return out
    prev = np.interp(t - dt, t[ok], x[ok])
    good = ok & (t - dt >= t[0] - 1e-9)
    out[good] = np.abs(x[good] - prev[good])
    return out


def image_motion(w_dps, v_mps, depth_m, f_px: float, dt: float) -> np.ndarray:
    """Expected image motion per frame [px]: f w dt + f v dt / d; translation term 0 where d is missing."""
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(np.asarray(depth_m, float) > 0, depth_m, np.nan)
        trans = f_px * np.asarray(v_mps, float) * dt / d
        return f_px * np.radians(np.asarray(w_dps, float)) * dt + np.where(np.isfinite(trans), trans, 0.0)


def interp_sampled(ts: np.ndarray, v: np.ndarray, t: np.ndarray, max_gap: float) -> np.ndarray:
    """Values at sampled times -> every frame; NaN where the finite neighbours are more than max_gap apart."""
    ok = np.isfinite(v)
    out = np.full(len(t), np.nan)
    if ok.sum() == 0:
        return out
    ts, v = ts[ok], v[ok]
    if len(ts) == 1:
        out[np.abs(t - ts[0]) <= max_gap / 2] = v[0]
        return out
    k = np.searchsorted(ts, t)
    lo, hi = np.clip(k - 1, 0, len(ts) - 1), np.clip(k, 0, len(ts) - 1)
    exact = np.isclose(ts[lo], t, atol=1e-6, rtol=0) | np.isclose(ts[hi], t, atol=1e-6, rtol=0)
    inside = (k > 0) & (k < len(ts)) & (ts[hi] - ts[lo] <= max_gap)
    good = inside | exact
    w = np.where(ts[hi] > ts[lo], (t - ts[lo]) / np.where(ts[hi] > ts[lo], ts[hi] - ts[lo], 1), 0.0)
    val = v[lo] + np.clip(w, 0, 1) * (v[hi] - v[lo])
    val = np.where(np.isclose(ts[hi], t, atol=1e-6, rtol=0), v[hi], val)
    out[good] = val[good]
    return out


def epi_dist(x1, x2, K, R, t):
    """Symmetric distance [px] of matches to the epipolar lines of E = [t]x R (X2 = R X1 + t)."""
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    Ki = np.linalg.inv(K)
    F = Ki.T @ tx @ R @ Ki
    h1, h2 = np.c_[x1, np.ones(len(x1))], np.c_[x2, np.ones(len(x2))]
    l2, l1 = h1 @ F.T, h2 @ F
    num = np.abs(np.sum(h2 * l2, axis=1))
    return 0.5 * (num / np.hypot(l2[:, 0], l2[:, 1]) + num / np.hypot(l1[:, 0], l1[:, 1]))


def triangulate(x1, x2, K, R, t, s: dict):
    """Depths in camera 1 of the matches that triangulate well (angle, positive depth, reprojection)."""
    import cv2
    P1 = K @ np.c_[np.eye(3), np.zeros(3)]
    P2 = K @ np.c_[R, t]
    X = cv2.triangulatePoints(P1, P2, x1.T.astype(float), x2.T.astype(float))
    X = (X[:3] / X[3]).T
    z1 = X[:, 2]
    X2 = X @ R.T + t
    z2 = X2[:, 2]
    c2 = -R.T @ t                                        # camera 2 centre in camera 1
    r1, r2 = X, X - c2
    cosang = np.sum(r1 * r2, 1) / (np.linalg.norm(r1, axis=1) * np.linalg.norm(r2, axis=1) + 1e-12)
    ang = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    with np.errstate(divide="ignore", invalid="ignore"):
        p1 = X @ K.T
        p1 = p1[:, :2] / p1[:, 2:3]
        p2 = X2 @ K.T
        p2 = p2[:, :2] / p2[:, 2:3]
    err = np.maximum(np.linalg.norm(p1 - x1, axis=1), np.linalg.norm(p2 - x2, axis=1))
    good = (z1 > 0) & (z2 > 0) & (ang >= s["tri_min_angle_deg"]) & (err <= s["tri_max_reproj_px"])
    return z1, good


def gt_pose_mats(tg, xyz, q, t_query, max_gap):
    p, qq, ok = interpolate_poses(tg, xyz, q, t_query, max_gap)
    ok &= np.isfinite(qq).all(1) & np.isfinite(p).all(1)
    T = np.tile(np.eye(4), (len(t_query), 1, 1))
    if ok.any():
        T[ok, :3, :3] = Rotation.from_quat(qq[ok]).as_matrix()
    T[:, :3, 3] = p
    return T, ok


def rel_pose(Ti, Tj):
    """X_j = R X_i + t for camera-to-world poses Ti, Tj."""
    Tr = np.linalg.inv(Tj) @ Ti
    return Tr[:3, :3], Tr[:3, 3]


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def code_version() -> str:
    h = hashlib.sha256(Path(__file__).read_bytes())
    h.update(json.dumps(SETTINGS, sort_keys=True).encode())
    h.update(json.dumps(Z_SPEC, sort_keys=True).encode())
    return h.hexdigest()[:16]


def input_fingerprint(prepared: Path, image_files: list[str]) -> str:
    """rgb.txt, meta.yaml, gt_tum.txt bytes + name and size of every image (stat only: cheap)."""
    h = hashlib.sha256()
    for n in ("rgb.txt", "meta.yaml", "gt_tum.txt"):
        p = prepared / n
        h.update(n.encode())
        h.update(p.read_bytes() if p.exists() else b"-")
    for f in image_files:
        p = prepared / f
        h.update(f"{f}:{p.stat().st_size if p.exists() else -1};".encode())
    return h.hexdigest()


def current_version() -> int:
    sys.path.insert(0, str(REPO / "scripts" / "convert"))
    import prepare_sequence as prep   # noqa: E402
    return int(prep.UNDISTORTION_VERSION)


class Timers:
    def __init__(self):
        self.s = defaultdict(float)

    def add(self, k, t0):
        self.s[k] += time.perf_counter() - t0
        return time.perf_counter()


# --------------------------------------------------------------------------- GT motion
def gt_motion(tg, xyz, q, t_img, s: dict) -> pd.DataFrame:
    """Speeds and accelerations at the image times from the GT resampled on a uniform grid; Savitzky-Golay
    (order 2, ~gt_smooth_s) per contiguous valid stretch; NaN where the GT has holes > gt_max_gap_s."""
    n = len(t_img)
    cols = ["gt_w_dps", "gt_v_mps", "gt_alpha_radps2", "gt_acc_mps2"]
    out = pd.DataFrame(np.nan, index=range(n), columns=cols)
    hz = s["gt_grid_hz"]
    dt = 1.0 / hz
    g = np.arange(tg[0], tg[-1], dt)
    if len(g) < 5:
        return out
    p, qq, ok = interpolate_poses(tg, xyz, q, g, s["gt_max_gap_s"])
    ok &= np.isfinite(qq).all(1)
    win = int(round(s["gt_smooth_s"] * hz)) | 1
    W = np.full((len(g), 4), np.nan)                     # w, v, alpha, acc on the grid
    k = 0
    while k < len(g):
        if not ok[k]:
            k += 1
            continue
        e = k
        while e < len(g) and ok[e]:
            e += 1
        if e - k >= win + 2:
            R = Rotation.from_quat(qq[k:e])
            om = (R[:-1].inv() * R[1:]).as_rotvec() / dt          # body-frame angular velocity, between samples
            om = np.vstack([om, om[-1:]])
            oms = savgol_filter(om, win, 2, axis=0)
            al = savgol_filter(om, win, 2, deriv=1, delta=dt, axis=0)
            v = savgol_filter(p[k:e], win, 2, deriv=1, delta=dt, axis=0)
            a = savgol_filter(p[k:e], win, 2, deriv=2, delta=dt, axis=0)
            W[k:e] = np.c_[np.degrees(np.linalg.norm(oms, axis=1)), np.linalg.norm(v, axis=1),
                           np.linalg.norm(al, axis=1), np.linalg.norm(a, axis=1)]
        k = e
    x = (t_img - g[0]) * hz
    i0 = np.floor(x).astype(int)
    inr = (i0 >= 0) & (i0 + 1 < len(g))
    w = x - i0
    for c in range(4):
        v = np.full(n, np.nan)
        v[inr] = (1 - w[inr]) * W[i0[inr], c] + w[inr] * W[i0[inr] + 1, c]
        out[cols[c]] = v
    return out


def window_motion(tg, xyz, q, t_img, s: dict):
    """Translation [m] and rotation [deg] between t - w/2 and t + w/2."""
    h = s["parallax_window_s"] / 2
    pa, qa, va = interpolate_poses(tg, xyz, q, t_img - h, s["gt_max_gap_s"])
    pb, qb, vb = interpolate_poses(tg, xyz, q, t_img + h, s["gt_max_gap_s"])
    ok = va & vb & np.isfinite(qa).all(1) & np.isfinite(qb).all(1)
    tr, rot = np.full(len(t_img), np.nan), np.full(len(t_img), np.nan)
    if ok.any():
        tr[ok] = np.linalg.norm(pb[ok] - pa[ok], axis=1)
        rot[ok] = np.degrees((Rotation.from_quat(qa[ok]).inv() * Rotation.from_quat(qb[ok])).magnitude())
    return tr, rot


# --------------------------------------------------------------------------- depth images
def depth_list(raw: Path | None):
    """[(t, path)] of the dataset depth images (depth.txt 'timestamp depth/x.png'), or None."""
    if raw is None or not (raw / "depth.txt").exists():
        return None
    rows = []
    for line in (raw / "depth.txt").read_text().splitlines():
        v = line.strip().split()
        if len(v) >= 2 and not v[0].startswith("#"):
            rows.append((float(v[0]), raw / v[1]))
    return rows or None


# --------------------------------------------------------------------------- main computation
def compute(prepared: Path, raw: Path | None = None, s: dict = SETTINGS, log=print):
    import cv2
    T = Timers()
    prepared = Path(prepared)
    meta_y = yaml.safe_load((prepared / "meta.yaml").read_text()) if (prepared / "meta.yaml").exists() else {}
    want = current_version()
    got = meta_y.get("undistortion_version", 1)
    if got != want:
        raise SystemExit(f"[causes] {prepared}: prepared with undistortion_version {got}, need {want} "
                         f"(re-prepare with scripts/convert/prepare_sequence.py)")
    entry = meta_y.get("entry") or {}
    dataset, sequence = entry.get("dataset", prepared.parent.name), entry.get("sequence", prepared.name)
    fx, fy, cx, cy = map(float, meta_y["K_out"])
    cam = meta_y.get("camera") or camera_mod.load(prepared)   # raw images: SIFT points undistorted with it
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
    fps = float(meta_y.get("fps") or 30.0)

    fr = read_frames(prepared / "rgb.txt")
    t_img = fr["timestamp"].to_numpy(float)
    n = len(fr)
    paths = [prepared / f for f in fr["image_file"]]
    step = max(1, int(round(s["sample_dt_s"] * fps)))
    sampled = np.arange(0, n, step)
    is_sample = np.zeros(n, bool)
    is_sample[sampled] = True

    gt_path = prepared / "gt_tum.txt"
    gt = load_tum(gt_path) if gt_path.exists() and gt_path.stat().st_size > 0 else None
    if raw is None and meta_y.get("raw") and Path(meta_y["raw"]).is_dir():
        raw = Path(meta_y["raw"])
    if raw is None and os.environ.get("DATA_ROOT") and entry.get("path"):
        cand = Path(os.environ["DATA_ROOT"]) / "raw" / entry["path"]
        raw = cand if cand.is_dir() else None
    depths = depth_list(raw)

    # ---------------------------------------------------------------- image pass
    t0 = time.perf_counter()
    mask = valid_mask(paths)
    t0 = T.add("valid_mask", t0)
    m8 = mask.astype(np.uint8) * 255
    inner = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    H, Wd = mask.shape
    gx_, gy_ = s["grid"]
    cell_y = np.minimum((np.arange(H) * gy_) // H, gy_ - 1)
    cell_x = np.minimum((np.arange(Wd) * gx_) // Wd, gx_ - 1)
    cell_id = cell_y[:, None] * gx_ + cell_x[None, :]
    cell_valid = np.bincount(cell_id[mask], minlength=gx_ * gy_) >= 0.5 * (H * Wd) / (gx_ * gy_)
    fast = cv2.FastFeatureDetector_create(threshold=s["fast_threshold"], nonmaxSuppression=True)
    sift = cv2.SIFT_create(nfeatures=s["sift_features"])
    bf = cv2.BFMatcher(cv2.NORM_L2)
    img_cols = ["brightness", "saturated_pct", "black_pct", "sharpness", "fast_count", "grad_mean",
                "feature_coverage"]
    V = np.full((n, len(img_cols)), np.nan)
    feats: dict[int, tuple] = {}            # sampled frame -> (undistorted pts, desc, raw pts), rolling window
    matches: dict[tuple[int, int], tuple] = {}   # (a, b) -> (undistorted pts in a, in b)
    match_raw_a: dict[tuple[int, int], np.ndarray] = {}   # (a, b) -> raw pts in a (depth image lookups)
    max_gap = max(s["pair_gaps"])
    sample_pos = {int(f): k for k, f in enumerate(sampled)}
    sha = hashlib.sha256()
    for i, p in enumerate(paths):
        t0 = time.perf_counter()
        try:
            buf = p.read_bytes()
        except OSError:
            continue
        sha.update(hashlib.sha256(buf).digest())
        im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_GRAYSCALE)
        t0 = T.add("read_decode", t0)
        if im is None or im.shape != mask.shape:
            continue
        px = im[mask]
        V[i, 0:3] = [px.mean(), 100.0 * (px >= s["saturated_level"]).mean(), 100.0 * (px <= s["black_level"]).mean()]
        t0 = T.add("brightness_saturation", t0)
        V[i, 3] = cv2.Laplacian(im, cv2.CV_64F)[inner].var()
        t0 = T.add("sharpness", t0)
        kps = fast.detect(im, m8)
        V[i, 4] = len(kps)
        if kps:
            pts = np.array([k.pt for k in kps])
            cid = cell_id[pts[:, 1].astype(int), pts[:, 0].astype(int)]
            hit = np.zeros(gx_ * gy_, bool)
            hit[cid] = True
            V[i, 6] = (hit & cell_valid).sum() / max(cell_valid.sum(), 1)
        else:
            V[i, 6] = 0.0
        t0 = T.add("fast_coverage", t0)
        gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
        V[i, 5] = np.sqrt(gx * gx + gy * gy)[inner].mean()
        t0 = T.add("gradient", t0)
        if is_sample[i]:
            kp, de = sift.detectAndCompute(im, m8)
            raw_pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
            feats[i] = (camera_mod.undistort_points(raw_pts, cam), de, raw_pts)
            t0 = T.add("sift", t0)
            k_i = sample_pos[i]
            for m in s["pair_gaps"]:
                if k_i - m < 0:
                    continue
                a = int(sampled[k_i - m])
                pa_, da, ra_ = feats.get(a, (None, None, None))
                pb_, db, _ = feats[i]
                if da is None or db is None or len(pa_) < 8 or len(pb_) < 8:
                    continue
                mm = bf.knnMatch(da, db, k=2)
                good = [x[0] for x in mm if len(x) == 2 and x[0].distance < s["ratio"] * x[1].distance]
                if s["mutual"] and good:
                    back = {x[0].queryIdx: x[0].trainIdx for x in bf.knnMatch(db, da, k=1) if x}
                    good = [g for g in good if back.get(g.trainIdx) == g.queryIdx]
                good = sorted(good, key=lambda g: g.distance)[: s["max_matches"]]
                if good:
                    qa, qb = [g.queryIdx for g in good], [g.trainIdx for g in good]
                    fin = np.isfinite(pa_[qa]).all(1) & np.isfinite(pb_[qb]).all(1)
                    matches[(a, i)] = (pa_[qa][fin], pb_[qb][fin])
                    match_raw_a[(a, i)] = ra_[qa][fin]
            for old in [f for f in feats if f < (sampled[max(k_i - max_gap, 0)])]:
                del feats[old]
            t0 = T.add("matching", t0)
        if (i + 1) % 500 == 0:
            log(f"  [causes] {dataset}/{sequence}: {i + 1}/{n} images")
    out = fr[["frame_idx", "timestamp", "image_file"]].copy()
    out["timestamp"] = fr["timestamp_text"]
    out[img_cols] = V
    out["brightness_change"] = np.abs(out["brightness"].diff())
    out["brightness_change_02s"] = change_over(
        running_mean(out["brightness"].to_numpy(), t_img, s["brightness_smooth_half_s"]), t_img, s["brightness_dt_s"])
    out["exposure_bad_pct"] = out["saturated_pct"] + out["black_pct"]
    fmed = np.nanmedian(out["fast_count"]) if np.isfinite(out["fast_count"]).any() else np.nan
    out["fast_rel"] = out["fast_count"] / fmed if np.isfinite(fmed) and fmed > 0 else np.nan
    loc = running_median(out["sharpness"].to_numpy(), t_img, s["local_half_s"])
    out["sharpness_rel"] = out["sharpness"] / np.where(loc > 0, loc, np.nan)

    info: dict = {"gt_available": gt is not None, "sample_step": int(step), "n_sampled": int(len(sampled)),
                  "n_pairs_matched": len(matches), "images_sha256": sha.hexdigest()}

    # ---------------------------------------------------------------- GT signals
    gt_cols = ["gt_w_dps", "gt_v_mps", "gt_alpha_radps2", "gt_acc_mps2", "shake_index", "gt_rot_1s_deg",
               "gt_trans_1s_m", "scene_depth_m", "parallax_deg", "rot_parallax_ratio", "dynamic_share",
               "image_motion_px"]
    for c in gt_cols:
        out[c] = np.nan
    info["epipolar"] = {"status": "no GT"}
    pair_rows = []
    if gt is not None:
        tg, xyz, q = gt
        t0 = time.perf_counter()
        # time offset: median epipolar error over a subset of the smallest-gap pairs
        keys = sorted(k for k in matches if k[1] - k[0] == step * s["pair_gaps"][0])
        if len(keys) > s["time_offset_pairs"]:
            keys = [keys[j] for j in np.linspace(0, len(keys) - 1, s["time_offset_pairs"]).astype(int)]

        def med_epi(dt, ks):
            Ta, oka = gt_pose_mats(tg, xyz, q, t_img[[a for a, _ in ks]] + dt, s["gt_max_gap_s"])
            Tb, okb = gt_pose_mats(tg, xyz, q, t_img[[b for _, b in ks]] + dt, s["gt_max_gap_s"])
            d = []
            for k, (a, b) in enumerate(ks):
                if oka[k] and okb[k] and np.linalg.norm(Ta[k][:3, 3] - Tb[k][:3, 3]) >= s["min_baseline_m"]:
                    R, t = rel_pose(Ta[k], Tb[k])
                    d.append(epi_dist(*matches[(a, b)], K, R, t))
            return float(np.median(np.concatenate(d))) if d else np.nan, len(d)

        lo_, hi_, st_ = s["time_offset_grid_s"]
        offset = 0.0
        if keys:
            grid = np.arange(lo_, hi_ + 1e-9, st_)
            e = np.array([med_epi(d, keys)[0] for d in grid])
            if np.isfinite(e).any():
                d0 = grid[int(np.nanargmin(e))]
                fine = np.arange(d0 - st_, d0 + st_ + 1e-9, 0.001)
                ef = np.array([med_epi(d, keys)[0] for d in fine])
                offset = float(fine[int(np.nanargmin(ef))])
                if abs(offset) > abs(lo_) - 1e-9:
                    offset = 0.0           # at the edge of the grid: no reliable minimum
        info["gt_time_offset_s"] = offset
        t0 = T.add("gt_time_offset", t0)
        tq = t_img + offset
        mot = gt_motion(tg, xyz, q, tq, s)
        for c in mot:
            out[c] = mot[c].to_numpy()
        za = np.maximum(robust_z(out["gt_acc_mps2"]), 0)
        zal = np.maximum(robust_z(out["gt_alpha_radps2"]), 0)
        out["shake_index"] = np.hypot(za, zal)
        tr, rot = window_motion(tg, xyz, q, tq, s)
        out["gt_trans_1s_m"], out["gt_rot_1s_deg"] = tr, rot
        t0 = T.add("gt_motion", t0)

        # per sampled anchor: dynamic share (smallest gap with baseline), depth (gap with most points)
        Tw, okw = gt_pose_mats(tg, xyz, q, tq, s["gt_max_gap_s"])
        rot_speed = out["gt_w_dps"].to_numpy()
        dyn = np.full(len(sampled), np.nan)
        dep = np.full(len(sampled), np.nan)
        dep_img_feat = np.full(len(sampled), np.nan)
        feat_pts: dict[int, np.ndarray] = {}
        for k_i, a in enumerate(sampled):
            a = int(a)
            dyn_done = False
            best = None
            for m in s["pair_gaps"]:
                if k_i + m >= len(sampled):
                    break
                b = int(sampled[k_i + m])
                if (a, b) not in matches or not (okw[a] and okw[b]):
                    continue
                x1, x2 = matches[(a, b)]
                if len(x1) < s["min_matches"]:
                    continue
                base = float(np.linalg.norm(Tw[a][:3, 3] - Tw[b][:3, 3]))
                if base < s["min_baseline_m"]:
                    continue
                R, t = rel_pose(Tw[a], Tw[b])
                d = epi_dist(x1, x2, K, R, t)
                if not dyn_done and len(d) >= s["min_matches_dyn"]:
                    dyn[k_i] = float(np.mean(d > max(s["epi_thresh_px"], s["epi_rel"] * float(np.median(d)))))
                    dyn_done = True
                    pair_rows.append((a, b, float(np.median(d)), max(rot_speed[a], rot_speed[b])))
                z, good = triangulate(x1, x2, K, R, t, s)
                if good.sum() >= s["tri_min_points"] and (best is None or good.sum() > best[0]):
                    best = (int(good.sum()), float(np.median(z[good])), match_raw_a[(a, b)][good], z[good])
            if best is not None:
                dep[k_i] = best[1]
                feat_pts[a] = best[2]
        t0 = T.add("epipolar_triangulation", t0)

        # epipolar check of the GT frame (pairs with the slower half of the rotation speeds)
        if pair_rows:
            P = np.array([r[2:] for r in pair_rows])
            slow = P[:, 1] <= np.nanmedian(P[:, 1])
            med_slow = float(np.median(P[slow, 0])) if slow.any() else float(np.median(P[:, 0]))
            passed = med_slow <= s["epi_gate_px"]
            info["epipolar"] = {"status": "PASS" if passed else "FAIL", "median_px_slow_half": med_slow,
                                "median_px_all": float(np.median(P[:, 0])), "n_pairs": int(len(P)),
                                "gate_px": s["epi_gate_px"],
                                "note": "median over pairs of the per-pair median symmetric epipolar distance "
                                        "(GT relative pose, prepared K); pairs with the slower half of the GT "
                                        "rotation speeds"}
        else:
            passed = False
            info["epipolar"] = {"status": "no pairs", "note": "no matched pair with GT and baseline"}

        gap = s["interp_max_gap_samples"] * step / fps * 1.0001
        ts_s = t_img[sampled]
        out["dynamic_share"] = interp_sampled(ts_s, dyn, t_img, gap)
        out["scene_depth_m"] = interp_sampled(ts_s, dep, t_img, gap)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["parallax_deg"] = np.degrees(2 * np.arctan(out["gt_trans_1s_m"] / (2 * out["scene_depth_m"])))
            out["rot_parallax_ratio"] = out["gt_rot_1s_deg"] / out["parallax_deg"]
        dt_frame = float(np.median(np.diff(t_img))) if n > 1 else 1.0 / fps
        out["image_motion_px"] = image_motion(out["gt_w_dps"], out["gt_v_mps"], out["scene_depth_m"], fx, dt_frame)
        info["n_depth_samples"] = int(np.isfinite(dep).sum())
        info["n_dynamic_samples"] = int(np.isfinite(dyn).sum())

        # dataset depth images (TUM, Bonn, ETH3D)
        if depths is not None:
            t0 = time.perf_counter()
            td = np.array([d[0] for d in depths])
            dimg = np.full(len(sampled), np.nan)
            for k_i, a in enumerate(sampled):
                j = int(np.argmin(np.abs(td - t_img[a])))
                if abs(td[j] - t_img[a]) > s["depth_max_dt_s"]:
                    continue
                D = cv2.imread(str(depths[j][1]), cv2.IMREAD_UNCHANGED)
                if D is None:
                    continue
                D = D.astype(float) / s["depth_factor"]
                v = D[(D > 0) & (D < s["depth_max_m"])]
                if v.size:
                    dimg[k_i] = float(np.median(v))
                if int(a) in feat_pts:
                    u = np.clip(np.round(feat_pts[int(a)]).astype(int), 0, [D.shape[1] - 1, D.shape[0] - 1])
                    dv = D[u[:, 1], u[:, 0]]
                    dv = dv[(dv > 0) & (dv < s["depth_max_m"])]
                    if dv.size >= 5:
                        dep_img_feat[k_i] = float(np.median(dv))
            out["depth_img_m"] = interp_sampled(ts_s, dimg, t_img, gap)
            out["depth_img_feat_m"] = interp_sampled(ts_s, dep_img_feat, t_img, gap)
            both = np.isfinite(dep) & np.isfinite(dep_img_feat)
            both_img = np.isfinite(dep) & np.isfinite(dimg)
            info["depth_comparison"] = {
                "n_samples": int(both.sum()),
                "triangulated_over_depthimg_at_features_median": float(np.median(dep[both] / dep_img_feat[both]))
                if both.any() else None,
                "abs_rel_diff_at_features_median": float(np.median(np.abs(dep[both] / dep_img_feat[both] - 1)))
                if both.any() else None,
                "abs_rel_diff_at_features_p90": float(np.percentile(np.abs(dep[both] / dep_img_feat[both] - 1), 90))
                if both.any() else None,
                "triangulated_over_depthimg_whole_median": float(np.median(dep[both_img] / dimg[both_img]))
                if both_img.any() else None,
                "spearman_whole_image": float(pd.Series(dep[both_img]).corr(pd.Series(dimg[both_img]),
                                                                              method="spearman"))
                if both_img.sum() > 3 else None,
                "depth_images": str(raw / "depth.txt"),
            }
            T.add("depth_images", t0)
        if not passed:
            for c in EPIPOLAR_SIGNALS:
                if c in out:
                    out[c] = np.nan
            info["epipolar_signals"] = "NaN: epipolar gate failed (GT not the camera pose of the images?)"
    else:
        info["gt_note"] = "no gt_tum.txt (sequence without public GT): image signals only, GT signals NaN"

    if "depth_img_m" not in out:
        out["depth_img_m"] = np.nan
        out["depth_img_feat_m"] = np.nan
        info.setdefault("depth_comparison", None)

    # ---------------------------------------------------------------- z-scores
    t0 = time.perf_counter()
    for c, (sign, tf, floor) in Z_SPEC.items():
        out[f"z_{c}"] = robust_z(out[c].to_numpy(), sign, tf, floor)
    T.add("zscores", t0)

    info["runtime_s"] = {k: round(v, 2) for k, v in sorted(T.s.items(), key=lambda kv: -kv[1])}
    info["runtime_total_s"] = round(sum(T.s.values()), 1)
    meta = {
        "dataset": dataset, "sequence": sequence, "prepared": str(prepared), "raw": str(raw) if raw else None,
        "undistortion_version": got, "n_frames": n, "image_size": [int(Wd), int(H)], "K": [fx, fy, cx, cy],
        "fps": fps,
        "gt": {"file": str(gt_path) if gt is not None else None, "frame": GT_FRAME.get(dataset, "unknown dataset"),
               "format": entry.get("format"), "T_body_cam": entry.get("T_body_cam"),
               "transform_applied_at_preparation": bool(entry.get("T_body_cam"))},
        "settings": SETTINGS, "z_spec": {k: {"sign": v[0], "transform": v[1], "min_scale": v[2]} for k, v in Z_SPEC.items()},
        "code_version": code_version(), "code_commit": git_commit(),
        "input_fingerprint": input_fingerprint(prepared, list(fr["image_file"])),
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    } | info
    return out, meta


def out_paths(out_root: Path, dataset: str, sequence: str) -> tuple[Path, Path]:
    d = Path(out_root) / dataset
    return d / f"{sequence}.csv", d / f"{sequence}.meta.json"


def up_to_date(prepared: Path, csv: Path, mj: Path) -> bool:
    if not (csv.exists() and mj.exists()):
        return False
    try:
        m = json.loads(mj.read_text())
    except json.JSONDecodeError:
        return False
    fr = read_frames(prepared / "rgb.txt")
    return (m.get("code_version") == code_version()
            and m.get("input_fingerprint") == input_fingerprint(prepared, list(fr["image_file"])))


def run(prepared: Path, out_root: Path, raw: Path | None = None, force: bool = False) -> Path:
    prepared = Path(prepared)
    my = yaml.safe_load((prepared / "meta.yaml").read_text()) if (prepared / "meta.yaml").exists() else {}
    e = my.get("entry") or {}
    ds, seq = e.get("dataset", prepared.parent.name), e.get("sequence", prepared.name)
    csv, mj = out_paths(out_root, ds, seq)
    if not force and up_to_date(prepared, csv, mj):
        print(f"[causes] {ds}/{seq}: signals up to date ({csv}), skipped (--force to redo)")
        return csv
    t = time.perf_counter()
    df, meta = compute(prepared, raw)
    meta["wall_time_s"] = round(time.perf_counter() - t, 1)
    csv.parent.mkdir(parents=True, exist_ok=True)
    # temp file in the same folder + atomic rename: a reader (cause figures of a run being post-processed) never
    # sees a half-written file. meta.json last: it carries the fingerprint up_to_date() trusts.
    tmp = csv.with_name(f".{csv.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False, float_format="%.6g")
    os.replace(tmp, csv)
    tmp = mj.with_name(f".{mj.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(meta, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    os.replace(tmp, mj)
    ep = meta["epipolar"]
    print(f"[causes] {ds}/{seq}: {len(df)} frames, epipolar {ep.get('status')} "
          f"({ep.get('median_px_slow_half', float('nan')):.2f} px), offset {round(meta.get('gt_time_offset_s', 0) * 1e3) + 0:+d} ms, "
          f"{meta['wall_time_s']} s -> {csv}")
    return csv


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--out-root", type=Path, default=None, help="default: $RESULTS_ROOT/signals_v2")
    ap.add_argument("--raw", type=Path, default=None,
                    help="raw sequence dir (depth images); default meta.yaml 'raw', else $DATA_ROOT/raw/<path>")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    root = a.out_root or (Path(os.environ["RESULTS_ROOT"]) / "signals_v2" if os.environ.get("RESULTS_ROOT")
                          else REPO / "results" / "signals_v2")
    run(a.prepared, root, a.raw, a.force)


if __name__ == "__main__":
    main()
