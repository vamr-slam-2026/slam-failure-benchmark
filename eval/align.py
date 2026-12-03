"""Shared helpers: TUM loading, GT interpolation to image timestamps, Sim(3) alignment, RPE.

System-independent (used by eval.sequence_signals and eval.orbslam3). Poses are camera-to-world,
quaternions in TUM order (qx qy qz qw).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


def load_tum(path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """TUM file -> (t [N], xyz [N,3], quat_xyzw [N,4]); '#' lines skipped, sorted, duplicate times dropped."""
    rows = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        v = s.replace(",", " ").split()
        if len(v) >= 8:
            rows.append([float(x) for x in v[:8]])
    if not rows:
        return np.zeros(0), np.zeros((0, 3)), np.zeros((0, 4))
    d = np.asarray(rows)
    d = d[np.argsort(d[:, 0], kind="stable")]
    _, first = np.unique(d[:, 0], return_index=True)
    d = d[first]
    return d[:, 0], d[:, 1:4], d[:, 4:8]


def interpolate_poses(t_src, xyz, quat, t_query, max_gap: float):
    """Poses at t_query: position linear, rotation slerp, only if the two neighbouring source samples
    are at most max_gap [s] apart (an exact match is always valid). Returns (xyz, quat, valid)."""
    t_src, t_query = np.asarray(t_src, float), np.asarray(t_query, float)
    n = len(t_query)
    out_xyz, out_q = np.full((n, 3), np.nan), np.full((n, 4), np.nan)
    valid = np.zeros(n, bool)
    if len(t_src) < 2:
        return out_xyz, out_q, valid
    k = np.searchsorted(t_src, t_query, side="right")          # t_src[k-1] <= t < t_src[k]
    lo, hi = np.clip(k - 1, 0, len(t_src) - 1), np.clip(k, 0, len(t_src) - 1)
    exact = np.isclose(t_src[lo], t_query, atol=1e-6, rtol=0)
    inside = (k > 0) & (k < len(t_src)) & (t_src[hi] - t_src[lo] <= max_gap)
    valid = exact | inside
    idx = np.flatnonzero(valid)
    if idx.size == 0:
        return out_xyz, out_q, valid
    a, b = lo[idx], hi[idx]
    span = t_src[b] - t_src[a]
    w = np.where(span > 0, (t_query[idx] - t_src[a]) / np.where(span > 0, span, 1), 0.0)
    w = np.where(exact[idx], 0.0, w)
    out_xyz[idx] = xyz[a] + w[:, None] * (xyz[b] - xyz[a])
    rots = Rotation.from_quat(quat)
    slerp = Slerp(t_src, rots)
    tq = np.clip(t_query[idx], t_src[0], t_src[-1])
    out_q[idx] = slerp(tq).as_quat()
    return out_xyz, out_q, valid


def umeyama(src: np.ndarray, dst: np.ndarray, with_scale: bool = True):
    """Least-squares similarity with dst ~ s * R @ src + t (Umeyama 1991). Returns (R, t, s)."""
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / len(src)
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale and var_s > 0 else 1.0
    t = mu_d - s * R @ mu_s
    return R, t, s


def apply_sim3(R, t, s, xyz):
    return s * (np.asarray(xyz) @ R.T) + t


def rotate_quat(R, quat_xyzw):
    """Rotation part of the alignment applied to camera-to-world orientations."""
    return (Rotation.from_matrix(R) * Rotation.from_quat(quat_xyzw)).as_quat()


def relative_error(p_gt_i, q_gt_i, p_gt_j, q_gt_j, p_es_i, q_es_i, p_es_j, q_es_j):
    """RPE between pose pairs (arrays of pairs), estimate already aligned (metric).
    E = (Q_i^-1 Q_j)^-1 (P_i^-1 P_j); returns (translation [m], rotation [deg])."""
    Rg_i, Rg_j = Rotation.from_quat(q_gt_i), Rotation.from_quat(q_gt_j)
    Re_i, Re_j = Rotation.from_quat(q_es_i), Rotation.from_quat(q_es_j)
    dRg, dRe = Rg_i.inv() * Rg_j, Re_i.inv() * Re_j
    dtg = Rg_i.inv().apply(p_gt_j - p_gt_i)
    dte = Re_i.inv().apply(p_es_j - p_es_i)
    rot = np.degrees((dRg.inv() * dRe).magnitude())
    trans = np.linalg.norm(dRg.inv().apply(dte - dtg), axis=1)
    return trans, rot


def running_median(x: np.ndarray, t: np.ndarray, half_window_s: float) -> np.ndarray:
    """Median of the finite values of x within +-half_window_s of each t (NaN if none)."""
    x, t = np.asarray(x, float), np.asarray(t, float)
    out = np.full(len(x), np.nan)
    lo = np.searchsorted(t, t - half_window_s, side="left")
    hi = np.searchsorted(t, t + half_window_s, side="right")
    for i in range(len(x)):
        w = x[lo[i]:hi[i]]
        w = w[np.isfinite(w)]
        if w.size:
            out[i] = np.median(w)
    return out


def path_length(xyz: np.ndarray) -> np.ndarray:
    """Cumulative path length (NaN rows contribute nothing)."""
    d = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    d = np.where(np.isfinite(d), d, 0.0)
    return np.concatenate([[0.0], np.cumsum(d)])
