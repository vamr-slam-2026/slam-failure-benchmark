"""DPV-SLAM online poses in the gauge of the final trajectory.

Every global bundle adjustment of DPV-SLAM (and its classic loop closure) first calls
PatchGraph.normalize(), which changes the gauge of the whole map (systems/DPVO/dpvo/patchgraph.py):

    s = mean inverse depth;  depths /= s;  t_cw <- s * t_cw          (scale)
    A = poses_[0] (after the scaling);  T_cw <- T_cw * A^-1            (re-anchor on the oldest keyframe)

with DPVO's poses_ stored world->camera (T_cw, tx ty tz qx qy qz qw). An online pose logged in gauge k is
therefore not in the frame of the final trajectory (gauge K = final_gauge_id) whenever k < K. The fork
records each call (gauge_log.csv, eval/run_format.py GAUGE_LOG_COLUMNS) and the gauge of every online pose
(poses_per_image.csv gauge_id). map_to_final_gauge applies the later changes k+1, ..., K in order.

The run format stores camera->world poses (T_wc = T_cw^-1). Scaling the translation of T_cw by s scales
that of T_wc by s (t_wc = -R^T t_cw), and (T_cw A^-1)^-1 = A T_wc, so per change j in camera->world:

    T_wc <- A_j * scale(T_wc, s_j),   i.e.  R_wc <- R_A R_wc,  t_wc <- R_A (s_j t_wc) + t_A.

Gauge changes are exact similarity transforms of the whole map, so an online pose and the final pose of
the same frame differ only by what the optimisation changed afterwards, not by the gauge.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from eval.run_format import GAUGE_LOG_COLUMNS, POSE_COLUMNS

GAUGE_LOG = "gauge_log.csv"


def read_gauge_log(path: Path) -> pd.DataFrame:
    g = pd.read_csv(path, dtype={"timestamp": str})
    missing = [c for c in GAUGE_LOG_COLUMNS if c not in g]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    k = g["gauge_id"].to_numpy()
    if not np.array_equal(k, np.arange(1, len(g) + 1)):
        raise ValueError(f"{path}: gauge_id must be 1..{len(g)} in order")
    return g


def map_to_final_gauge(poses_c2w: np.ndarray, gauge_ids: np.ndarray, gauge_log: pd.DataFrame,
                       final_gauge: int | None = None) -> np.ndarray:
    """poses_c2w [n, 7] (tx ty tz qx qy qz qw, camera->world, NaN rows allowed), gauge_ids [n] (gauge in
    which each pose was logged; NaN: no pose) -> the poses in gauge final_gauge (default: the last gauge
    of the log). Rows already in the final gauge, and NaN rows, are returned unchanged."""
    P = np.array(poses_c2w, dtype=float, copy=True)
    gid = np.asarray(gauge_ids, dtype=float)
    K = int(gauge_log["gauge_id"].max()) if final_gauge is None and len(gauge_log) else int(final_gauge or 0)
    if np.nanmax(gid, initial=0) > K:
        raise ValueError(f"gauge_id up to {int(np.nanmax(gid))} but the final gauge is {K}")
    valid = np.isfinite(P).all(axis=1) & np.isfinite(gid) & (gid < K)     # only poses of earlier gauges change
    if not valid.any() or K == 0:
        return P
    t = P[valid, :3]
    R = Rotation.from_quat(P[valid, 3:]).as_matrix()          # [m, 3, 3], R_wc
    g = gid[valid]
    rows = gauge_log.set_index("gauge_id")
    for j in range(1, K + 1):
        sel = g < j
        if not sel.any():
            continue
        r = rows.loc[j]
        RA = Rotation.from_quat([r["a_qx"], r["a_qy"], r["a_qz"], r["a_qw"]]).as_matrix()
        tA = np.array([r["a_tx"], r["a_ty"], r["a_tz"]], float)
        t[sel] = (r["scale"] * t[sel]) @ RA.T + tA
        R[sel] = RA @ R[sel]
    q = Rotation.from_matrix(R).as_quat()
    q *= np.where(q[:, 3:] < 0, -1.0, 1.0)            # qw >= 0, as the rest of the eval writes them
    P[valid, :3], P[valid, 3:] = t, q
    return P


def correct_online(frames: pd.DataFrame, raw: Path, meta: dict) -> str:
    """DPV-SLAM run: map the online poses of `frames` (poses_per_image.csv, in place) into the final gauge.
    Returns 'corrected', or 'not_corrected' for runs without gauge_log.csv / gauge_id (made before the
    fork recorded normalize())."""
    p = Path(raw) / GAUGE_LOG
    if not p.exists() or "gauge_id" not in frames:
        return "not_corrected"
    g = read_gauge_log(p)
    final = ((meta.get("system_specific") or {}).get("gauge") or {}).get("final_gauge_id")
    has = frames["pose_valid"].to_numpy(bool)
    out = map_to_final_gauge(frames.loc[has, POSE_COLUMNS].to_numpy(float),
                             frames.loc[has, "gauge_id"].to_numpy(float), g, final)
    frames.loc[has, POSE_COLUMNS] = out
    return "corrected"
