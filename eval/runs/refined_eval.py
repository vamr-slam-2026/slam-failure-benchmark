"""Refined poses compared like for like with the keyframes (eval/POSTPROCESSING.md, section 3b).

The per-trajectory ATEs (ate.kf, ate.refined) are not comparable with each other: each has its own
Sim(3) alignment (few keyframes overfit it), its own largest map and its own frame set (refinement
failures drop frames). Here everything is evaluated on ONE map, ONE alignment and ONE frame set:

- map M: the largest final map (the headline map of ate.final).
- shared alignment: Sim(3) fitted on the keyframes of M (traj_kf, the trajectory the papers report),
  applied unchanged to the keyframe, refined, final and interpolated poses.
- ate_at_kf: keyframe frames of M that also have a refined pose: KF pose vs refined pose.
- ate_nonkf: the common non-keyframe frames (below): refined vs final vs interpolated.
- anchored_nonkf: error of each non-keyframe pose relative to its nearest keyframe of M (in time),
  against the same relative GT pose. Rigid-invariant (an RPE), so only the scale is needed: the
  shared-alignment scale for poses anchored on traj_kf (refined, final, interpolated); the online
  map's own alignment scale for online poses, anchored on the online pose of the same keyframe.
  It removes the keyframe's own error (drift), leaving the error the per-frame pose adds on top.
- common frame set: non-keyframes of M (in traj_final, not in traj_kf) with GT, a refined pose in M,
  a final pose, an interpolated pose (strictly between two keyframes of M) and an online pose in
  the anchor keyframe's online map.
- baselines: final (ORB-SLAM3's export, non-keyframes re-anchored on their reference keyframe),
  interpolated (position linear, rotation slerp between the bracketing keyframes of M), online.
"""
from __future__ import annotations

import numpy as np

from eval.align import apply_sim3, interpolate_poses, relative_error, rotate_quat, umeyama

MIN_ALIGN = 10


def _stats(x) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {"rmse": None, "mean": None, "median": None, "max": None, "n": 0}
    return {"rmse": float(np.sqrt(np.mean(x ** 2))), "mean": float(x.mean()), "median": float(np.median(x)),
            "max": float(x.max()), "n": int(x.size)}


def _has(x):
    return np.isfinite(x).all(1)


def _largest(info: list[dict]):
    return max(info, key=lambda d: d["n_poses"])["map_id"] if info else None


def _angle_deg(qa, qb):
    """Rotation angle between quaternions (x, y, z, w) per row, degrees; NaN where either is NaN."""
    d = np.abs(np.sum(qa * qb, axis=1)) / (np.linalg.norm(qa, axis=1) * np.linalg.norm(qb, axis=1))
    return np.degrees(2 * np.arccos(np.clip(d, 0, 1)))


def map_eval(M, t, gt_xyz, gt_q, gt_valid, kf, final, refined, online, info_o, per_frame: bool = False):
    """Everything of refined_eval for one map M (aligned on its own keyframes). Returns the dict part
    (n_align, aligned[, scale, coverage, ate_at_kf, ate_nonkf, anchored_nonkf, anchor_dt_s]) and, with
    per_frame, a dict of per-frame arrays for the frames of M (NaN / False elsewhere), else None."""
    kx, kq, km = kf
    fx, fq, fm = final
    rx, rq, rm = refined
    ox, oq, om = online
    n = len(t)
    is_kf = (km == M) & _has(kx)
    fit = is_kf & gt_valid
    out = {"n_align": int(fit.sum())}
    if fit.sum() < MIN_ALIGN:
        out["aligned"] = False
        return out, None
    R, tt, s = umeyama(kx[fit], gt_xyz[fit])
    out.update(aligned=True, scale=float(s))

    def ate(x):
        return np.linalg.norm(apply_sim3(R, tt, s, x) - gt_xyz, axis=1)

    # interpolation between the keyframes of M (no extrapolation past the first / last one)
    ki = np.flatnonzero(is_kf)
    ix, iq, iv = interpolate_poses(t[ki], kx[ki], kq[ki], t, max_gap=np.inf)
    iv &= ~np.isin(np.arange(n), ki)

    # anchor: nearest keyframe of M in time, with GT
    kg = np.flatnonzero(fit)
    p = np.searchsorted(t[kg], t)
    lo, hi = kg[np.clip(p - 1, 0, kg.size - 1)], kg[np.clip(p, 0, kg.size - 1)]
    anchor = np.where(np.abs(t - t[lo]) <= np.abs(t[hi] - t), lo, hi)

    online_ok = _has(ox) & (om >= 0) & _has(ox[anchor]) & (om == om[anchor])
    nonkf = (fm == M) & (km < 0) & gt_valid
    common = nonkf & _has(rx) & (rm == M) & _has(fx) & iv & online_ok
    out["coverage"] = {"nonkf": int(nonkf.sum()), "nonkf_common": int(common.sum()),
                       "common_of_nonkf": float(common.sum() / max(nonkf.sum(), 1))}

    at_kf = fit & _has(rx) & (rm == M)
    out["ate_at_kf"] = {"kf": _stats(ate(kx)[at_kf]), "refined": _stats(ate(rx)[at_kf])}
    out["ate_nonkf"] = {"refined": _stats(ate(rx)[common]), "final": _stats(ate(fx)[common]),
                        "interp": _stats(ate(ix)[common])}

    # anchored errors, per frame wherever the pose and its anchor exist; the stats use the common set
    so = {d["map_id"]: d["scale"] for d in info_o if d.get("aligned")}
    s_on = np.array([so.get(int(m), np.nan) if m >= 0 else np.nan for m in om])
    anch_pf = {}
    for name, (x, q, sc, ax, aq, avail) in {
            "refined": (rx, rq, np.full(n, s), kx, kq, nonkf & _has(rx) & (rm == M)),
            "final": (fx, fq, np.full(n, s), kx, kq, nonkf & _has(fx)),
            "interp": (ix, iq, np.full(n, s), kx, kq, nonkf & iv),
            "online": (ox, oq, s_on, ox, oq, nonkf & online_ok & np.isfinite(s_on))}.items():
        tr_all, rot_all = np.full(n, np.nan), np.full(n, np.nan)
        c = np.flatnonzero(avail)
        if c.size:
            a, k = anchor[c], sc[c, None]
            tr_all[c], rot_all[c] = relative_error(gt_xyz[a], gt_q[a], gt_xyz[c], gt_q[c], k * ax[a], aq[a],
                                                   k * x[c], q[c])
        anch_pf[name] = (tr_all, rot_all)
    out["anchored_nonkf"] = {k: {"trans_m": _stats(tr[common]), "rot_deg": _stats(rot[common])}
                             for k, (tr, rot) in anch_pf.items()}
    out["anchor_dt_s"] = _stats(np.abs(t - t[anchor])[common])
    if not per_frame:
        return out, None

    # ---- per-frame arrays (frames of M)
    in_map = (fm == M) | (km == M)
    kt = t[ki]
    pp = np.searchsorted(kt, t, side="right") - 1          # last KF at or before t
    pn = np.searchsorted(kt, t, side="left")               # first KF at or after t
    dt_prev = np.where(pp >= 0, t - kt[np.clip(pp, 0, kt.size - 1)], np.nan)
    dt_next = np.where(pn < kt.size, kt[np.clip(pn, 0, kt.size - 1)] - t, np.nan)

    def err(x, q, sel):
        e_t = np.where(sel & gt_valid, ate(x), np.nan)
        e_r = np.where(sel & gt_valid, _angle_deg(rotate_quat(R, np.nan_to_num(q, nan=1.0)), gt_q), np.nan)
        return e_t, e_r

    pf = {"in_map": in_map, "is_kf": is_kf, "dt_prev_kf_s": np.where(in_map, dt_prev, np.nan),
          "dt_next_kf_s": np.where(in_map, dt_next, np.nan), "in_common": common,
          "anchor_idx": np.where(in_map & (fm == M) & (km < 0), anchor, -1)}
    for name, (x, q, sel) in {"kf": (kx, kq, is_kf), "refined": (rx, rq, in_map & _has(rx) & (rm == M)),
                              "final": (fx, fq, in_map & _has(fx)), "interp": (ix, iq, in_map & iv),
                              "online_abs": (ox, oq, in_map & _has(ox))}.items():
        pf[f"err_{name}_t_m"], pf[f"err_{name}_r_deg"] = err(x, q, sel)
    for name, (tr, rot) in anch_pf.items():
        pf[f"anch_err_{name}_t_m"], pf[f"anch_err_{name}_r_deg"] = tr, rot
    for name, x in {"gt": gt_xyz, "kf": kx, "refined": rx}.items():
        xyz = x if name == "gt" else apply_sim3(R, tt, s, x)
        sel = in_map & (gt_valid if name == "gt" else (is_kf if name == "kf" else (rm == M)))
        pf[f"xyz_{name}"] = np.where(sel[:, None], xyz, np.nan)
    return out, pf


def refined_eval(t, gt_xyz, gt_q, gt_valid, kf, final, refined, online, info_k, info_f, info_o,
                 per_frame: bool = False):
    """kf, final, refined, online: (xyz [n,3], quat [n,4], map_id [n]) per image (map -1 = no pose).
    Evaluated on the largest final map. With per_frame, returns (dict, per-frame arrays of that map)."""
    fm, rm = final[2], refined[2]
    M, Mk = _largest(info_f), _largest(info_k)
    out = {"map_id": M, "kf_largest_map_id": Mk, "kf_map_differs": bool(M != Mk),
           "alignment": "sim3 on the keyframes of the largest final map, shared by all trajectories"}
    final_any = fm >= 0
    out["coverage"] = {"refined_of_final": float((final_any & (rm >= 0)).sum() / max(final_any.sum(), 1))}
    if M is None:
        out.update(n_align=0, aligned=False)
        return (out, None) if per_frame else out
    part, pf = map_eval(M, t, gt_xyz, gt_q, gt_valid, kf, final, refined, online, info_o, per_frame)
    cov = part.pop("coverage", {})
    out.update(part)
    if part.get("aligned"):
        out["coverage"] |= cov
        # keep the key order of the published metrics.json
        out = {k: out[k] for k in ("map_id", "kf_largest_map_id", "kf_map_differs", "alignment", "coverage",
                                   "n_align", "aligned", "scale", "ate_at_kf", "ate_nonkf", "anchored_nonkf",
                                   "anchor_dt_s")}
    return (out, pf) if per_frame else out
