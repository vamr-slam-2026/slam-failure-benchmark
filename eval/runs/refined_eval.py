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

from eval.align import apply_sim3, interpolate_poses, relative_error, umeyama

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


def refined_eval(t, gt_xyz, gt_q, gt_valid, kf, final, refined, online, info_k, info_f, info_o) -> dict:
    """kf, final, refined, online: (xyz [n,3], quat [n,4], map_id [n]) per image (map -1 = no pose)."""
    kx, kq, km = kf
    fx, fq, fm = final
    rx, rq, rm = refined
    ox, oq, om = online
    M, Mk = _largest(info_f), _largest(info_k)
    out = {"map_id": M, "kf_largest_map_id": Mk, "kf_map_differs": bool(M != Mk),
           "alignment": "sim3 on the keyframes of the largest final map, shared by all trajectories"}
    final_any = fm >= 0
    out["coverage"] = {"refined_of_final": float((final_any & (rm >= 0)).sum() / max(final_any.sum(), 1))}
    is_kf = (km == M) & _has(kx) if M is not None else np.zeros(len(t), bool)
    fit = is_kf & gt_valid
    out["n_align"] = int(fit.sum())
    if M is None or fit.sum() < MIN_ALIGN:
        out["aligned"] = False
        return out
    R, tt, s = umeyama(kx[fit], gt_xyz[fit])
    out.update(aligned=True, scale=float(s))

    def ate(x):
        return np.linalg.norm(apply_sim3(R, tt, s, x) - gt_xyz, axis=1)

    # interpolation between the keyframes of M (no extrapolation past the first / last one)
    ki = np.flatnonzero(is_kf)
    ix, iq, iv = interpolate_poses(t[ki], kx[ki], kq[ki], t, max_gap=np.inf)
    iv &= ~np.isin(np.arange(len(t)), ki)

    # anchor: nearest keyframe of M in time, with GT
    kg = np.flatnonzero(fit)
    p = np.searchsorted(t[kg], t)
    lo, hi = kg[np.clip(p - 1, 0, kg.size - 1)], kg[np.clip(p, 0, kg.size - 1)]
    anchor = np.where(np.abs(t - t[lo]) <= np.abs(t[hi] - t), lo, hi)

    online_ok = _has(ox) & (om >= 0) & _has(ox[anchor]) & (om == om[anchor])
    nonkf = (fm == M) & (km < 0) & gt_valid
    common = nonkf & _has(rx) & (rm == M) & _has(fx) & iv & online_ok
    out["coverage"] |= {"nonkf": int(nonkf.sum()), "nonkf_common": int(common.sum()),
                        "common_of_nonkf": float(common.sum() / max(nonkf.sum(), 1))}

    at_kf = fit & _has(rx) & (rm == M)
    out["ate_at_kf"] = {"kf": _stats(ate(kx)[at_kf]), "refined": _stats(ate(rx)[at_kf])}
    out["ate_nonkf"] = {"refined": _stats(ate(rx)[common]), "final": _stats(ate(fx)[common]),
                        "interp": _stats(ate(ix)[common])}

    c, a = np.flatnonzero(common), anchor[common]
    anch = {}
    for name, (x, q) in {"refined": (rx, rq), "final": (fx, fq), "interp": (ix, iq)}.items():
        tr, rot = relative_error(gt_xyz[a], gt_q[a], gt_xyz[c], gt_q[c], s * kx[a], kq[a], s * x[c], q[c])
        anch[name] = {"trans_m": _stats(tr), "rot_deg": _stats(rot)}
    so = {d["map_id"]: d["scale"] for d in info_o if d.get("aligned")}
    s_on = np.array([so.get(int(m), np.nan) for m in om[c]]) if c.size else np.zeros(0)
    ok = np.isfinite(s_on)
    tr, rot = relative_error(gt_xyz[a[ok]], gt_q[a[ok]], gt_xyz[c[ok]], gt_q[c[ok]], s_on[ok, None] * ox[a[ok]],
                             oq[a[ok]], s_on[ok, None] * ox[c[ok]], oq[c[ok]]) if ok.any() else ([], [])
    anch["online"] = {"trans_m": _stats(tr), "rot_deg": _stats(rot)}
    out["anchored_nonkf"] = anch
    out["anchor_dt_s"] = _stats(np.abs(t[c] - t[a]))
    return out
