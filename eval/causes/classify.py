"""Failure-cause classification of the tracking-loss episodes of one run (output only, not drawn in the figure).

Per episode, in its pre-episode window (thresholds.yaml pre_episode_window: from 1.0 s before the last valid pose
before the episode to 0.5 s after it), for every signal of thresholds.yaml:
  value      the window's 90th percentile in the "worse" direction (high: 90th, low: 10th percentile;
             brightness, worse on both sides: the side that is flagged, else the side with the larger z)
  z          robust z of that value against the run's baseline: frames with an online pose (state OK, pose_valid)
             outside every episode; (transform(value) - median) / max(1.4826 MAD, min_scale), sign: positive = worse
  flagged    value beyond the threshold and z >= z_min
A cause is flagged if any of its signals is (thresholds.yaml causes), with these dependencies:
  texture    counts only if the image is usable in the window: median sharpness_rel >= sharpness_rel_min and
             median brightness within its thresholds (else 'texture_suppressed' says why)
  blur       subtype "motion blur" if image motion or angular speed (motion_blur_signals) is above its threshold in
             the window (90th percentile), else "blur"
primary cause = flagged cause with the highest z (max over its flagged signals); "unexplained" if none.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval.causes import thresholds as thr

BASE_COLUMNS = ["episode", "t_start_s", "t_end_s", "recovered", "t_last_pose_s", "window_start_s", "window_end_s",
                "n_window_frames", "causes", "primary_cause", "primary_z", "blur_subtype", "texture_suppressed"]


def signal_columns(cfg: dict | None = None) -> list[str]:
    cfg = cfg or thr.load()
    out = []
    for name in cfg["signals"]:
        out += [f"z_{name}", f"value_{name}", f"flag_{name}"]
    return out


def columns(cfg: dict | None = None) -> list[str]:
    return BASE_COLUMNS + signal_columns(cfg)


def _transform(x, how: str):
    x = np.asarray(x, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(x > 0, np.log(x), np.nan) if how == "log" else x


def baseline_stats(x: np.ndarray, base: np.ndarray, zspec: dict) -> tuple[float, float]:
    v = _transform(x[base], zspec.get("transform", "lin"))
    v = v[np.isfinite(v)]
    if v.size < 3:
        return np.nan, np.nan
    med = float(np.median(v))
    return med, max(1.4826 * float(np.median(np.abs(v - med))), float(zspec.get("min_scale", 0.0)), 1e-12)


def pre_window(t: np.ndarray, ep: dict, cfg: dict | None = None) -> tuple[float, float, float]:
    """(t of the last valid pose before the episode, window start, window end)."""
    cfg = cfg or thr.load()
    w = cfg["pre_episode_window"]
    tl = float(t[max(int(ep["start"]) - 1, 0)])
    return tl, tl - w["before_last_pose_s"], tl + w["after_last_pose_s"]


def baseline_mask(st: np.ndarray, t: np.ndarray, eps: list[dict]) -> np.ndarray:
    base = np.asarray(st) == 1
    for e in eps:
        base &= ~((t >= e["t_start"]) & (t < e["t_end"]))
    return base


def z_series(x: np.ndarray, base: np.ndarray, spec: dict) -> np.ndarray:
    """Per-frame robust z on the worse side(s) of the signal against the baseline (positive = worse; brightness:
    the larger of the dark and the bright side). Same z as the classification, frame by frame (heatmap)."""
    med, sc = baseline_stats(x, base, spec.get("z", {}))
    if not np.isfinite(med):
        return np.full(len(x), np.nan)
    v = _transform(x, spec.get("z", {}).get("transform", "lin"))
    sides = []
    if "high" in spec:
        sides.append((v - med) / sc)
    if "low" in spec:
        sides.append((med - v) / sc)
    return np.fmax.reduce(sides) if len(sides) > 1 else sides[0]


def evaluate_signal(x: np.ndarray, win: np.ndarray, base: np.ndarray, spec: dict, cfg: dict) -> dict:
    """{'value', 'z', 'flag'} of one signal in one window (see the module docstring)."""
    p = cfg["classification"]["percentile"]
    zmin = cfg["classification"]["z_min"]
    xs = x[win]
    xs = xs[np.isfinite(xs)]
    if xs.size == 0:
        return {"value": np.nan, "z": np.nan, "flag": False}
    med, sc = baseline_stats(x, base, spec.get("z", {}))
    tf = spec.get("z", {}).get("transform", "lin")
    sides = []
    if "high" in spec:
        v = float(np.percentile(xs, p))
        z = (float(_transform([v], tf)[0]) - med) / sc if np.isfinite(med) else np.nan
        sides.append({"value": v, "z": z, "beyond": v > spec["high"]})
    if "low" in spec:
        v = float(np.percentile(xs, 100 - p))
        z = (med - float(_transform([v], tf)[0])) / sc if np.isfinite(med) else np.nan
        sides.append({"value": v, "z": z, "beyond": v < spec["low"]})
    for s in sides:
        s["flag"] = bool(s["beyond"] and np.isfinite(s["z"]) and s["z"] >= zmin)
    best = max(sides, key=lambda s: (s["flag"], s["beyond"], np.nan_to_num(s["z"], nan=-np.inf)))
    return {"value": best["value"], "z": best["z"], "flag": best["flag"]}


def classify(sig: pd.DataFrame, t: np.ndarray, st: np.ndarray, eps: list[dict], cfg: dict | None = None) -> pd.DataFrame:
    """One row per tracking-loss episode (columns()); sig = the sequence signals, row-aligned with t / st."""
    cfg = cfg or thr.load()
    eps = [e for e in eps if e.get("kind", "tracking_loss") == "tracking_loss"]
    base = baseline_mask(st, t, eps)
    S = cfg["signals"]
    col = {n: (sig[s["column"]].to_numpy(float) if s["column"] in sig else np.full(len(t), np.nan))
           for n, s in S.items()}
    rows = []
    for e in eps:
        tl, a, b = pre_window(t, e, cfg)
        win = (t >= a) & (t <= b)
        res = {n: evaluate_signal(col[n], win, base, s, cfg) for n, s in S.items()}
        cause_z = {}
        for cause, names in cfg["causes"].items():
            zs = [res[n]["z"] for n in names if res[n]["flag"]]
            if zs:
                cause_z[cause] = max(zs)
        suppressed = ""
        if "texture" in cause_z:
            req = cfg["classification"]["texture_requires"]
            why = []
            sh = np.nanmedian(col["sharpness"][win]) if np.isfinite(col["sharpness"][win]).any() else np.nan
            if np.isfinite(sh) and sh < req["sharpness_rel_min"]:
                why.append(f"sharpness_rel median {sh:.2f} < {req['sharpness_rel_min']}")
            if req.get("brightness_within_thresholds") and np.isfinite(col["brightness"][win]).any():
                br = float(np.nanmedian(col["brightness"][win]))
                lo, hi = S["brightness"].get("low", -np.inf), S["brightness"].get("high", np.inf)
                if not lo <= br <= hi:
                    why.append(f"brightness median {br:.0f} outside [{lo}, {hi}]")
            if why:
                del cause_z["texture"]
                suppressed = "; ".join(why)
        subtype = ""
        if "blur" in cause_z:
            fast = False
            for n in cfg["classification"]["motion_blur_signals"]:
                xs = col[n][win]
                xs = xs[np.isfinite(xs)]
                if xs.size and "high" in S[n] and np.percentile(xs, cfg["classification"]["percentile"]) > S[n]["high"]:
                    fast = True
            subtype = "motion blur" if fast else "blur"
        causes = sorted(cause_z, key=lambda c: -cause_z[c])
        r = {"episode": e["id"], "t_start_s": round(float(e["t_start"]), 3), "t_end_s": round(float(e["t_end"]), 3),
             "recovered": bool(e["recovered"]), "t_last_pose_s": round(tl, 3), "window_start_s": round(a, 3),
             "window_end_s": round(b, 3), "n_window_frames": int(win.sum()),
             "causes": ";".join(causes) if causes else "unexplained",
             "primary_cause": causes[0] if causes else "unexplained",
             "primary_z": round(cause_z[causes[0]], 2) if causes else np.nan,
             "blur_subtype": subtype, "texture_suppressed": suppressed}
        for n in S:
            r[f"z_{n}"] = round(res[n]["z"], 2) if np.isfinite(res[n]["z"]) else np.nan
            r[f"value_{n}"] = res[n]["value"]
            r[f"flag_{n}"] = res[n]["flag"]
        rows.append(r)
    return pd.DataFrame(rows, columns=columns(cfg))
