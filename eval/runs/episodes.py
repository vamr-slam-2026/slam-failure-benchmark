"""Failure episodes of one run (analysis aid, not labels). See eval/POSTPROCESSING.md, section 4."""
from __future__ import annotations

import numpy as np
import pandas as pd

from eval.runs.io import split_events

DEFAULTS = dict(k=5.0, recover_s=1.0, init_s=2.0, merge_s=1.0, ctx_before_s=2.0, ctx_after_s=1.0)

EPISODE_COLUMNS = ["episode_id", "kind", "frame_start", "frame_end", "t_start", "t_end", "duration_s",
                   "ctx_start", "ctx_end", "recovered", "states", "events", "max_rpe_ratio", "max_gt_w_dps",
                   "max_gt_rot_dominance", "min_n_inliers", "min_blur_rel_local", "max_abs_brightness_change",
                   "min_fast_rel_seq", "suggested_causes"]


def _frame_at(t: np.ndarray, value: float, side: str) -> int:
    return int(np.clip(np.searchsorted(t, value, side=side) - (side == "right"), 0, len(t) - 1))


def detect(T: pd.DataFrame, k=DEFAULTS["k"], recover_s=DEFAULTS["recover_s"], init_s=DEFAULTS["init_s"],
           merge_s=DEFAULTS["merge_s"]) -> list[tuple[int, int, bool, str]]:
    """Returns (start, end, recovered, kind) frame ranges (inclusive, rows of T).

    Only processed images take part (a stride leaves rows without state); ranges are mapped back to
    the rows of T. Systems without a tracking state (DROID-SLAM) count a frame as tracked when it
    has a final pose."""
    if "processed" in T and not T["processed"].astype(bool).all():
        rows = np.flatnonzero(T["processed"].astype(bool).to_numpy())
        sub = detect(T.iloc[rows].reset_index(drop=True), k, recover_s, init_s, merge_s)
        return [(int(rows[a]), int(rows[b]), rec, kind) for a, b, rec, kind in sub]
    if "state" in T and (T["state"].fillna("") == "").all() and "in_final" in T:
        T = T.assign(state=np.where(T["in_final"].astype(bool), "OK", "LOST"))
    t = T["timestamp"].astype(float).to_numpy()
    n = len(t)
    state = T["state"].to_numpy()
    ratio = T["rpe_ratio"].to_numpy(float) if "rpe_ratio" in T else np.full(n, np.nan)
    new_map = np.array(["new_map" in {e for e, _ in split_events(s)} for s in T["events"]])
    ok = np.flatnonzero(state == "OK")
    first_ok = int(ok[0]) if ok.size else n
    eps = []
    if first_ok > 0 and (t[min(first_ok, n - 1)] - t[0] > init_s or first_ok == n):
        eps.append([0, first_ok - 1, first_ok < n, "init"])
    good = (state == "OK") & ~(ratio > k)
    bad = ~good | new_map
    i = first_ok
    while i < n:
        if not bad[i]:
            i += 1
            continue
        start, j, run_start = i, i + 1, None
        end, recovered = n - 1, False
        while j < n:
            if bad[j]:
                run_start = None
            elif run_start is None:
                run_start = j
            if run_start is not None and t[j] - t[run_start] >= recover_s:
                end, recovered = run_start - 1, True
                break
            j += 1
        eps.append([start, end, recovered, "tracking"])
        i = end + 1 if recovered else n
    merged = []
    for e in eps:
        if merged and e[3] == merged[-1][3] == "tracking" and t[e[0]] - t[merged[-1][1]] < merge_s:
            merged[-1][1], merged[-1][2] = e[1], e[2]
        else:
            merged.append(e)
    return [tuple(e) for e in merged]


def _num(x):
    x = np.asarray(x, float)
    return x[np.isfinite(x)]


def describe(T: pd.DataFrame, ranges, ctx_before_s=DEFAULTS["ctx_before_s"],
             ctx_after_s=DEFAULTS["ctx_after_s"]) -> pd.DataFrame:
    t = T["timestamp"].astype(float).to_numpy()
    rows = []
    w_p90 = np.nanpercentile(T["gt_w_dps"], 90) if "gt_w_dps" in T and T["gt_w_dps"].notna().any() else np.nan
    b_p10 = np.nanpercentile(T["brightness"], 10) if "brightness" in T and T["brightness"].notna().any() else np.nan

    def ext(col, fn, s):
        if col not in T:
            return None
        v = _num(s[col])
        return float(fn(v)) if v.size else None

    for n_ep, (a, b, rec, kind) in enumerate(ranges, start=1):
        s = T.iloc[a:b + 1]
        r = {"episode_id": n_ep, "kind": kind, "frame_start": a, "frame_end": b, "t_start": t[a], "t_end": t[b],
             "duration_s": float(t[b] - t[a]), "ctx_start": _frame_at(t, t[a] - ctx_before_s, "left"),
             "ctx_end": _frame_at(t, t[b] + ctx_after_s, "right"), "recovered": bool(rec),
             "states": "|".join(dict.fromkeys(s["state"])),
             "events": ";".join(e for e in s["events"] if e),
             "max_rpe_ratio": ext("rpe_ratio", np.max, s), "max_gt_w_dps": ext("gt_w_dps", np.max, s),
             "max_gt_rot_dominance": ext("gt_rot_dominance", np.max, s),
             "min_n_inliers": ext("n_inliers", np.min, s), "min_blur_rel_local": ext("blur_rel_local", np.min, s),
             "max_abs_brightness_change": ext("brightness_change", lambda v: np.max(np.abs(v)), s),
             "min_fast_rel_seq": ext("fast_rel_seq", np.min, s)}
        causes = []
        if (r["max_gt_rot_dominance"] or 0) > 10:
            causes.append("pure_rotation")
        if r["max_gt_w_dps"] is not None and np.isfinite(w_p90) and r["max_gt_w_dps"] > w_p90:
            causes.append("fast_motion")
        if r["min_blur_rel_local"] is not None and r["min_blur_rel_local"] < 0.5:
            causes.append("blur")
        if (r["max_abs_brightness_change"] or 0) > 15:
            causes.append("exposure_change")
        mb = ext("brightness", np.min, s)
        if mb is not None and np.isfinite(b_p10) and mb < b_p10 and mb < 40:
            causes.append("low_light")
        if r["min_fast_rel_seq"] is not None and r["min_fast_rel_seq"] < 0.4:
            causes.append("low_texture")
        r["suggested_causes"] = ";".join(causes)
        rows.append(r)
    return pd.DataFrame(rows, columns=EPISODE_COLUMNS)


def episodes(T: pd.DataFrame, **kw) -> pd.DataFrame:
    p = DEFAULTS | kw
    ranges = detect(T, p["k"], p["recover_s"], p["init_s"], p["merge_s"])
    return describe(T, ranges, p["ctx_before_s"], p["ctx_after_s"])
