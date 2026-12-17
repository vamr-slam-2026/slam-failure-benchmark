"""Per-sequence signals, independent of the SLAM system: GT at the image timestamps, GT motion and
image statistics of the prepared images (version 3: the raw distorted images the systems get). See eval/POSTPROCESSING.md, section 1.

CLI:
    python -m eval.sequence_signals --prepared $PREPARED_ROOT/euroc/MH_04_difficult \
        [--copy-to signals/euroc/MH_04_difficult.csv] [--gt-max-gap 0.1] [--no-images]
Writes <prepared>/sequence_signals.csv (and the copy), each through a temp file + rename: a reader never sees a
half-written file, and two writers of the same sequence leave one complete file.
"""
from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from eval.align import interpolate_poses, load_tum, running_median

SATURATED, BLACK = 250, 5
FAST_THRESHOLD = 20
DIFF_HALF_WINDOW = 0.05  # s, central difference for GT velocities
ROT_DOM_MIN_V = 0.05     # m/s
ROT_DOM_CAP = 100.0


def read_frames(rgb_txt: Path) -> pd.DataFrame:
    """rgb.txt ('timestamp file', '#' lines skipped) -> frame_idx, timestamp, timestamp_text, image_file."""
    rows = []
    for line in Path(rgb_txt).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        v = s.split()
        if len(v) >= 2:
            rows.append((v[0], v[1]))
    df = pd.DataFrame(rows, columns=["timestamp_text", "image_file"])
    df.insert(0, "timestamp", df["timestamp_text"].astype(float))
    df.insert(0, "frame_idx", np.arange(len(df)))
    return df


def gt_signals(t_img: np.ndarray, gt_path: Path | None, max_gap: float) -> pd.DataFrame:
    n = len(t_img)
    cols = ["gt_tx", "gt_ty", "gt_tz", "gt_qx", "gt_qy", "gt_qz", "gt_qw"]
    out = pd.DataFrame(np.nan, index=range(n), columns=cols + ["gt_v_mps", "gt_w_dps", "gt_rot_dominance"])
    out.insert(0, "gt_valid", False)
    if gt_path is None or not Path(gt_path).exists():
        return out
    tg, xyz, q = load_tum(gt_path)
    p, qi, valid = interpolate_poses(tg, xyz, q, t_img, max_gap)
    out["gt_valid"] = valid
    out[cols[:3]] = p
    out[cols[3:]] = qi
    # velocities: central difference over +-DIFF_HALF_WINDOW on the GT itself
    pa, qa, va = interpolate_poses(tg, xyz, q, t_img - DIFF_HALF_WINDOW, max_gap)
    pb, qb, vb = interpolate_poses(tg, xyz, q, t_img + DIFF_HALF_WINDOW, max_gap)
    ok = va & vb
    v = np.full(n, np.nan)
    w = np.full(n, np.nan)
    if ok.any():
        v[ok] = np.linalg.norm(pb[ok] - pa[ok], axis=1) / (2 * DIFF_HALF_WINDOW)
        dR = Rotation.from_quat(qa[ok]).inv() * Rotation.from_quat(qb[ok])
        w[ok] = np.degrees(dR.magnitude()) / (2 * DIFF_HALF_WINDOW)
    out["gt_v_mps"] = v
    out["gt_w_dps"] = w
    out["gt_rot_dominance"] = np.minimum(np.radians(w) / np.maximum(v, ROT_DOM_MIN_V), ROT_DOM_CAP)
    return out


def valid_mask(paths: list[Path], n_sample: int = 30, erode_px: int = 3):
    """Pixels that are non-zero in at least one sampled image (undistortion leaves black borders)."""
    import cv2
    idx = np.unique(np.linspace(0, len(paths) - 1, min(n_sample, len(paths))).astype(int))
    acc = None
    for i in idx:
        im = cv2.imread(str(paths[i]), cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        m = im > 0
        acc = m if acc is None else (acc | m)
    if acc is None:
        return None
    k = np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8)
    return cv2.erode(acc.astype(np.uint8), k).astype(bool)


def image_signals(paths: list[Path], t_img: np.ndarray) -> pd.DataFrame:
    import cv2
    n = len(paths)
    cols = ["brightness", "saturated_pct", "black_pct", "blur_lapvar", "fast_count", "grad_mean"]
    out = pd.DataFrame(np.nan, index=range(n), columns=cols)
    mask = valid_mask(paths)
    if mask is None:
        return out
    m8 = mask.astype(np.uint8) * 255
    inner = mask.copy()  # Laplacian / gradient need a neighbourhood: shrink once more
    inner = cv2.erode(inner.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    fast = cv2.FastFeatureDetector_create(threshold=FAST_THRESHOLD, nonmaxSuppression=True)
    vals = np.full((n, len(cols)), np.nan)
    for i, p in enumerate(paths):
        im = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        if im is None or im.shape != mask.shape:
            continue
        px = im[mask]
        lap = cv2.Laplacian(im, cv2.CV_64F)[inner]
        gx = cv2.Sobel(im, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(im, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)[inner]
        vals[i] = [px.mean(), 100.0 * (px >= SATURATED).mean(), 100.0 * (px <= BLACK).mean(),
                   lap.var(), len(fast.detect(im, m8)), grad.mean()]
    out[cols] = vals
    out["brightness_change"] = out["brightness"].diff()
    med = np.nanmedian(out["blur_lapvar"])
    out["blur_rel_seq"] = out["blur_lapvar"] / med if med > 0 else np.nan
    loc = running_median(out["blur_lapvar"].to_numpy(), t_img, 1.0)
    out["blur_rel_local"] = out["blur_lapvar"] / np.where(loc > 0, loc, np.nan)
    medf = np.nanmedian(out["fast_count"])
    out["fast_rel_seq"] = out["fast_count"] / medf if medf > 0 else np.nan
    return out


def compute(prepared: Path, gt_max_gap: float = 0.1, images: bool = True) -> pd.DataFrame:
    prepared = Path(prepared)
    fr = read_frames(prepared / "rgb.txt")
    t = fr["timestamp"].to_numpy()
    gt = prepared / "gt_tum.txt"
    parts = [fr.drop(columns="timestamp_text"), gt_signals(t, gt if gt.exists() else None, gt_max_gap)]
    if images:
        parts.append(image_signals([prepared / f for f in fr["image_file"]], t))
    df = pd.concat(parts, axis=1)
    df["timestamp"] = fr["timestamp_text"]  # keep the exact text: float formatting would round it
    return df


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--out", type=Path, default=None, help="default: <prepared>/sequence_signals.csv")
    ap.add_argument("--copy-to", type=Path, default=None, help="also copy the CSV here (e.g. into the repo)")
    ap.add_argument("--gt-max-gap", type=float, default=0.1, help="max GT sample spacing to interpolate [s]")
    ap.add_argument("--no-images", action="store_true", help="GT signals only")
    a = ap.parse_args(argv)
    df = compute(a.prepared, a.gt_max_gap, not a.no_images)
    out = a.out or a.prepared / "sequence_signals.csv"
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False, float_format="%.7g")
    os.replace(tmp, out)
    if a.copy_to:
        a.copy_to.parent.mkdir(parents=True, exist_ok=True)
        tmp = a.copy_to.with_name(f".{a.copy_to.name}.{os.getpid()}.tmp")
        shutil.copyfile(out, tmp)
        os.replace(tmp, a.copy_to)
    print(f"[sequence_signals] {len(df)} frames, GT at {int(df['gt_valid'].sum())} -> {out}")


if __name__ == "__main__":
    main()
