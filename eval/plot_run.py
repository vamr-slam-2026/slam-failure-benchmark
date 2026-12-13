"""Plot one run against ground truth: trajectory, ATE per image and RPE per image.

Uses the same association, Sim(3) alignment and RPE as eval.evaluate ('raw', no poses dropped).
The trajectory plot always shows the full ground truth within the image sequence; the estimate
is interrupted where the system has no pose.

CLI:
    python -m eval.plot_run --run-dir results/orbslam3/euroc/MH_01_easy \
        --prepared $DATA_ROOT/prepared/euroc/MH_01_easy
Reads <run-dir>/out/traj.txt; writes to <run-dir>: trajectory.png, ate_per_image.png, rpe_per_image.png,
errors_per_image.csv.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from eval import timeline as tlmod
from eval.evaluate import associate_and_align, ate_errors, load_tum, read_frame_times

GT, EST, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e7e7e7"


def image_index(ts: np.ndarray, frame_times: np.ndarray, tol: float = 0.02) -> np.ndarray:
    """Index of the closest input image for every timestamp."""
    hi = np.clip(np.searchsorted(frame_times, ts), 1, len(frame_times) - 1)
    i = np.where(np.abs(frame_times[hi - 1] - ts) <= np.abs(frame_times[hi] - ts), hi - 1, hi)
    if np.any(np.abs(frame_times[i] - ts) > tol):
        raise ValueError("pose timestamp without a matching input image")
    return i


def per_image(n: int, idx: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Values on the full image axis, nan where there is none (so lines break at gaps)."""
    out = np.full(n, np.nan)
    out[idx] = values
    return out


def rolling_median(y: np.ndarray, w: int) -> np.ndarray:
    """Centred running median, nan where the value itself is missing."""
    h = w // 2
    return np.array([np.nan if np.isnan(y[i]) else np.nanmedian(y[max(0, i - h): i + h + 1]) for i in range(len(y))])


def compute(est_path, gt_path, frames_path) -> dict:
    frame_times = read_frame_times(frames_path)
    gt = load_tum(gt_path)
    ref, est, (_, _, scale) = associate_and_align(gt, load_tum(est_path))
    idx = image_index(est.timestamps, frame_times)
    tl = tlmod.rpe_timeline(ref, est)
    j = tl.idx_end
    consecutive = idx[j] - idx[j - 1] == 1          # RPE only between neighbouring images
    n = len(frame_times)
    inside = (gt.timestamps >= frame_times[0]) & (gt.timestamps <= frame_times[-1])
    return dict(gt_xyz=gt.positions_xyz[inside],    # full ground truth, independent of the estimate
                gt_image=np.interp(gt.timestamps[inside], frame_times, np.arange(n)),  # fractional image index
                ref=ref, est=est, scale=scale, idx=idx, times=frame_times,
                ate=per_image(n, idx, ate_errors(ref, est)),
                rpe_t=per_image(n, idx[j][consecutive], tl.trans[consecutive]),
                rpe_r=per_image(n, idx[j][consecutive], tl.rot_deg[consecutive]))


def rmse(y: np.ndarray) -> float:
    return float(np.sqrt(np.nanmean(y ** 2)))


def _style(ax, xlabel="", ylabel=""):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.set_xlabel(xlabel, color=MUTED)
    ax.set_ylabel(ylabel, color=MUTED)


def plot_all(d: dict, out: Path, name: str, window: int = 21) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    p, n = d["gt_xyz"], len(d["times"])
    x = np.arange(n)
    q = np.column_stack([per_image(n, d["idx"], d["est"].positions_xyz[:, k]) for k in range(3)])

    # ---- trajectory: two projections and the three coordinates
    fig = plt.figure(figsize=(13, 9.5))
    gs = fig.add_gridspec(4, 2, height_ratios=[2.6, 1, 1, 1], hspace=0.38, wspace=0.18)
    for col, (a, b, title) in enumerate(((0, 1, "Top view"), (0, 2, "Side view"))):
        ax = fig.add_subplot(gs[0, col])
        ax.plot(p[:, a], p[:, b], color=GT, lw=4, label="Ground truth")
        ax.plot(q[:, a], q[:, b], color=EST, lw=1.2, label="Estimate (Sim(3) aligned)")
        ax.plot(*p[0, [a, b]], "o", ms=8, mfc="white", mec=INK, label="Start")
        ax.set_aspect("equal", adjustable="datalim")
        _style(ax, f"{'xyz'[a]} [m]", f"{'xyz'[b]} [m]")
        ax.set_title(title, loc="left", color=INK, fontsize=11)
        if col == 0:
            ax.legend(frameon=False, fontsize=9, loc="best")
    for k in range(3):
        ax = fig.add_subplot(gs[k + 1, :])
        ax.plot(d["gt_image"], p[:, k], color=GT, lw=4)
        ax.plot(x, q[:, k], color=EST, lw=1.2)
        ax.set_xlim(0, n)
        _style(ax, "image index" if k == 2 else "", f"{'xyz'[k]} [m]")
    fig.suptitle(f"{name}: trajectory vs. ground truth   (ATE RMSE {100 * rmse(d['ate']):.2f} cm, "
                 f"scale {d['scale']:.3f})", color=INK, fontsize=13, y=0.94)
    fig.savefig(out / "trajectory.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- ATE
    y = 100 * d["ate"]
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(x, y, color=GT, lw=1.2)
    ax.axhline(rmse(y), color=MUTED, lw=1, ls="--")
    ax.annotate(f"RMSE {rmse(y):.2f} cm", (1, rmse(y)), xycoords=("axes fraction", "data"), xytext=(6, 0),
                textcoords="offset points", ha="left", va="center", color=INK, fontsize=9)
    k = int(np.nanargmax(y))
    ax.plot(k, y[k], "o", ms=8, color=GT, mec="white", mew=2)
    ax.annotate(f"max {y[k]:.2f} cm (image {k})", (k, y[k]), xytext=(8, 0), textcoords="offset points",
                color=INK, fontsize=9, va="center")
    ax.set_xlim(0, n)
    ax.set_ylim(0, 1.08 * y[k])
    _style(ax, "image index", "position error [cm]")
    ax.set_title(f"{name}: ATE per image", loc="left", color=INK)
    fig.savefig(out / "ate_per_image.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    # ---- RPE
    fig, axes = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True)
    for ax, y, lab in ((axes[0], 100 * d["rpe_t"], "translation [cm]"), (axes[1], d["rpe_r"], "rotation [deg]")):
        ax.plot(x, y, color=GT, lw=0.6, alpha=0.45, label="per image")
        ax.plot(x, rolling_median(y, window), color=EST, lw=2, label=f"running median ({window} images)")
        ax.set_xlim(0, n)
        ax.set_ylim(0, 1.05 * np.nanmax(y))
        _style(ax, "", lab)
        ax.annotate(f"RMSE {rmse(y):.3g}, median {np.nanmedian(y):.2g}, max {np.nanmax(y):.3g} "
                    f"(image {int(np.nanargmax(y))})", (1, 1), xycoords="axes fraction", xytext=(-4, -4),
                    textcoords="offset points", ha="right", va="top", color=INK, fontsize=9,
                    bbox=dict(fc="white", ec="none", alpha=0.85))
    axes[0].legend(frameon=False, fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2)
    axes[1].set_xlabel("image index", color=MUTED)
    axes[0].set_title(f"{name}: RPE between consecutive images", loc="left", color=INK)
    fig.savefig(out / "rpe_per_image.png", dpi=130, bbox_inches="tight")
    plt.close(fig)


def write_csv(d: dict, path: Path) -> None:
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "timestamp", "ate_m", "rpe_trans_m", "rpe_rot_deg"])
        for i, t in enumerate(d["times"]):
            w.writerow([i, f"{t:.9f}", *(f"{d[k][i]:.6g}" for k in ("ate", "rpe_t", "rpe_r"))])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, type=Path)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--name", default=None, help="title (default: last parts of --run-dir)")
    a = ap.parse_args(argv)
    from eval.run_format import raw_dir, run_root
    a.run_dir = run_root(a.run_dir)
    d = compute(raw_dir(a.run_dir) / "traj.txt", a.prepared / "gt_tum.txt", a.prepared / "rgb.txt")
    plot_all(d, a.run_dir, a.name or " / ".join(a.run_dir.resolve().parts[-3:]))
    write_csv(d, a.run_dir / "errors_per_image.csv")
    print(f"ATE RMSE {rmse(d['ate']):.5f} m | RPE trans RMSE {rmse(d['rpe_t']):.5f} m, rot RMSE {rmse(d['rpe_r']):.4f} deg | "
          f"{np.isfinite(d['ate']).sum()} of {len(d['times'])} images evaluated -> {a.run_dir}")


if __name__ == "__main__":
    main()
