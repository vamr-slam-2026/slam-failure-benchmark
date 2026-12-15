"""Plot image, tracking, ground-truth and ORB-SLAM motion around EuRoC tracking losses.

Ground-truth motion uses only EuRoC orientations; IMU measurements are not read.
"""
from __future__ import annotations

import argparse
import csv
import io
import math
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import convolve
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation

ROOMS = {"MH": "machine_hall", "V1": "vicon_room1", "V2": "vicon_room2"}
LAPLACIAN = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float32)
MEDIAN_WIDTH = 5
OUTSTANDING_Z = 2.5
NEW_INDEX_FIELDS = [
    "candidate_signal",
    "candidate_run",
    "candidate_frame",
    "candidate_value",
    "candidate_baseline",
    "candidate_robust_z",
]

PANEL_INFO = {
    "brightness": ("Brightness\nmean gray [0-255]", "#34495e"),
    "inliers": ("ORB inliers\n(texture support)", "#257de0"),
    "rotation": ("Pure rotation\n(GT, deg/s)", "#e67e22"),
    "orb_rotation": ("Pure rotation\n(ORB-SLAM3, deg/s)", "#d35400"),
    "angular_acceleration": ("Angular accel.\n(GT, rad/s^2)", "#8e44ad"),
    "orb_angular_acceleration": ("Angular accel.\n(ORB-SLAM3, rad/s^2)", "#6c3483"),
    "blur": ("Sharpness\n(Laplacian; lower = blur)", "#2a9d8f"),
}


def _mpl():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_numeric_csv(zf: zipfile.ZipFile, member: str) -> np.ndarray:
    rows = []
    with zf.open(member) as binary:
        for line in io.TextIOWrapper(binary, encoding="utf-8"):
            text = line.strip()
            if not text or text.startswith("#"):
                continue
            try:
                rows.append([float(value.strip()) for value in text.split(",")])
            except ValueError:
                continue
    if not rows:
        raise ValueError(f"No numeric rows in archive member {member}")
    widths = {len(row) for row in rows}
    if len(widths) != 1:
        raise ValueError(f"Inconsistent column count in archive member {member}")
    return np.asarray(rows, dtype=float)


def _read_camera_frames(zf: zipfile.ZipFile) -> tuple[np.ndarray, list[str], str]:
    members = zf.namelist()
    csv_member = next((name for name in members if name.endswith("mav0/cam0/data.csv")), None)
    if csv_member is None:
        raise FileNotFoundError("EuRoC archive has no mav0/cam0/data.csv")
    timestamps, filenames = [], []
    with zf.open(csv_member) as binary:
        reader = csv.DictReader(io.TextIOWrapper(binary, encoding="utf-8"))
        for row in reader:
            row = {key.strip(): value.strip() for key, value in row.items() if key is not None}
            timestamp_key = next((key for key in row if key.startswith("#timestamp")), None)
            if timestamp_key is None or not row.get("filename"):
                raise ValueError(f"Unexpected camera CSV columns in {csv_member}")
            timestamps.append(float(row[timestamp_key]) * 1e-9)
            filenames.append(row["filename"])
    if not timestamps:
        raise ValueError(f"No camera frames in archive member {csv_member}")
    return np.asarray(timestamps), filenames, csv_member.rsplit("data.csv", 1)[0] + "data/"


def _read_ground_truth(zf: zipfile.ZipFile) -> tuple[np.ndarray, np.ndarray]:
    member = next(
        (name for name in zf.namelist() if name.endswith("state_groundtruth_estimate0/data.csv")),
        None,
    )
    if member is None:
        raise FileNotFoundError("EuRoC archive has no state_groundtruth_estimate0/data.csv")
    data = _read_numeric_csv(zf, member)
    if data.shape[1] < 8:
        raise ValueError(f"Ground truth needs timestamp and pose columns: {member}")
    order = np.argsort(data[:, 0], kind="stable")
    data = data[order]
    _, first = np.unique(data[:, 0], return_index=True)
    data = data[first]
    t = data[:, 0] * 1e-9
    q_xyzw = data[:, [5, 6, 7, 4]]
    return t, q_xyzw


def _interp(t_source: np.ndarray, values: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    result = np.interp(t_query, t_source, values)
    result[(t_query < t_source[0]) | (t_query > t_source[-1])] = np.nan
    return result


def _smooth_vectors(values: np.ndarray, window: int = 11) -> np.ndarray:
    n = len(values)
    width = min(window, n if n % 2 else n - 1)
    if width < 5:
        return values
    return savgol_filter(values, width, polyorder=2, axis=0, mode="interp")


def gt_motion_signals(
    t_gt: np.ndarray,
    q_xyzw: np.ndarray,
    t_camera: np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive translation-independent GT rotation signals at camera times."""
    rotations = Rotation.from_quat(q_xyzw)
    dt = np.diff(t_gt)
    if not len(dt) or np.any(dt <= 0):
        raise ValueError("Ground-truth timestamps must be strictly increasing")

    delta_world = rotations[1:] * rotations[:-1].inv()
    t_mid = (t_gt[1:] + t_gt[:-1]) * 0.5
    omega_world = delta_world.as_rotvec() / dt[:, None]
    omega_world = _smooth_vectors(omega_world)
    angular_acceleration = np.gradient(omega_world, t_mid, axis=0)

    angular_speed_dps = np.degrees(np.linalg.norm(omega_world, axis=1))
    angular_acceleration_norm = np.linalg.norm(angular_acceleration, axis=1)

    rotation_camera = _interp(t_mid, angular_speed_dps, t_camera)
    alpha_camera = _interp(t_mid, angular_acceleration_norm, t_camera)
    return {
        "rotation": rotation_camera,
        "angular_acceleration": alpha_camera,
    }


def _image_signals(zf: zipfile.ZipFile, image_dir: str, filenames: list[str]) -> dict[str, np.ndarray]:
    brightness = np.full(len(filenames), np.nan)
    sharpness = np.full(len(filenames), np.nan)
    for i, filename in enumerate(filenames):
        member = image_dir + filename
        try:
            pixels = np.asarray(Image.open(io.BytesIO(zf.read(member))).convert("L"), dtype=np.float32)
        except KeyError as exc:
            raise FileNotFoundError(f"Image {member} is missing from the EuRoC archive") from exc
        brightness[i] = float(pixels.mean(dtype=np.float64))
        laplacian = convolve(pixels, LAPLACIAN, mode="reflect")
        sharpness[i] = float(np.var(laplacian, dtype=np.float64))
        if (i + 1) % 500 == 0:
            print(f"  image signals: {i + 1}/{len(filenames)} frames")
    return {"brightness": brightness, "blur": sharpness}


def _run_pose_files(sequence_dir: Path):
    for run_dir in sorted(sequence_dir.glob("run_*")):
        path = run_dir / "out" / "poses_per_image.csv"
        if not path.is_file():
            path = run_dir / "poses_per_image.csv"
        if path.is_file():
            yield run_dir.name, path


def _load_inliers(sequence_dir: Path, n_frames: int) -> dict[str, np.ndarray]:
    result = {}
    for run, path in _run_pose_files(sequence_dir):
        values = np.full(n_frames, np.nan)
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                frame = int(row["frame_idx"])
                if 0 <= frame < n_frames and row.get("n_inliers"):
                    try:
                        value = float(row["n_inliers"])
                    except ValueError:
                        continue
                    if math.isfinite(value):
                        values[frame] = value
        result[run] = values
    return result


def _orb_motion_signals(
    timestamps: np.ndarray,
    q_xyzw: np.ndarray,
    pose_valid: np.ndarray,
    map_ids: np.ndarray,
) -> dict[str, np.ndarray]:
    """Derive ORB-SLAM angular motion, omitting invalid-frame and map-change gaps."""
    n_frames = len(timestamps)
    omega = np.full((n_frames, 3), np.nan)
    t_mid = np.full(n_frames, np.nan)
    for frame in range(1, n_frames):
        if not (pose_valid[frame - 1] and pose_valid[frame]):
            continue
        if map_ids[frame - 1] != map_ids[frame]:
            continue
        dt = timestamps[frame] - timestamps[frame - 1]
        if not np.isfinite(dt) or dt <= 0:
            continue
        previous = Rotation.from_quat(q_xyzw[frame - 1])
        current = Rotation.from_quat(q_xyzw[frame])
        omega[frame] = ((current * previous.inv()).as_rotvec()) / dt
        t_mid[frame] = (timestamps[frame - 1] + timestamps[frame]) * 0.5

    angular_speed = np.degrees(np.linalg.norm(omega, axis=1))
    angular_acceleration = np.full(n_frames, np.nan)
    valid_samples = np.flatnonzero(np.isfinite(angular_speed))
    if valid_samples.size:
        groups = np.split(valid_samples, np.flatnonzero(np.diff(valid_samples) > 1) + 1)
        for group in groups:
            if len(group) >= 2:
                alpha = np.gradient(omega[group], t_mid[group], axis=0)
                angular_acceleration[group] = np.linalg.norm(alpha, axis=1)
    return {
        "orb_rotation": angular_speed,
        "orb_angular_acceleration": angular_acceleration,
    }


def _load_orb_motion(sequence_dir: Path, n_frames: int) -> dict[str, dict[str, np.ndarray]]:
    result = {}
    for run, path in _run_pose_files(sequence_dir):
        timestamps = np.full(n_frames, np.nan)
        q_xyzw = np.full((n_frames, 4), np.nan)
        pose_valid = np.zeros(n_frames, dtype=bool)
        map_ids = np.full(n_frames, -1, dtype=int)
        with path.open(newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            for row in reader:
                frame = int(row["frame_idx"])
                if not 0 <= frame < n_frames or row.get("pose_valid") != "1":
                    continue
                try:
                    timestamps[frame] = float(row["timestamp"])
                    q_xyzw[frame] = [float(row[key]) for key in ("qx", "qy", "qz", "qw")]
                    map_ids[frame] = int(row["map_id"])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid ORB-SLAM pose in {path} at frame {frame}") from exc
                if not np.isfinite(timestamps[frame]) or not np.isfinite(q_xyzw[frame]).all():
                    raise ValueError(f"Non-finite ORB-SLAM pose in {path} at frame {frame}")
                pose_valid[frame] = True
        result[run] = _orb_motion_signals(timestamps, q_xyzw, pose_valid, map_ids)
    return result


def _median_filter(values: np.ndarray, width: int = MEDIAN_WIDTH) -> np.ndarray:
    out = np.full(values.shape, np.nan)
    radius = width // 2
    for i in range(len(values)):
        window = values[max(0, i - radius) : min(len(values), i + radius + 1)]
        finite = window[np.isfinite(window)]
        if finite.size:
            out[i] = np.median(finite)
    return out


def _median_filter_segments(values: np.ndarray, width: int = MEDIAN_WIDTH) -> np.ndarray:
    filtered = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values))
    if not valid.size:
        return filtered
    groups = np.split(valid, np.flatnonzero(np.diff(valid) > 1) + 1)
    for group in groups:
        filtered[group] = _median_filter(values[group], width)
    return filtered


def _parse_run_frames(value: str) -> dict[str, int]:
    result = {}
    for entry in value.split(";"):
        run, sep, frame = entry.strip().partition(":")
        if sep and frame.strip().isdigit():
            result[run.strip()] = int(frame)
    return result


def _robust_scale(baseline: np.ndarray, floor: float) -> float:
    median = float(np.median(baseline))
    mad = float(np.median(np.abs(baseline - median)))
    return max(1.4826 * mad, floor)


def _candidate_for_event(
    event: dict,
    signals: dict,
    inliers: dict,
    orb_motion: dict | None = None,
) -> dict:
    starts = _parse_run_frames(event.get("bad_start_by_run", ""))
    candidates = []
    n = len(signals["brightness"])
    orb_motion = orb_motion or {}
    settings = [
        ("brightness", "absolute", 1.0, "Brightness"),
        ("rotation", "high", 1.0, "GT pure rotation"),
        ("orb_rotation", "high", 1.0, "ORB-SLAM3 pure rotation"),
        ("angular_acceleration", "high", 0.1, "GT angular acceleration"),
        ("orb_angular_acceleration", "high", 0.1, "ORB-SLAM3 angular acceleration"),
        ("blur", "low", 1.0, "Image sharpness"),
    ]
    for run, start in starts.items():
        left, right = max(0, start - 10), min(n, start + 1)
        base_left, base_right = max(0, start - 35), max(0, start - 10)
        for metric, direction, floor, label in settings:
            values = signals.get(metric)
            if values is None:
                values = orb_motion.get(run, {}).get(metric)
            if values is None:
                continue
            baseline_values = values[base_left:base_right]
            window_values = values[left:right]
            if np.isfinite(baseline_values).sum() < 5 or not np.isfinite(window_values).any():
                continue
            baseline_values = baseline_values[np.isfinite(baseline_values)]
            center = float(np.median(baseline_values))
            scale = _robust_scale(baseline_values, floor)
            indices = np.arange(left, right)
            valid = np.isfinite(window_values)
            indices, window_values = indices[valid], window_values[valid]
            if direction == "absolute":
                deviations = np.abs(window_values - center)
            elif direction == "high":
                deviations = window_values - center
            else:
                deviations = center - window_values
            best = int(np.argmax(deviations))
            difference = float(deviations[best])
            score = difference / scale
            candidates.append(
                {
                    "signal": metric,
                    "run": run,
                    "frame": int(indices[best]),
                    "value": float(window_values[best]),
                    "baseline": center,
                    "score": score,
                    "label": label,
                }
            )

        run_values = inliers.get(run)
        if run_values is not None:
            values = run_values
            baseline_values = values[base_left:base_right]
            window_values = values[left:right]
            if np.isfinite(baseline_values).sum() >= 5 and np.isfinite(window_values).any():
                baseline_values = baseline_values[np.isfinite(baseline_values)]
                center = float(np.median(baseline_values))
                scale = _robust_scale(baseline_values, max(1.0, abs(center) * 0.02))
                indices = np.arange(left, right)
                valid = np.isfinite(window_values)
                indices, window_values = indices[valid], window_values[valid]
                best = int(np.argmin(window_values))
                difference = center - float(window_values[best])
                candidates.append(
                    {
                        "signal": "inliers",
                        "run": run,
                        "frame": int(indices[best]),
                        "value": float(window_values[best]),
                        "baseline": center,
                        "score": difference / scale,
                        "label": f"ORB inliers / {run}",
                    }
                )
    if not candidates:
        return {}
    candidate = max(candidates, key=lambda item: item["score"])
    if candidate["score"] < OUTSTANDING_Z:
        return {}
    return candidate


def _event_code(event_id: str) -> str:
    return event_id.rsplit("-", 1)[-1]


def _plot_sequence(
    sequence: str,
    x: np.ndarray,
    signals: dict,
    inliers: dict,
    orb_motion: dict,
    events: list[dict],
    output: Path,
):
    plt = _mpl()
    panels = list(PANEL_INFO)
    fig, axes = plt.subplots(
        len(panels),
        1,
        figsize=(15, 16),
        sharex=True,
        gridspec_kw={"hspace": 0.35},
    )
    fig.subplots_adjust(left=0.16, right=0.99, top=0.91, bottom=0.08)
    axes_by_name = dict(zip(panels, axes))
    filtered = {name: _median_filter(values) for name, values in signals.items()}
    filtered_inliers = {run: _median_filter(values) for run, values in inliers.items()}
    filtered_orb_motion = {
        run: {name: _median_filter_segments(values) for name, values in metrics.items()}
        for run, metrics in orb_motion.items()
    }

    for ax, name in zip(axes, panels):
        title, color = PANEL_INFO[name]
        if name in ("inliers", "orb_rotation", "orb_angular_acceleration"):
            for run in sorted(inliers if name == "inliers" else orb_motion):
                values = filtered_inliers[run] if name == "inliers" else filtered_orb_motion[run][name]
                ax.plot(x, values, lw=0.8, alpha=0.85, label=run)
            ax.legend(loc="upper right", fontsize=7, ncol=5, frameon=False)
        else:
            ax.plot(x, filtered[name], color=color, lw=0.85)
        ax.set_ylabel(title, fontsize=8)
        ax.grid(color="#e7e7e7", lw=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for row in events:
        start, end = int(row["video_start_frame"]), int(row["video_end_frame"])
        for ax in axes:
            ax.axvspan(start - 0.5, end + 0.5, color="#f4a261", alpha=0.12, lw=0)
        code = _event_code(row["event_id"])
        axes[0].text(start, 0.98, code, transform=axes[0].get_xaxis_transform(),
                     fontsize=7, color="#9a4f00", va="top")
        bad_starts = _parse_run_frames(row.get("bad_start_by_run", ""))
        bad_ends = _parse_run_frames(row.get("bad_end_by_run", ""))
        for run, bad_start in bad_starts.items():
            bad_end = bad_ends.get(run, bad_start)
            for ax in axes:
                ax.axvspan(bad_start - 0.5, bad_end + 0.5, color="#e15759", alpha=0.10, lw=0)

        candidate = row.get("_candidate", {})
        if candidate:
            ax = axes_by_name[candidate["signal"]]
            frame, value = candidate["frame"], candidate["value"]
            span = np.nanmax(ax.get_ylim()) - np.nanmin(ax.get_ylim())
            underline_y = value - 0.025 * span
            ax.plot([frame - 2, frame + 2], [underline_y, underline_y], color="#d62728", lw=2.0,
                    solid_capstyle="round", zorder=5)
            ax.scatter([frame], [value], marker="*", s=42, color="#d62728", zorder=6)
            ax.annotate(
                f'{code}/{candidate["run"]}',
                xy=(frame, value),
                xytext=(3, 5),
                textcoords="offset points",
                color="#a11",
                fontsize=7,
                fontweight="bold",
            )

    fig.suptitle(
        f"{sequence}: tracking-loss signals (GT + ORB-SLAM3 motion, no IMU)",
        x=0.01,
        ha="left",
        fontsize=12,
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.955,
        "5-frame centered median. Orange = extracted video; red = logged LOST / RECENTLY_LOST. "
        "\nStar + underline = strongest pre-loss anomaly (>2.5 robust sigma), through the first bad frame; "
        "not proof of cause. ORB-SLAM3 motion uses consecutive valid poses within one map; gaps are omitted.",
        fontsize=8,
        color="#555555",
    )
    axes[-1].set_xlabel("EuRoC cam0 frame index (20 fps)")
    axes[-1].set_xlim(x[0], x[-1])
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)


def _sequence_data(archive: Path, sequence_dir: Path):
    with zipfile.ZipFile(archive) as zf:
        t_camera, filenames, image_dir = _read_camera_frames(zf)
        t_gt, q_xyzw = _read_ground_truth(zf)
        signals = _image_signals(zf, image_dir, filenames)
    signals.update(gt_motion_signals(t_gt, q_xyzw, t_camera))
    inliers = _load_inliers(sequence_dir, len(t_camera))
    if not inliers:
        raise FileNotFoundError(f"No run */poses_per_image.csv files for {sequence_dir}")
    orb_motion = _load_orb_motion(sequence_dir, len(t_camera))
    return t_camera, signals, inliers, orb_motion


def _write_index(path: Path, rows: list[dict], candidates: dict[str, dict]):
    fieldnames = [key for key in rows[0] if not key.startswith("_")] if rows else []
    for name in NEW_INDEX_FIELDS:
        if name not in fieldnames:
            fieldnames.append(name)
    for row in rows:
        event_id = row["event_id"]
        if event_id not in candidates:
            for name in NEW_INDEX_FIELDS:
                row.setdefault(name, "")
            continue
        candidate = candidates[event_id]
        row["candidate_signal"] = candidate.get("label", "no standout")
        row["candidate_run"] = candidate.get("run", "")
        row["candidate_frame"] = candidate.get("frame", "")
        row["candidate_value"] = f'{candidate["value"]:.6g}' if candidate else ""
        row["candidate_baseline"] = f'{candidate["baseline"]:.6g}' if candidate else ""
        row["candidate_robust_z"] = f'{candidate["score"]:.3f}' if candidate else ""
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    repo = Path(__file__).resolve().parents[1]
    default_results = repo / "results" / "orbslam3" / "euroc"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=default_results)
    parser.add_argument("--dataset-root", type=Path, default=repo.parents[1] / "EuRoC")
    parser.add_argument("--index", type=Path, default=None)
    parser.add_argument("--sequence", nargs="*", default=None)
    args = parser.parse_args(argv)
    index = args.index or args.results_root / "tracking_loss_review" / "event_video_index.csv"
    with index.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    selected = set(args.sequence) if args.sequence else {row["sequence"] for row in rows}
    unknown = selected - {row["sequence"] for row in rows}
    if unknown:
        raise ValueError(f"Sequences not present in the event index: {', '.join(sorted(unknown))}")

    candidates = {}
    for sequence in sorted(selected):
        room = ROOMS.get(sequence.split("_", 1)[0])
        if room is None:
            raise ValueError(f"Unrecognized EuRoC sequence name: {sequence}")
        archive = args.dataset_root / room / sequence / f"{sequence}.zip"
        if not archive.is_file():
            raise FileNotFoundError(f"EuRoC archive not found: {archive}")
        sequence_dir = args.results_root / sequence
        print(f"{sequence}: reading GT and cam0 images from {archive}")
        t_camera, raw_signals, inliers, orb_motion = _sequence_data(archive, sequence_dir)
        filtered_signals = {name: _median_filter(raw_signals[name]) for name in raw_signals}
        filtered_inliers = {run: _median_filter(values) for run, values in inliers.items()}
        filtered_orb_motion = {
            run: {name: _median_filter_segments(values) for name, values in metrics.items()}
            for run, metrics in orb_motion.items()
        }
        sequence_events = [row for row in rows if row["sequence"] == sequence]
        for event in sequence_events:
            candidate = _candidate_for_event(
                event, filtered_signals, filtered_inliers, filtered_orb_motion
            )
            event["_candidate"] = candidate
            candidates[event["event_id"]] = candidate
        output = (
            args.results_root
            / "tracking_loss_review"
            / "metric_plots"
            / sequence
            / "filtered_metrics.png"
        )
        _plot_sequence(
            sequence,
            np.arange(len(t_camera)),
            raw_signals,
            inliers,
            orb_motion,
            sequence_events,
            output,
        )
        print(f"  wrote {output}; {len(sequence_events)} event(s)")

    _write_index(index, rows, candidates)
    print(f"Updated event annotations in {index}")


if __name__ == "__main__":
    main()
