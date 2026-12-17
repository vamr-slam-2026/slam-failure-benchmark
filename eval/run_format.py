"""Run-folder format shared by all systems, with ORB-SLAM3 (vamr mono_tum) as the template.

Standard library + numpy only: the DPVO / MASt3R-SLAM runners import it inside their own
environments. The evaluation (eval/runs/) and the format check (eval/check_format.py) use the
same constants, so writer, loader and check cannot drift apart.

Files of one run (names, columns, number formats as mono_tum writes them):
    poses_per_image.csv   one row per processed image: FRAME_COLUMNS, then system extra columns
    traj_final.txt        final pose of every frame with an estimate, TUM, end of run
    traj_online.txt       pose of each frame as estimated at that frame (pose_valid rows), TUM
    traj_kf.txt           final keyframe poses, TUM
    traj_final_maps.csv, traj_kf_maps.csv   'timestamp,map_id' for the two files above
    KeyFrameTrajectory.txt     keyframes, TUM with 6/7 decimals (ORB-SLAM3's own saver)
    FrameTrajectory_euroc.txt  frames of traj_final, timestamp in ns (ORB-SLAM3's own saver)
    meta.json             META_KEYS, then a "system_specific" block
    status.txt            written by jobs/scripts/run_one.sh for every system
Optional, ORB-SLAM3 with mono_tum --refine (a-posteriori refinement of every frame against the final
map, after the run; without the flag the files above are unchanged):
    traj_refined.txt, traj_refined_maps.csv   refined poses (refine_status ok/one_sided/cross_map), TUM
    poses_per_image.csv   REFINE_COLUMNS appended after all other columns
    meta.json             a "refinement" block (settings, counts per status, checksums of the files above)
Poses are camera-to-world, 'tx ty tz qx qy qz qw', timestamps in seconds as in rgb.txt.

Run folder: results/<system>/<dataset>/<sequence>/run_<n>/ (or <sequence>/ without RUN_ID):
    out/      raw output of the run: everything the system and jobs/scripts/run_one.sh write (the files
              above, status.txt, stdout.log / log.txt, traj.txt, ...); see raw_dir()
    eval/ ... derived outputs (post-processing, comparisons), regenerated from out/
Tools take the run folder (run_<n>/) and read the raw files from run_<n>/out/.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

OUT_DIR = "out"                      # raw output of a run: <run folder>/out/
# derived files that stay in the run folder (everything else of an old-layout run is raw output)
DERIVED_IN_RUN_DIR = {"eval", "comp", OUT_DIR, "results.json", "errors_per_image.csv", "timeline.csv"}


def raw_dir(run_dir) -> Path:
    """<run_dir>/out/: where the raw output of a run lives. Given the out/ folder itself, returns it.
    Raises for a run folder in the old layout (raw files directly in it)."""
    run_dir = Path(run_dir)
    if run_dir.name == OUT_DIR:
        return run_dir
    raw = run_dir / OUT_DIR
    if not raw.exists() and any((run_dir / f).exists() for f in ("poses_per_image.csv", "status.txt", "traj.txt")):
        raise FileNotFoundError(f"{run_dir}: raw files directly in the run folder (old layout); move them into "
                                f"{OUT_DIR}/ with: python scripts/migrate_run_layout.py {run_dir}")
    return raw


def run_root(path) -> Path:
    """The run folder for a run folder or its out/ folder."""
    path = Path(path)
    return path.parent if path.name == OUT_DIR else path

FRAME_COLUMNS = ["frame_idx", "image_file", "timestamp", "state", "map_id", "pose_valid", "tx", "ty", "tz",
                 "qx", "qy", "qz", "qw", "is_keyframe", "n_features", "n_matches", "n_inliers", "f2f_method",
                 "n_matches_f2f", "n_inliers_f2f", "track_time_ms", "events"]
POSE_COLUMNS = ["tx", "ty", "tz", "qx", "qy", "qz", "qw"]

# ORB-SLAM3 tracking states. Other systems map onto the four in TRACKING_STATES and keep their
# own state in an extra column.
STATES = ["SYSTEM_NOT_READY", "NO_IMAGES_YET", "NOT_INITIALIZED", "OK", "RECENTLY_LOST", "LOST", "OK_KLT"]
TRACKING_STATES = ["NOT_INITIALIZED", "OK", "RECENTLY_LOST", "LOST"]

# Events derived from the state sequence (same rule for every system, see state_events) and
# events counted by the system. Detail after ':' (count or 'a-b' frame pair), joined with ';'.
STATE_EVENTS = ["init_done", "recently_lost", "tracking_lost", "relocalized", "new_map"]
COUNTED_EVENTS = ["loop_closure", "map_merge", "reset"]
SYSTEM_EVENTS = {
    "orbslam3": [],
    "dpvo": ["global_ba"],
    "mast3r": ["reloc_attempt", "reloc_failed", "global_opt"],
    "droid": [],
}
# Systems whose internals are logged. DROID-SLAM only has its final trajectory (traj.txt), turned
# into this format by eval/runs/adapt_droid.py: no state, no online pose, no keyframes.
INSTRUMENTED = {"orbslam3", "dpvo", "mast3r"}

# Documented extra columns of poses_per_image.csv, after FRAME_COLUMNS, in this order.
SYSTEM_EXTRA_COLUMNS = {
    "orbslam3": [],
    "dpvo": ["motion_probe", "motion_mag", "conf_median", "conf_mean", "n_edges", "ref_frame_idx", "gauge_id"],
    "mast3r": ["raw_mode", "try_reloc", "ref_kf_id", "ref_frame_idx", "match_frac", "kf_overlap", "mean_C",
               "mean_Q", "track_iters", "final_cost", "cholesky_failed", "backend_wait_ms", "sim3_scale"],
    "droid": [],
}
# Columns appended to poses_per_image.csv by mono_tum --refine, in this order (after any extra column).
REFINE_COLUMNS = ["tx_refined", "ty_refined", "tz_refined", "qx_refined", "qy_refined", "qz_refined", "qw_refined",
                  "refined_map_id", "refine_status", "refine_n_matches", "refine_n_inliers", "refine_reproj_rmse_px",
                  "refine_delta_trans", "refine_delta_rot_deg"]
REFINE_STATUSES = ["ok", "one_sided", "cross_map", "failed", "skipped"]
REFINED_OK = ["ok", "one_sided", "cross_map"]      # statuses with a refined pose (in traj_refined.txt)
REFINE_FILES = ["traj_refined.txt", "traj_refined_maps.csv"]

# Extra files a system writes besides RUN_FILES.
SYSTEM_EXTRA_FILES = {"orbslam3": [], "dpvo": ["loop_closures.csv", "gauge_log.csv"],
                      "mast3r": ["loop_closures.csv", "T_CkCf.csv", "traj_kf_scale.csv"], "droid": []}

# DPV-SLAM gauge_log.csv: one row per PatchGraph.normalize() (fork instrumentation). gauge_id k: the
# change from gauge k-1 to k, t <- scale * t, then T_cw <- T_cw * A^-1 (A = a_*, world->camera, after the
# scaling). phase: update (during the frame loop) or terminate. poses_per_image.csv gauge_id: the gauge of
# the online pose; the final trajectory is in gauge meta.json system_specific.gauge.final_gauge_id.
GAUGE_LOG_COLUMNS = ["gauge_id", "frame_idx", "timestamp", "n_keyframes", "scale",
                     "a_tx", "a_ty", "a_tz", "a_qx", "a_qy", "a_qz", "a_qw", "phase"]

META_KEYS = ["program", "argv", "vocabulary", "settings", "sequence_dir", "timestamps", "viewer", "hostname",
             "start_time", "end_time", "runtime_s", "n_images", "n_valid_poses", "n_keyframes_created",
             "n_maps_created", "n_maps_final", "n_loop_closures", "n_map_merges", "n_resets",
             "track_time_median_ms", "track_time_mean_ms"]
# added by run_one.sh after the run
META_RUN_KEYS = ["dataset", "sequence", "system_commit", "bench_commit", "slurm_job_id", "run_id",
                 "settings_sha256"]
# hardware and input setup, added by run_one.sh after the run (runs made before 2026-12-08 do not
# have them, so the format check accepts a reference without them). input_*: image size and
# intrinsics actually fed to the system; undistorted: the images the system works on are undistorted
# (version 2: by prepare_sequence.py; version 3: by the system or its wrapper; ORB-SLAM3 false, it undistorts
# keypoints only); calibrated: the system uses the intrinsics (MASt3R-SLAM: use_calib).
META_SETUP_KEYS = ["gpu_model", "cpu_model", "n_threads", "input_width", "input_height", "input_fx", "input_fy",
                   "input_cx", "input_cy", "undistorted", "calibrated", "calib_sha256", "frames_sha256",
                   "undistortion_version"]
# version 3 (raw distorted input) adds: camera_model (camera.json model), undistortion (system: the system
# undistorts with its own model; wrapper: eval/prep/fisheye.py before the system, native-equivalent; none:
# pinhole input) and, for wrapper, wrapper_undistortion (target K, fx/fy, FOV). Optional for older runs.
META_SETUP_KEYS_V3 = ["camera_model", "undistortion", "wrapper_undistortion"]
# undistortion_version: prepare_sequence.py UNDISTORTION_VERSION of the prepared input (meta.yaml); runs whose
# meta.json has no such key were made on version-1 input (optimal new K, alpha / balance 0)
UNDISTORTION_VERSION_DEFAULT = 1

TRAJ_FILES = ["traj_final.txt", "traj_online.txt", "traj_kf.txt", "traj_final_maps.csv", "traj_kf_maps.csv",
              "KeyFrameTrajectory.txt", "FrameTrajectory_euroc.txt"]
RUN_FILES = ["poses_per_image.csv", "meta.json", *TRAJ_FILES]


def sha256_file(path, chunk: int = 1 << 20) -> str:
    """sha256 of a file, read in chunks (model checkpoints of several GB)."""
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def state_events(states: list[str], map_ids: list[int], prev_state: str = "NO_IMAGES_YET") -> list[list[str]]:
    """State-derived events per row, as mono_tum defines them."""
    out, prev_s, prev_m = [], prev_state, None
    for i, (s, m) in enumerate(zip(states, map_ids)):
        ev = []
        if s == "OK" and prev_s in ("NOT_INITIALIZED", "NO_IMAGES_YET"):
            ev.append("init_done")
        if s == "RECENTLY_LOST" and prev_s != "RECENTLY_LOST":
            ev.append("recently_lost")
        if s == "LOST" and prev_s in ("OK", "OK_KLT", "RECENTLY_LOST"):
            ev.append("tracking_lost")
        if s == "OK" and prev_s in ("RECENTLY_LOST", "LOST") and m == prev_m:
            ev.append("relocalized")
        if i > 0 and m != prev_m:
            ev.append(f"new_map:{prev_m}->{m}")
        out.append(ev)
        prev_s, prev_m = s, m
    return out


# --------------------------------------------------------------------------- number formats
def _num(v, fmt: str) -> str:
    """'' for None (count not applicable), 'nan' for NaN, else formatted."""
    if v is None:
        return ""
    v = float(v)
    return "nan" if not math.isfinite(v) else format(v, fmt)


def _int(v) -> str:
    if v is None:
        return ""
    if isinstance(v, float) and not math.isfinite(v):
        return ""
    return str(int(v))


def tum_line(t: float, p, decimals: int = 9) -> str:
    return f"{t:.9f} " + " ".join(f"{float(x):.{decimals}f}" for x in p)


def write_tum(path: Path, rows) -> None:
    """rows: iterable of (timestamp, (tx ty tz qx qy qz qw))."""
    with open(path, "w") as f:
        for t, p in rows:
            f.write(tum_line(t, p) + "\n")


def write_maps(path: Path, rows) -> None:
    with open(path, "w") as f:
        f.write("timestamp,map_id\n")
        for t, m in rows:
            f.write(f"{t:.9f},{int(m)}\n")


def normalize_quat(p) -> np.ndarray:
    p = np.asarray(p, float).copy()
    p[3:] /= np.linalg.norm(p[3:])
    return p


class RunWriter:
    """Collects per-frame rows and end-of-run trajectories, writes the run folder.

    frames: list of (timestamp text, image file) of the ORIGINAL image list (rgb.txt), so
    frame_idx always refers to it, whatever stride the system used.
    """

    def __init__(self, out_dir, frames: list[tuple[str, str]], system: str, extra_columns: list[str]):
        if system not in SYSTEM_EVENTS:
            raise ValueError(f"unknown system {system}")
        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.frames = frames
        self.system = system
        self.extra = list(extra_columns)
        self.rows: dict[int, dict] = {}

    # ---- per frame
    def add_frame(self, frame_idx: int, state: str, pose_valid: bool, pose=None, is_keyframe: bool = False,
                  track_time_ms: float = float("nan"), events: list[str] | None = None, map_id: int = 0,
                  counts: dict | None = None, extra: dict | None = None) -> dict:
        if state not in STATES and not (state == "" and self.system not in INSTRUMENTED):
            raise ValueError(f"unknown state {state}")
        if frame_idx in self.rows:
            raise ValueError(f"frame {frame_idx} added twice")
        row = {"frame_idx": int(frame_idx), "state": state, "map_id": int(map_id), "pose_valid": bool(pose_valid),
               "pose": normalize_quat(pose) if pose_valid else None, "is_keyframe": bool(is_keyframe),
               "track_time_ms": track_time_ms, "events": list(events or []), "counts": dict(counts or {}),
               "extra": dict(extra or {})}
        unknown = set(row["extra"]) - set(self.extra)
        if unknown:
            raise ValueError(f"extra columns not declared: {sorted(unknown)}")
        self.rows[frame_idx] = row
        return row

    def row(self, frame_idx: int) -> dict:
        return self.rows[frame_idx]

    def processed(self) -> list[int]:
        return sorted(self.rows)

    def add_state_events(self) -> None:
        """Prepend the state-derived events (init_done, ...) in front of the system's own events."""
        idx = self.processed()
        ev = state_events([self.rows[i]["state"] for i in idx], [self.rows[i]["map_id"] for i in idx])
        for i, e in zip(idx, ev):
            self.rows[i]["events"] = e + [x for x in self.rows[i]["events"] if x.split(":")[0] not in STATE_EVENTS]

    # ---- files
    def write_frames(self) -> Path:
        p = self.out / "poses_per_image.csv"
        with open(p, "w") as f:
            f.write(",".join(FRAME_COLUMNS + self.extra) + "\n")
            for i in self.processed():
                r = self.rows[i]
                ts, img = self.frames[i]
                c = r["counts"]
                pose = r["pose"] if r["pose_valid"] else [float("nan")] * 7
                cells = [str(i), img, ts, r["state"], str(r["map_id"]), "1" if r["pose_valid"] else "0",
                         *(_num(x, ".9f") for x in pose), "1" if r["is_keyframe"] else "0",
                         _int(c.get("n_features")), _int(c.get("n_matches")), _int(c.get("n_inliers")),
                         c.get("f2f_method") or "", _int(c.get("n_matches_f2f")), _int(c.get("n_inliers_f2f")),
                         _num(r["track_time_ms"], ".3f"), ";".join(r["events"])]
                for k in self.extra:
                    v = r["extra"].get(k)
                    if isinstance(v, (bool, np.bool_)):
                        cells.append("1" if v else "0")
                    elif isinstance(v, (int, np.integer)):
                        cells.append(str(int(v)))
                    elif isinstance(v, (float, np.floating)):
                        cells.append(_num(v, ".6g"))
                    else:
                        cells.append("" if v is None else str(v).replace(",", " "))
                f.write(",".join(cells) + "\n")
        return p

    def write_trajectories(self, final: dict[int, np.ndarray], kf: dict[int, np.ndarray]) -> None:
        """final / kf: frame_idx -> pose (tx ty tz qx qy qz qw), end of run. One map (map_id 0)."""
        t = {i: float(self.frames[i][0]) for i in range(len(self.frames))}
        fin = [(t[i], normalize_quat(final[i])) for i in sorted(final)]
        kfs = [(t[i], normalize_quat(kf[i])) for i in sorted(kf)]
        online = [(t[i], self.rows[i]["pose"]) for i in self.processed() if self.rows[i]["pose_valid"]]
        write_tum(self.out / "traj_final.txt", fin)
        write_tum(self.out / "traj_kf.txt", kfs)
        write_tum(self.out / "traj_online.txt", online)
        write_maps(self.out / "traj_final_maps.csv", [(ti, 0) for ti, _ in fin])
        write_maps(self.out / "traj_kf_maps.csv", [(ti, 0) for ti, _ in kfs])
        with open(self.out / "KeyFrameTrajectory.txt", "w") as f:       # SaveKeyFrameTrajectoryTUM
            for ti, p in kfs:
                f.write(f"{ti:.6f} " + " ".join(f"{x:.7f}" for x in p) + "\n")
        if fin:                                                          # SaveTrajectoryEuRoC (no file if empty)
            with open(self.out / "FrameTrajectory_euroc.txt", "w") as f:
                for ti, p in fin:
                    f.write(f"{ti * 1e9:.6f} " + " ".join(f"{x:.9f}" for x in p) + "\n")

    def write_meta(self, shared: dict, system_specific: dict) -> Path:
        """shared: values for META_KEYS (missing -> null). Keys outside META_KEYS are refused,
        so system information can only go into system_specific."""
        extra = set(shared) - set(META_KEYS)
        if extra:
            raise ValueError(f"not ORB-SLAM3 meta keys (put them in system_specific): {sorted(extra)}")
        m = {k: _json_clean(shared.get(k)) for k in META_KEYS}
        m["system_specific"] = _json_clean(system_specific)
        p = self.out / "meta.json"
        p.write_text(json.dumps(m, indent=2) + "\n")
        return p

    def frame_totals(self) -> dict:
        """meta.json values that follow from the rows."""
        rows = [self.rows[i] for i in self.processed()]
        tt = np.array([r["track_time_ms"] for r in rows], float)
        tt = tt[np.isfinite(tt)]
        return {"n_images": len(rows), "n_valid_poses": sum(r["pose_valid"] for r in rows),
                "n_keyframes_created": sum(r["is_keyframe"] for r in rows),
                "track_time_median_ms": float(np.sort(tt)[len(tt) // 2]) if tt.size else None,
                "track_time_mean_ms": float(tt.mean()) if tt.size else None}


def _json_clean(o):
    if isinstance(o, dict):
        return {str(k): _json_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_clean(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, Path):
        return str(o)
    return o


def read_frame_list(prepared) -> list[tuple[str, str]]:
    """prepared/rgb.txt -> [(timestamp text, image file)], '#' lines skipped (as mono_tum)."""
    out = []
    for line in (Path(prepared) / "rgb.txt").read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            t, f = s.split()[:2]
            out.append((t, f))
    return out
