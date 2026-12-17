"""Run MASt3R-SLAM (vamr fork) on a prepared sequence and write the shared run format.

    python mast3r_run.py --prepared <prepared seq> --output_dir <run dir> --mast3r-dir systems/MASt3R-SLAM \
        [--config config/eval_calib.yaml] [--subsample N]

Runs the fork's main.py unchanged (headless, --vamr-log) with a dataset loader that reads
prepared/rgb.txt, then converts the raw records (raw/vamr_*.jsonl, see the fork's
mast3r_slam/vamr_log.py) into eval/run_format.py files: poses_per_image.csv,
traj_final/online/kf.txt, *_maps.csv, KeyFrameTrajectory.txt, FrameTrajectory_euroc.txt,
meta.json, plus T_CkCf.csv and loop_closures.csv.

Input: the raw distorted images of the prepared sequence. radtan: mast3r_calib.yaml carries the distortion and
MASt3R-SLAM undistorts itself (Intrinsics.from_calib: getOptimalNewCameraMatrix + remap, as its own EuRoC
loader). equidistant (fisheye, no MASt3R model): read_img remaps with eval/prep/fisheye.py (target K = original
K) and mast3r_calib.yaml holds K only, so MASt3R-SLAM then does its normal remap / resize on a pinhole image.

Mapping onto the ORB-SLAM3 format:
- state: first frame (INIT) NOT_INITIALIZED; TRACKING -> OK; the frame on which tracking fails
  (try_reloc) -> RECENTLY_LOST; frames in RELOC mode -> LOST, or OK when relocalisation succeeds
  on that frame (it then becomes a keyframe). Raw mode in the raw_mode column. State events
  (recently_lost, tracking_lost, relocalized, ...) follow the ORB-SLAM3 rules.
- pose_valid 0 where the frame keeps the previous pose (try_reloc, failed relocalisation, INIT).
- traj_final: keyframes use their final pose; other tracked frames final T_WC of their reference
  keyframe x the T_CkCf of tracking. All Sim(3) -> SE(3) with the fork's as_SE3.
- ORB-SLAM3 feature/match/inlier columns are empty: MASt3R has no sparse features; the matching
  quality is in match_frac / kf_overlap.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import shutil
import socket
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval.run_format import SYSTEM_EXTRA_COLUMNS, RunWriter, read_frame_list, sha256_file  # noqa: E402
from frames import read_rgb_list  # noqa: E402

EXTRA_COLUMNS = SYSTEM_EXTRA_COLUMNS["mast3r"]


def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(s) for s in p.read_text().splitlines() if s.strip()] if p.exists() else []


def run_mast3r(prepared: Path, raw: Path, config: str, mast3r_dir: Path, subsample: int | None,
               log: bool = True) -> dict:
    """main.py of the fork, unchanged, in this process. Returns the effective config."""
    os.chdir(mast3r_dir)                    # checkpoints/ and config/ are repo-relative
    sys.path.insert(0, str(mast3r_dir))
    import mast3r_slam.dataloader as dl
    from eval.prep import camera as camera_mod
    from eval.prep.fisheye import FisheyeUndistorter

    import yaml
    cam = camera_mod.load(prepared)
    calib = yaml.safe_load((prepared / "mast3r_calib.yaml").read_text())["calibration"]
    fisheye = None
    try:
        camera_mod.check_square_pixels(calib[:4], str(prepared / "mast3r_calib.yaml"))
        if cam["model"] == "equidistant":
            fisheye = FisheyeUndistorter(cam, str(prepared))       # asserts square pixels of the target K
            print(f"[mast3r_run] fisheye: undistorted by eval/prep/fisheye.py, target K {fisheye.K_target}, "
                  f"fx/fy {fisheye.fx_fy:.4f}, hfov {fisheye.hfov_deg:.1f} deg, vfov {fisheye.vfov_deg:.1f} deg")
    except ValueError as e:
        raise SystemExit(f"[mast3r_run] {e}")
    # radtan: the distortion goes to MASt3R-SLAM (it undistorts itself); pinhole / equidistant: K only
    expect = 4 + (len(cam["D"]) if cam["model"] == "radtan" else 0)
    if len(calib) != expect:
        raise SystemExit(f"{prepared / 'mast3r_calib.yaml'}: {len(calib)} values, camera.json ({cam['model']}) "
                         f"needs {expect}")

    class RGBListDataset(dl.MonocularDataset):
        def __init__(self, dataset_path):
            super().__init__()
            self.dataset_path = Path(dataset_path)
            ts, files = read_rgb_list(self.dataset_path)
            self.rgb_files = files
            self.timestamps = ts

        def read_img(self, idx):
            img = super().read_img(idx)
            return fisheye(img) if fisheye is not None else img

    dl.load_dataset = lambda path: RGBListDataset(path)  # main.py imports it by name at run time

    raw.mkdir(parents=True, exist_ok=True)
    cfg = str(Path(config).resolve())
    if subsample is not None:                # same config, only the subsample overridden
        cfg = str(raw / "config.yaml")
        Path(cfg).write_text(f"inherit: \"{Path(config).resolve()}\"\ndataset:\n  subsample: {subsample}\n")
    sys.argv = ["main.py", "--dataset", str(prepared), "--config", cfg, "--calib", str(prepared / "mast3r_calib.yaml"),
                "--no-viz", "--save-as", str(raw / "mast3r_logs")] + (["--vamr-log", str(raw)] if log else [])
    g = runpy.run_path(str(Path(mast3r_dir).resolve() / "main.py"), run_name="__main__")   # main.py's module globals after the run
    from mast3r_slam.config import config as eff
    setup = input_setup(g, prepared)
    setup.update(camera_model=cam["model"],
                 undistortion="wrapper" if fisheye else "system" if camera_mod.has_distortion(cam) else "none")
    if fisheye is not None:
        setup["wrapper_undistortion"] = fisheye.setup()
    return eff, setup


def input_setup(g: dict, prepared: Path) -> dict:
    """Image size and intrinsics MASt3R-SLAM actually works with (resized to img_size, K_frame)."""
    ds = g.get("dataset")
    out = {"width": g.get("w"), "height": g.get("h"), "fx": None, "fy": None, "cx": None, "cy": None,
           "undistorted": True, "calibrated": bool(g.get("use_calib")), "calib_file": str(prepared / "mast3r_calib.yaml")}
    intr = getattr(ds, "camera_intrinsics", None)
    if intr is not None:
        K = intr.K_frame
        out.update(fx=float(K[0, 0]), fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]))
    return out


def convert(out: Path, raw: Path, frames, subsample: int):
    import lietorch
    import numpy as np
    import torch
    from mast3r_slam.lietorch_utils import as_SE3

    def se3(sim3_data) -> np.ndarray:
        return as_SE3(lietorch.Sim3(torch.tensor(sim3_data, dtype=torch.float32).view(1, 8))).data.numpy().reshape(-1)

    recs = read_jsonl(raw / "vamr_frames.jsonl")
    back = read_jsonl(raw / "vamr_backend.jsonl")
    kfs = read_jsonl(raw / "vamr_keyframes.jsonl")
    kf_frame = {k["kf"]: k["frame_id"] * subsample for k in kfs}
    reloc = {b["frame_id"]: b for b in back if b["event"] == "reloc"}

    W = RunWriter(out, frames, "mast3r", EXTRA_COLUMNS)
    tck_rows, final = [], {}
    n_fail = n_reloc_ok = n_reloc = 0
    for r in recs:
        fidx = r["frame_id"] * subsample
        mode, tr = r["mode"], r.get("track") or {}
        is_kf, pose, events = False, None, []
        if mode == "INIT":
            state, is_kf = "NOT_INITIALIZED", True
        elif mode == "TRACKING":
            if r["try_reloc"]:
                state = "RECENTLY_LOST"
                n_fail += 1
            else:
                state, pose, is_kf = "OK", se3(r["T_WC"]), r["new_kf"]
        else:                                                  # RELOC
            n_reloc += 1
            events.append("reloc_attempt")
            ok = r["n_kf_after"] > r["n_kf_before"] and (reloc.get(r["frame_id"], {}).get("success", True))
            if ok:
                state, pose, is_kf = "OK", se3(r["new_kf_T_WC"]), True
                n_reloc_ok += 1
            else:
                state = "LOST"
                events.append("reloc_failed")
        ref_kf = tr.get("ref_kf_id") if mode == "TRACKING" else None
        extra = {"raw_mode": mode, "try_reloc": bool(r["try_reloc"]), "ref_kf_id": ref_kf,
                 "ref_frame_idx": kf_frame.get(ref_kf) if ref_kf is not None else None,
                 "backend_wait_ms": r["backend_wait_ms"],
                 "sim3_scale": float(r["T_WC"][7]) if pose is not None and mode == "TRACKING" else
                 (float(r["new_kf_T_WC"][7]) if pose is not None else None),
                 **{k: tr.get(k) for k in ("match_frac", "kf_overlap", "mean_C", "mean_Q", "track_iters",
                                           "final_cost", "cholesky_failed")}}
        W.add_frame(fidx, state, pose is not None, pose, is_keyframe=is_kf, track_time_ms=r["track_ms"],
                    events=events, extra=extra)
        # final pose of tracked non-keyframes: final reference keyframe x T_CkCf
        if state == "OK" and not is_kf and tr.get("T_CkCf") is not None:
            tck_rows.append((fidx, kf_frame.get(ref_kf, -1), tr["T_CkCf"]))
            k_final = next((k for k in kfs if k["kf"] == ref_kf), None)
            if k_final is not None:
                T = lietorch.Sim3(torch.tensor(k_final["T_WC"], dtype=torch.float32).view(1, 8)) * \
                    lietorch.Sim3(torch.tensor(tr["T_CkCf"], dtype=torch.float32).view(1, 8))
                final[fidx] = as_SE3(T).data.numpy().reshape(-1)

    kf_poses = {k["frame_id"] * subsample: se3(k["T_WC"]) for k in kfs}
    final.update(kf_poses)

    # backend events on the row of the frame that made the keyframe
    n_lc = n_opt = 0
    lc_rows = []
    for b in back:
        if b["event"] != "kf_opt":
            continue
        fidx = b["frame_id"] * subsample
        if fidx not in W.rows:
            continue
        n_opt += 1
        W.row(fidx)["events"].append("global_opt")
        added = [kf_frame[j] for j in b["lc_added"] if j in kf_frame]
        for j in added:
            lc_rows.append((j, fidx, fidx, len(b["lc_candidates"])))
        if added:
            n_lc += 1
            W.row(fidx)["events"].append(f"loop_closure:{min(added)}-{fidx}")
    for i in W.processed():                                     # same event order as ORB-SLAM3 rows
        ev = W.row(i)["events"]
        W.row(i)["events"] = [e for e in ev if e.startswith("loop_closure")] + \
                             [e for e in ev if not e.startswith("loop_closure")]
    W.add_state_events()
    W.write_frames()
    W.write_trajectories(final, kf_poses)
    with open(out / "traj_kf_scale.csv", "w") as f:        # Sim(3) scale of each final keyframe pose
        f.write("timestamp,sim3_scale\n")
        for k in sorted(kfs, key=lambda k: k["frame_id"]):
            f.write(f"{float(frames[k['frame_id'] * subsample][0]):.9f},{k['T_WC'][7]:.9g}\n")
    with open(out / "T_CkCf.csv", "w") as f:
        f.write("frame_idx,ref_frame_idx,tx,ty,tz,qx,qy,qz,qw,s\n")
        for fidx, ref, d in tck_rows:
            f.write(f"{fidx},{ref}," + ",".join(f"{x:.9g}" for x in d) + "\n")
    with open(out / "loop_closures.csv", "w") as f:
        f.write("frame_idx_old,frame_idx_new,added_at_frame_idx,n_candidates\n")
        for row in lc_rows:
            f.write(",".join(str(int(x)) for x in row) + "\n")
    rows = [W.row(i) for i in W.processed()]
    mf = np.array([x["extra"]["match_frac"] for x in rows if x["extra"]["match_frac"] is not None], float)
    mc = np.array([x["extra"]["mean_C"] for x in rows if x["extra"]["mean_C"] is not None], float)
    stats = {"n_tracking_failures": n_fail, "n_reloc_attempts": n_reloc, "n_reloc_successes": n_reloc_ok,
             "n_global_opt": n_opt, "n_loop_closure_candidates": sum(len(b["lc_candidates"]) for b in back
                                                                     if b["event"] == "kf_opt"),
             "match_frac_median": float(np.nanmedian(mf)) if mf.size else None,
             "match_frac_mean": float(np.nanmean(mf)) if mf.size else None,
             "mean_C_median": float(np.nanmedian(mc)) if mc.size else None,
             "mean_C_mean": float(np.nanmean(mc)) if mc.size else None,
             "n_keyframes_final": len(kf_poses)}
    return W, n_lc, stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--mast3r-dir", required=True, type=Path)
    ap.add_argument("--config", default="config/eval_calib.yaml")
    ap.add_argument("--subsample", type=int, default=None, help="default: the config's dataset.subsample")
    ap.add_argument("--keep-raw", action="store_true", help="keep raw/ (JSON lines, MASt3R's own outputs)")
    ap.add_argument("--reference", type=Path, default=None,
                    help="instead: run main.py without --vamr-log (works on the base commit) and copy MASt3R's own "
                         "keyframe trajectory to this file; use --mast3r-dir of the base commit")
    a = ap.parse_args(argv)

    prepared, out = a.prepared.resolve(), a.output_dir.resolve()
    mast3r_dir = a.mast3r_dir.resolve()
    raw = out / "raw"
    if raw.exists():
        shutil.rmtree(raw)
    t_start, wall0 = datetime.now(timezone.utc).astimezone(), time.time()
    import torch
    torch.cuda.reset_peak_memory_stats()
    if a.reference is not None:
        ref = a.reference if a.reference.is_absolute() else out / a.reference
        _ = run_mast3r(prepared, raw, a.config, mast3r_dir, a.subsample, log=False)
        ref.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(raw / "mast3r_logs" / f"{prepared.stem}.txt", ref)   # eval.save_traj: keyframes, TUM
        shutil.rmtree(raw, ignore_errors=True)
        print(f"[mast3r_run] reference: MASt3R-SLAM's own keyframe trajectory -> {ref}")
        return
    cfg, setup = run_mast3r(prepared, raw, a.config, mast3r_dir, a.subsample)
    sub = int(cfg["dataset"]["subsample"])

    frames = read_frame_list(prepared)
    W, n_lc, stats = convert(out, raw, frames, sub)
    shared = dict(program="mast3r_run.py (vamr)", argv=sys.argv if argv is None else ["mast3r_run.py", *argv],
                  vocabulary=None, settings=str((mast3r_dir / a.config).resolve()), sequence_dir=str(prepared),
                  timestamps=str(prepared / "rgb.txt"), viewer=False, hostname=socket.gethostname(),
                  start_time=t_start.isoformat(timespec="seconds"),
                  end_time=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                  runtime_s=time.time() - wall0, n_maps_created=1, n_maps_final=1, n_loop_closures=n_lc,
                  n_map_merges=0, n_resets=0, **W.frame_totals())
    # checkpoints main.py loads (mast3r_utils.load_mast3r / load_retriever, relative to mast3r_dir): model,
    # retrieval model and its codebook, all named after the model
    ckpts = sorted((mast3r_dir / "checkpoints").glob("MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric*"))
    if not ckpts:
        raise SystemExit(f"no MASt3R checkpoints in {mast3r_dir / 'checkpoints'}")
    specific = {"system": "mast3r", "weights_sha256": {p.name: sha256_file(p) for p in ckpts},
                "subsample": sub, "n_processed": len(W.processed()),
                "n_images_sequence": len(frames), **stats,
                "gpu_peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,   # main process (tracking)
                "input": setup,
                "config": {"use_calib": cfg.get("use_calib"), "single_thread": cfg.get("single_thread"),
                           "dataset": cfg.get("dataset"), "tracking": cfg.get("tracking"),
                           "local_opt": cfg.get("local_opt"), "retrieval": cfg.get("retrieval"),
                           "reloc": cfg.get("reloc")}}
    W.write_meta(shared, specific)
    if not a.keep_raw:
        shutil.rmtree(raw / "mast3r_logs", ignore_errors=True)
    print(f"[mast3r_run] {len(W.processed())} frames, {stats['n_keyframes_final']} keyframes, "
          f"{stats['n_tracking_failures']} tracking failures, {n_lc} loop closures -> {out}")


if __name__ == "__main__":
    main()
