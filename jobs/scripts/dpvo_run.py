"""Run DPVO / DPV-SLAM (vamr fork) on a prepared sequence and write the shared run format.

    python dpvo_run.py --prepared <prepared seq> --output_dir <run dir> --dpvo-dir systems/DPVO \
        --weights dpvo.pth [--config config/default.yaml] [--opts LOOP_CLOSURE True] [--stride 1] [--seed 0]

The frame loop is the one of DPVO's demo.run (same image_stream, same DPVO calls, same
terminate()); this script only reads state after each call and the records of the fork's
DPVO.vamr_log hooks (see systems/DPVO/CHANGES.md). Always headless (no viewer).

Input: the raw distorted images of the prepared sequence. radtan: calib.txt carries the distortion and
DPVO's image_stream undistorts each image itself (cv2.undistort with K as new camera matrix). equidistant
(fisheye, no DPVO model): fisheye_stream below is image_stream with the remap of eval/prep/fisheye.py
(target K = original K) in place of cv2.undistort; DPVO gets K with zero distortion.

Outputs (eval/run_format.py): poses_per_image.csv, traj_final/online/kf.txt, *_maps.csv,
KeyFrameTrajectory.txt, FrameTrajectory_euroc.txt, meta.json, loop_closures.csv, gauge_log.csv.

Mapping onto the ORB-SLAM3 format:
- state NOT_INITIALIZED until DPVO initialises (8 frames with enough motion), then OK. DPVO
  has no lost state. Frames before initialisation have no online pose (pose_valid 0).
- Frames dropped by the motion probe before initialisation only copy the previous pose
  (identity relative pose): they are left out of traj_final. The 8 initialisation frames get
  real poses at initialisation and stay in traj_final / traj_kf.
- is_keyframe: the final decision (1 if the frame is still in the patch graph at the end).
- online pose: the newest frame's pose after its update(); traj_final: what terminate() returns.
- gauge: every global BA (and terminate) calls PatchGraph.normalize(), which rescales and re-anchors all
  poses. gauge_log.csv records each call; gauge_id (poses_per_image.csv) is the gauge of the online pose.
  eval/runs/dpvo_gauge.py maps the online poses into the gauge of the final trajectory.
"""
from __future__ import annotations

import argparse
import os
import random
import socket
import sys
import time
from datetime import datetime, timezone
from multiprocessing import Process, Queue
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval.run_format import GAUGE_LOG_COLUMNS, SYSTEM_EXTRA_COLUMNS, RunWriter, read_frame_list, sha256_file  # noqa: E402

EXTRA_COLUMNS = SYSTEM_EXTRA_COLUMNS["dpvo"]


def fisheye_stream(queue, imagedir, cam, stride, skip=0):
    """dpvo.stream.image_stream for an equidistant camera: same file order, crop and queue protocol, the
    undistortion done by eval/prep/fisheye.py (target K = original K) instead of cv2.undistort."""
    from itertools import chain

    import cv2
    import numpy as np
    from eval.prep.fisheye import FisheyeUndistorter
    und = FisheyeUndistorter(cam, imagedir)
    intrinsics = np.array(und.K_target)
    image_list = sorted(chain.from_iterable(Path(imagedir).glob(e) for e in ["*.png", "*.jpeg", "*.jpg"]))[skip::stride]
    image = None
    for t, imfile in enumerate(image_list):
        image = und(cv2.imread(str(imfile)))
        h, w, _ = image.shape
        image = image[:h - h % 16, :w - w % 16]
        queue.put((t, image, intrinsics))
    queue.put((-1, image, intrinsics))


def set_seed(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def edge_conf(slam, k: int):
    """Flow confidence of the active edges that involve graph frame k (pg.weight of the last update)."""
    import torch
    w = getattr(slam.pg, "weight", None)
    if w is None or w.shape[1] != slam.pg.ii.numel():
        return float("nan"), float("nan"), 0
    sel = (slam.pg.ii == k) | (slam.pg.jj == k)
    n = int(sel.sum().item())
    if n == 0:
        return float("nan"), float("nan"), 0
    v = w[0, sel].float().mean(dim=-1)
    return float(torch.median(v).item()), float(v.mean().item()), n


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepared", required=True, type=Path)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--dpvo-dir", required=True, type=Path)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--config", default="config/default.yaml")
    ap.add_argument("--opts", nargs="*", default=[], help="cfg overrides, e.g. LOOP_CLOSURE True")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reference", type=Path, default=None,
                    help="instead: run DPVO's own demo.run (no hooks, same seed/config/stride) and write its "
                         "trajectory (TUM, rgb.txt timestamps) to this file; use --dpvo-dir of the base commit")
    a = ap.parse_args(argv)

    prepared, out = a.prepared.resolve(), a.output_dir.resolve()
    weights = str(Path(a.weights).resolve())
    os.chdir(a.dpvo_dir)
    sys.path.insert(0, str(a.dpvo_dir.resolve()))
    import numpy as np
    import torch
    from dpvo.config import cfg
    from dpvo.dpvo import DPVO
    from dpvo.lietorch import SE3
    from dpvo.stream import image_stream

    cfg.merge_from_file(a.config)
    cfg.merge_from_list(a.opts)
    set_seed(a.seed)
    torch.cuda.reset_peak_memory_stats()

    from eval.prep import camera as camera_mod
    from eval.prep.fisheye import FisheyeUndistorter
    cam = camera_mod.load(prepared)          # raw distorted images: radtan undistorted by image_stream itself
    calib = np.loadtxt(prepared / "calib.txt", ndmin=1)
    fisheye = None
    try:
        camera_mod.check_square_pixels(calib[:4], str(prepared / "calib.txt"))
        if cam["model"] == "equidistant":
            fisheye = FisheyeUndistorter(cam, str(prepared))       # asserts square pixels of the target K
            print(f"[dpvo_run] fisheye: undistorted by eval/prep/fisheye.py, target K {fisheye.K_target}, "
                  f"fx/fy {fisheye.fx_fy:.4f}, hfov {fisheye.hfov_deg:.1f} deg, vfov {fisheye.vfov_deg:.1f} deg")
    except ValueError as e:
        raise SystemExit(f"[dpvo_run] {e}")
    expect = 4 + (len(cam["D"]) if cam["model"] == "radtan" else 0)
    if len(calib) != expect:
        raise SystemExit(f"{prepared / 'calib.txt'}: {len(calib)} values, camera.json ({cam['model']}) needs {expect}")
    frames = read_frame_list(prepared)
    if a.reference is not None:
        if fisheye is not None:
            raise SystemExit("[dpvo_run] --reference runs DPVO's own demo.run, which has no fisheye model")
        import demo  # <dpvo-dir>/demo.py
        (poses, tstamps), _ = demo.run(cfg, weights, str(prepared / "rgb"), str(prepared / "calib.txt"),
                                       stride=a.stride, skip=0)
        ref = Path(a.reference).resolve() if Path(a.reference).is_absolute() else out / a.reference
        ref.parent.mkdir(parents=True, exist_ok=True)
        from eval.run_format import write_tum
        write_tum(ref, [(float(frames[int(c) * a.stride][0]), p) for c, p in zip(tstamps, poses)])
        print(f"[dpvo_run] reference: {len(poses)} poses of the unmodified demo.run -> {ref}")
        return
    W = RunWriter(out, frames, "dpvo", EXTRA_COLUMNS)
    t_start, wall0 = datetime.now(timezone.utc).astimezone(), time.time()

    log: list[tuple] = []
    probe, mag = {}, {}
    loop_rows = []              # (frame_idx_old, frame_idx_new, added_at_frame_idx)
    n_global_ba = 0
    init_counter = None
    dropped = set()             # pre-init frames the motion probe rejected (pose copied from the previous frame)
    gauge_rows = []             # gauge_log.csv rows, one per normalize()

    # ---- frame loop of demo.run (headless)
    slam = None
    queue = Queue(maxsize=8)
    if fisheye is None:
        reader = Process(target=image_stream, args=(queue, str(prepared / "rgb"), str(prepared / "calib.txt"),
                                                    a.stride, 0))
    else:
        reader = Process(target=fisheye_stream, args=(queue, str(prepared / "rgb"), cam, a.stride, 0))
    reader.start()
    with torch.no_grad():
        while True:
            (t, image, intrinsics) = queue.get()
            if t < 0:
                break
            image = torch.from_numpy(image).permute(2, 0, 1).cuda()
            intrinsics = torch.from_numpy(intrinsics).cuda()
            if slam is None:
                _, H, Wd = image.shape
                slam = DPVO(cfg, weights, ht=H, wd=Wd, viz=False)
                slam.vamr_log = log
                k_in = [float(x) for x in intrinsics.cpu().tolist()]   # image_stream: no resize, crop to /16
                setup = {"width": int(Wd), "height": int(H), "fx": k_in[0], "fy": k_in[1], "cx": k_in[2],
                         "cy": k_in[3], "undistorted": True, "calibrated": True,
                         "calib_file": str(prepared / "calib.txt"), "camera_model": cam["model"],
                         "undistortion": ("wrapper" if fisheye else
                                          "system" if camera_mod.has_distortion(cam) else "none")}
                if fisheye is not None:
                    setup["wrapper_undistortion"] = fisheye.setup()

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            slam(t, image, intrinsics)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1e3

            c = slam.counter - 1                       # processed-frame counter (= t)
            fidx = c * a.stride
            accepted = c not in slam.pg.delta          # pre-init frames without enough motion are not added
            init = slam.is_initialized
            if not accepted:
                dropped.add(c)
            if init and init_counter is None:
                init_counter = c
            pose, cm, cmean, ne = None, float("nan"), float("nan"), 0
            if accepted and init:
                k = slam.n - 1
                assert int(slam.pg.tstamps_[k]) == c, (slam.pg.tstamps_[k], c)
                pose = SE3(slam.pg.poses_[k]).inv().data.cpu().numpy()
                cm, cmean, ne = edge_conf(slam, k)
            W.add_frame(fidx, "OK" if init else "NOT_INITIALIZED", pose is not None, pose,
                        is_keyframe=accepted, track_time_ms=ms,
                        extra={"conf_median": cm, "conf_mean": cmean, "n_edges": ne,
                               "gauge_id": slam.pg.vamr_gauge})
            # records of this call
            for rec in log:
                if rec[0] == "motion_probe":
                    probe[rec[1]] = rec[2]
                elif rec[0] == "motion_mag":
                    mag[rec[1]] = rec[2]
                elif rec[0] == "loop_edges":
                    add_loop_rows(W, rec[2], fidx, a.stride, loop_rows)
                elif rec[0] == "global_ba":
                    n_global_ba += 1
                    W.row(fidx)["events"].append("global_ba")
                elif rec[0] == "normalize":
                    gauge_rows.append(gauge_row(rec, frames, a.stride, "update"))
            log.clear()
    reader.join()

    # ---- end of run (terminate: final loop edges, 12 updates, interpolation)
    last = max(W.processed())
    poses, tstamps = slam.terminate()
    for rec in log:
        if rec[0] == "loop_edges":
            add_loop_rows(W, rec[2], last, a.stride, loop_rows)
        elif rec[0] == "global_ba":
            n_global_ba += 1
            W.row(last)["events"].append("global_ba")
        elif rec[0] == "normalize":
            gauge_rows.append(gauge_row(rec, frames, a.stride, "terminate"))
    log.clear()
    if [r[0] for r in gauge_rows] != list(range(1, slam.pg.vamr_gauge + 1)):
        raise SystemExit(f"gauge records {[r[0] for r in gauge_rows]} do not cover 1..{slam.pg.vamr_gauge}")

    kf_counters = [int(x) for x in slam.pg.tstamps_[:slam.n]]
    kf_set = set(kf_counters)
    final = {int(c) * a.stride: poses[c] for c in range(len(poses)) if c not in dropped}
    kf_poses = SE3(slam.pg.poses_[:slam.n]).inv().data.cpu().numpy()
    kf = {c * a.stride: kf_poses[k] for k, c in enumerate(kf_counters)}

    removed = 0
    for fidx in W.processed():
        c = fidx // a.stride
        r = W.row(fidx)
        was_kf = r["is_keyframe"]
        r["is_keyframe"] = c in kf_set
        removed += int(was_kf and not r["is_keyframe"])
        ref = slam.pg.delta[c][0] if c in slam.pg.delta else None
        r["extra"].update(motion_probe=probe.get(c, float("nan")), motion_mag=mag.get(c, float("nan")),
                          ref_frame_idx=None if ref is None else int(ref) * a.stride)
    W.add_state_events()
    W.write_frames()
    W.write_trajectories(final, kf)
    write_loop_csv(out / "loop_closures.csv", loop_rows)
    write_gauge_csv(out / "gauge_log.csv", gauge_rows)

    tot = W.frame_totals()
    conf = np.array([W.row(i)["extra"]["conf_mean"] for i in W.processed()], float)
    conf = conf[np.isfinite(conf)]
    n_lc = sum(1 for i in W.processed() for e in W.row(i)["events"] if e.split(":")[0] == "loop_closure")
    shared = dict(program="dpvo_run.py (vamr)", argv=sys.argv if argv is None else ["dpvo_run.py", *argv],
                  vocabulary=None, settings=str(Path(a.config).resolve()), sequence_dir=str(prepared),
                  timestamps=str(prepared / "rgb.txt"), viewer=False, hostname=socket.gethostname(),
                  start_time=t_start.isoformat(timespec="seconds"),
                  end_time=datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
                  runtime_s=time.time() - wall0, n_maps_created=1, n_maps_final=1, n_loop_closures=n_lc,
                  n_map_merges=0, n_resets=0, **tot)
    specific = {
        "system": "dpvo", "weights": weights, "weights_sha256": sha256_file(weights), "stride": a.stride, "seed": a.seed,
        "n_processed": len(W.processed()), "n_images_sequence": len(frames),
        "init_frame_idx": None if init_counter is None else init_counter * a.stride,
        "init_time_s": None if init_counter is None
        else float(frames[init_counter * a.stride][0]) - float(frames[0][0]),
        "n_probe_dropped": len(dropped), "n_keyframes_final": len(kf), "n_keyframes_removed": removed,
        "loop_closures": {"proximity": n_lc, "retrieval": 0}, "n_loop_edge_pairs": len(loop_rows),
        "n_global_ba": n_global_ba,
        "gauge": {"log_file": "gauge_log.csv", "n_normalize": len(gauge_rows),
                  "final_gauge_id": int(slam.pg.vamr_gauge),
                  "convention": "per gauge_log row: t <- scale * t, then T_cw <- T_cw * A^-1 (world->camera)"},
        "conf_median": float(np.median(conf)) if conf.size else None,
        "conf_mean": float(conf.mean()) if conf.size else None,
        "gpu_peak_mem_mb": torch.cuda.max_memory_allocated() / 2**20,
        "input": setup,
        "config": {k: cfg[k] for k in ("LOOP_CLOSURE", "CLASSIC_LOOP_CLOSURE", "BUFFER_SIZE", "PATCHES_PER_FRAME",
                                       "KEYFRAME_INDEX", "KEYFRAME_THRESH", "REMOVAL_WINDOW",
                                       "OPTIMIZATION_WINDOW", "PATCH_LIFETIME", "GLOBAL_OPT_FREQ",
                                       "MIXED_PRECISION")},
        "opts": a.opts,
    }
    W.write_meta(shared, specific)
    print(f"[dpvo_run] {len(W.processed())} frames, {len(final)} final poses, {len(kf)} keyframes, "
          f"{n_lc} loop closures, {n_global_ba} global BA -> {out}")


def add_loop_rows(W: RunWriter, pairs, at_fidx: int, stride: int, rows: list) -> None:
    """Loop edges added at one step: one loop_closure event (detail: the pair with the oldest frame),
    every pair in loop_closures.csv."""
    if not pairs:
        return
    pairs = sorted((a * stride, b * stride) for a, b in pairs)
    rows.extend((a, b, at_fidx) for a, b in pairs)
    a, b = min(pairs, key=lambda p: (p[0] - p[1], p[0]))
    W.row(at_fidx)["events"].append(f"loop_closure:{a}-{b}")


def gauge_row(rec, frames, stride: int, phase: str) -> tuple:
    """('normalize', k, frame counter, n, s, A[7]) -> gauge_log.csv row (GAUGE_LOG_COLUMNS)."""
    _, k, c, n, s, A = rec
    fidx = int(c) * stride
    return (int(k), fidx, frames[fidx][0], int(n), float(s), *[float(x) for x in A], phase)


def write_gauge_csv(path: Path, rows) -> None:
    with open(path, "w") as f:
        f.write(",".join(GAUGE_LOG_COLUMNS) + "\n")
        for r in rows:
            k, fidx, ts, n, s, *A, phase = r
            f.write(",".join([str(k), str(fidx), str(ts), str(n), repr(s), *(repr(x) for x in A), phase]) + "\n")


def write_loop_csv(path: Path, rows) -> None:
    with open(path, "w") as f:
        f.write("frame_idx_old,frame_idx_new,added_at_frame_idx\n")
        for r in rows:
            f.write(",".join(str(int(x)) for x in r) + "\n")


if __name__ == "__main__":
    main()
