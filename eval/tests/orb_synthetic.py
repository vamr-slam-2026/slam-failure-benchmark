"""Synthetic ORB-SLAM3 run folder (vamr mono_tum output format) and prepared sequence, for tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from eval.runs.check_outputs import COLUMNS, expected_events
from eval.tests.synthetic import corrupt, make_gt

N = 600
RATE = 20.0
INIT_END = 10        # frames 0..9 not initialised
LOST_AT = 300        # 300..305 RECENTLY_LOST (pose only at 300), 306 LOST -> new map 1
REINIT = 321         # map 1 initialised
JUMP = 450           # pose jump inside map 1
LOOP_AT = 520        # loop closure reported here


def _tum_lines(t, xyz, q):
    return "".join(f"{a:.9f} {p[0]:.9f} {p[1]:.9f} {p[2]:.9f} {r[0]:.9f} {r[1]:.9f} {r[2]:.9f} {r[3]:.9f}\n"
                   for a, p, r in zip(t, xyz, q))


def _split(traj):
    P = np.array(traj.poses_se3)
    return P[:, :3, 3], Rotation.from_matrix(P[:, :3, :3]).as_quat()


def write_prepared(root: Path, images: bool = False) -> Path:
    gt = make_gt(N, RATE)
    seq = root / "prepared" / "synth" / "seq"
    seq.mkdir(parents=True, exist_ok=True)
    xyz, q = _split(gt)
    (seq / "gt_tum.txt").write_text("# t x y z qx qy qz qw\n" + _tum_lines(gt.timestamps, xyz, q))
    lines = [f"{t:.6f} rgb/{i:06d}.png" for i, t in enumerate(gt.timestamps)]
    (seq / "rgb.txt").write_text("# synthetic\n# file: rgb.txt\n# timestamp filename\n" + "\n".join(lines) + "\n")
    if images:
        import cv2
        (seq / "rgb").mkdir(exist_ok=True)
        rng = np.random.default_rng(0)
        base = (20 + rng.random((48, 64)) * 235).astype(np.uint8)   # no dark pixels in the content
        for i in range(N):
            im = np.roll(base, i, axis=1).copy()
            if 200 <= i < 210:
                im = cv2.GaussianBlur(im, (9, 9), 3)        # blur burst
            im[:, :2] = 0                                   # black border, like undistortion
            cv2.imwrite(str(seq / "rgb" / f"{i:06d}.png"), im)
    return seq


def write_run(root: Path, run: int = 1, seed: int = 0) -> Path:
    gt = make_gt(N, RATE)
    t = gt.timestamps
    est0 = corrupt(gt, jump_frame=None, scale_start=1.0, scale_end=1.0, sim3_scale=2.0, seed=seed)
    est1 = corrupt(gt, jump_frame=JUMP, jump_trans=0.4, scale_start=1.0, scale_end=1.0, sim3_scale=0.7,
                   seed=seed + 1)
    x0, q0 = _split(est0)
    x1, q1 = _split(est1)
    x1 = (Rotation.from_euler("z", 40, degrees=True).apply(x1)) + [1.0, 2.0, 0.0]   # another map frame
    q1 = (Rotation.from_euler("z", 40, degrees=True) * Rotation.from_quat(q1)).as_quat()

    state = np.array(["OK"] * N, dtype=object)
    state[:INIT_END] = "NOT_INITIALIZED"
    state[LOST_AT:LOST_AT + 6] = "RECENTLY_LOST"
    state[LOST_AT + 6] = "LOST"
    state[LOST_AT + 7:REINIT] = "NOT_INITIALIZED"
    map_id = np.where(np.arange(N) >= LOST_AT + 6, 1, 0)
    valid = (state == "OK")
    valid[LOST_AT] = True
    xyz = np.where((map_id == 0)[:, None], x0, x1)
    q = np.where((map_id == 0)[:, None], q0, q1)
    xyz[~valid], q[~valid] = np.nan, np.nan
    kf = valid & (state == "OK") & ((np.arange(N) % 10 == 0) | (np.arange(N) == INIT_END) | (np.arange(N) == REINIT))
    kf[INIT_END - 1] = kf[REINIT - 1] = True   # initialisation turns an earlier frame into a keyframe

    ev = [sorted(e) for e in expected_events(list(state), list(map_id))]
    events = []
    for i, e in enumerate(ev):
        e = ["new_map:0->1" if x == "new_map" else x for x in e]
        if i == LOOP_AT:
            e.append("loop_closure")
        events.append(";".join(e))

    d = root / "results" / "orbslam3" / "synth" / "seq" / f"run_{run}"
    raw = d / "out"                                   # raw output of the run (eval.run_format.OUT_DIR)
    raw.mkdir(parents=True, exist_ok=True)
    rows = [",".join(COLUMNS)]
    rng = np.random.default_rng(seed)
    for i in range(N):
        good = state[i] == "OK"
        nf = 1500
        nm = int(rng.integers(150, 300)) if good else ""
        ni = int(0.8 * nm) if good else ""
        pose = [f"{v:.9f}" for v in (*xyz[i], *q[i])] if valid[i] else ["nan"] * 7
        rows.append(",".join(map(str, [i, f"rgb/{i:06d}.png", f"{t[i]:.6f}", state[i], map_id[i], int(valid[i]),
                                       *pose, int(kf[i]), nf, nm, ni, "motion_model" if good else "",
                                       nm, ni, 12.5, events[i]])))
    (raw / "poses_per_image.csv").write_text("\n".join(rows) + "\n")

    in_final = valid & (state == "OK")
    fxyz = xyz + np.array([1e-3, 0.0, 0.0])   # end-of-run poses differ from the online ones (loop closure)
    (raw / "traj_final.txt").write_text(_tum_lines(t[in_final], fxyz[in_final], q[in_final]))
    (raw / "traj_final_maps.csv").write_text("timestamp,map_id\n" + "".join(
        f"{a:.9f},{m}\n" for a, m in zip(t[in_final], map_id[in_final])))
    k = kf & valid
    (raw / "traj_kf.txt").write_text(_tum_lines(t[k], fxyz[k], q[k]))
    (raw / "traj_kf_maps.csv").write_text("timestamp,map_id\n" + "".join(f"{a:.9f},{m}\n" for a, m in zip(t[k], map_id[k])))
    (raw / "meta.json").write_text(json.dumps({
        "n_images": N, "n_valid_poses": int(valid.sum()), "n_keyframes_created": int(kf.sum()),
        "n_maps_final": 2, "runtime_s": 30.0, "dataset": "synth", "sequence": "seq"}))
    return d
