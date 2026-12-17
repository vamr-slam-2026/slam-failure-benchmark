"""Verify, without a GPU, that the prepared input (calibration / undistortion fix) is correct for ORB-SLAM3,
DPV-SLAM and MASt3R-SLAM, and that the DPV-SLAM gauge fix is in place.

    python -m eval.checks.verify_pipeline --static-only --data-root <root> [--sequences euroc/V2_02_medium ...]
        [--orb-runs 5] [--skip-orb] [--skip-prepare] [--out results/checks] [--results-root DIR]

<root>/raw/<sequences.yaml path> must hold the raw sequences (read only) and <root>/prepared/ is where
prepare_sequence.py writes (may be a link to a scratch disk). Nothing starts DPV-SLAM or MASt3R-SLAM and
nothing imports CUDA code: DPVO's image_stream (cv2 + numpy only) is loaded from its file; MASt3R-SLAM's
Intrinsics.from_calib / resize_img import torch, so they are reproduced here line by line in numpy/PIL.

Writes <out>/verify_static_<date>.json / .md (table: check | system | sequence | expected | measured | status)
and figures <out>/undistort_<seq>.png, straight_<seq>.png.

Sections: 1 prepared intrinsics, 2 prepared images (vs upstream DPVO cv2.undistort), 3 epipolar consistency
with GT, 4 straightness, 5 DPV-SLAM input path, 6 DPV-SLAM gauge fix, 7 MASt3R-SLAM input path,
8 ORB-SLAM3 on CPU.

Preparation version 3 (raw distorted images, every system undistorts itself): sections 2 (pixels), 3 and 4 test
the undistortion of the prepared images and are SKIPPED; section 1 checks the distortion handed to each system,
5 the DPVO stream (cv2.undistort inside image_stream, or eval/prep/fisheye.py for fisheye), 7 MASt3R-SLAM's
calibration with distortion.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import date
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts" / "convert"))
import prepare_sequence as prep  # noqa: E402

from eval.align import interpolate_poses, load_tum  # noqa: E402

DEFAULT_SEQUENCES = ["euroc/V2_02_medium", "euroc/MH_01_easy", "euroc/V1_01_easy",
                     "tum/fr1_desk", "tum/fr1_floor", "tum/fr1_room"]
# wanted by the task but checked for on the data disk (reported SKIPPED when absent)
WANTED_OTHER = ["tum fr2 (any)", "tum fr3 (any)", "uzhfpv (fisheye)", "eth3d", "lamaria", "bonn"]
EXPECTED_K = {"euroc": (458.654, 457.296, 367.215, 248.375), "tum/fr1": (517.3, 516.5, 318.6, 255.3),
              "tum/fr2": (520.9, 521.0, 325.1, 249.7), "tum/fr3": (535.4, 539.2, 320.1, 247.6)}
# MASt3R-SLAM K_frame (512 px): version 2 got undistorted images with zero distortion (euroc 324.29 / 323.52,
# tum/fr1 443.10 / 442.39); version 3 undistorts itself (getOptimalNewCameraMatrix alpha 0 with the dataset D:
# barrel EuRoC zooms out, pincushion TUM fr1 zooms in)
MAST3R_EXPECTED = {"euroc": (299.02, 298.31), "tum/fr1": (458.88, 458.14)}
# ORB-SLAM3 monocular keyframe ATE [m] (ORB-SLAM3 paper, Campos et al. 2021, Table II, monocular;
# TUM fr1_desk as given in the task); fr1_floor / fr1_room not in the paper
PAPER_ORB = {"euroc/MH_01_easy": 0.016, "euroc/MH_02_easy": 0.027, "euroc/MH_03_medium": 0.028,
             "euroc/MH_04_difficult": 0.138, "euroc/MH_05_difficult": 0.072, "euroc/V1_01_easy": 0.033,
             "euroc/V1_02_medium": 0.015, "euroc/V1_03_difficult": 0.033, "euroc/V2_01_easy": 0.023,
             "euroc/V2_02_medium": 0.029, "tum/fr1_desk": 0.017}
TOL_K = 0.005                     # 0.5 %
PAIR_GAP = 5                      # epipolar pairs: frame i and i + PAIR_GAP
N_PAIRS = 100
MIN_BASELINE = 0.02               # m
MAX_PIX_FRAMES = None             # all frames in the pixel check

ROWS: list[dict] = []
DETAIL: dict = {}
# results of earlier runs read by sections 1, 5, 6, 8: --results-root, else $RESULTS_ROOT, else <repo>/results
RESULTS = Path(os.environ.get("RESULTS_ROOT") or REPO / "results")


def row(check, system, seq, expected, measured, status, note=""):
    ROWS.append(dict(check=check, system=system, sequence=seq, expected=str(expected), measured=str(measured),
                     status=status, note=note))
    print(f"[{status:7s}] {check} | {system} | {seq} | exp {expected} | got {measured}" + (f" | {note}" if note else ""),
          flush=True)


def fmt(v, n=3):
    return "[" + ", ".join(f"{x:.{n}f}" for x in v) + "]"


def kmat(k):
    fx, fy, cx, cy = k
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])


def seq_key(ds, seq):
    return "euroc" if ds == "euroc" else f"{ds}/{seq[:3]}" if ds == "tum" else ds


def old_alpha0_K(cal) -> np.ndarray | None:
    """K of undistortion version 1 (OpenCV optimal new K, alpha / balance 0)."""
    fx, fy, cx, cy = cal["K"]
    K, D, size = kmat(cal["K"]), np.asarray(cal["D"], float), (cal["width"], cal["height"])
    if cal["model"] == "radtan" and np.any(D):
        return cv2.getOptimalNewCameraMatrix(K, D, size, 0, size)[0]
    if cal["model"] == "equidistant":
        return cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(K, D[:4], size, np.eye(3), balance=0)
    return None


# --------------------------------------------------------------------------- data
class Seq:
    def __init__(self, entry, data_root: Path):
        self.entry = entry
        self.ds, self.name = entry["dataset"], entry["sequence"]
        self.id = f"{self.ds}/{self.name}"
        self.raw = data_root / "raw" / entry["path"]
        self.prep = data_root / "prepared" / self.ds / self.name
        self.cal = None
        self.frames = None

    def load(self):
        self.cal = prep.load_calib(self.entry, self.raw)
        self.frames = prep.list_frames(self.entry, self.raw)

    def prepared_list(self):
        rows = [l.split() for l in (self.prep / "rgb.txt").read_text().splitlines() if l and not l.startswith("#")]
        return [(float(t), self.prep / f) for t, f in rows]


def du(p: Path) -> int:
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


# --------------------------------------------------------------------------- 1. intrinsics
def read_orb_yaml(p: Path) -> dict:
    fs = cv2.FileStorage(str(p), cv2.FILE_STORAGE_READ)
    d = {k: fs.getNode(k).real() for k in ("Camera1.fx", "Camera1.fy", "Camera1.cx", "Camera1.cy", "Camera1.k1",
                                          "Camera1.k2", "Camera1.p1", "Camera1.p2", "Camera1.k3", "Camera1.k4")}
    d["width"], d["height"] = int(fs.getNode("Camera.width").real()), int(fs.getNode("Camera.height").real())
    d["type"] = fs.getNode("Camera.type").string()
    fs.release()
    return d


V3 = prep.UNDISTORTION_VERSION >= 3       # raw distorted images, the systems undistort


def skip_v3(check: str, system: str, s: str) -> None:
    row(check, system, s, "-", "version 3: prepared images are the raw images", "SKIPPED",
        "the systems undistort themselves; nothing undistorted by the preparation to test")


def section1(S: Seq, prep_time: float | None):
    s = S.id
    K_src = S.cal["K"]
    exp = EXPECTED_K.get(seq_key(S.ds, S.name))
    calib = np.loadtxt(S.prep / "calib.txt", ndmin=1)
    m3 = yaml.safe_load((S.prep / "mast3r_calib.yaml").read_text())
    orb = read_orb_yaml(S.prep / "orbslam3.yaml")
    meta = yaml.safe_load((S.prep / "meta.yaml").read_text())
    k_orb = [orb["Camera1.fx"], orb["Camera1.fy"], orb["Camera1.cx"], orb["Camera1.cy"]]
    k_dpvo, k_m3 = calib.tolist()[:4], [float(x) for x in m3["calibration"]][:4]
    d_dpvo, d_m3 = calib.tolist()[4:], [float(x) for x in m3["calibration"]][4:]
    DETAIL.setdefault(s, {})["intrinsics"] = dict(source=K_src, orbslam3=k_orb, dpvo_calib=k_dpvo, mast3r=k_m3,
                                                  meta_K_out=meta["K_out"], model_in=S.cal["model"], D_in=S.cal["D"])
    if exp:
        dev = max(abs(a / b - 1) for a, b in zip(k_orb, exp))
        row("1 K vs expected (0.5 %)", "all", s, fmt(exp, 3), fmt(k_orb, 3), "PASS" if dev < TOL_K else "FAIL",
            f"max rel. dev {dev:.2e}")
    else:
        dev = max(abs(a / b - 1) for a, b in zip(k_orb, K_src))
        row("1 K vs dataset K (0.5 %)", "all", s, fmt(K_src, 3), fmt(k_orb, 3), "PASS" if dev < TOL_K else "FAIL")
    ar_in, ar_out = K_src[0] / K_src[1], k_orb[0] / k_orb[1]
    row("1 fx/fy preserved", "all", s, f"{ar_in:.5f}", f"{ar_out:.5f}",
        "PASS" if abs(ar_out / ar_in - 1) < TOL_K else "FAIL")
    same = np.allclose(k_orb, k_dpvo, atol=1e-5) and np.allclose(k_orb, k_m3, atol=1e-5) \
        and np.allclose(k_orb, meta["K_out"], atol=1e-5)
    row("1 same K for all systems", "orb/dpvo/mast3r", s, "identical", "identical" if same else
        f"orb {fmt(k_orb)} dpvo {fmt(k_dpvo)} mast3r {fmt(k_m3)}", "PASS" if same else "FAIL")
    # version 3: raw distorted images; every system gets the distortion of camera.json in its own format
    cam = json.loads((S.prep / "camera.json").read_text())
    D = [float(v) for v in cam["D"]]
    if cam["model"] == "equidistant":
        d_orb = [orb[f"Camera1.k{i}"] for i in (1, 2, 3, 4)]
        want_type, want_sys = "KannalaBrandt8", []          # DPVO / MASt3R: K only, eval/prep/fisheye.py first
    else:
        d_orb = [orb[k] for k in ("Camera1.k1", "Camera1.k2", "Camera1.p1", "Camera1.p2")] + \
            ([orb["Camera1.k3"]] if len(D) > 4 else [])
        want_type, want_sys = "PinHole", D
    D4 = D if D else [0.0] * 4
    ok = (orb["type"] == want_type and np.allclose(d_orb, D4[:len(d_orb)], atol=1e-7)
          and np.allclose(d_dpvo, want_sys, atol=1e-7) and len(d_dpvo) == len(want_sys)
          and np.allclose(d_m3, want_sys, atol=1e-7) and len(d_m3) == len(want_sys))
    row("1 distortion handed to the systems", "orb/dpvo/mast3r", s,
        f"{cam['model']}: ORB {want_type} D={fmt(D4)}; calib.txt / mast3r D={fmt(want_sys)}",
        f"ORB {orb['type']} {fmt(d_orb)}; calib.txt {fmt(d_dpvo)}; mast3r {fmt(d_m3)}", "PASS" if ok else "FAIL")
    rgb0 = S.prepared_list()[0][1]
    row("1 raw images (symlinks, nothing resampled)", "all", s, "symlink", "symlink" if rgb0.is_symlink() else
        "file", "PASS" if rgb0.is_symlink() else "FAIL")
    # crop / resize: prepare_sequence does neither
    img = cv2.imread(str(S.prepared_list()[0][1]), cv2.IMREAD_UNCHANGED)
    sizes = {(S.cal["width"], S.cal["height"]), (int(m3["width"]), int(m3["height"])), (orb["width"], orb["height"]),
             (img.shape[1], img.shape[0])}
    row("1 no crop / resize (size everywhere = raw size)", "all", s, f"{S.cal['width']}x{S.cal['height']}",
        " / ".join(f"{w}x{h}" for w, h in sorted(sizes)), "PASS" if len(sizes) == 1 else "FAIL")
    if meta.get("undistortion_version") != prep.UNDISTORTION_VERSION:
        row("1 meta.yaml undistortion_version", "all", s, prep.UNDISTORTION_VERSION, meta.get("undistortion_version"),
            "FAIL")
    if prep_time is not None:
        DETAIL[s]["prepare"] = dict(runtime_s=prep_time, size_bytes=du(S.prep), n_frames=meta["n_frames"])
        row("1 prepare runtime / size", "prepare", s, "-", f"{prep_time:.0f} s, {du(S.prep) / 1e6:.0f} MB, "
            f"{meta['n_frames']} frames", "INFO")


def old_values_search(seqs: list[Seq]):
    """The version-1 (alpha = 0) K values must not appear in code, configs, or the new prepared meta."""
    olds = {}
    for S in seqs:
        Ko = old_alpha0_K(S.cal)
        if Ko is not None:
            olds[S.id] = [Ko[0, 0], Ko[1, 1], Ko[0, 2], Ko[1, 2]]
    DETAIL["old_alpha0_K"] = olds
    needles = sorted({f"{v:.2f}" for k in olds.values() for v in k[:2]} | {"356.35", "418.19"})
    pat = re.compile("|".join(re.escape(n) for n in needles))
    code_hits, prep_hits, run_hits = [], [], []
    for d in ("configs", "jobs", "scripts", "eval"):
        for f in (REPO / d).rglob("*"):
            if f.is_file() and f.suffix in (".py", ".yaml", ".yml", ".sh", ".txt", ".json", ".md") \
                    and "checks" not in f.parts and "tests" not in f.parts:
                if pat.search(f.read_text(errors="ignore")):
                    code_hits.append(str(f.relative_to(REPO)))
    for S in seqs:
        for f in ("meta.yaml", "calib.txt", "mast3r_calib.yaml", "orbslam3.yaml"):
            if pat.search((S.prep / f).read_text()):
                prep_hits.append(f"{S.id}/{f}")
    for f in RESULTS.glob("*/*/*/run_*/out/meta.json"):
        if pat.search(f.read_text(errors="ignore")):
            run_hits.append(str(f.relative_to(RESULTS)))
    row("1 old alpha=0 K absent from code/configs", "all", "-", "no match for " + ", ".join(needles),
        f"{len(code_hits)} files" + (f": {code_hits[:5]}" if code_hits else ""), "PASS" if not code_hits else "FAIL")
    row("1 old alpha=0 K absent from new prepared files", "all", "-", "no match", f"{len(prep_hits)} files",
        "PASS" if not prep_hits else "FAIL", ", ".join(prep_hits[:5]))
    by_sys = pd.Series([Path(h).parts[0] for h in run_hits]).value_counts().to_dict() if run_hits else {}
    row("1 old alpha=0 K in existing run meta.json", "all", "-", "only in runs made before the fix",
        f"{len(run_hits)} files {by_sys}", "INFO",
        "old runs (undistortion version 1): to be redone after re-preparing; not a defect of the new preparation")


def assert_fires():
    """check_square_pixels and prepare() refuse an anisotropic K before writing anything."""
    K = kmat([500.0, 440.0, 320.0, 240.0])
    try:
        prep.check_square_pixels(K, "synthetic")
        fired = False
    except ValueError as e:
        fired, msg = True, str(e)
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        (root / "raw" / "x").mkdir(parents=True)
        img = np.full((48, 64), 128, np.uint8)
        cv2.imwrite(str(root / "raw" / "x" / "0.png"), img)
        (root / "raw" / "x" / "rgb.txt").write_text("1.0 0.png\n")
        (root / "raw" / "x" / "gt.txt").write_text("1.0 0 0 0 0 0 0 1\n")
        entry = dict(dataset="synth", sequence="aniso", path="x", format="tum", images="rgb.txt", gt="gt.txt",
                     calibration=dict(source="inline", model="radtan", width=64, height=48,
                                      intrinsics=[50.0, 40.0, 32.0, 24.0], distortion=[0.1, 0, 0, 0]))
        try:
            prep.prepare(entry, root)
            fired2 = False
        except ValueError:
            fired2 = True
        wrote = (root / "prepared" / "synth" / "aniso").exists()
    row("1 square-pixel assert fires", "prepare", "synthetic K fx/fy=1.136 / 1.25",
        "ValueError, nothing written", f"check_square_pixels: {'raised' if fired else 'silent'}; prepare(): "
        f"{'raised' if fired2 else 'silent'}; output dir {'written' if wrote else 'not written'}",
        "PASS" if fired and fired2 and not wrote else "FAIL", msg if fired else "")


# --------------------------------------------------------------------------- 2. images
def _pix_one(args):
    raw_p, prep_p, K, D = args
    raw = cv2.imread(str(raw_p), cv2.IMREAD_UNCHANGED)
    ours = cv2.imread(str(prep_p), cv2.IMREAD_UNCHANGED)
    up = cv2.undistort(raw, K, D)          # upstream DPVO image_stream: cv2.undistort(image, K, calib[4:])
    if up.ndim == 3:
        up = cv2.cvtColor(up, cv2.COLOR_BGR2GRAY)
        ours = cv2.cvtColor(ours, cv2.COLOR_BGR2GRAY) if ours.ndim == 3 else ours
    h, w = up.shape[:2]
    up, ours = up[: h - h % 16, : w - w % 16], ours[: h - h % 16, : w - w % 16]   # same crop as image_stream
    mad = float(np.mean(np.abs(up.astype(np.float32) - ours.astype(np.float32))))
    win = cv2.createHanningWindow(up.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(up.astype(np.float32), ours.astype(np.float32), win)
    return mad, float(np.hypot(dx, dy)), ours.shape


def section2(S: Seq, out: Path, jobs: int):
    s = S.id
    pl = S.prepared_list()
    # same files for every system: ORB-SLAM3 and MASt3R-SLAM read rgb.txt, DPVO globs rgb/*.png sorted
    dpvo_list = sorted(p for e in ("*.png", "*.jpeg", "*.jpg") for p in (S.prep / "rgb").glob(e))
    same = [p for _, p in pl] == dpvo_list
    sample = [pl[i][1] for i in np.linspace(0, len(pl) - 1, 10).astype(int)]
    sha = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sample}
    DETAIL.setdefault(s, {})["sha256_sample"] = sha
    row("2 same image files for all systems", "orb/dpvo/mast3r", s,
        "rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO)",
        f"{len(pl)} vs {len(dpvo_list)} files, {'identical' if same else 'DIFFERENT'} order; sha256 of 10 sampled "
        "frames recorded (one file per frame, read by all three)", "PASS" if same else "FAIL")
    if V3:
        skip_v3("2 pixels vs upstream cv2.undistort", "dpvo", s)
        return
    meta = yaml.safe_load((S.prep / "meta.yaml").read_text())
    shapes = set()
    K, D = kmat(S.cal["K"]), np.asarray(S.cal["D"], float)
    if S.cal["model"] == "pinhole" or not np.any(D):
        row("2 pixels vs upstream cv2.undistort", "dpvo", s, "-", "pinhole input (symlinks)", "SKIPPED",
            "nothing to undistort")
        return
    if S.cal["model"] != "radtan":
        row("2 pixels vs upstream cv2.undistort", "dpvo", s, "-", S.cal["model"], "SKIPPED",
            "upstream cv2.undistort is radtan only")
        return
    n = len(pl) if MAX_PIX_FRAMES is None else min(MAX_PIX_FRAMES, len(pl))
    tasks = [(S.frames[i][1], pl[i][1], K, D) for i in range(n)]
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        res = list(ex.map(_pix_one, tasks, chunksize=16))
    mad = np.array([r[0] for r in res])
    sh = np.array([r[1] for r in res])
    shapes = {r[2] for r in res}
    DETAIL[s]["pixel_check"] = dict(n=n, mad_mean=float(mad.mean()), mad_max=float(mad.max()),
                                    shift_max_px=float(sh.max()), shift_median_px=float(np.median(sh)),
                                    seconds=time.time() - t0)
    ok = mad.max() < 1.0 and sh.max() < 0.5
    row("2 pixels vs upstream cv2.undistort (every frame)", "dpvo", s, "MAD < 1 grey level, shift < 0.5 px",
        f"{n} frames: MAD mean {mad.mean():.3f} / max {mad.max():.3f}; shift median {np.median(sh):.3f} / "
        f"max {sh.max():.3f} px", "PASS" if ok else "FAIL")
    W, H = S.cal["width"], S.cal["height"]
    hw = {(x[1], x[0]) for x in shapes}
    row("2 image size = meta", "all", s, f"{W}x{H} (meta.yaml calibration_in, mast3r_calib.yaml)",
        " ".join(f"{w}x{h}" for w, h in hw), "PASS" if hw == {(W, H)} and meta["calibration_in"]["width"] == W
        else "FAIL")
    # side by side, one frame
    i = len(pl) // 2
    raw = cv2.imread(str(S.frames[i][1]), cv2.IMREAD_GRAYSCALE)
    ours = cv2.imread(str(pl[i][1]), cv2.IMREAD_GRAYSCALE)
    pad = np.full((raw.shape[0], 8), 255, np.uint8)
    img = cv2.cvtColor(np.hstack([raw, pad, ours]), cv2.COLOR_GRAY2BGR)
    for x in range(0, raw.shape[1], 64):           # vertical grid lines help to see the bending
        cv2.line(img, (x, 0), (x, raw.shape[0]), (0, 200, 255), 1)
        cv2.line(img, (x + raw.shape[1] + 8, 0), (x + raw.shape[1] + 8, raw.shape[0]), (0, 200, 255), 1)
    cv2.putText(img, f"raw {S.name} #{i}", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.putText(img, "prepared (K kept, D = 0)", (raw.shape[1] + 18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    cv2.imwrite(str(out / f"undistort_{S.name}.png"), img)


# --------------------------------------------------------------------------- 3. epipolar
def match(a, b, sift):
    ka, da = sift.detectAndCompute(a, None)
    kb, db = sift.detectAndCompute(b, None)
    if da is None or db is None or len(ka) < 8 or len(kb) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db, k=2)
    good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
    return (np.float64([ka[g.queryIdx].pt for g in good]), np.float64([kb[g.trainIdx].pt for g in good]))


def epi_dist(x1, x2, K1, K2, R, t):
    """Symmetric distance [px] of matches to the epipolar lines of E = [t]x R (x2 ~ K2 (R X1 + t))."""
    tx = np.array([[0, -t[2], t[1]], [t[2], 0, -t[0]], [-t[1], t[0], 0]])
    F = np.linalg.inv(K2).T @ tx @ R @ np.linalg.inv(K1)
    h1, h2 = np.c_[x1, np.ones(len(x1))], np.c_[x2, np.ones(len(x2))]
    l2, l1 = h1 @ F.T, h2 @ F
    num = np.abs(np.sum(h2 * l2, axis=1))
    return 0.5 * (num / np.hypot(l2[:, 0], l2[:, 1]) + num / np.hypot(l1[:, 0], l1[:, 1]))


def gt_poses(S: Seq, t_query):
    t, xyz, q = load_tum(S.prep / "gt_tum.txt")
    gx, gq, ok = interpolate_poses(t, xyz, q, t_query, 0.1)
    ok &= np.isfinite(gq).all(1)
    T = np.tile(np.eye(4), (len(t_query), 1, 1))
    T[ok, :3, :3] = Rotation.from_quat(gq[ok]).as_matrix()
    T[:, :3, 3] = gx
    return T, ok


def section3(S: Seq):
    s = S.id
    if V3:
        skip_v3("3 epipolar consistency of the prepared images", "all", s)
        return
    pl = S.prepared_list()
    ts = np.array([x[0] for x in pl])
    Twc, good = gt_poses(S, ts)
    gx = Twc[:, :3, 3]
    cand = [i for i in range(0, len(pl) - PAIR_GAP, 3) if good[i] and good[i + PAIR_GAP]
            and np.linalg.norm(gx[i + PAIR_GAP] - gx[i]) >= MIN_BASELINE]

    # GT-camera time offsets turn rotation speed into epipolar error (1 ms at 1 rad/s ~ 0.5 px): keep the
    # half of the pairs with the slowest GT rotation (the geometry under test does not depend on it)
    def omega(k):
        a, b = max(k - 1, 0), min(k + 1, len(pl) - 1)
        if not (good[a] and good[b]):
            return np.inf
        return Rotation.from_matrix(Twc[a, :3, :3].T @ Twc[b, :3, :3]).magnitude() / (ts[b] - ts[a])
    w = np.array([max(omega(i), omega(i + PAIR_GAP)) for i in cand])
    cand = [c for c, x in zip(cand, w) if x <= np.median(w)]
    if len(cand) > N_PAIRS:
        cand = [cand[k] for k in np.linspace(0, len(cand) - 1, N_PAIRS).astype(int)]
    sift = cv2.SIFT_create(nfeatures=2000)
    K = kmat(S.cal["K"])
    D = np.asarray(S.cal["D"], float)
    Ko = old_alpha0_K(S.cal)
    K85 = K.copy()
    K85[0, 0] *= 0.85
    # matches once: prepared images (prepared K) and raw images (points undistorted with K, D: reference)
    M = []
    for i in cand:
        j = i + PAIR_GAP
        a = cv2.imread(str(pl[i][1]), cv2.IMREAD_GRAYSCALE)
        b = cv2.imread(str(pl[j][1]), cv2.IMREAD_GRAYSCALE)
        x1, x2 = match(a, b, sift)
        ra = cv2.imread(str(S.frames[i][1]), cv2.IMREAD_GRAYSCALE)
        rb = cv2.imread(str(S.frames[j][1]), cv2.IMREAD_GRAYSCALE)
        y1, y2 = match(ra, rb, sift)
        if len(y1):
            y1 = cv2.undistortPoints(y1.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
            y2 = cv2.undistortPoints(y2.reshape(-1, 1, 2), K, D, P=K).reshape(-1, 2)
        if len(x1) >= 20 and len(y1) >= 20:
            M.append((i, j, x1, x2, y1, y2))
    if not M:
        row("3 epipolar error vs GT", "all", s, "median < ~1 px", "no usable pairs", "FAIL")
        return {}

    def dists(dt, which, Km):
        T, ok = gt_poses(S, ts + dt)
        out = []
        for i, j, x1, x2, y1, y2 in M:
            if not (ok[i] and ok[j]):
                continue
            Tr = np.linalg.inv(T[j]) @ T[i]                  # camera i -> camera j
            p1, p2 = (x1, x2) if which == "prep" else (y1, y2)
            out.append(epi_dist(p1, p2, Km, Km, Tr[:3, :3], Tr[:3, 3]))
        return out

    med = lambda v: float(np.median(np.concatenate(v)))
    grid = np.arange(-0.05, 0.0501, 0.005)
    errs = [med(dists(d, "prep", K)) for d in grid]
    d0 = grid[int(np.argmin(errs))]
    fine = np.arange(d0 - 0.005, d0 + 0.0051, 0.001)
    errs_f = [med(dists(d, "prep", K)) for d in fine]
    dt = float(fine[int(np.argmin(errs_f))])
    variants = {"prepared": ("prep", K), "fx*0.85": ("prep", K85), "raw+undistortPoints": ("raw", K)}
    if Ko is not None:
        variants["old alpha=0 K"] = ("prep", Ko)
    acc = {k: dists(dt, w_, Km) for k, (w_, Km) in variants.items()}
    acc0 = dists(0.0, "prep", K)
    res = {"time_offset_s": dt, "prepared_at_offset_0": dict(median_px=med(acc0))}
    for k, v in acc.items():
        allm = np.concatenate(v)
        res[k] = dict(pairs=len(v), matches=int(allm.size), median_px=float(np.median(allm)),
                      p90_px=float(np.percentile(allm, 90)))
    DETAIL.setdefault(s, {})["epipolar"] = res
    p, r = res["prepared"], res["raw+undistortPoints"]
    gt_limited = p["median_px"] <= 1.1 * r["median_px"]
    row("3 epipolar error vs GT (prepared, prepared K)", "all", s, "median < ~1 px",
        f"median {p['median_px']:.2f} px, p90 {p['p90_px']:.2f} px ({p['pairs']} pairs, {p['matches']} matches; "
        f"GT time offset {dt * 1e3:+.0f} ms, without it {res['prepared_at_offset_0']['median_px']:.2f} px)",
        "PASS" if p["median_px"] < 1.0 else ("WARN" if gt_limited else "FAIL"),
        "" if p["median_px"] < 1.0 else "GT-limited: the reference (raw images, original K + distortion) gives "
        f"{r['median_px']:.2f} px")
    rel = p["median_px"] / r["median_px"]
    row("3 prepared vs reference (raw + undistortPoints)", "all", s, "prepared <= reference (+10 %)",
        f"{p['median_px']:.2f} vs {r['median_px']:.2f} px (ratio {rel:.2f})", "PASS" if rel <= 1.1 else "FAIL")
    base = np.array([np.median(x) for x in acc["prepared"]])
    for k in ("fx*0.85", "old alpha=0 K"):
        if k in res:
            f = res[k]["median_px"] / p["median_px"]
            worse = float(np.mean(np.array([np.median(x) for x in acc[k]]) > base))   # paired, same matches
            res[k]["share_pairs_worse"] = worse
            okk = worse >= 0.8
            row(f"3 sensitivity: {k}", "all", s, "error clearly larger: worse in >= 80 % of the pairs",
                f"median {res[k]['median_px']:.2f} px ({f:.2f}x); worse in {worse:.0%} of {len(base)} pairs",
                "PASS" if okk else "WEAK", "" if okk else "test too weak to detect this K error on this sequence")
    return res



# --------------------------------------------------------------------------- 4. straightness
def valid_mask(S: Seq, prepared: bool) -> np.ndarray:
    """Pixels with image content, eroded: the prepared image has a black, curved border where the
    undistortion has no source pixel; it must not count as a line."""
    W, H = S.cal["width"], S.cal["height"]
    if prepared:
        _, mx, my = prep.undistort_maps(S.cal)
        m = ((mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)).astype(np.uint8)
    else:
        m = np.ones((H, W), np.uint8)
        m[[0, -1], :] = 0
        m[:, [0, -1]] = 0
    return cv2.erode(m, np.ones((21, 21), np.uint8)) > 0


def chains(img, min_len=150.0, mask=None):
    """LSD segments chained where they continue each other locally (gap <= 12 px, direction <= 5 deg,
    lateral offset <= 2 px from the previous segment's line); chains >= min_len px with their deviation
    from one straight line (total least squares)."""
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    g = cv2.GaussianBlur(img, (3, 3), 0).astype(np.float32)
    grad = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))
    segs = lsd.detect(img)[0]
    if segs is None:
        return []
    segs = segs.reshape(-1, 4).astype(float)
    L = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    segs = segs[L >= 15]
    if mask is not None:
        inside = lambda x, y: mask[np.clip(np.round(y).astype(int), 0, mask.shape[0] - 1),
                                   np.clip(np.round(x).astype(int), 0, mask.shape[1] - 1)]
        segs = segs[inside(segs[:, 0], segs[:, 1]) & inside(segs[:, 2], segs[:, 3])]
    used = np.zeros(len(segs), bool)
    order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
    out = []

    def direction(sg):
        d = sg[2:] - sg[:2]
        return d / np.linalg.norm(d)

    for s0 in order:
        if used[s0]:
            continue
        used[s0] = True
        chain = [segs[s0].copy()]
        for end in (1, 0):                         # grow at the tail, then at the head
            while True:
                tip_seg = chain[-1] if end else chain[0]
                tip = tip_seg[2:] if end else tip_seg[:2]
                d0 = direction(tip_seg)
                best, best_gap = None, 12.0
                nrm = np.array([-d0[1], d0[0]])
                for k in np.flatnonzero(~used):
                    sg = segs[k]
                    for flip in (False, True):
                        a, b = (sg[2:], sg[:2]) if flip else (sg[:2], sg[2:])
                        near = a if end else b
                        gap = np.linalg.norm(near - tip)
                        dk = (b - a) / np.linalg.norm(b - a)
                        lateral = abs(np.dot(near - tip, nrm))
                        if gap < best_gap and lateral <= 2.0 and np.dot(dk, d0) > np.cos(np.radians(5)):
                            best, best_gap = (k, np.r_[a, b]), gap
                if best is None:
                    break
                used[best[0]] = True
                chain.append(best[1]) if end else chain.insert(0, best[1])
        length = sum(np.linalg.norm(c[2:] - c[:2]) for c in chain)
        if length < min_len:
            continue
        # edge pixels along the chain: each sample snaps to the strongest gradient within +-3 px across the
        # segment, so the points follow the real (possibly curved) edge, not LSD's straight pieces
        pts = []
        for c in chain:
            d = (c[2:] - c[:2]) / np.linalg.norm(c[2:] - c[:2])
            nrm = np.array([-d[1], d[0]])
            for p0 in np.linspace(c[:2], c[2:], max(int(np.linalg.norm(c[2:] - c[:2]) / 3), 2)):
                offs = np.arange(-3, 3.01, 0.5)
                q = p0[None] + offs[:, None] * nrm[None]
                x, y = np.round(q[:, 0]).astype(int), np.round(q[:, 1]).astype(int)
                if x.min() < 0 or y.min() < 0 or x.max() >= grad.shape[1] or y.max() >= grad.shape[0]:
                    continue
                pts.append(q[int(np.argmax(grad[y, x]))])
        if len(pts) < 20:
            continue
        pts = np.array(pts)
        ctr = pts.mean(0)
        _, _, vt = np.linalg.svd(pts - ctr)
        dev = (pts - ctr) @ vt[1]
        # sagitta: deviation of the middle from the chord of the ends (robust to edge noise: 10 % quantiles)
        t_along = (pts - ctr) @ vt[0]
        o = np.argsort(t_along)
        k10 = max(len(o) // 10, 2)
        a_, m_, b_ = (np.median(dev[o[:k10]]), np.median(dev[o[len(o) // 2 - k10 // 2: len(o) // 2 + k10 // 2 + 1]]),
                      np.median(dev[o[-k10:]]))
        out.append(dict(segments=chain, length=length, mean_dev=float(np.abs(dev).mean()),
                        sagitta=float(abs(m_ - 0.5 * (a_ + b_)))))
    return out


def section4(S: Seq, out: Path):
    s = S.id
    if V3:
        skip_v3("4 straightness", "all", s)
        return
    pl = S.prepared_list()
    if not np.any(S.cal["D"]):
        row("4 straightness", "all", s, "-", "pinhole input", "SKIPPED")
        return
    m_raw, m_prep = valid_mask(S, False), valid_mask(S, True)
    best, best_len = None, -1
    for i in np.linspace(0, len(pl) - 1, 25).astype(int):
        im = cv2.imread(str(pl[i][1]), cv2.IMREAD_GRAYSCALE)
        L = sum(c["length"] for c in chains(im, 200, m_prep))
        if L > best_len:
            best, best_len = i, L
    raw = cv2.imread(str(S.frames[best][1]), cv2.IMREAD_GRAYSCALE)
    ours = cv2.imread(str(pl[best][1]), cv2.IMREAD_GRAYSCALE)
    cr, co = chains(raw, mask=m_raw), chains(ours, mask=m_prep)
    # long lines only, weighted by length: the bending grows with the distance from the centre
    wmean = lambda c: float(np.average([x["sagitta"] for x in c], weights=[x["length"] for x in c])) if c else np.nan
    mr, mo = wmean(cr), wmean(co)
    DETAIL.setdefault(s, {})["straightness"] = dict(frame=int(best), raw_chains=len(cr), prepared_chains=len(co),
                                                    raw_mean_dev_px=mr, prepared_mean_dev_px=mo)
    row("4 straightness (LSD chains >= 150 px, edge pixels)", "all", s, "prepared clearly straighter than raw",
        f"frame {best}: length-weighted sagitta raw {mr:.2f} px ({len(cr)} chains) vs prepared {mo:.2f} px ({len(co)} chains)",
        "PASS" if np.isfinite(mr) and np.isfinite(mo) and mo < 0.7 * mr else "WEAK")
    vis = []
    for im, cs in ((raw, cr), (ours, co)):
        v = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        for c in cs:
            col = (0, 0, 255) if c["sagitta"] > 1.0 else (0, 200, 0)
            for sg in c["segments"]:
                cv2.line(v, tuple(int(x) for x in sg[:2]), tuple(int(x) for x in sg[2:]), col, 2)
        vis.append(v)
    canvas = np.hstack([vis[0], np.full((raw.shape[0], 8, 3), 255, np.uint8), vis[1]])
    cv2.putText(canvas, f"raw: {mr:.2f} px", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.putText(canvas, f"prepared: {mo:.2f} px", (raw.shape[1] + 18, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    cv2.imwrite(str(out / f"straight_{S.name}.png"), canvas)


# --------------------------------------------------------------------------- 5. DPV-SLAM input path
def load_dpvo_stream():
    spec = importlib.util.spec_from_file_location("dpvo_stream", REPO / "systems" / "DPVO" / "dpvo" / "stream.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)           # cv2, numpy, multiprocessing only
    return mod


class _Q:
    def __init__(self):
        self.items = []

    def put(self, x):
        self.items.append(x)


def section5(S: Seq, scratch: Path):
    s = S.id
    stream = load_dpvo_stream()
    pl = S.prepared_list()
    d = scratch / f"dpvo_{S.name}"
    shutil.rmtree(d, ignore_errors=True)
    (d / "rgb").mkdir(parents=True)
    for _, p in pl[:50]:
        os.symlink(p, d / "rgb" / p.name)
    q = _Q()
    cam = json.loads((S.prep / "camera.json").read_text()) if (S.prep / "camera.json").exists() else None
    calib = np.loadtxt(S.prep / "calib.txt", ndmin=1)
    K = calib[:4]
    first = cv2.imread(str(pl[0][1]))
    if cam is not None and cam["model"] == "equidistant":       # dpvo_run.fisheye_stream (eval/prep/fisheye.py)
        spec = importlib.util.spec_from_file_location("dpvo_run", REPO / "jobs" / "scripts" / "dpvo_run.py")
        dr = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(dr)
        dr.fisheye_stream(q, str(d / "rgb"), cam, 1, 0)
        from eval.prep.fisheye import FisheyeUndistorter
        first = FisheyeUndistorter(cam)(first)
        how = "fisheye_stream: eval/prep/fisheye.py remap"
    else:                                                        # DPVO's own image_stream (cv2.undistort if D)
        stream.image_stream(q, str(d / "rgb"), str(S.prep / "calib.txt"), 1, 0)
        if len(calib) > 4:
            first = cv2.undistort(first, kmat(K), calib[4:])
        how = "image_stream: cv2.undistort(raw, K, D)" if len(calib) > 4 else "image_stream: raw pixels"
    items = [x for x in q.items if x[0] >= 0]
    shapes = {x[1].shape for x in items}
    intr = {tuple(np.round(x[2], 6)) for x in items}
    W, H = S.cal["width"], S.cal["height"]
    exp_shape = (H - H % 16, W - W % 16, 3)
    ok_k = intr == {tuple(np.round(K, 6))}
    ok_s = shapes == {exp_shape}
    # one undistortion only, by the stream: first image == raw file undistorted once (cropped)
    first = first[: exp_shape[0], : exp_shape[1]]
    same_px = np.array_equal(items[0][1], first)
    DETAIL.setdefault(s, {})["dpvo_dry_run"] = dict(n=len(items), intrinsics=[list(x) for x in intr],
                                                    shapes=[list(x) for x in shapes])
    row("5 DPVO image_stream dry run (50 frames)", "dpvo", s,
        f"K {fmt(K)}, image {exp_shape} (crop to /16: {H % 16}, {W % 16} px), pixels = {how}",
        f"K {', '.join(fmt(x) for x in intr)}; shapes {sorted(shapes)}; pixels {'identical' if same_px else 'DIFFER'}",
        "PASS" if ok_k and ok_s and same_px else "FAIL",
        "real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the "
        "bottom/right only")


def section5_static():
    """Config and code path, read from the files."""
    rs = (REPO / "jobs" / "scripts" / "run_one.sh").read_text()
    cm = (REPO / "jobs" / "common.sh").read_text()
    dr = (REPO / "jobs" / "scripts" / "dpvo_run.py").read_text()
    stream = (REPO / "systems" / "DPVO" / "dpvo" / "stream.py").read_text()
    default_yaml = yaml.safe_load((REPO / "systems" / "DPVO" / "config" / "default.yaml").read_text())
    from_cfg = subprocess.run(["git", "-C", str(REPO / "systems" / "DPVO"), "show", "HEAD:dpvo/config.py"],
                              capture_output=True, text=True).stdout
    m = re.search(r"_C\.CLASSIC_LOOP_CLOSURE\s*=\s*(\w+)", from_cfg)
    classic_default = m.group(1) if m else "?"
    classic = default_yaml.get("CLASSIC_LOOP_CLOSURE", classic_default)
    stride = "DPVO_STRIDE:-1" in rs
    lc = "LOOP_CLOSURE True" in cm and "DPVO_OPTS-LOOP_CLOSURE True" in rs
    seed = "--seed $(( ${RUN_ID:-1} - 1 ))" in rs
    row("5 DPVO config", "dpvo", "-", "stride 1, LOOP_CLOSURE True, CLASSIC_LOOP_CLOSURE False, seed = RUN_ID - 1",
        f"stride default 1: {stride}; LOOP_CLOSURE True: {lc}; CLASSIC_LOOP_CLOSURE: {classic}; seed: {seed}",
        "PASS" if stride and lc and seed and str(classic) == "False" else "FAIL",
        "seeds 0-4 come from RUN_ID 1-5 (jobs submit 5 runs)")
    chain = ("--prepared \"$IN\"" in rs and "calib.txt" in dr and "image_stream" in dr
             and "if len(calib) > 4:" in stream and "fisheye_stream" in dr and "check_square_pixels" in dr)
    row("5 DPVO code path", "dpvo", "-", "run_one.sh -> dpvo_run.py --prepared -> image_stream(calib.txt: K + radtan D "
        "-> cv2.undistort inside DPVO) or fisheye_stream (eval/prep/fisheye.py)", "found" if chain else "not found",
        "PASS" if chain else "FAIL", "dpvo_run.py refuses calib.txt not matching camera.json or fx/fy off by >= 1 %")
    mr = (REPO / "jobs" / "scripts" / "mast3r_run.py").read_text()
    ms = (REPO / "jobs" / "scripts" / "meta_setup.py").read_text()
    code_d = '"weights_sha256": sha256_file(weights)' in dr
    code_m = '"weights_sha256": {p.name: sha256_file(p) for p in ckpts}' in mr
    row("5 weights_sha256 written (code)", "dpvo/mast3r", "-", "dpvo_run.py and mast3r_run.py put weights_sha256 "
        "into meta.json system_specific", f"dpvo_run.py: {code_d}; mast3r_run.py: {code_m}",
        "PASS" if code_d and code_m else "FAIL")
    # chunked hashing gives the same digest as hashlib on the whole file
    from eval.run_format import sha256_file
    with tempfile.NamedTemporaryFile() as f:
        blob = os.urandom(3 * (1 << 20) + 17)
        f.write(blob)
        f.flush()
        same = sha256_file(f.name) == hashlib.sha256(blob).hexdigest()
    row("5 sha256_file (1 MiB chunks) = hashlib", "-", "-", "identical digest", "identical" if same else "DIFFERENT",
        "PASS" if same else "FAIL")
    # real runs on version-2 input (cluster): the field must be there
    metas = []
    for sysname in ("dpvo", "mast3r"):
        for f in RESULTS.glob(f"**/{sysname}/*/*/run_*/out/meta.json"):
            m = json.loads(f.read_text())
            if m.get("undistortion_version") == prep.UNDISTORTION_VERSION:
                metas.append((sysname, f, bool((m.get("system_specific") or {}).get("weights_sha256"))))
    if metas:
        bad = [str(f.relative_to(RESULTS)) for _, f, ok in metas if not ok]
        row("5 weights_sha256 in meta.json of version-2 runs", "dpvo/mast3r", "-", "present in every run",
            f"{len(metas) - len(bad)}/{len(metas)} runs", "PASS" if not bad else "FAIL", ", ".join(bad[:5]))
    else:
        row("5 weights_sha256 in meta.json of version-2 runs", "dpvo/mast3r", "-", "present in every run",
            "no version-2 DPV-SLAM / MASt3R-SLAM runs yet", "SKIPPED", "needs the GPU reruns")
    ver = "undistortion_version=undistortion_version(prepared)" in ms
    row("5 undistortion_version in run meta.json (code)", "all", "-", "meta_setup.py copies it from the prepared "
        "meta.yaml; summaries keep versions apart", f"meta_setup.py: {ver}", "PASS" if ver else "FAIL")
    nan_code = "pose, cm, cmean, ne = None" in dr and "pose is not None, pose" in dr
    hits = []
    for f in sorted((RESULTS / "dpvo").glob("*/*/run_1/out/poses_per_image.csv"))[:5]:
        T = pd.read_csv(f)
        pre = T[T["state"] == "NOT_INITIALIZED"]
        hits.append(bool(len(pre)) and bool((pre["pose_valid"] == 0).all()) and bool(pre[["tx", "qw"]].isna().all().all()))
    if not hits:      # no DPV-SLAM runs under RESULTS yet: only the code can be checked
        row("5 pre-init frames NaN, pose_valid 0", "dpvo", "-", "code + existing runs",
            f"code: {'pose None until initialised' if nan_code else 'not found'}; no DPV-SLAM run_1 under {RESULTS}",
            "SKIPPED" if nan_code else "FAIL", "needs a DPV-SLAM run (--results-root / $RESULTS_ROOT)")
    else:
        row("5 pre-init frames NaN, pose_valid 0", "dpvo", "-", "code + existing runs",
            f"code: {'pose None until initialised' if nan_code else 'not found'}; {sum(hits)}/{len(hits)} run_1 files "
            "have NOT_INITIALIZED rows all NaN / pose_valid 0", "PASS" if nan_code and all(hits) else "FAIL")


# --------------------------------------------------------------------------- 6. DPV-SLAM gauge
def section6():
    pg = (REPO / "systems" / "DPVO" / "dpvo" / "patchgraph.py").read_text()
    dp = (REPO / "systems" / "DPVO" / "dpvo" / "dpvo.py").read_text()
    lt = (REPO / "systems" / "DPVO" / "dpvo" / "loop_closure" / "long_term.py").read_text()
    dr = (REPO / "jobs" / "scripts" / "dpvo_run.py").read_text()
    io = (REPO / "eval" / "runs" / "io.py").read_text()
    body = pg[pg.index("def normalize"):pg.index("@property", pg.index("def normalize"))]
    rec = '"normalize", self.vamr_gauge' in body and "self.vamr_gauge += 1" in body
    before = body.index("vamr_log.append") < body.index("SE3(self.poses_[[0]]).inv()")
    callers = [ln.strip() for ln in (dp + lt).splitlines() if ".normalize()" in ln]
    prop = "self.pg.vamr_log = log" in dp
    row("6 fork records every normalize()", "dpvo", "-", "k, frame, n, scale, anchor A (after scaling, before "
        "re-anchoring); all callers", f"record: {rec}; A read before re-anchor: {before}; callers via "
        f"PatchGraph.normalize: {callers}; DPVO.vamr_log forwarded to the patch graph: {prop}",
        "PASS" if rec and before and prop and all(c == "self.pg.normalize()" for c in callers) else "FAIL")
    runner = all(x in dr for x in ('"gauge_id": slam.pg.vamr_gauge', "write_gauge_csv", '"final_gauge_id"',
                                   'rec[0] == "normalize"'))
    row("6 runner writes gauge_log.csv, gauge_id, meta", "dpvo", "-", "gauge_log.csv + gauge_id column + "
        "meta.json gauge block (update and terminate)", "found" if runner else "missing", "PASS" if runner else "FAIL")
    ev = "correct_online(frames, raw, meta)" in io
    row("6 eval maps online poses into the final gauge", "dpvo", "-", "load_run -> dpvo_gauge.correct_online "
        "(online ATE, online-final diff, scale drift, plots)", "found" if ev else "missing", "PASS" if ev else "FAIL")
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "eval/tests/test_dpvo_gauge.py"],
                       cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"})
    last = (r.stdout.strip().splitlines() or ["?"])[-1]
    row("6 synthetic gauge test (exact, noise, format, load_run)", "dpvo", "-",
        "position error < 1e-6 m, step ratio 1.0; noise not amplified", last, "PASS" if r.returncode == 0 else "FAIL",
        "eval/tests/test_dpvo_gauge.py; normalize() reimplemented in numpy (lietorch SE3 is a CUDA extension): "
        "t *= s, then T_cw <- T_cw * A^-1")
    old = sorted((RESULTS / "dpvo").glob("*/*/run_*/out"))
    with_log = [p for p in old if (p / "gauge_log.csv").exists()]
    row("6 gauge records in existing DPV-SLAM runs", "dpvo", "e.g. euroc/V2_02_medium run_1",
        "gauge_log.csv present", f"{len(with_log)}/{len(old)} runs", "SKIPPED" if not with_log else "PASS",
        "runs predate the fix: verifying the gauge on real data needs a GPU rerun")


# --------------------------------------------------------------------------- 7. MASt3R-SLAM input path
def mast3r_K_frame(W, H, calib, center=True, img_size=512):
    """Intrinsics.from_calib + resize_img(..., return_transformation=True) of MASt3R-SLAM, in numpy/PIL."""
    fx, fy, cx, cy = calib[:4]
    K = kmat([fx, fy, cx, cy])
    dist = np.zeros(4) if len(calib) <= 4 else np.array(calib[4:])
    K_opt, _ = cv2.getOptimalNewCameraMatrix(K, dist, (W, H), 0, (W, H), centerPrincipalPoint=center)
    S_ = max(W, H)
    new = tuple(int(round(x * img_size / S_)) for x in (W, H))        # dust3r _resize_pil_image
    Wr, Hr = new
    cxr, cyr = Wr // 2, Hr // 2
    halfw, halfh = ((2 * cxr) // 16) * 8, ((2 * cyr) // 16) * 8
    if Wr == Hr:
        halfh = 3 * halfw / 4
    crop_w, crop_h = int(2 * halfw), int(2 * halfh)
    scale_w, scale_h = W / Wr, H / Hr
    hcw, hch = (Wr - crop_w) / 2, (Hr - crop_h) / 2
    Kf = K_opt.copy()
    Kf[0, 0], Kf[1, 1] = K_opt[0, 0] / scale_w, K_opt[1, 1] / scale_h
    Kf[0, 2], Kf[1, 2] = K_opt[0, 2] / scale_w - hcw, K_opt[1, 2] / scale_h - hch
    return K_opt, Kf, (crop_w, crop_h), (Wr, Hr)


def section7(S: Seq):
    s = S.id
    m3 = yaml.safe_load((S.prep / "mast3r_calib.yaml").read_text())
    calib = [float(x) for x in m3["calibration"]]
    K_prep = np.loadtxt(S.prep / "calib.txt", ndmin=1)    # K + the distortion MASt3R-SLAM undistorts itself (radtan)
    ok4 = len(calib) == len(K_prep) and np.allclose(calib, K_prep, atol=1e-6)
    row("7 mast3r_calib.yaml", "mast3r", s, f"= calib.txt {fmt(K_prep, 6)}", fmt(calib, 6),
        "PASS" if ok4 else "FAIL")
    img = cv2.imread(str(S.prepared_list()[0][1]))
    cam = json.loads((S.prep / "camera.json").read_text()) if (S.prep / "camera.json").exists() else None
    if cam is not None and cam["model"] == "equidistant":    # mast3r_run.read_img: eval/prep/fisheye.py first
        from eval.prep.fisheye import FisheyeUndistorter
        img = FisheyeUndistorter(cam)(img)
    W, H = int(m3["width"]), int(m3["height"])
    K_opt, Kf, crop, resized = mast3r_K_frame(W, H, calib)
    # the image itself, as get_image + resize_img would produce it
    import PIL.Image
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    dist = np.zeros(4) if len(calib) <= 4 else np.array(calib[4:])
    mapx, mapy = cv2.initUndistortRectifyMap(kmat(calib[:4]), dist, None, K_opt, (W, H), cv2.CV_32FC1)
    rem = cv2.remap(rgb, mapx, mapy, cv2.INTER_LINEAR)
    pim = PIL.Image.fromarray(rem).resize(resized, PIL.Image.LANCZOS)
    Wr, Hr = pim.size
    pim = pim.crop((Wr // 2 - crop[0] // 2, Hr // 2 - crop[1] // 2, Wr // 2 + crop[0] // 2, Hr // 2 + crop[1] // 2))
    ar = Kf[0, 0] / Kf[1, 1]
    exp = MAST3R_EXPECTED.get(seq_key(S.ds, S.name))
    DETAIL.setdefault(s, {})["mast3r"] = dict(K_opt=[K_opt[0, 0], K_opt[1, 1], K_opt[0, 2], K_opt[1, 2]],
                                              K_frame=[Kf[0, 0], Kf[1, 1], Kf[0, 2], Kf[1, 2]],
                                              image=list(pim.size), resized=list(resized), input=[W, H])
    row("7 MASt3R K_frame fx/fy", "mast3r", s, "|fx/fy - fx_in/fy_in| < 0.5 %" + (f"; ~{exp[0]}/{exp[1]}" if exp else ""),
        f"K_frame {fmt([Kf[0, 0], Kf[1, 1], Kf[0, 2], Kf[1, 2]], 2)}, fx/fy {ar:.4f}, image {pim.size[0]}x{pim.size[1]}",
        "PASS" if abs(ar / (calib[0] / calib[1]) - 1) < TOL_K and (not exp or abs(Kf[0, 0] / exp[0] - 1) < 0.01)
        else "FAIL",
        "reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K")
    zoom = K_opt[0, 0] / calib[0]
    row("7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp)", "mast3r", s, "info",
        f"K_opt {fmt([K_opt[0, 0], K_opt[1, 1], K_opt[0, 2], K_opt[1, 2]], 2)}: zoom {zoom:.4f} (same for x and y), "
        f"pp moved by ({K_opt[0, 2] - calib[2]:+.1f}, {K_opt[1, 2] - calib[3]:+.1f}) px", "INFO",
        "upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; "
        "K_frame accounts for it, pixels stay square")


def section7_static():
    c = yaml.safe_load((REPO / "systems" / "MASt3R-SLAM" / "config" / "eval_calib.yaml").read_text())
    b = yaml.safe_load((REPO / "systems" / "MASt3R-SLAM" / "config" / "base.yaml").read_text())
    rc = (REPO / "jobs" / "common.sh").read_text()
    cfg_default = "eval_calib.yaml" in rc or "eval_calib.yaml" in (REPO / "jobs" / "scripts" / "mast3r_run.py").read_text()
    ok = c.get("use_calib") is True and c.get("single_thread") is True and c["dataset"]["subsample"] == 2
    row("7 MASt3R config", "mast3r", "-", "eval_calib.yaml: use_calib True, single_thread True, subsample 2 (default)",
        f"use_calib {c.get('use_calib')}, single_thread {c.get('single_thread')}, subsample {c['dataset']['subsample']}, "
        f"center_principle_point {b['dataset']['center_principle_point']}; default config: {cfg_default}",
        "PASS" if ok and cfg_default else "FAIL", "main.py --calib sets use_calib True as well")


# --------------------------------------------------------------------------- 8. ORB-SLAM3 on CPU
def section8(S: Seq, runs: int, work: Path):
    s = S.id
    from eval.runs import postprocess
    mono = REPO / "systems" / "ORB_SLAM3" / "Examples" / "Monocular" / "mono_tum"
    vocab = REPO / "systems" / "ORB_SLAM3" / "Vocabulary" / "ORBvoc.txt"
    res = []
    for r in range(1, runs + 1):
        d = work / "orbslam3" / S.ds / S.name / f"run_{r}"
        shutil.rmtree(d, ignore_errors=True)
        (d / "out").mkdir(parents=True)
        t0 = time.time()
        p = subprocess.run([str(mono), "--vocab", str(vocab), "--settings", str(S.prep / "orbslam3.yaml"),
                            "--sequence_dir", str(S.prep), "--output_dir", str(d / "out"), "--no_viewer"],
                           capture_output=True, text=True)
        (d / "out" / "stdout.log").write_text(p.stdout + p.stderr)
        if p.returncode != 0 or not (d / "out" / "traj_kf.txt").exists():
            res.append(dict(run=r, ok=False, rc=p.returncode))
            continue
        m = postprocess.postprocess(d, S.prep, make_plots=False)
        kf = (m["ate"]["kf"]["largest_map"] or {}).get("rmse")
        res.append(dict(run=r, ok=bool(m["ok"]), ate_kf=kf, coverage_final=m["coverage"]["final"],
                        coverage_largest=m["coverage"]["largest_final_map"], seconds=time.time() - t0))
        print(f"[orb] {s} run {r}: ATE kf {kf}, coverage {m['coverage']['final']:.2f}", flush=True)
    DETAIL.setdefault(s, {})["orbslam3"] = res
    ate = [x["ate_kf"] for x in res if x.get("ate_kf") is not None]
    cov = [x["coverage_final"] for x in res if "coverage_final" in x]
    sr = RESULTS / "orbslam3" / "summary_runs.csv"
    old = pd.read_csv(sr) if sr.exists() else pd.DataFrame(columns=["dataset", "sequence", "ok", "ate_kf_rmse",
                                                                     "coverage_final"])
    old = old[(old["dataset"] == S.ds) & (old["sequence"] == S.name)]
    o_ate = float(old.loc[old["ok"], "ate_kf_rmse"].median()) if len(old) else np.nan
    o_cov = float(old["coverage_final"].median()) if len(old) else np.nan
    paper = PAPER_ORB.get(s)
    if not ate:
        row("8 ORB-SLAM3 ATE kf (CPU, new preparation)", "orbslam3", s, "runs succeed", f"{len(res)} runs, none ok",
            "FAIL")
        return
    a = float(np.median(ate))
    flag = []
    if np.isfinite(o_ate) and abs(a / o_ate - 1) > 0.3:
        flag.append(f"vs old {a / o_ate - 1:+.0%}")
    if paper and abs(a / paper - 1) > 0.3:
        flag.append(f"vs paper {a / paper - 1:+.0%}")
    row("8 ORB-SLAM3 ATE kf (CPU, new preparation)", "orbslam3", s,
        f"old median {o_ate:.4f} m (cov {o_cov:.2f})" + (f", paper {paper:.3f} m" if paper else ", paper n/a"),
        f"median {a:.4f} m over {len(ate)}/{len(res)} runs (each {', '.join(f'{x:.4f}' for x in ate)}), "
        f"cov {np.median(cov):.2f}", "FLAG" if flag else "PASS", "; ".join(flag) + (" (> +-30 %)" if flag else ""))


# --------------------------------------------------------------------------- report
def write_report(out: Path, args, seqs, missing, t_total):
    stamp = date.today().isoformat()
    js = out / f"verify_static_{stamp}.json"
    md = out / f"verify_static_{stamp}.md"
    js.write_text(json.dumps(dict(date=stamp, args=vars(args) | {"data_root": str(args.data_root)},
                                  sequences=[S.id for S in seqs], missing=missing, rows=ROWS, detail=DETAIL,
                                  runtime_s=t_total), indent=2, default=str))
    lines = [f"# Static pipeline verification ({stamp})", "",
             f"Sequences: {', '.join(S.id for S in seqs)}. Missing on the data disk: {', '.join(missing) or 'none'}.",
             f"Runtime {t_total / 60:.1f} min. Details: `{js.name}`.", "",
             "| check | system | sequence | expected | measured | status |", "|---|---|---|---|---|---|"]
    for r in ROWS:
        m = r["measured"] + (f" — {r['note']}" if r["note"] else "")
        lines.append(f"| {r['check']} | {r['system']} | {r['sequence']} | {r['expected']} | {m} | {r['status']} |")
    counts = pd.Series([r["status"] for r in ROWS]).value_counts().to_dict()
    lines += ["", f"Counts: {counts}", "", "## Remaining GPU-only checks", "",
              "- DPV-SLAM gauge on real runs: rerun with the fork at `1ff3aba` (gauge_log.csv), check online ATE "
              "after `map_to_final_gauge` against traj_final, e.g. euroc/V2_02_medium.",
              "- DPV-SLAM accuracy vs paper (ATE [m]): fr1_floor 0.057, fr1_desk 0.018, V2_02 0.011, V2_03 0.040.",
              "- MASt3R-SLAM (calibrated) accuracy vs paper (ATE [m]): fr1_floor 0.025, fr1_desk 0.016, V2_02 0.025, "
              "V2_03 0.043.",
              "- Upstream comparison runs: DPVO on raw fr1_floor (its own cv2.undistort), MASt3R-SLAM on raw V2_03 "
              "(its own calibration path), against the same runs on the prepared input.",
              "- MASt3R-SLAM K_frame and image size as logged by a real run (meta.json input_*), against section 7."]
    md.write_text("\n".join(lines) + "\n")
    print(f"-> {js}\n-> {md}")


def main(argv=None):
    global MAX_PIX_FRAMES, RESULTS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--static-only", action="store_true", help="no GPU: every section here is static (required)")
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--sequences", nargs="*", default=DEFAULT_SEQUENCES)
    ap.add_argument("--out", type=Path, default=REPO / "results" / "checks")
    ap.add_argument("--work", type=Path, default=None, help="ORB-SLAM3 runs and temp files (default <data-root>/work)")
    ap.add_argument("--skip-prepare", action="store_true", help="use the prepared sequences as they are")
    ap.add_argument("--skip-orb", action="store_true")
    ap.add_argument("--orb-runs", type=int, default=5)
    ap.add_argument("--orb-sequences", nargs="*", default=["tum/fr1_desk", "tum/fr1_floor", "euroc/V2_02_medium"])
    ap.add_argument("--pixel-frames", type=int, default=None, help="limit the pixel check (default: all frames)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--results-root", type=Path, default=None,
                    help="earlier runs to inspect (default: $RESULTS_ROOT, else <repo>/results)")
    a = ap.parse_args(argv)
    if not a.static_only:
        ap.error("only --static-only is implemented (no GPU)")
    MAX_PIX_FRAMES = a.pixel_frames
    if a.results_root:
        RESULTS = a.results_root
    print(f"[verify] earlier runs read from {RESULTS}", flush=True)
    t_start = time.time()
    a.out.mkdir(parents=True, exist_ok=True)
    work = a.work or (a.data_root / "work")
    work.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="verify_"))
    entries = prep.load_config()
    seqs, missing = [], []
    for sid in a.sequences:
        ds, name = sid.split("/")
        e = prep.find_entry(entries, ds, name)
        S = Seq(e, a.data_root)
        (seqs if S.raw.is_dir() else missing).append(S if S.raw.is_dir() else sid)
    for sid in WANTED_OTHER:
        missing.append(sid)
        row("data available", "-", sid, "raw sequence on the data disk", "missing", "SKIPPED",
            "dataset not on the SSD")
    for S in seqs:
        S.load()
        print(f"== {S.id}: {len(S.frames)} frames, model {S.cal['model']}", flush=True)
        t0 = None
        if not a.skip_prepare:
            t0 = time.time()
            prep.prepare(S.entry, a.data_root, force=True)
            t0 = time.time() - t0
        section1(S, t0)
    old_values_search(seqs)
    assert_fires()
    for S in seqs:
        section2(S, a.out, a.jobs)
        section3(S)
        section4(S, a.out)
        section5(S, scratch)
        section7(S)
    section5_static()
    section6()
    section7_static()
    if not a.skip_orb:
        for sid in a.orb_sequences:
            S = next((x for x in seqs if x.id == sid), None)
            if S is None:
                row("8 ORB-SLAM3 ATE kf", "orbslam3", sid, "-", "sequence not prepared", "SKIPPED")
            else:
                section8(S, a.orb_runs, work)
    shutil.rmtree(scratch, ignore_errors=True)
    write_report(a.out, a, seqs, missing, time.time() - t_start)


if __name__ == "__main__":
    main()
