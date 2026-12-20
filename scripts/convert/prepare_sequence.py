"""Turn a raw dataset sequence into the common input layout used by every system.

    <prepared root>/<dataset>/<sequence>/   (--prepared-root, else $PREPARED_ROOT, else $DATA_ROOT/prepared)
        rgb/000000.png ...   symlinks to the raw (distorted) dataset images: nothing is resampled
        rgb.txt              'timestamp[s] rgb/000000.png'  (TUM style; read by all runners)
        camera.json          model, size, K, D of the raw images (eval/prep/camera.py)
        calib.txt            'fx fy cx cy [k1 k2 p1 p2 [k3]]' (DROID-SLAM / DPVO: they undistort radtan themselves;
                             equidistant: K only, the wrapper undistorts with eval/prep/fisheye.py first)
        mast3r_calib.yaml    width/height/calibration [fx fy cx cy, distortion]  (MASt3R-SLAM --calib; same rule)
        orbslam3.yaml        ORB-SLAM3 monocular settings (PinHole + k1 k2 p1 p2 [k3], or KannalaBrandt8)
        gt_tum.txt           ground truth in TUM format, camera frame where an extrinsic is known
        meta.yaml            source paths, calibration used, preparation version (written last)

Every system gets the raw distorted images and undistorts them itself (ORB-SLAM3: keypoints only;
DPVO / DROID-SLAM: cv2.undistort; MASt3R-SLAM: its Intrinsics remap). Equidistant (fisheye) cameras are
native in ORB-SLAM3 only; the other wrappers remap them with eval/prep/fisheye.py (target K = original K).

CLI:
    python scripts/convert/prepare_sequence.py --all
    python scripts/convert/prepare_sequence.py --dataset euroc --sequence MH_04_difficult
        [--data-root $DATA_ROOT] [--prepared-root $PREPARED_ROOT]
Raw input from <data-root>/raw/<path>. Output to --prepared-root, else $PREPARED_ROOT (jobs/common.sh), else
<data-root>/prepared: the folder run_one.sh reads.

A sequence prepared by an older version (meta.yaml without the current UNDISTORTION_VERSION, e.g. the
undistorted images of version 2) is prepared again, and its sequence_signals.csv (image statistics of the old images) is removed.
A sequence whose images are current but whose GT conversion is older (meta.yaml gt_version below
eval/gt_convert.GT_VERSION of its format, e.g. Bonn before the marker -> camera conversion) gets only
gt_tum.txt and meta.yaml rewritten: the images, and every run made on them, stay valid (runs need a new
evaluation against the new gt_tum.txt).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from eval import gt_convert  # noqa: E402
from eval.prep import camera as cammod  # noqa: E402


# --------------------------------------------------------------------------- config
def load_config(path=REPO / "configs" / "sequences.yaml") -> list[dict]:
    return yaml.safe_load(Path(path).read_text())["sequences"]


def find_entry(entries, dataset, sequence) -> dict:
    for e in entries:
        if e["dataset"] == dataset and e["sequence"] == sequence:
            return e
    raise KeyError(f"{dataset}/{sequence} not in sequences.yaml")


def resolve(raw: Path, rel: str) -> Path:
    """Resolve a path relative to the raw sequence dir; globs must match exactly one file."""
    p = (raw / rel)
    if any(c in rel for c in "*?["):
        hits = sorted(glob.glob(str(p)))
        if len(hits) != 1:
            raise FileNotFoundError(f"pattern {p} matched {len(hits)} files")
        return Path(hits[0])
    return p


# --------------------------------------------------------------------------- frames
def _numeric_rows(path: Path):
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        yield s.replace(",", " ").split()


def list_frames(entry: dict, raw: Path) -> list[tuple[float, Path]]:
    fmt, images = entry["format"], entry["images"]
    if fmt in ("euroc", "lamaria"):  # ASL: data.csv '#timestamp [ns],filename'
        csv = raw / images
        return [(int(r[0]) * 1e-9, csv.parent / "data" / r[1]) for r in _numeric_rows(csv)]
    if fmt in ("tum", "bonn"):       # rgb.txt 'timestamp rgb/xxx.png'
        lst = raw / images
        return [(float(r[0]), raw / r[1]) for r in _numeric_rows(lst)]
    if fmt == "uzhfpv":              # left_images.txt '# id timestamp image_name'
        lst = raw / images
        return [(float(r[1]), raw / r[2]) for r in _numeric_rows(lst)]
    if fmt == "tartanair":           # no timestamps: t_i = i / fps (same rule as gt_convert)
        files = sorted(raw.glob(images))
        return [(i / float(entry["fps"]), f) for i, f in enumerate(files)]
    raise ValueError(f"unknown format {fmt}")


# --------------------------------------------------------------------------- calibration
def load_calib(entry: dict, raw: Path) -> dict:
    c = entry["calibration"]
    src = c.get("source", "inline")
    if src == "inline":
        return dict(model=c.get("model", "pinhole"), width=int(c["width"]), height=int(c["height"]),
                    K=list(map(float, c["intrinsics"])), D=list(map(float, c.get("distortion", []))))
    f = resolve(raw, c["file"])
    if src == "eth3d_txt":           # ETH3D calibration.txt 'fx fy cx cy' (images already undistorted)
        K = list(map(float, f.read_text().split()[:4]))
        first = next(iter(list_frames(entry, raw)))[1]
        img = cv2.imread(str(first), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise IOError(f"cannot read {first}")
        return dict(model="pinhole", width=int(img.shape[1]), height=int(img.shape[0]), K=K, D=[], file=str(f))
    if src == "lamaria_json":        # LaMAria pinhole_calibrations/<seq>.json, cam0 = left (PINHOLE, rectified)
        cam = json.loads(f.read_text())[c.get("camera", "cam0")]
        if cam["model"] != "PINHOLE":
            raise ValueError(f"{f}: expected a PINHOLE camera, got {cam['model']}")
        return dict(model="pinhole", width=int(cam["resolution"]["width"]),
                    height=int(cam["resolution"]["height"]), K=list(map(float, cam["params"][:4])), D=[],
                    file=str(f))
    d = yaml.safe_load(f.read_text())
    if src == "sensor_yaml":         # ASL sensor.yaml
        model = {"radial-tangential": "radtan", "radtan": "radtan", "equidistant": "equidistant",
                 "none": "pinhole"}.get(d.get("distortion_model", "radial-tangential"), "radtan")
        D = list(map(float, d.get("distortion_coefficients", [])))
        if not any(D):
            model = "pinhole"
        return dict(model=model, width=int(d["resolution"][0]), height=int(d["resolution"][1]),
                    K=list(map(float, d["intrinsics"])), D=D, file=str(f))
    if src == "kalibr":
        cam = d["cam0"]
        model = {"radtan": "radtan", "equidistant": "equidistant"}[cam["distortion_model"]]
        return dict(model=model, width=int(cam["resolution"][0]), height=int(cam["resolution"][1]),
                    K=list(map(float, cam["intrinsics"])), D=list(map(float, cam["distortion_coeffs"])),
                    file=str(f))
    raise ValueError(f"unknown calibration source {src}")


# 3: raw distorted images (symlinks), every system undistorts itself (eval/prep/fisheye.py for fisheye in the
#    wrappers of DROID-SLAM / DPVO / MASt3R-SLAM)
# 2: undistorted images keep the original K (1: OpenCV's optimal new K with alpha=0 / balance=0, which
#    made the pixels non-square on EuRoC, fx/fy = 0.85, and zoomed in ~5 % on TUM fr1/fr2)
UNDISTORTION_VERSION = 3
MAX_ASPECT_DEVIATION = cammod.MAX_ASPECT_DEVIATION      # |fx/fy - 1| of the K given to the systems


def check_square_pixels(K, what: str) -> None:
    K = np.asarray(K, float)
    cammod.check_square_pixels([K[0, 0], K[1, 1], K[0, 2], K[1, 2]] if K.ndim == 2 else K, what)


def camera_of(cal: dict) -> dict:
    """camera.json content: model (pinhole when there is no distortion), size, K, D."""
    D = [float(v) for v in cal.get("D") or []]
    model = cal["model"] if cal["model"] != "pinhole" and any(D) else "pinhole"
    if model not in cammod.MODELS:
        raise ValueError(f"unknown distortion model {cal['model']}")
    if model == "equidistant" and len(D) < 4:
        raise ValueError(f"equidistant camera needs 4 coefficients, got {D}")
    return {"model": model, "width": int(cal["width"]), "height": int(cal["height"]),
            "K": [float(v) for v in cal["K"][:4]], "D": D if model != "pinhole" else []}


def system_calib(cam: dict) -> list[float]:
    """fx fy cx cy plus the distortion a system undistorts itself (radtan); K only for pinhole and
    equidistant (the wrapper undistorts fisheye images before the system sees them)."""
    return cam["K"] + (cam["D"] if cam["model"] == "radtan" else [])


def _meta(out: Path) -> dict:
    m = out / "meta.yaml"
    return (yaml.safe_load(m.read_text()) or {}) if m.exists() else {}


def images_current(out: Path) -> bool:
    """Prepared completely (meta.yaml is written last) with the current preparation version."""
    return _meta(out).get("undistortion_version") == UNDISTORTION_VERSION


def gt_current(out: Path, fmt: str) -> bool:
    """gt_tum.txt written by the current GT conversion of the format (meta.yaml gt_version, 1 if absent)."""
    return int(_meta(out).get("gt_version", 1)) == gt_convert.gt_version(fmt)


def is_current(out: Path, fmt: str | None = None) -> bool:
    """Images current and, with fmt, the GT conversion too."""
    return images_current(out) and (fmt is None or gt_current(out, fmt))


def _yaml_real(x) -> str:
    """A float for an OpenCV FileStorage yaml: '{:.9g}' writes 0.0 as '0', which OpenCV reads as an int, and
    ORB-SLAM3 then aborts ('Camera1.k1 parameter must be a real number'; rectified cameras: TUM fr3, LaMAria)."""
    s = f"{float(x):.9g}"
    return s if any(c in s for c in ".eEn") else s + ".0"


def orbslam3_yaml(cam: dict, fps, n_features=1500) -> str:
    """ORB-SLAM3 settings with the camera's own model: PinHole + k1 k2 p1 p2 [k3] (radtan, or zeros), or
    KannalaBrandt8 k1..k4 (equidistant). ORB-SLAM3 extracts on the raw image and undistorts the keypoints."""
    fx, fy, cx, cy = cam["K"]
    D = cam["D"]
    if cam["model"] == "equidistant":
        dist = "".join(f"Camera1.k{i + 1}: {_yaml_real(D[i])}\n" for i in range(4))
        ctype = "KannalaBrandt8"
    else:
        d = list(D) + [0.0] * (4 - len(D)) if len(D) < 4 else list(D)
        dist = (f"Camera1.k1: {_yaml_real(d[0])}\nCamera1.k2: {_yaml_real(d[1])}\n"
                f"Camera1.p1: {_yaml_real(d[2])}\nCamera1.p2: {_yaml_real(d[3])}\n"
                + (f"Camera1.k3: {_yaml_real(d[4])}\n" if len(d) > 4 and d[4] != 0 else ""))
        ctype = "PinHole"
    return f"""%YAML:1.0
# generated by scripts/convert/prepare_sequence.py (raw distorted input, model {cam['model']})
File.version: "1.0"
Camera.type: "{ctype}"
Camera1.fx: {fx:.6f}
Camera1.fy: {fy:.6f}
Camera1.cx: {cx:.6f}
Camera1.cy: {cy:.6f}
{dist}Camera.width: {cam['width']}
Camera.height: {cam['height']}
Camera.fps: {int(round(fps))}
Camera.RGB: 0
ORBextractor.nFeatures: {n_features}
ORBextractor.scaleFactor: 1.2
ORBextractor.nLevels: 8
ORBextractor.iniThFAST: 20
ORBextractor.minThFAST: 7
Viewer.KeyFrameSize: 0.05
Viewer.KeyFrameLineWidth: 1.0
Viewer.GraphLineWidth: 0.9
Viewer.PointSize: 2.0
Viewer.CameraSize: 0.08
Viewer.CameraLineWidth: 3.0
Viewer.ViewpointX: 0.0
Viewer.ViewpointY: -0.7
Viewer.ViewpointZ: -1.8
Viewer.ViewpointF: 500.0
"""


# --------------------------------------------------------------------------- GT
def body_to_cam(entry: dict, raw: Path, cal: dict):
    spec = entry.get("T_body_cam")
    if not spec:
        return None
    if spec == "auto":
        if "file" not in cal:
            raise ValueError(f"{entry['sequence']}: T_body_cam=auto needs a sensor_yaml/kalibr calibration")
        return gt_convert.load_matrix(cal["file"])
    return gt_convert.load_matrix(resolve(raw, spec))


def write_gt(entry: dict, raw: Path, cal: dict, out: Path, frames, fps) -> tuple:
    """gt_tum.txt in the camera frame; returns (trajectory, share of the frames inside the GT time range)."""
    gt_path = resolve(raw, entry["gt"])
    traj = gt_convert.convert(entry["format"], gt_path, body_to_cam(entry, raw, cal), fps=float(fps))
    gt_convert.write_tum(traj, out / "gt_tum.txt")
    # frames and GT must share a time base, otherwise every evaluation silently fails
    ts = np.array([t for t, _ in frames])
    g0, g1 = float(traj.timestamps[0]), float(traj.timestamps[-1])
    gt_cover = float(np.mean((ts >= g0) & (ts <= g1)))
    if gt_cover < 0.5:
        print(f"[warn] {entry['dataset']}/{entry['sequence']}: only {gt_cover:.0%} of the frames lie in the GT time "
              f"range (frames {ts[0]:.3f}-{ts[-1]:.3f} s, GT {g0:.3f}-{g1:.3f} s): check the time base")
    return traj, gt_cover


def redo_gt(entry: dict, raw: Path, out: Path) -> Path:
    """Images current, GT conversion old: rewrite gt_tum.txt and the GT keys of meta.yaml only."""
    meta = _meta(out)
    if not raw.is_dir():
        raise FileNotFoundError(f"raw sequence missing: {raw}")
    frames = list_frames(entry, raw)
    (out / "meta.yaml").unlink()                       # incomplete until meta.yaml is written again
    (out / "sequence_signals.csv").unlink(missing_ok=True)
    traj, gt_cover = write_gt(entry, raw, meta["calibration_in"], out, frames, meta.get("fps", 30))
    meta.update(entry=entry, gt_poses=int(traj.num_poses), frames_in_gt_range=round(gt_cover, 4),
                gt_version=gt_convert.gt_version(entry["format"]))
    (out / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
    print(f"[gt] {out}: gt_tum.txt rewritten (gt_version {meta['gt_version']}), images kept; re-evaluate its runs")
    return out


def prepare(entry: dict, data_root: Path, force: bool = False, prepared_root: Path | None = None) -> Path:
    """Prepare one sequence into <prepared_root>/<dataset>/<sequence> (default <data_root>/prepared)."""
    raw = data_root / "raw" / entry["path"]
    out = Path(prepared_root or data_root / "prepared") / entry["dataset"] / entry["sequence"]
    if is_current(out, entry["format"]) and not force:
        print(f"[skip] {out} exists (use --force)")
        return out
    if images_current(out) and not force:
        return redo_gt(entry, raw, out)
    if (out / "meta.yaml").exists():
        print(f"[redo] {out}: prepared with an older version, preparing again")
    if not raw.is_dir():
        raise FileNotFoundError(f"raw sequence missing: {raw}")
    frames = list_frames(entry, raw)
    if not frames:
        raise RuntimeError(f"no frames found for {entry['dataset']}/{entry['sequence']}")
    cal = load_calib(entry, raw)
    cam = camera_of(cal)
    check_square_pixels(cam["K"], f"{entry['dataset']}/{entry['sequence']}")
    for stale in ("meta.yaml", "sequence_signals.csv"):   # incomplete until meta.yaml; signals of old images
        (out / stale).unlink(missing_ok=True)
    fps = entry.get("fps", 30)
    if fps == "auto":                # median frame interval (LaMAria, ETH3D)
        ts = np.array([t for t, _ in frames])
        fps = float(1.0 / np.median(np.diff(ts))) if len(ts) > 1 else 30.0

    (out / "rgb").mkdir(parents=True, exist_ok=True)
    lines = []
    for i, (t, src) in enumerate(frames):
        dst = out / "rgb" / f"{i:06d}.png"
        if dst.is_symlink() or dst.exists():   # also the undistorted copies of version 2
            dst.unlink()
        os.symlink(src.resolve(), dst)
        lines.append(f"{t:.9f} rgb/{i:06d}.png")
    # Exactly 3 header lines like TUM's rgb.txt: ORB-SLAM3's mono_tum skips the first 3 lines
    # unconditionally; the other readers skip '#' lines.
    header = (f"# frames of {entry['dataset']}/{entry['sequence']} (raw images, {cam['model']})\n# file: rgb.txt\n"
              "# timestamp filename\n")
    (out / "rgb.txt").write_text(header + "\n".join(lines) + "\n")

    fx, fy, cx, cy = cam["K"]
    W, H = cam["width"], cam["height"]
    calib = system_calib(cam)
    (out / "camera.json").write_text(json.dumps(cam, indent=2) + "\n")
    (out / "calib.txt").write_text(" ".join(f"{v:.9g}" for v in calib) + "\n")
    (out / "mast3r_calib.yaml").write_text(yaml.safe_dump(
        {"width": W, "height": H, "calibration": [float(v) for v in calib]}))
    (out / "orbslam3.yaml").write_text(orbslam3_yaml(cam, fps))

    traj, gt_cover = write_gt(entry, raw, cal, out, frames, fps)

    (out / "meta.yaml").write_text(yaml.safe_dump({
        "entry": entry, "raw": str(raw), "n_frames": len(frames), "calibration_in": cal,
        "camera": cam, "K_out": [float(fx), float(fy), float(cx), float(cy)],
        "undistortion": "by the systems (raw distorted images)", "undistortion_version": UNDISTORTION_VERSION,
        "gt_version": gt_convert.gt_version(entry["format"]),
        "fps": float(fps), "gt_poses": int(traj.num_poses),
        "frames_in_gt_range": round(gt_cover, 4),
    }, sort_keys=False))
    print(f"[ok] {out}: {len(frames)} frames, {traj.num_poses} GT poses, model={cal['model']}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(REPO / "configs" / "sequences.yaml"))
    ap.add_argument("--data-root", default=os.environ.get("DATA_ROOT"))
    ap.add_argument("--prepared-root", default=os.environ.get("PREPARED_ROOT") or None,
                    help="output root (default: $PREPARED_ROOT, else <data-root>/prepared)")
    ap.add_argument("--dataset"), ap.add_argument("--sequence")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if not a.data_root:
        ap.error("--data-root or $DATA_ROOT required")
    print(f"[prepare] raw {Path(a.data_root) / 'raw'} -> prepared "
          f"{a.prepared_root or Path(a.data_root) / 'prepared'}")
    entries = load_config(a.config)
    if a.all:
        todo = entries
    elif a.dataset and not a.sequence:   # every sequence of one dataset
        todo = [e for e in entries if e["dataset"] == a.dataset]
        if not todo:
            ap.error(f"no sequences of dataset {a.dataset!r} in {a.config}")
    else:
        todo = [find_entry(entries, a.dataset, a.sequence)]
    failed = []
    for e in todo:
        try:
            prepare(e, Path(a.data_root), a.force, Path(a.prepared_root) if a.prepared_root else None)
        except Exception as ex:  # noqa: BLE001 - keep going over the other sequences
            print(f"[fail] {e['dataset']}/{e['sequence']}: {ex}")
            failed.append(e["sequence"])
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
