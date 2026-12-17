"""Add what a runner does not know to meta.json (standard library only; called by run_one.sh).

    python3 meta_setup.py <meta.json> <system> <dataset> <sequence> <system_commit> <bench_commit> \
        <slurm_job_id> <run_id> <prepared seq>

Adds (eval/run_format.py): META_RUN_KEYS (dataset, sequence, commits, job, run id, settings hash)
and META_SETUP_KEYS (GPU / CPU model, threads, input image size and intrinsics actually fed to the
system, undistorted / calibrated flags, camera model, who undistorts (system / wrapper / none; the fisheye
details of eval/prep/fisheye.py in wrapper_undistortion), sha256 of the calibration file and of rgb.txt).
Input setup: from system_specific.input (DPVO, MASt3R-SLAM runners); ORB-SLAM3 from
<prepared>/orbslam3.yaml (also its ORBextractor settings into system_specific); DROID-SLAM from
calib.txt and the resize rule of jobs/scripts/droid_run.py.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from pathlib import Path


def sha256(p) -> str | None:
    if not p or not Path(p).is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def undistortion_version(prepared: Path) -> int:
    """prepare_sequence.py UNDISTORTION_VERSION from <prepared>/meta.yaml; 1 if the field is absent."""
    p = prepared / "meta.yaml"
    m = re.search(r"^undistortion_version:\s*(\d+)", p.read_text(), re.M) if p.is_file() else None
    return int(m.group(1)) if m else 1


def gpu_model() -> str | None:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=20)
        names = [s.strip() for s in out.stdout.splitlines() if s.strip()]
        return ", ".join(names) if names else None
    except (OSError, subprocess.SubprocessError):
        return None


def cpu_model() -> str | None:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return None


def n_threads() -> int:
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 0


def png_size(p: Path) -> tuple[int, int] | None:
    with open(p, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def first_image(prepared: Path) -> Path | None:
    for line in (prepared / "rgb.txt").read_text().splitlines():
        s = line.strip()
        if s and not s.startswith("#"):
            return prepared / s.split()[1]
    return None


def yaml_values(p: Path) -> dict:
    """'Key: value' lines of an OpenCV yaml (orbslam3.yaml), numbers only."""
    out = {}
    for line in p.read_text().splitlines():
        m = re.match(r"^([A-Za-z0-9_.]+):\s*([-+0-9.eE]+)\s*$", line)
        if m:
            out[m.group(1)] = float(m.group(2))
    return out


def input_setup(system: str, spec: dict, prepared: Path) -> tuple[dict, dict]:
    """(input dict, extra system_specific) for systems whose runner did not record it."""
    if isinstance(spec.get("input"), dict):
        return spec["input"], {}
    cp = prepared / "camera.json"
    cam = json.loads(cp.read_text()) if cp.is_file() else {}
    if system == "orbslam3":
        y = prepared / "orbslam3.yaml"
        v = yaml_values(y) if y.exists() else {}
        extractor = {k.split(".", 1)[1]: v.get(k) for k in ("ORBextractor.nFeatures", "ORBextractor.scaleFactor",
                                                           "ORBextractor.nLevels", "ORBextractor.iniThFAST",
                                                           "ORBextractor.minThFAST")}
        for k in ("nFeatures", "nLevels", "iniThFAST", "minThFAST"):
            if extractor[k] is not None:
                extractor[k] = int(extractor[k])
        return ({"width": int(v["Camera.width"]) if "Camera.width" in v else None,
                 "height": int(v["Camera.height"]) if "Camera.height" in v else None,
                 "fx": v.get("Camera1.fx"), "fy": v.get("Camera1.fy"), "cx": v.get("Camera1.cx"),
                 "cy": v.get("Camera1.cy"), "undistorted": False, "calibrated": True, "calib_file": str(y),
                 # ORB-SLAM3 extracts on the raw image and undistorts the keypoints (PinHole k1..k3 / KannalaBrandt8)
                 "camera_model": cam.get("model"), "undistortion": "system" if cam.get("D") else "none"},
                {"system": "orbslam3", "ORBextractor": extractor})
    if system == "droid":
        fx, fy, cx, cy = [float(x) for x in (prepared / "calib.txt").read_text().split()[:4]]
        img = first_image(prepared)
        size = png_size(img) if img is not None and img.exists() else None
        model = cam.get("model")
        out = {"width": None, "height": None, "fx": None, "fy": None, "cx": None, "cy": None,
               "undistorted": True, "calibrated": True, "calib_file": str(prepared / "calib.txt"),
               "camera_model": model, "undistortion": "wrapper" if model == "equidistant" else
               "system" if cam.get("D") else "none"}
        if size:                                   # droid_run.py: area ~384x512, crop to /8
            w0, h0 = size
            h1 = int(h0 * math.sqrt((384 * 512) / (h0 * w0)))
            w1 = int(w0 * math.sqrt((384 * 512) / (h0 * w0)))
            out.update(width=w1 - w1 % 8, height=h1 - h1 % 8, fx=fx * w1 / w0, fy=fy * h1 / h0,
                       cx=cx * w1 / w0, cy=cy * h1 / h0)
        return out, {}
    return {}, {}


def main(argv=None):
    p, system, ds, seq, sc, bc, job, run, prepared = (argv or sys.argv[1:])
    prepared = Path(prepared)
    m = json.loads(Path(p).read_text())
    spec = m.pop("system_specific", None) or {}
    inp, extra = input_setup(system, spec, prepared)
    for k, v in extra.items():
        spec.setdefault(k, v)
    m.update(dataset=ds, sequence=seq, system_commit=sc, bench_commit=bc, slurm_job_id=job, run_id=run,
             settings_sha256=sha256(m.get("settings")))
    m.update(gpu_model=gpu_model(), cpu_model=cpu_model(), n_threads=n_threads(),
             input_width=inp.get("width"), input_height=inp.get("height"), input_fx=inp.get("fx"),
             input_fy=inp.get("fy"), input_cx=inp.get("cx"), input_cy=inp.get("cy"),
             undistorted=inp.get("undistorted"), calibrated=inp.get("calibrated"),
             calib_sha256=sha256(inp.get("calib_file")), frames_sha256=sha256(prepared / "rgb.txt"),
             undistortion_version=undistortion_version(prepared),
             camera_model=inp.get("camera_model"), undistortion=inp.get("undistortion"))
    if inp.get("wrapper_undistortion"):
        m["wrapper_undistortion"] = inp["wrapper_undistortion"]
    if spec:
        m["system_specific"] = spec                 # always last
    Path(p).write_text(json.dumps(m, indent=2) + "\n")


if __name__ == "__main__":
    main()
