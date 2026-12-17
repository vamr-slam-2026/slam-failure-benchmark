"""The camera of a prepared sequence: <prepared>/camera.json, written by scripts/convert/prepare_sequence.py.

    {"model": "pinhole" | "radtan" | "equidistant", "width": W, "height": H,
     "K": [fx, fy, cx, cy], "D": [...]}

The images in <prepared>/rgb/ are the raw (distorted) dataset images; camera.json is their calibration.
radtan: OpenCV order k1 k2 p1 p2 [k3]; equidistant: Kannala-Brandt / cv2.fisheye k1 k2 k3 k4.
Standard library + numpy + OpenCV only.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

FILE = "camera.json"
MODELS = ("pinhole", "radtan", "equidistant")
MAX_ASPECT_DEVIATION = 0.01      # |fx/fy - 1| the systems accept (square pixels)


def load(prepared) -> dict:
    cam = json.loads((Path(prepared) / FILE).read_text())
    if cam["model"] not in MODELS:
        raise ValueError(f"{prepared}/{FILE}: unknown camera model {cam['model']!r}")
    return cam


def K_matrix(K) -> np.ndarray:
    fx, fy, cx, cy = map(float, K[:4])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]])


def has_distortion(cam: dict) -> bool:
    return cam["model"] != "pinhole" and bool(np.any(np.asarray(cam.get("D") or [], float)))


def aspect(K) -> float:
    """fx / fy."""
    return float(K[0]) / float(K[1])


def check_square_pixels(K, what: str) -> float:
    """Raises ValueError if |fx/fy - 1| >= MAX_ASPECT_DEVIATION; returns fx/fy."""
    r = aspect(K)
    if abs(r - 1) >= MAX_ASPECT_DEVIATION:
        raise ValueError(f"{what}: fx/fy = {r:.4f} (fx {float(K[0]):.3f}, fy {float(K[1]):.3f}); the systems need "
                         f"square pixels, |fx/fy - 1| < {MAX_ASPECT_DEVIATION}")
    return r


def pinhole_fov_deg(K, width: int, height: int) -> tuple[float, float]:
    """(horizontal, vertical) field of view [deg] of a pinhole image of this size and K (edge to edge)."""
    fx, fy, cx, cy = map(float, K[:4])
    h = math.degrees(math.atan(cx / fx) + math.atan((width - cx) / fx))
    v = math.degrees(math.atan(cy / fy) + math.atan((height - cy) / fy))
    return h, v


def undistort_points(pts, cam: dict) -> np.ndarray:
    """Pixel coordinates in the raw image (N x 2) -> ideal pinhole pixel coordinates with the same K
    (what the geometry of the GT relative pose needs). Pinhole / no distortion: unchanged."""
    import cv2
    pts = np.asarray(pts, np.float64).reshape(-1, 2)
    if not len(pts) or not has_distortion(cam):
        return pts.copy()
    K = K_matrix(cam["K"])
    D = np.asarray(cam["D"], np.float64)
    src = pts.reshape(-1, 1, 2)
    if cam["model"] == "radtan":
        # iterate to convergence (default: 5 iterations); TUM fr1 corner residual 0.08 px either way
        crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-9)
        if hasattr(cv2, "undistortImagePoints"):
            out = cv2.undistortImagePoints(src, K, D, crit)
        else:
            out = cv2.undistortPoints(src, K, D, P=K)
    else:                                                  # equidistant
        out = cv2.fisheye.undistortPoints(src, K, D[:4], P=K)
    return out.reshape(-1, 2)
