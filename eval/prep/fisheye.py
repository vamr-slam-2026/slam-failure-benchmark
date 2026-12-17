"""Fisheye (equidistant / Kannala-Brandt) undistortion for the systems that cannot do it themselves.

DROID-SLAM, DPVO and MASt3R-SLAM undistort radial-tangential images themselves (cv2.undistort /
cv2.initUndistortRectifyMap with the coefficients of their calibration file) but have no fisheye model.
For an equidistant camera their wrappers (jobs/scripts/{dpvo,mast3r,droid}_run.py) call this module
instead: the raw image is remapped with cv2.fisheye to a pinhole image with the ORIGINAL K as target
matrix (the same convention as DPVO's cv2.undistort(image, K, D) for radtan: newCameraMatrix = K), and
the system gets that image with K and zero distortion. ORB-SLAM3 stays native (KannalaBrandt8).

The target K must have square pixels (|fx/fy - 1| < 1 %): checked before any map is built.
setup() is what the wrappers write into meta.json (system_specific.input.wrapper_undistortion).
"""
from __future__ import annotations

import numpy as np

from eval.prep import camera as C

METHOD = "cv2.fisheye.initUndistortRectifyMap(K, D, I, K_target = K) + cv2.remap(INTER_LINEAR)"


class FisheyeUndistorter:
    def __init__(self, cam: dict, what: str = "camera"):
        if cam["model"] != "equidistant":
            raise ValueError(f"{what}: FisheyeUndistorter needs an equidistant camera, got {cam['model']}")
        self.cam = cam
        self.width, self.height = int(cam["width"]), int(cam["height"])
        self.K_target = [float(v) for v in cam["K"][:4]]          # original K
        self.fx_fy = C.check_square_pixels(self.K_target, what)  # raises before anything is built
        self.hfov_deg, self.vfov_deg = C.pinhole_fov_deg(self.K_target, self.width, self.height)
        self._maps = None

    def maps(self):
        if self._maps is None:
            import cv2
            K = C.K_matrix(self.cam["K"])
            D = np.asarray(self.cam["D"], np.float64)[:4]
            self._maps = cv2.fisheye.initUndistortRectifyMap(K, D, np.eye(3), C.K_matrix(self.K_target),
                                                             (self.width, self.height), cv2.CV_32FC1)
        return self._maps

    def __call__(self, image: np.ndarray) -> np.ndarray:
        import cv2
        if image.shape[1] != self.width or image.shape[0] != self.height:
            raise ValueError(f"image {image.shape[1]}x{image.shape[0]}, calibration {self.width}x{self.height}")
        mx, my = self.maps()
        return cv2.remap(image, mx, my, cv2.INTER_LINEAR)

    def setup(self) -> dict:
        return {"by": "wrapper (native-equivalent)", "module": "eval/prep/fisheye.py", "method": METHOD,
                "model_in": "equidistant", "K_in": [float(v) for v in self.cam["K"][:4]],
                "D_in": [float(v) for v in self.cam["D"]], "K_target": self.K_target,
                "fx_fy": round(self.fx_fy, 6), "hfov_deg": round(self.hfov_deg, 3),
                "vfov_deg": round(self.vfov_deg, 3), "size": [self.width, self.height]}


def for_prepared(prepared, what: str | None = None) -> FisheyeUndistorter | None:
    """The undistorter for an equidistant prepared sequence, None for pinhole / radtan."""
    cam = C.load(prepared)
    return FisheyeUndistorter(cam, what or str(prepared)) if cam["model"] == "equidistant" else None
