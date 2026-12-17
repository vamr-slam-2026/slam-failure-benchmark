"""eval/prep/camera.py and eval/prep/fisheye.py: point undistortion, square-pixel assert, fisheye remap, FOV."""
import cv2
import numpy as np
import pytest

from eval.prep import camera as C
from eval.prep.fisheye import FisheyeUndistorter

FPV = {"model": "equidistant", "width": 640, "height": 480, "K": [278.0, 278.2, 319.5, 241.0],
       "D": [-0.0137, 0.0204, -0.0128, 0.0029]}


def test_undistort_points_inverts_projection():
    Kv = [517.306408, 516.469215, 318.64304, 255.313989]                  # TUM fr1 (radtan, 5 coefficients)
    D = np.array([0.262383, -0.953104, -0.005358, 0.002628, 1.163314])
    K = C.K_matrix(Kv)
    ideal = np.array([[100.0, 80.0], [318.0, 255.0], [560.0, 420.0], [30.0, 450.0]])
    rays = np.c_[(ideal - K[:2, 2]) / np.diag(K)[:2], np.ones(len(ideal))]
    raw, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)
    cam = {"model": "radtan", "width": 640, "height": 480, "K": Kv, "D": D.tolist()}
    np.testing.assert_allclose(C.undistort_points(raw.reshape(-1, 2), cam), ideal, atol=1e-3)
    raw_f, _ = cv2.fisheye.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, np.array(FPV["D"]))
    np.testing.assert_allclose(C.undistort_points(raw_f.reshape(-1, 2), dict(FPV, K=Kv)),
                               ideal, atol=1e-3)
    pin = {"model": "pinhole", "width": 640, "height": 480, "K": [1, 1, 0, 0], "D": []}
    np.testing.assert_array_equal(C.undistort_points(ideal, pin), ideal)


def test_fisheye_undistorter():
    und = FisheyeUndistorter(FPV)
    assert und.K_target == FPV["K"] and abs(und.fx_fy - 278.0 / 278.2) < 1e-12
    h, v = C.pinhole_fov_deg(FPV["K"], 640, 480)
    assert und.hfov_deg == pytest.approx(h) and 95 < h < 100 and 80 < v < 85
    img = np.zeros((480, 640, 3), np.uint8)
    img[230:250, 300:340] = 255
    out = und(img)
    assert out.shape == img.shape and out[240, 320].min() == 255      # the centre stays (target K = K)
    st = und.setup()
    assert st["by"] == "wrapper (native-equivalent)" and st["K_target"] == FPV["K"] and "hfov_deg" in st
    with pytest.raises(ValueError, match="square"):
        FisheyeUndistorter(dict(FPV, K=[300.0, 278.0, 319.5, 241.0]))
    with pytest.raises(ValueError, match="equidistant"):
        FisheyeUndistorter(dict(FPV, model="radtan"))
