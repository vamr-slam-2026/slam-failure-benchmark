# Static pipeline verification (2026-12-15)

Sequences: euroc/V2_02_medium, euroc/MH_01_easy, euroc/V1_01_easy, tum/fr1_desk, tum/fr1_floor, tum/fr1_room. Missing on the data disk: tum fr2 (any), tum fr3 (any), uzhfpv (fisheye), eth3d, lamaria, bonn.
Runtime 74.4 min. Details: `verify_static_2026-12-15.json`.

| check | system | sequence | expected | measured | status |
|---|---|---|---|---|---|
| data available | - | tum fr2 (any) | raw sequence on the data disk | missing — dataset not on the SSD | SKIPPED |
| data available | - | tum fr3 (any) | raw sequence on the data disk | missing — dataset not on the SSD | SKIPPED |
| data available | - | uzhfpv (fisheye) | raw sequence on the data disk | missing — dataset not on the SSD | SKIPPED |
| data available | - | eth3d | raw sequence on the data disk | missing — dataset not on the SSD | SKIPPED |
| data available | - | lamaria | raw sequence on the data disk | missing — dataset not on the SSD | SKIPPED |
| data available | - | bonn | raw sequence on the data disk | missing — dataset not on the SSD | SKIPPED |
| 1 K vs expected (0.5 %) | all | euroc/V2_02_medium | [458.654, 457.296, 367.215, 248.375] | [458.654, 457.296, 367.215, 248.375] — max rel. dev 0.00e+00 | PASS |
| 1 fx/fy preserved | all | euroc/V2_02_medium | 1.00297 | 1.00297 | PASS |
| 1 same K for all systems | orb/dpvo/mast3r | euroc/V2_02_medium | identical | identical | PASS |
| 1 zero distortion | orb/dpvo/mast3r | euroc/V2_02_medium | ORB k1..p2 = 0, PinHole; calib.txt 4 values; mast3r 4 values | ORB [0.0, 0.0, 0.0, 0.0] PinHole; calib.txt 4; mast3r 4 | PASS |
| 1 no crop / resize (size everywhere = raw size) | all | euroc/V2_02_medium | 752x480 | 752x480 | PASS |
| 1 prepare runtime / size | prepare | euroc/V2_02_medium | - | 195 s, 389 MB, 2348 frames | INFO |
| 1 K vs expected (0.5 %) | all | euroc/MH_01_easy | [458.654, 457.296, 367.215, 248.375] | [458.654, 457.296, 367.215, 248.375] — max rel. dev 0.00e+00 | PASS |
| 1 fx/fy preserved | all | euroc/MH_01_easy | 1.00297 | 1.00297 | PASS |
| 1 same K for all systems | orb/dpvo/mast3r | euroc/MH_01_easy | identical | identical | PASS |
| 1 zero distortion | orb/dpvo/mast3r | euroc/MH_01_easy | ORB k1..p2 = 0, PinHole; calib.txt 4 values; mast3r 4 values | ORB [0.0, 0.0, 0.0, 0.0] PinHole; calib.txt 4; mast3r 4 | PASS |
| 1 no crop / resize (size everywhere = raw size) | all | euroc/MH_01_easy | 752x480 | 752x480 | PASS |
| 1 prepare runtime / size | prepare | euroc/MH_01_easy | - | 397 s, 719 MB, 3682 frames | INFO |
| 1 K vs expected (0.5 %) | all | euroc/V1_01_easy | [458.654, 457.296, 367.215, 248.375] | [458.654, 457.296, 367.215, 248.375] — max rel. dev 0.00e+00 | PASS |
| 1 fx/fy preserved | all | euroc/V1_01_easy | 1.00297 | 1.00297 | PASS |
| 1 same K for all systems | orb/dpvo/mast3r | euroc/V1_01_easy | identical | identical | PASS |
| 1 zero distortion | orb/dpvo/mast3r | euroc/V1_01_easy | ORB k1..p2 = 0, PinHole; calib.txt 4 values; mast3r 4 values | ORB [0.0, 0.0, 0.0, 0.0] PinHole; calib.txt 4; mast3r 4 | PASS |
| 1 no crop / resize (size everywhere = raw size) | all | euroc/V1_01_easy | 752x480 | 752x480 | PASS |
| 1 prepare runtime / size | prepare | euroc/V1_01_easy | - | 277 s, 510 MB, 2912 frames | INFO |
| 1 K vs expected (0.5 %) | all | tum/fr1_desk | [517.300, 516.500, 318.600, 255.300] | [517.306, 516.469, 318.643, 255.314] — max rel. dev 1.35e-04 | PASS |
| 1 fx/fy preserved | all | tum/fr1_desk | 1.00162 | 1.00162 | PASS |
| 1 same K for all systems | orb/dpvo/mast3r | tum/fr1_desk | identical | identical | PASS |
| 1 zero distortion | orb/dpvo/mast3r | tum/fr1_desk | ORB k1..p2 = 0, PinHole; calib.txt 4 values; mast3r 4 values | ORB [0.0, 0.0, 0.0, 0.0] PinHole; calib.txt 4; mast3r 4 | PASS |
| 1 no crop / resize (size everywhere = raw size) | all | tum/fr1_desk | 640x480 | 640x480 | PASS |
| 1 prepare runtime / size | prepare | tum/fr1_desk | - | 76 s, 275 MB, 613 frames | INFO |
| 1 K vs expected (0.5 %) | all | tum/fr1_floor | [517.300, 516.500, 318.600, 255.300] | [517.306, 516.469, 318.643, 255.314] — max rel. dev 1.35e-04 | PASS |
| 1 fx/fy preserved | all | tum/fr1_floor | 1.00162 | 1.00162 | PASS |
| 1 same K for all systems | orb/dpvo/mast3r | tum/fr1_floor | identical | identical | PASS |
| 1 zero distortion | orb/dpvo/mast3r | tum/fr1_floor | ORB k1..p2 = 0, PinHole; calib.txt 4 values; mast3r 4 values | ORB [0.0, 0.0, 0.0, 0.0] PinHole; calib.txt 4; mast3r 4 | PASS |
| 1 no crop / resize (size everywhere = raw size) | all | tum/fr1_floor | 640x480 | 640x480 | PASS |
| 1 prepare runtime / size | prepare | tum/fr1_floor | - | 164 s, 589 MB, 1242 frames | INFO |
| 1 K vs expected (0.5 %) | all | tum/fr1_room | [517.300, 516.500, 318.600, 255.300] | [517.306, 516.469, 318.643, 255.314] — max rel. dev 1.35e-04 | PASS |
| 1 fx/fy preserved | all | tum/fr1_room | 1.00162 | 1.00162 | PASS |
| 1 same K for all systems | orb/dpvo/mast3r | tum/fr1_room | identical | identical | PASS |
| 1 zero distortion | orb/dpvo/mast3r | tum/fr1_room | ORB k1..p2 = 0, PinHole; calib.txt 4 values; mast3r 4 values | ORB [0.0, 0.0, 0.0, 0.0] PinHole; calib.txt 4; mast3r 4 | PASS |
| 1 no crop / resize (size everywhere = raw size) | all | tum/fr1_room | 640x480 | 640x480 | PASS |
| 1 prepare runtime / size | prepare | tum/fr1_room | - | 202 s, 608 MB, 1362 frames | INFO |
| 1 old alpha=0 K absent from code/configs | all | - | no match for 356.35, 418.19, 543.05, 546.75 | 0 files | PASS |
| 1 old alpha=0 K absent from new prepared files | all | - | no match | 0 files | PASS |
| 1 old alpha=0 K in existing run meta.json | all | - | only in runs made before the fix | 153 files {'orbslam3': 98, 'dpvo': 55} — old runs (undistortion version 1): to be redone after re-preparing; not a defect of the new preparation | INFO |
| 1 square-pixel assert fires | prepare | synthetic K fx/fy=1.136 / 1.25 | ValueError, nothing written | check_square_pixels: raised; prepare(): raised; output dir not written — synthetic: fx/fy = 1.1364 (fx 500.000, fy 440.000); the systems need square pixels, |fx/fy - 1| < 0.01 | PASS |
| 2 same image files for all systems | orb/dpvo/mast3r | euroc/V2_02_medium | rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO) | 2348 vs 2348 files, identical order; sha256 of 10 sampled frames recorded (one file per frame, read by all three) | PASS |
| 2 pixels vs upstream cv2.undistort (every frame) | dpvo | euroc/V2_02_medium | MAD < 1 grey level, shift < 0.5 px | 2348 frames: MAD mean 0.049 / max 0.111; shift median 0.003 / max 0.012 px | PASS |
| 2 image size = meta | all | euroc/V2_02_medium | 752x480 (meta.yaml calibration_in, mast3r_calib.yaml) | 752x480 | PASS |
| 3 epipolar error vs GT (prepared, prepared K) | all | euroc/V2_02_medium | median < ~1 px | median 0.38 px, p90 2.00 px (99 pairs, 30037 matches; GT time offset -0 ms, without it 0.38 px) | PASS |
| 3 prepared vs reference (raw + undistortPoints) | all | euroc/V2_02_medium | prepared <= reference (+10 %) | 0.38 vs 0.41 px (ratio 0.92) | PASS |
| 3 sensitivity: fx*0.85 | all | euroc/V2_02_medium | error clearly larger: worse in >= 80 % of the pairs | median 1.45 px (3.85x); worse in 99% of 99 pairs | PASS |
| 3 sensitivity: old alpha=0 K | all | euroc/V2_02_medium | error clearly larger: worse in >= 80 % of the pairs | median 2.07 px (5.49x); worse in 99% of 99 pairs | PASS |
| 4 straightness (LSD chains >= 150 px, edge pixels) | all | euroc/V2_02_medium | prepared clearly straighter than raw | frame 1662: length-weighted sagitta raw 2.67 px (12 chains) vs prepared 0.60 px (15 chains) | PASS |
| 5 DPVO image_stream dry run (50 frames) | dpvo | euroc/V2_02_medium | K [458.654, 457.296, 367.215, 248.375], image (480, 752, 3) (crop to /16: 0, 0 px), pixels = prepared | K [458.654, 457.296, 367.215, 248.375]; shapes [(480, 752, 3)]; pixels identical — real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the bottom/right only | PASS |
| 7 mast3r_calib.yaml | mast3r | euroc/V2_02_medium | 4 values = prepared K [458.654, 457.296, 367.215, 248.375] | [458.654, 457.296, 367.215, 248.375] | PASS |
| 7 MASt3R K_frame fx/fy | mast3r | euroc/V2_02_medium | |fx/fy - fx_in/fy_in| < 0.5 %; ~324.29/323.52 | K_frame [324.29, 323.52, 255.66, 159.66], fx/fy 1.0024, image 512x320 — reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K | PASS |
| 7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp) | mast3r | euroc/V2_02_medium | info | K_opt [476.30, 474.89, 375.50, 239.50]: zoom 1.0385 (same for x and y), pp moved by (+8.3, -8.9) px — upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; K_frame accounts for it, pixels stay square | INFO |
| 2 same image files for all systems | orb/dpvo/mast3r | euroc/MH_01_easy | rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO) | 3682 vs 3682 files, identical order; sha256 of 10 sampled frames recorded (one file per frame, read by all three) | PASS |
| 2 pixels vs upstream cv2.undistort (every frame) | dpvo | euroc/MH_01_easy | MAD < 1 grey level, shift < 0.5 px | 3682 frames: MAD mean 0.082 / max 0.120; shift median 0.002 / max 0.008 px | PASS |
| 2 image size = meta | all | euroc/MH_01_easy | 752x480 (meta.yaml calibration_in, mast3r_calib.yaml) | 752x480 | PASS |
| 3 epipolar error vs GT (prepared, prepared K) | all | euroc/MH_01_easy | median < ~1 px | median 0.24 px, p90 0.94 px (100 pairs, 83037 matches; GT time offset -0 ms, without it 0.24 px) | PASS |
| 3 prepared vs reference (raw + undistortPoints) | all | euroc/MH_01_easy | prepared <= reference (+10 %) | 0.24 vs 0.26 px (ratio 0.91) | PASS |
| 3 sensitivity: fx*0.85 | all | euroc/MH_01_easy | error clearly larger: worse in >= 80 % of the pairs | median 0.52 px (2.20x); worse in 87% of 100 pairs | PASS |
| 3 sensitivity: old alpha=0 K | all | euroc/MH_01_easy | error clearly larger: worse in >= 80 % of the pairs | median 0.78 px (3.31x); worse in 98% of 100 pairs | PASS |
| 4 straightness (LSD chains >= 150 px, edge pixels) | all | euroc/MH_01_easy | prepared clearly straighter than raw | frame 1687: length-weighted sagitta raw 3.13 px (19 chains) vs prepared 0.56 px (26 chains) | PASS |
| 5 DPVO image_stream dry run (50 frames) | dpvo | euroc/MH_01_easy | K [458.654, 457.296, 367.215, 248.375], image (480, 752, 3) (crop to /16: 0, 0 px), pixels = prepared | K [458.654, 457.296, 367.215, 248.375]; shapes [(480, 752, 3)]; pixels identical — real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the bottom/right only | PASS |
| 7 mast3r_calib.yaml | mast3r | euroc/MH_01_easy | 4 values = prepared K [458.654, 457.296, 367.215, 248.375] | [458.654, 457.296, 367.215, 248.375] | PASS |
| 7 MASt3R K_frame fx/fy | mast3r | euroc/MH_01_easy | |fx/fy - fx_in/fy_in| < 0.5 %; ~324.29/323.52 | K_frame [324.29, 323.52, 255.66, 159.66], fx/fy 1.0024, image 512x320 — reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K | PASS |
| 7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp) | mast3r | euroc/MH_01_easy | info | K_opt [476.30, 474.89, 375.50, 239.50]: zoom 1.0385 (same for x and y), pp moved by (+8.3, -8.9) px — upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; K_frame accounts for it, pixels stay square | INFO |
| 2 same image files for all systems | orb/dpvo/mast3r | euroc/V1_01_easy | rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO) | 2912 vs 2912 files, identical order; sha256 of 10 sampled frames recorded (one file per frame, read by all three) | PASS |
| 2 pixels vs upstream cv2.undistort (every frame) | dpvo | euroc/V1_01_easy | MAD < 1 grey level, shift < 0.5 px | 2912 frames: MAD mean 0.057 / max 0.094; shift median 0.003 / max 0.011 px | PASS |
| 2 image size = meta | all | euroc/V1_01_easy | 752x480 (meta.yaml calibration_in, mast3r_calib.yaml) | 752x480 | PASS |
| 3 epipolar error vs GT (prepared, prepared K) | all | euroc/V1_01_easy | median < ~1 px | median 1.08 px, p90 3.46 px (100 pairs, 69219 matches; GT time offset -6 ms, without it 1.10 px) — GT-limited: the reference (raw images, original K + distortion) gives 1.20 px | WARN |
| 3 prepared vs reference (raw + undistortPoints) | all | euroc/V1_01_easy | prepared <= reference (+10 %) | 1.08 vs 1.20 px (ratio 0.90) | PASS |
| 3 sensitivity: fx*0.85 | all | euroc/V1_01_easy | error clearly larger: worse in >= 80 % of the pairs | median 1.42 px (1.32x); worse in 64% of 100 pairs — test too weak to detect this K error on this sequence | WEAK |
| 3 sensitivity: old alpha=0 K | all | euroc/V1_01_easy | error clearly larger: worse in >= 80 % of the pairs | median 1.81 px (1.67x); worse in 71% of 100 pairs — test too weak to detect this K error on this sequence | WEAK |
| 4 straightness (LSD chains >= 150 px, edge pixels) | all | euroc/V1_01_easy | prepared clearly straighter than raw | frame 2668: length-weighted sagitta raw 4.52 px (7 chains) vs prepared 0.98 px (9 chains) | PASS |
| 5 DPVO image_stream dry run (50 frames) | dpvo | euroc/V1_01_easy | K [458.654, 457.296, 367.215, 248.375], image (480, 752, 3) (crop to /16: 0, 0 px), pixels = prepared | K [458.654, 457.296, 367.215, 248.375]; shapes [(480, 752, 3)]; pixels identical — real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the bottom/right only | PASS |
| 7 mast3r_calib.yaml | mast3r | euroc/V1_01_easy | 4 values = prepared K [458.654, 457.296, 367.215, 248.375] | [458.654, 457.296, 367.215, 248.375] | PASS |
| 7 MASt3R K_frame fx/fy | mast3r | euroc/V1_01_easy | |fx/fy - fx_in/fy_in| < 0.5 %; ~324.29/323.52 | K_frame [324.29, 323.52, 255.66, 159.66], fx/fy 1.0024, image 512x320 — reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K | PASS |
| 7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp) | mast3r | euroc/V1_01_easy | info | K_opt [476.30, 474.89, 375.50, 239.50]: zoom 1.0385 (same for x and y), pp moved by (+8.3, -8.9) px — upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; K_frame accounts for it, pixels stay square | INFO |
| 2 same image files for all systems | orb/dpvo/mast3r | tum/fr1_desk | rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO) | 613 vs 613 files, identical order; sha256 of 10 sampled frames recorded (one file per frame, read by all three) | PASS |
| 2 pixels vs upstream cv2.undistort (every frame) | dpvo | tum/fr1_desk | MAD < 1 grey level, shift < 0.5 px | 613 frames: MAD mean 0.057 / max 0.100; shift median 0.003 / max 0.013 px | PASS |
| 2 image size = meta | all | tum/fr1_desk | 640x480 (meta.yaml calibration_in, mast3r_calib.yaml) | 640x480 | PASS |
| 3 epipolar error vs GT (prepared, prepared K) | all | tum/fr1_desk | median < ~1 px | median 1.28 px, p90 4.84 px (95 pairs, 31918 matches; GT time offset -6 ms, without it 1.64 px) — GT-limited: the reference (raw images, original K + distortion) gives 1.26 px | WARN |
| 3 prepared vs reference (raw + undistortPoints) | all | tum/fr1_desk | prepared <= reference (+10 %) | 1.28 vs 1.26 px (ratio 1.02) | PASS |
| 3 sensitivity: fx*0.85 | all | tum/fr1_desk | error clearly larger: worse in >= 80 % of the pairs | median 1.81 px (1.41x); worse in 73% of 95 pairs — test too weak to detect this K error on this sequence | WEAK |
| 3 sensitivity: old alpha=0 K | all | tum/fr1_desk | error clearly larger: worse in >= 80 % of the pairs | median 1.41 px (1.11x); worse in 68% of 95 pairs — test too weak to detect this K error on this sequence | WEAK |
| 4 straightness (LSD chains >= 150 px, edge pixels) | all | tum/fr1_desk | prepared clearly straighter than raw | frame 535: length-weighted sagitta raw 1.48 px (4 chains) vs prepared 0.64 px (5 chains) | PASS |
| 5 DPVO image_stream dry run (50 frames) | dpvo | tum/fr1_desk | K [517.306, 516.469, 318.643, 255.314], image (480, 640, 3) (crop to /16: 0, 0 px), pixels = prepared | K [517.306, 516.469, 318.643, 255.314]; shapes [(480, 640, 3)]; pixels identical — real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the bottom/right only | PASS |
| 7 mast3r_calib.yaml | mast3r | tum/fr1_desk | 4 values = prepared K [517.306, 516.469, 318.643, 255.314] | [517.306, 516.469, 318.643, 255.314] | PASS |
| 7 MASt3R K_frame fx/fy | mast3r | tum/fr1_desk | |fx/fy - fx_in/fy_in| < 0.5 %; ~443.1/442.39 | K_frame [443.10, 442.39, 255.60, 191.60], fx/fy 1.0016, image 512x384 — reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K | PASS |
| 7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp) | mast3r | tum/fr1_desk | info | K_opt [553.88, 552.98, 319.50, 239.50]: zoom 1.0707 (same for x and y), pp moved by (+0.9, -15.8) px — upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; K_frame accounts for it, pixels stay square | INFO |
| 2 same image files for all systems | orb/dpvo/mast3r | tum/fr1_floor | rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO) | 1242 vs 1242 files, identical order; sha256 of 10 sampled frames recorded (one file per frame, read by all three) | PASS |
| 2 pixels vs upstream cv2.undistort (every frame) | dpvo | tum/fr1_floor | MAD < 1 grey level, shift < 0.5 px | 1242 frames: MAD mean 0.049 / max 0.071; shift median 0.003 / max 0.012 px | PASS |
| 2 image size = meta | all | tum/fr1_floor | 640x480 (meta.yaml calibration_in, mast3r_calib.yaml) | 640x480 | PASS |
| 3 epipolar error vs GT (prepared, prepared K) | all | tum/fr1_floor | median < ~1 px | median 0.69 px, p90 3.05 px (100 pairs, 37477 matches; GT time offset -10 ms, without it 0.72 px) | PASS |
| 3 prepared vs reference (raw + undistortPoints) | all | tum/fr1_floor | prepared <= reference (+10 %) | 0.69 vs 0.66 px (ratio 1.03) | PASS |
| 3 sensitivity: fx*0.85 | all | tum/fr1_floor | error clearly larger: worse in >= 80 % of the pairs | median 1.40 px (2.04x); worse in 83% of 100 pairs | PASS |
| 3 sensitivity: old alpha=0 K | all | tum/fr1_floor | error clearly larger: worse in >= 80 % of the pairs | median 0.82 px (1.20x); worse in 58% of 100 pairs — test too weak to detect this K error on this sequence | WEAK |
| 4 straightness (LSD chains >= 150 px, edge pixels) | all | tum/fr1_floor | prepared clearly straighter than raw | frame 827: length-weighted sagitta raw 0.63 px (9 chains) vs prepared 0.40 px (7 chains) | PASS |
| 5 DPVO image_stream dry run (50 frames) | dpvo | tum/fr1_floor | K [517.306, 516.469, 318.643, 255.314], image (480, 640, 3) (crop to /16: 0, 0 px), pixels = prepared | K [517.306, 516.469, 318.643, 255.314]; shapes [(480, 640, 3)]; pixels identical — real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the bottom/right only | PASS |
| 7 mast3r_calib.yaml | mast3r | tum/fr1_floor | 4 values = prepared K [517.306, 516.469, 318.643, 255.314] | [517.306, 516.469, 318.643, 255.314] | PASS |
| 7 MASt3R K_frame fx/fy | mast3r | tum/fr1_floor | |fx/fy - fx_in/fy_in| < 0.5 %; ~443.1/442.39 | K_frame [443.10, 442.39, 255.60, 191.60], fx/fy 1.0016, image 512x384 — reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K | PASS |
| 7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp) | mast3r | tum/fr1_floor | info | K_opt [553.88, 552.98, 319.50, 239.50]: zoom 1.0707 (same for x and y), pp moved by (+0.9, -15.8) px — upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; K_frame accounts for it, pixels stay square | INFO |
| 2 same image files for all systems | orb/dpvo/mast3r | tum/fr1_room | rgb.txt list (ORB, MASt3R) == sorted rgb/*.png (DPVO) | 1362 vs 1362 files, identical order; sha256 of 10 sampled frames recorded (one file per frame, read by all three) | PASS |
| 2 pixels vs upstream cv2.undistort (every frame) | dpvo | tum/fr1_room | MAD < 1 grey level, shift < 0.5 px | 1362 frames: MAD mean 0.054 / max 0.084; shift median 0.003 / max 0.012 px | PASS |
| 2 image size = meta | all | tum/fr1_room | 640x480 (meta.yaml calibration_in, mast3r_calib.yaml) | 640x480 | PASS |
| 3 epipolar error vs GT (prepared, prepared K) | all | tum/fr1_room | median < ~1 px | median 1.30 px, p90 8.48 px (100 pairs, 27679 matches; GT time offset -7 ms, without it 1.40 px) — GT-limited: the reference (raw images, original K + distortion) gives 1.25 px | WARN |
| 3 prepared vs reference (raw + undistortPoints) | all | tum/fr1_room | prepared <= reference (+10 %) | 1.30 vs 1.25 px (ratio 1.04) | PASS |
| 3 sensitivity: fx*0.85 | all | tum/fr1_room | error clearly larger: worse in >= 80 % of the pairs | median 2.15 px (1.66x); worse in 78% of 100 pairs — test too weak to detect this K error on this sequence | WEAK |
| 3 sensitivity: old alpha=0 K | all | tum/fr1_room | error clearly larger: worse in >= 80 % of the pairs | median 1.63 px (1.26x); worse in 70% of 100 pairs — test too weak to detect this K error on this sequence | WEAK |
| 4 straightness (LSD chains >= 150 px, edge pixels) | all | tum/fr1_room | prepared clearly straighter than raw | frame 1190: length-weighted sagitta raw 1.24 px (12 chains) vs prepared 1.12 px (12 chains) | WEAK |
| 5 DPVO image_stream dry run (50 frames) | dpvo | tum/fr1_room | K [517.306, 516.469, 318.643, 255.314], image (480, 640, 3) (crop to /16: 0, 0 px), pixels = prepared | K [517.306, 516.469, 318.643, 255.314]; shapes [(480, 640, 3)]; pixels identical — real dpvo/stream.py image_stream on CPU (no network); cx, cy unchanged because the crop is at the bottom/right only | PASS |
| 7 mast3r_calib.yaml | mast3r | tum/fr1_room | 4 values = prepared K [517.306, 516.469, 318.643, 255.314] | [517.306, 516.469, 318.643, 255.314] | PASS |
| 7 MASt3R K_frame fx/fy | mast3r | tum/fr1_room | |fx/fy - fx_in/fy_in| < 0.5 %; ~443.1/442.39 | K_frame [443.10, 442.39, 255.60, 191.60], fx/fy 1.0016, image 512x384 — reproduced in numpy/PIL (dataloader imports torch, pyrealsense2); fx/fy of K_frame = fx/fy of the dataset K | PASS |
| 7 MASt3R internal remap (getOptimalNewCameraMatrix alpha=0, centred pp) | mast3r | tum/fr1_room | info | K_opt [553.88, 552.98, 319.50, 239.50]: zoom 1.0707 (same for x and y), pp moved by (+0.9, -15.8) px — upstream behaviour with zero distortion: centres the principal point and zooms to avoid black borders; K_frame accounts for it, pixels stay square | INFO |
| 5 DPVO config | dpvo | - | stride 1, LOOP_CLOSURE True, CLASSIC_LOOP_CLOSURE False, seed = RUN_ID - 1 | stride default 1: True; LOOP_CLOSURE True: True; CLASSIC_LOOP_CLOSURE: False; seed: True — seeds 0-4 come from RUN_ID 1-5 (jobs submit 5 runs) | PASS |
| 5 DPVO code path | dpvo | - | run_one.sh -> dpvo_run.py --prepared -> image_stream(calib.txt); 4-value calib -> no cv2.undistort | found — dpvo_run.py refuses calib.txt with != 4 values or fx/fy off by >= 1 % | PASS |
| 5 weights_sha256 in meta.json | dpvo | - | written | not written (meta.json system_specific.weights holds the path only) — fix: dpvo_run.py specific['weights_sha256'] = hashlib.sha256(Path(weights).read_bytes()).hexdigest() (same for MASt3R checkpoints) | FAIL |
| 5 pre-init frames NaN, pose_valid 0 | dpvo | - | code + existing runs | code: pose None until initialised; 5/5 run_1 files have NOT_INITIALIZED rows all NaN / pose_valid 0 | PASS |
| 6 fork records every normalize() | dpvo | - | k, frame, n, scale, anchor A (after scaling, before re-anchoring); all callers | record: True; A read before re-anchor: True; callers via PatchGraph.normalize: ['self.pg.normalize()', 'self.pg.normalize()']; DPVO.vamr_log forwarded to the patch graph: True | PASS |
| 6 runner writes gauge_log.csv, gauge_id, meta | dpvo | - | gauge_log.csv + gauge_id column + meta.json gauge block (update and terminate) | found | PASS |
| 6 eval maps online poses into the final gauge | dpvo | - | load_run -> dpvo_gauge.correct_online (online ATE, online-final diff, scale drift, plots) | found | PASS |
| 6 synthetic gauge test (exact, noise, format, load_run) | dpvo | - | position error < 1e-6 m, step ratio 1.0; noise not amplified | 7 passed in 1.35s — eval/tests/test_dpvo_gauge.py; normalize() reimplemented in numpy (lietorch SE3 is a CUDA extension): t *= s, then T_cw <- T_cw * A^-1 | PASS |
| 6 gauge records in existing DPV-SLAM runs | dpvo | e.g. euroc/V2_02_medium run_1 | gauge_log.csv present | 0/105 runs — runs predate the fix: verifying the gauge on real data needs a GPU rerun | SKIPPED |
| 7 MASt3R config | mast3r | - | eval_calib.yaml: use_calib True, single_thread True, subsample 2 (default) | use_calib True, single_thread True, subsample 2, center_principle_point True; default config: True — main.py --calib sets use_calib True as well | PASS |
| 8 ORB-SLAM3 ATE kf (CPU, new preparation) | orbslam3 | tum/fr1_desk | old median 0.0470 m (cov 0.94), paper 0.017 m | median 0.0150 m over 5/5 runs (each 0.0150, 0.0148, 0.0146, 0.0157, 0.0158), cov 0.99 — vs old -68% (> +-30 %) | FLAG |
| 8 ORB-SLAM3 ATE kf (CPU, new preparation) | orbslam3 | tum/fr1_floor | old median 0.0154 m (cov 0.93), paper n/a | median 0.0182 m over 5/5 runs (each 0.0186, 0.0182, 0.0172, 0.0709, 0.0173), cov 0.94 | PASS |
| 8 ORB-SLAM3 ATE kf (CPU, new preparation) | orbslam3 | euroc/V2_02_medium | old median 0.0558 m (cov 0.94), paper 0.029 m | median 0.1085 m over 5/5 runs (each 0.9468, 0.0270, 0.0994, 0.4413, 0.1085), cov 0.94 — vs old +95%; vs paper +274% (> +-30 %) | FLAG |

Counts: {'PASS': 97, 'INFO': 13, 'WEAK': 8, 'SKIPPED': 7, 'WARN': 3, 'FLAG': 2, 'FAIL': 1}

## Remaining GPU-only checks

- DPV-SLAM gauge on real runs: rerun with the fork at `1ff3aba` (gauge_log.csv), check online ATE after `map_to_final_gauge` against traj_final, e.g. euroc/V2_02_medium.
- DPV-SLAM accuracy vs paper (ATE [m]): fr1_floor 0.057, fr1_desk 0.018, V2_02 0.011, V2_03 0.040.
- MASt3R-SLAM (calibrated) accuracy vs paper (ATE [m]): fr1_floor 0.025, fr1_desk 0.016, V2_02 0.025, V2_03 0.043.
- Upstream comparison runs: DPVO on raw fr1_floor (its own cv2.undistort), MASt3R-SLAM on raw V2_03 (its own calibration path), against the same runs on the prepared input.
- MASt3R-SLAM K_frame and image size as logged by a real run (meta.json input_*), against section 7.

## Summary

Raw data: `/mnt/d/VAMR - Monocular SLAM benchmark/Datasets` (EuRoC, TUM fr1 only). Prepared sequences and
ORB-SLAM3 runs: `<SSD>/verify_tmp/` (V2_02_medium cam0 + GT extracted from `vicon_room2.zip` there).
Branch state verified: `fix/dpvo-gauge` (undistortion fix 86cdca7f + gauge fix 5b8013cb, DPVO fork 1ff3aba).

**Intrinsics (1): PASS on all 6 sequences.** ORB-SLAM3, DPVO and MASt3R-SLAM get the identical K, equal to
the dataset K (EuRoC cam0 458.654 457.296 367.215 248.375; TUM fr1 517.306 516.469 318.643 255.314), fx/fy
unchanged, zero distortion, no crop or resize. The square-pixel assert fires on an anisotropic K before
anything is written. The old alpha=0 values appear in no code, config or new prepared file; they remain in
153 `meta.json` of runs made before the fix (98 ORB-SLAM3, 55 DPV-SLAM), which must be redone.

**Images (2): PASS.** All systems read the same files. Every frame of all 6 sequences (12 159 frames) matches
upstream DPVO's `cv2.undistort(image, K, D)`: MAD <= 0.12 grey levels, shift <= 0.013 px.

**Geometry (3).** EuRoC MH_01 / V2_02: median epipolar error 0.24 / 0.38 px, the old alpha=0 K gives 3.3x /
5.5x more and is worse in 98-99 % of the pairs: the test clearly separates correct from wrong intrinsics there.
V1_01 and TUM fr1 (1.1-1.3 px, fr1_floor 0.69 px) are limited by GT noise / time sync: the reference (raw images
with the original K and distortion) is equally far (ratio 0.90-1.04 on every sequence), so the preparation is
as good as the reference everywhere, but on these sequences the test is too weak to detect a 5 % zoom (WEAK
rows); a GT time offset of -6 to -10 ms was estimated for TUM and applied to all variants alike.

**Straightness (4): PASS on 5/6** (sagitta raw 0.6-4.5 px -> prepared 0.4-1.0 px); fr1_room WEAK: the selected
frame is motion-blurred and its long lines lie near the centre, where fr1 distortion is small.

**DPV-SLAM input (5): PASS** except `weights_sha256`. The real `dpvo/stream.py` `image_stream` (CPU) delivers
the prepared K and the prepared pixels unchanged (752x480 and 640x480 are multiples of 16: no crop); 4-value
`calib.txt`, so no second undistortion. Config: stride 1, LOOP_CLOSURE True, CLASSIC_LOOP_CLOSURE False,
seed = RUN_ID - 1. Pre-init frames NaN / pose_valid 0.

**DPV-SLAM gauge (6): PASS (code + synthetic), real data SKIPPED.** Every `normalize()` (both callers) is
recorded with scale and anchor; `dpvo_run.py` writes `gauge_log.csv` and `gauge_id`; `load_run` maps online
poses into the final gauge; synthetic tests recover the trajectory to < 1e-6 m (step ratio 1.0). None of the
105 existing DPV-SLAM runs has a gauge log: a GPU rerun is needed.

**MASt3R-SLAM input (7): PASS.** `mast3r_calib.yaml` = prepared K (4 values). Reproduced in numpy/PIL
(the loader imports torch / pyrealsense2): K_frame EuRoC 324.29 / 323.52 (512x320), TUM fr1 443.10 / 442.39
(512x384), fx/fy = dataset fx/fy. MASt3R's own `getOptimalNewCameraMatrix(alpha=0, centred pp)` still zooms
by 1.039 (EuRoC) / 1.071 (TUM) equally in x and y and moves the principal point to the centre; K_frame
accounts for it. Config eval_calib.yaml: use_calib, single_thread, subsample 2.

**ORB-SLAM3 on CPU (8), keyframe ATE, 5 runs each:**

| sequence | new (median, runs) | old (median, runs) | paper |
|---|---|---|---|
| tum/fr1_desk | 0.0150 (0.0146-0.0158, 5/5 good, cov 0.99) | 0.0470 (0.016, 0.025, 0.047, 0.379, 0.606; cov 0.94) | 0.017 |
| tum/fr1_floor | 0.0182 (0.017-0.019, one 0.071; cov 0.94) | 0.0154 (cov 0.93) | - |
| euroc/V2_02_medium | 0.1085 (0.027, 0.099, 0.109, 0.441, 0.947; cov 0.94) | 0.0558 (0.015, 0.028, 0.083, 0.565; cov 0.94) | 0.029 |

The two FLAGs are not regressions of the preparation: fr1_desk improved (all 5 runs now at the paper value;
the old runs were bimodal); V2_02 is bimodal for ORB-SLAM3 monocular with both preparations (best runs 0.027
new / 0.015 old, failures 0.44-0.95 / 0.57), so a median of 4-5 runs depends on how many runs fail. More runs
are needed to compare V2_02.

### FAIL

- **5 `weights_sha256` not in meta.json** (`jobs/scripts/dpvo_run.py`, `specific["weights"]` holds the path
  only; `jobs/scripts/meta_setup.py` hashes settings, calibration and rgb.txt but no weights). Fix: in
  `dpvo_run.py` add `"weights_sha256": hashlib.sha256(Path(weights).read_bytes()).hexdigest()` to `specific`;
  same for the MASt3R-SLAM checkpoints in `mast3r_run.py`. Not changed here (verification only).

### Not covered (data missing on the SSD)

TUM fr2 / fr3, UZH-FPV (fisheye / equidistant path untested), ETH3D, LaMAria, Bonn.

### Verdict

The preparation is **ready to re-prepare all radtan / pinhole sequences** for the GPU reruns: same K for all
systems, pixels identical to upstream undistortion, geometry as good as the raw-image reference and clearly
better than the old K where the test has power. Before the reruns: add `weights_sha256` (FAIL above), and
check one UZH-FPV sequence (equidistant model, not on this disk) with this script. Every existing run with
the old K (153 meta.json) and every DPV-SLAM run (gauge log) has to be redone.
