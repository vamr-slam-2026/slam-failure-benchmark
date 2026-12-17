# Failure-cause signals and figures

Two steps, CPU only:

1. **Per-sequence signals** (`eval/causes/sequence_signals.py`), once per sequence, shared by every run of
   every system: `$RESULTS_ROOT/signals_v2/<dataset>/<sequence>.csv` (one row per image of `rgb.txt`:
   `frame_idx, timestamp, image_file`, the signals, `z_<signal>`) and `<sequence>.meta.json`.
2. **Per-run figures** (`eval/causes/plot_causes.py`), cheap, from the cached signals:
   `<run>/eval/plots/cause_<sequence>_run<n>.png`, `cause_heatmap_…png`, `cause_profile_…png/.csv`, and the
   episode classification `causes_<sequence>_run<n>.csv` (`eval/causes/classify.py`; its columns also go into the
   episode table `episodes_orbslam3.{xlsx,csv}`, representative run). All thresholds: `eval/causes/thresholds.yaml`.
   Also drawn by `eval.runs.postprocess` for every new run once the signals exist (skipped with a note before).

## Inputs

- Prepared images of the current preparation only (`meta.yaml undistortion_version` == 3: raw distorted images, SIFT points undistorted with `camera.json` before the geometry,
  `scripts/convert/prepare_sequence.py`); version 1 is refused. A run is drawn only against signals of its own
  version (`meta.json undistortion_version`).
- GT: `<prepared>/gt_tum.txt`, which the preparation already moved into the camera frame of the images
  (`T_body_cam` in `configs/sequences.yaml`). Per dataset (written to `meta.json → gt.frame`):

  | dataset | gt_tum.txt is | transform |
  |---|---|---|
  | euroc | cam0 | body (IMU) GT × `T_BS` of `mav0/cam0/sensor.yaml` |
  | tum | RGB camera | none (TUM file formats: RGB optical centre) |
  | eth3d | RGB (left) camera | none |
  | uzhfpv | cam0 (left) | IMU GT × inv(`cam0.T_cam_imu`) of the Kalibr camchain-imucam |
  | lamaria | cam0 (left) | none (pseudo-GT is world_from_body, body = left SLAM camera) |
  | bonn | RGB camera | marker GT → `T_ROS · T · T_ROS · T_m` (dataset page, `compute_global_transformation.py`; `T_m` projected to the nearest rotation), `eval/gt_convert.read_bonn`, `meta.yaml gt_version: 2` |

  Every sequence is also checked empirically: median symmetric epipolar distance of SIFT matches under the
  GT relative pose and the prepared K (pairs with the slower half of the rotation speeds). Above
  `epi_gate_px` (3 px) the GT is not the camera pose of the images: the epipolar signals (dynamic share,
  scene depth, parallax) are set to NaN and `meta.json → epipolar.status = FAIL`. Bonn balloon: 1.4 px with
  the conversion, 15.9 px with the raw marker poses (older preparations, `gt_version` 1, rewritten by
  `prepare_sequence.py` without touching the images).
- A GT-camera time offset is estimated once per sequence (grid search ±50 ms on the median epipolar error)
  and applied to every GT query (`meta.json → gt_time_offset_s`).
- No `gt_tum.txt` (test splits): image signals only, GT signals NaN, `gt_available: false`.
- Depth images (TUM, Bonn, ETH3D): `depth.txt` of the raw sequence (`--raw`, else `meta.yaml raw`, else
  `$DATA_ROOT/raw/<path>`), factor 5000. Only used to check the triangulated depth
  (`meta.json → depth_comparison`) and drawn nowhere else.

## Signals

| group | columns | z sign (positive = worse) |
|---|---|---|
| GT motion | `gt_w_dps`, `gt_v_mps`, `gt_alpha_radps2`, `gt_acc_mps2`, `shake_index` | high |
| parallax | `scene_depth_m` (median depth of matches triangulated with the GT pose), `parallax_deg` = 2 atan(translation over 1 s / 2 depth), `rot_parallax_ratio` = rotation over 1 s / parallax | parallax low, ratio high |
| image | `brightness`, `brightness_change` (\|Δ\|), `saturated_pct` (> 250), `black_pct` (< 5), `sharpness` (Laplacian variance), `sharpness_rel` (/ running median ±1 s) | dark, change high, saturated/black high, sharpness low |
| texture | `fast_count` (FAST, threshold 20), `fast_rel` (/ sequence median), `grad_mean`, `feature_coverage` (share of 8×6 cells with a corner) | low |
| derived | `brightness_change_02s` (\|Δ\| over 0.2 s of the brightness smoothed ±0.05 s), `exposure_bad_pct` (black + saturated), `image_motion_px` = f ω Δt + f v Δt / d (translation term 0 where d is missing) | high |
| dynamics | `dynamic_share`: share of matches > max(3 px, 3 × the pair's median) from the GT epipolar line, pairs with ≥ 40 matches | high |

z = sign · (x − median) / max(1.4826 MAD, min_scale), on log for sharpness / parallax / ratio and log1p for
FAST counts; `min_scale` per signal (`Z_SPEC`) keeps near-constant signals (black % is 0 on most frames) from
producing z of several hundred.

Sampled signals (matching, triangulation, dynamic share): every k-th frame, k = round(0.25 s · fps)
(EuRoC 5, TUM 8; `meta.json → sample_step`); SIFT 1500, ratio 0.6 + mutual check, pairs of 1, 2, 4 sampled
frames; linear interpolation to every frame, never across more than 3 sampled steps. The matcher is strict on
purpose: with ratio 0.75 and no mutual check ~9 % of the matches on static EuRoC are mismatches, all of which
count as "dynamic"; with 0.6 + mutual 2-3 %. The threshold is relative to each pair's median epipolar distance
because on Kinect data (TUM, Bonn) GT sync and the rolling shutter put static points several px off their lines at
fast rotation: a fixed 3 px gave a median of 22 % "dynamic" on static fr1_desk and 21 % on fr1_360 (relative: 5-6 %,
EuRoC unchanged at 2.5 %). On Bonn balloon the outliers of the highest pair sit on the moving person.

## Episodes

From `<sequence dir>/episodes/episodes.csv` (eval/episodes/extract_episodes.py) when it exists (IDs ep01, …),
else detected the same way: no online pose (state OK and pose_valid) for ≥ 0.5 s after the first valid pose,
gaps joined while the OK phase between them is < 2 s, initialisation excluded. A run without episodes still
gets every figure (the profile says so).

## Cluster (CPU only)

```bash
# all prepared sequences of the current version: step 1 (signals, skipped when up to date) + step 2 (figures)
jobs/causes/submit_causes.sh
DATASETS=euroc,tum jobs/causes/submit_causes.sh      # some datasets
STEPS=2 jobs/causes/submit_causes.sh                  # figures only, signals already cached
FORCE=1 jobs/causes/submit_causes.sh                  # recompute the signals
DRY_RUN=1 MAX_PARALLEL=20 jobs/causes/submit_causes.sh

# by hand: one array task per line 'dataset sequence' of LIST
sbatch --array=1-N%10 --output="$LOG_ROOT/sb-causes-%A_%a.out" jobs/causes/causes.sbatch LIST
# one sequence, no SLURM
bash jobs/causes/run_causes.sh euroc V2_02_medium
```

Up to date = same input fingerprint (`rgb.txt`, `meta.yaml`, `gt_tum.txt`, name and size of every image) and
same code version (hash of `sequence_signals.py` + settings). The full image checksum is recorded as
`images_sha256`. Runtime per signal is in `meta.json → runtime_s`.

Per run, without the job:

```bash
python -m eval.causes.plot_causes --run-dir $RESULTS_ROOT/orbslam3/euroc/V2_02_medium/run_1
python -m eval.causes.plot_causes --sequence-dir $RESULTS_ROOT/orbslam3/euroc/V2_02_medium
```

## System support panel

ORB-SLAM3: `n_features`, `n_matches`, `n_inliers` (30-inlier line) and inlier ratio; DPV-SLAM: `n_edges`,
`conf_median`; MASt3R-SLAM: `match_frac`, `kf_overlap` (poses_per_image.csv extras). The heatmap row
"low system support" is the z of `n_inliers` / `conf_median` / `match_frac` within the run.

## Cause figure and classification

Cause figure: the five cause categories (Lighting, Pure rotation, Fast / jerky motion, Blur, Texture), each a group
of panels with its own colour; ORB-SLAM3 runs also get the tracking state and the ORB support (features / matches /
inliers). Grey: pre-episode window (1.0 s before the last valid pose before the episode to 0.5 s after it); light red:
the episode. Dashed: the median of each signal over the run's baseline (online pose, outside episodes), the
reference of the z-scores; the thresholds (`thresholds.yaml`) are used by the classification only.

Classification (`classify.py`, not drawn): per episode and signal, the window's 90th percentile in the worse
direction must be beyond the threshold and its robust z against the run's baseline (frames with an online pose
outside episodes, median / MAD) ≥ 3. Low texture counts only if the window's median sharpness_rel ≥ 0.7 and its
median brightness is within thresholds; blur is "motion blur" if image motion or angular speed is above threshold
in the window. Primary cause: the highest z; "unexplained" if nothing is flagged.

Heatmap and profile use the same format: the heatmap has the same strips and group bars, with one row per signal
coloured by the z of the classification, frame by frame. The profile shows, per episode, the z of every signal in the
pre-episode window (bar in its group colour: solid = flagged, light = beyond the threshold but z < 3, outline =
within the threshold) and the median z during the episode. `--figures cause` draws the cause figure only.

All cause signals are computed on the raw (distorted) images, the same for every system; geometric signals use
keypoints detected on the raw image with only their coordinates undistorted.
