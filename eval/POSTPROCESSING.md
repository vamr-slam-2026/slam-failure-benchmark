# Post-processing (ORB-SLAM3, DPV-SLAM, MASt3R-SLAM)

What the evaluation of one run produces, and how. ORB-SLAM3, DPVO / DPV-SLAM and MASt3R-SLAM write
the same run folder (ORB-SLAM3's `mono_tum` outputs are the template) and go through the same code;
DROID-SLAM still uses the older `eval/evaluate.py` path.

Code: `eval/run_format.py` (the format: columns, states, events, meta keys, writer),
`eval/sequence_signals.py` (per sequence) and `eval/runs/` (per run, across runs).

## Input

One run folder `results/<system>/<dataset>/<sequence>/run_<n>/`. Its raw output, the files below
written by `mono_tum` (vamr fork, see `systems/ORB_SLAM3/CHANGES.md`), by `jobs/scripts/dpvo_run.py`
or by `jobs/scripts/mast3r_run.py` (forks: `systems/*/CHANGES.md`) plus `status.txt` / `stdout.log`
from `run_one.sh`, is in `run_<n>/out/`; everything derived (`eval/`, ...) is written next to it in
`run_<n>/`. The tools take the run folder (`run_<n>/`) and read `run_<n>/out/`
(`eval.run_format.raw_dir`). Run folders in the old layout (raw files directly in `run_<n>/`):
`python scripts/migrate_run_layout.py <folder>` moves them (`git mv` for tracked files).

| file | content |
|---|---|
| `poses_per_image.csv` | one row per input image: state, map id (active map), pose as returned at this frame (camera-to-world), keyframe flag, feature / match / inlier counts, track time, events |
| `traj_final.txt` + `traj_final_maps.csv` | all frames, every map, end of run (after loop closing / global BA), TUM; final map id per pose |
| `traj_kf.txt` + `traj_kf_maps.csv` | keyframes, same |
| `traj_online.txt` | pose of each frame as estimated at that frame (the `pose_valid` rows), TUM. For ORB-SLAM3 derived from `poses_per_image.csv` (`eval.runs.derive_online`) |
| `KeyFrameTrajectory.txt`, `FrameTrajectory_euroc.txt` | ORB-SLAM3's own savers; the other systems write the same formats |
| `meta.json` | run information and totals (`run_one.sh` adds commits, settings hash, dataset, sequence); system information only under `system_specific` |
| `stdout.log` | console output |
| `traj_refined.txt` + `traj_refined_maps.csv` | optional, ORB-SLAM3 with `mono_tum --refine` (`ORB_REFINE=1` in `run_one.sh`): every frame refined a posteriori against the final map (see below); only frames with `refine_status` ok / one_sided / cross_map; final map id per pose |

**A-posteriori refinement** (`mono_tum --refine`, default off; `systems/ORB_SLAM3/CHANGES.md`). In
`traj_final` a frame that is not a keyframe is only re-anchored on its reference keyframe: its
pose relative to that keyframe stays as tracking estimated it. After the run (all threads finished,
all files above written), each frame with a `traj_final` pose is matched again against the final
map: ORB features re-extracted from the image, local map = previous / next keyframe of the same
final map (≤ 2 s away, no untracked frame or new map in between; else one side, else the reference
keyframe) and their 10 best covisible keyframes, `SearchByProjection` from the `traj_final` pose,
motion-only BA (`PoseOptimization`, same kernel and outlier rejection as tracking), two passes.
Keyframes and map points are not changed. Fewer than 30 inliers (`--refine_min_inliers`): failed.
Appended to `poses_per_image.csv`: `tx_refined … qw_refined, refined_map_id, refine_status`
(`ok` both sides, `one_sided`, `cross_map` (bracketing keyframes in another final map, the
reference keyframe's map is used), `failed`, `skipped` (no pose / LOST)), `refine_n_matches,
refine_n_inliers, refine_reproj_rmse_px, refine_delta_trans` (map units), `refine_delta_rot_deg`
(both vs the `traj_final` pose). `meta.json` gets a `refinement` block (settings, counts, FNV-1a
checksums of the other files taken before refining; `python -m eval.runs.verify_refinement <run>`
recomputes them). All other files are the same as without `--refine`.

Plus the prepared sequence (`rgb.txt`, `gt_tum.txt`, images) and its `sequence_signals.csv`.

### Other systems

Same files, same columns in the same order, same units and vocabulary; system values only in extra
columns after the ORB-SLAM3 ones (`SYSTEM_EXTRA_COLUMNS`), extra files (`loop_closures.csv`, MASt3R
`T_CkCf.csv`) and `meta.json` `system_specific`. Fields a system does not have are empty / NaN /
null. One map (`map_id` 0, map counts 1). `frame_idx` is the index in `rgb.txt`; with a stride /
subsample only the processed images have rows, and the loader expands the table to every image
(`processed` = 0 and NaN for the others), so `frames_eval.csv` always has one row per image.

| | DPVO / DPV-SLAM | MASt3R-SLAM |
|---|---|---|
| runs as | `dpvo_run.py`: `demo.run` loop, `LOOP_CLOSURE True` (proximity), seed = `RUN_ID - 1`, stride 1 | `mast3r_run.py`: `main.py --vamr-log`, `config/eval_calib.yaml` (single thread), subsample 1 (`MAST3R_SUBSAMPLE`) |
| `NOT_INITIALIZED` | until the 8-frame initialisation; no online pose | first frame (INIT) |
| `OK` | every frame after | TRACKING; RELOC frame that relocalises (becomes a keyframe) |
| `RECENTLY_LOST` / `LOST` | never | frame with `try_reloc` / frames in RELOC mode |
| `traj_final` | `terminate()`, without the frames the motion probe dropped before initialisation (copied poses) | keyframes: final pose; other tracked frames: final reference keyframe × `T_CkCf`; `as_SE3` |
| `is_keyframe` | final decision (frame still in the patch graph at the end) | `new_kf` (keyframes are never removed) |
| system events | `global_ba` | `reloc_attempt`, `reloc_failed`, `global_opt` |
| extra | `motion_probe, motion_mag, conf_median, conf_mean, n_edges, ref_frame_idx, gauge_id` | `raw_mode, try_reloc, ref_kf_id, ref_frame_idx, match_frac, kf_overlap, mean_C, mean_Q, track_iters, final_cost, cholesky_failed, backend_wait_ms, sim3_scale` (Sim(3) scale of the online `T_WC` before `as_SE3`; keyframes: `traj_kf_scale.csv`) |
| `loop_closure:a-b` | proximity loop edges added at this step; pair with the oldest frame, all pairs in `loop_closures.csv` | retrieved non-neighbour keyframe that got an edge; all in `loop_closures.csv` |
| counts columns | empty | empty (matching quality in `match_frac`, `kf_overlap`) |
| online gauge | every global BA first calls `PatchGraph.normalize()`: all poses rescaled (mean inverse depth) and re-anchored on the oldest keyframe. `gauge_log.csv` (one row per call: `gauge_id, frame_idx, timestamp, n_keyframes, scale, a_tx..a_qw, phase`) and `gauge_id` (gauge of the online pose); the loader maps the online poses into the gauge of `traj_final` (`eval/runs/dpvo_gauge.py`). Runs without `gauge_log.csv` (before the fork recorded it): online poses as logged, `online_gauge` = `not_corrected` in `metrics.json` and the summaries, and their online metrics are not valid | online `T_WC` already in the frame of the final map (no gauge change) |

State events (`init_done`, `recently_lost`, `tracking_lost`, `relocalized`, `new_map`) follow the
ORB-SLAM3 rules for every system (`run_format.state_events`). A frame can have several events,
separated by `;`, each `name` or `name:detail` (e.g. `tracking_lost;new_map:0->1`).

**DROID-SLAM** is not instrumented: `eval/runs/adapt_droid.py` turns its `traj.txt` into
`poses_per_image.csv` (one row per processed frame: `frame_idx, image_file, timestamp`, everything
else empty) and `traj_final.txt`; no online pose, keyframes or states. Episodes then use "has a
final pose" instead of the state. Summaries mark it as not instrumented.

**`meta.json` setup keys** (`run_one.sh` → `jobs/scripts/meta_setup.py`, runs from 2026-12-08 on):
`gpu_model, cpu_model, n_threads`, `input_width/height/fx/fy/cx/cy` (image size and intrinsics
actually fed to the system: ORB-SLAM3 `orbslam3.yaml`, DPVO the cropped stream, MASt3R-SLAM the
512-px resize `K_frame`, DROID-SLAM its resize), `undistorted`, `calibrated`, `calib_sha256`,
`frames_sha256` (`rgb.txt`). ORB-SLAM3 also gets `system_specific.ORBextractor` from its settings.

## Conventions

- **x-axis = frame index** of the original image sequence (`rgb.txt` order). Timestamps [s] are
  always kept as a column; plots show the frame index, with seconds on a secondary top axis.
  Windows are defined in seconds and converted via the timestamps.
- **GT at image timestamps**: position linear, rotation slerp, only between GT samples at most
  `--gt-max-gap` apart (default 0.1 s); otherwise NaN. No interpolation between sparse control
  points (LaMAria control points belong to the official cvg/lamaria evaluation only).
- **Poses** camera-to-world. **Sim(3) alignment** (Umeyama, with scale) for monocular.
- **Maps**: every final map (map id at the end of the run, so merged maps count as one) is aligned
  on its own: a new map has its own frame and scale, one alignment over several maps is meaningless.
  Maps with fewer than 10 poses with GT are not aligned (NaN). The **headline** is the largest
  final map; per-map values and pooled values are kept.
- **Trajectories**: `final` (headline), `kf` (keyframes, own alignment), `online` (pose returned at
  each frame, aligned per online map id), `refined` (if the run has `traj_refined.txt`, aligned per
  final map like `final`). Every output states which one and the scale `s`.
- **No filtering / no failure labels** in this version: all poses are used as logged. The tools
  give values and plots to analyse sequences; labelling is manual.
- Sequence-only signals (GT motion, image statistics) are computed once per sequence.

## 1. Sequence signals — `sequence_signals.csv` (per sequence)

Computed with `python -m eval.sequence_signals --prepared <prepared seq dir>` next to the data
(Euler), written to `<prepared>/sequence_signals.csv` and copied to
`signals/<dataset>/<sequence>.csv` in the repo, so plots work without the data.

| column | definition |
|---|---|
| `frame_idx, timestamp, image_file` | from `rgb.txt` |
| `gt_valid` | GT available at this image (see conventions) |
| `gt_tx … gt_qw` | GT pose at the image timestamp |
| `gt_v_mps` | linear speed, central difference over ±0.05 s of GT |
| `gt_w_dps` | angular speed [deg/s], same window |
| `gt_rot_dominance` | `w[rad/s] / max(v[m/s], 0.05)`, capped at 100 (high = rotation without translation, no parallax) |
| `brightness` | mean intensity in the valid region |
| `brightness_change` | `brightness - brightness(previous image)` |
| `saturated_pct, black_pct` | % of valid pixels ≥ 250 / ≤ 5 |
| `blur_lapvar` | variance of the Laplacian in the valid region |
| `blur_rel_seq` | `blur_lapvar / median over the sequence` |
| `blur_rel_local` | `blur_lapvar / running median over ±1 s` (sudden blur; less confused with low texture) |
| `fast_count` | FAST corners (threshold 20, non-max suppression) in the valid region |
| `fast_rel_seq` | `fast_count / median over the sequence` |
| `grad_mean` | mean Sobel gradient magnitude in the valid region |

Valid region: undistorted images (version 2) have black borders, raw images (version 3) usually none; excluded either way: pixels that are non-zero in at
least one of 30 sampled images, eroded by 3 px.

## 2. Per-frame table — `eval/frames_eval.csv` (per run)

One row per input image, NaN/empty where not available.

| column | definition |
|---|---|
| `frame_idx, timestamp, image_file` | |
| `state, map_id_online, pose_valid, is_keyframe, events` | from `poses_per_image.csv` |
| `map_id_final, in_final` | final map of this frame in `traj_final` (empty if not in it) |
| `ate_final_m` | position error of the aligned `traj_final` pose |
| `ate_kf_m` | same for keyframes (`traj_kf`, own alignment); NaN on other frames |
| `al_tx, al_ty, al_tz` | aligned `traj_final` position (for plots) |
| `ate_online_m` | same for the online pose (aligned per online map) |
| `online_final_diff_m` | distance between aligned online and aligned final position (how much loop closing / BA moved the frame) |
| `rpe_trans_m, rpe_rot_deg` | relative pose error of `traj_final` between this pose and the previous **valid** pose of the same final map, scale-corrected by the map's alignment |
| `rpe_gap_frames, rpe_dt_s, rpe_spans_gap` | frame gap and time to that pose; `spans_gap` = gap > 1 frame (such pairs are kept but marked, no fake spikes) |
| `rpe_trans_mpm` | `rpe_trans_m / GT path length` between the two poses [m/m] |
| `rpe_rot_dps` | `rpe_rot_deg / rpe_dt_s` [deg/s] |
| `rpe_trans_mpm_med, rpe_rot_dps_med` | running median over ±1 s |
| `rpe_ratio` | `max(rpe_trans_mpm / med_seq, rpe_rot_dps / med_seq)` with sequence medians: a value for plots, not a filter |
| `scale_t` | windowed scale: Sim(3) of `traj_final` vs GT in 5 s windows with 50 % overlap, only windows with GT path ≥ 0.5 m and ≥ 10 poses; relative to the map's global scale (1 = consistent); per frame the median of the windows containing it |
| `n_features, n_matches, n_inliers, f2f_method, n_matches_f2f, n_inliers_f2f, track_time_ms` | from `poses_per_image.csv` |
| sequence signals | all columns of section 1 except the GT orientation (`gt_tx, gt_ty, gt_tz` kept) |
| `processed` | 1 if the system processed this image (0: skipped by stride / subsample; then no state, NaN pose) |
| system extras | the system's extra columns of `poses_per_image.csv`, at the end (with `--refine`: then the refine columns) |
| `in_refined, ate_refined_m` | only with `traj_refined`: frame has a refined pose; position error of the aligned refined pose (per final map) |
| `tracking_error_m, tracking_error_deg` | only with `traj_refined`: aligned online pose vs aligned refined pose (position, rotation angle): how far the pose tracking returned is from the same frame matched against the final map (includes the drift later corrected by loop closing / BA) |

Gaps: a consecutive-RPE pair spans a gap (`rpe_spans_gap`) only if a *processed* image without a
final pose lies between the two; images skipped by a stride are not gaps. Episodes are detected on
the processed images only.

## 3. Run metrics — `eval/metrics.json` (per run)

- `ate.{final,kf,online[,refined]}`: for the largest map and per map: `rmse, mean, median, max, n, scale,
  map_id, n_frames`; plus `pooled_rmse` over all aligned maps.
- `coverage`: share of images with a valid online pose, in `traj_final`, in the largest final map,
  and with GT; frame index and time of the first initialisation.
- `rpe_1s`, `rpe_1m`: on `traj_final` (same map, scale-corrected), pairs 1 s / 1 m (GT path) apart:
  trans [m/m] and rot [deg/s] for 1 s, trans [m] and rot [deg] for 1 m: `mean, median, max, n`.
- `rpe_consecutive`: same statistics for the per-frame `rpe_trans_mpm`, `rpe_rot_dps`.
- `scale_drift`: `min, max, max/min` of `scale_t`.
- `counts`: `recently_lost`, `tracking_lost`, `new_maps`, `loop_closures`, `map_merges`, `resets`
  (from events), `maps_final`, `keyframes`.
- `evaluated`: headline trajectory (`final`, also `kf`, `online`), alignment (`sim3 per final
  map`, `min_poses_per_map`), `scale` of the largest map, `gt_source` (signals file or GT file),
  `gt_at_images` (interpolation rule), `association_tolerance_s` (trajectory → image timestamp),
  `filtering: none`.
- `run_info` (same keys for every system, null where not applicable): `system, instrumented,
  stride, n_processed, n_images_sequence, init_frame_idx, init_time_s, n_keyframes_final, seed,
  gpu_peak_mem_mb`.
- `coverage.processed`: share of images the system processed.
- `ok`: the run finished and the largest final map could be aligned (used for "x/N successful").
- `tracking_error` (only with `traj_refined`): `mean, median, max, n` of `tracking_error_m`
  (`trans_m`) and `tracking_error_deg` (`rot_deg`).

### 3b. Refined poses vs keyframes — `refined_eval` (only with `traj_refined`)

`ate.kf` and `ate.refined` are not comparable: each has its own Sim(3) (a few keyframes overfit it,
so `ate.kf` is optimistic), its own largest map and its own frames (frames where refinement failed
are missing from `ate.refined`). `refined_eval` (`eval/runs/refined_eval.py`) puts everything on
one map, one alignment and one frame set, to say whether a per-frame pose is as accurate as the
keyframes (the trajectory the papers report):

- `map_id`: the largest final map M; `kf_largest_map_id`, `kf_map_differs`: `ate.kf` used another map.
- `alignment`, `n_align`, `scale`: ONE Sim(3) fitted on the keyframes of M (`traj_kf`), applied to
  the keyframe, refined, final and interpolated poses.
- common frame set: non-keyframes of M (in `traj_final`, not in `traj_kf`) with GT that have a
  refined pose in M, a final pose, an interpolated pose (strictly between two keyframes of M) and
  an online pose in the online map of their anchor keyframe. `coverage`: `refined_of_final` (share
  of final poses that have a refined pose), `nonkf`, `nonkf_common`, `common_of_nonkf`.
- `ate_at_kf.{kf,refined}`: ATE at the keyframes of M that have a refined pose (same frames).
- `ate_nonkf.{refined,final,interp}`: ATE on the common frame set.
- `anchored_nonkf.{refined,final,interp,online}.{trans_m,rot_deg}`: error of each non-keyframe
  pose relative to the nearest keyframe of M in time (RPE of the pair keyframe → frame against GT).
  Removes the keyframe's own error (drift): what the per-frame pose adds on top of keyframe
  accuracy. Refined / final / interp are anchored on the `traj_kf` pose with the shared scale;
  online on the online pose of the same keyframe with the scale of its online map's alignment.
  `anchor_dt_s`: time to the anchor keyframe.
- Baselines: `final` (ORB-SLAM3's export: non-keyframes re-anchored on their reference keyframe),
  `interp` (position linear, rotation slerp between the bracketing keyframes), `online` (tracking).
- The anchored errors scale with the keyframe alignment: for runs whose largest map is broken
  (ATE of the keyframes ≫ the others) the scale, and so the anchored errors, are not meaningful.

`python -m eval.runs.postprocess --refined-eval-only results/orbslam3` adds or refreshes only this
block in every evaluated run with `traj_refined` (sequence signals as for `--run-dir`), leaving all
other values and files untouched.

## 4. Episodes — removed

Episode detection (`eval/episodes.csv`) and the labels table (`results/comparison/episode_labels.csv`)
were removed; a redesigned version will replace them.

## 5. Figures (per run)

Two figures per run in `eval/plots/` (code: `eval/plots/`, called from `eval.runs.postprocess`). The frame index is the shared reference: it is the image index of the trajectory figure and the top axis of the timeline, whose bottom axis is in seconds.

- **Alignment:** one Sim(3) per map, fitted on its keyframes ↔ GT (`analysis.align_groups` on `traj_kf`; the alignment of the `sa_*` columns). It is applied to the keyframes and to the plotted per-frame poses: `traj_refined`, or `traj_final` for runs without `--refine`.
- **Maps that are not drawn:** maps with fewer than 10 keyframes with GT are not aligned and not drawn, and the legend says so.
- **Gaps and map changes:** lines never cross a map change or a frame without a pose.
- **Redrawing:** `--plots-only` redraws the figures (`eval/plots/`) without rewriting `frames_eval.csv` or `metrics.json`.
- **Cause figures:** `cause_*`, `cause_heatmap_*`, `cause_profile_*` (eval/causes/README.md), from the cached
  per-sequence cause signals `<results root>/signals_v2/<dataset>/<sequence>.csv` (`--cause-signals`); skipped
  with a note while they do not exist (made by `jobs/causes/submit_causes.sh`), `--no-cause-plots` to skip.

`trajectory_trans_<sequence>_run<n>.png` (positions; before: `trajectory_<sequence>_run<n>.png`). The title gives system / dataset / sequence · run and ATE_kf (largest map).

1. **Top view.**
   - GT is a wide light-grey line; the per-frame poses are dots coloured by APE (viridis, colour bar).
   - ○ marks the start; events are drawn as markers: tracking_lost, new_map, loop_closure, map_merge, reset.
   - Plane: x–y for EuRoC (z up). For other datasets it is the plane of the two largest-variance directions of the GT positions (PCA). The axis labels give each direction as weights of x/y/z, and the panel title gives the share of variance. The aspect ratio is equal.
2. **x, y and z over the image index** (3 panels), in the format of `eval/plot_run.py`: GT wide blue, estimate thin orange, gaps where there is no pose. The image index is the frame index on the timeline's top axis.
   - The estimate is not fitted on its own: each map's Sim(3) is fitted on that map's keyframes ↔ GT only, and the refined poses of the map reuse it.
   - Events are vertical lines with the top view's markers on the top edge; markers of events on neighbouring frames (e.g. tracking_lost, then reset) are stacked.

`trajectory_rot_<sequence>_run<n>.png` (eval/plots/rotation.py): rotation about the GT world x, y and z axes over the image index, in the format of the x/y/z panels above.
- Angles are accumulated: the sum of the frame-to-frame rotation increments (world-frame rotation vectors), so full turns add up instead of wrapping at ±180°.
- The estimate (refined, else final) is rotated onto the GT orientation at the first frame with GT of each map (rotation only, no Sim(3)), then accumulates its own increments. After a gap (lost / relocalised) it continues at the GT value plus its orientation error there: an increment across the gap could exceed 180° and wrap. A new map (ORB-SLAM3) restarts on the GT; the ORB figure says so under the title.
- Rotation only, because on rotation-dominated sequences (fr1_360) the position-based Sim(3) leaves the alignment's rotation poorly determined and leaks the yaw into the other axes.

`timeline_<sequence>_run<n>.png`. The title gives system · sequence · run, ATE_kf, ATE of the per-frame poses (largest map, same alignment), largest-map coverage and the number of maps.

1. **ORB status strip.**
   - Colour by tracking state: OK green, RECENTLY_LOST orange, LOST red, NOT_INITIALIZED grey (NO_IMAGES_YET is drawn as NOT_INITIALIZED), other states neutral.
   - The online map id is written inside OK segments wide enough to read it. It is the id the frame had when it was tracked, so a map that was later merged keeps its old id there; the title counts final maps. The map merge marker is labelled in black with the maps it joined (`0→1`: online map 0 merged into final map 1, from `eval/scale_drift.json`).
   - Events are vertical lines on every panel, with a marker above the strip: new map, loop closure, map merge, reset, relocalization.
   - A thin row below the strip shows the pose per frame: tracking pose (the online pose) / no tracking pose.
2. **Features, matches and inliers per frame.**
   - The y-axis runs from 0 to the run's `ORBextractor.nFeatures` (dotted line), plus 8% headroom. The value is read from the settings file in `meta.json`, else `<prepared>/orbslam3.yaml`, else "Features per image" in `stdout.log`; the fallback is 2000.
   - The dashed line marks the ORB tracking threshold of 30 inliers.
   - The second axis shows the inlier ratio (inliers / matches).
3. **Scale drift** (r of the 4 s windows, see "Scale drift" below).
   - r at the window centres, log y-axis, a line at 1 and a shaded ±10 % band.
   - Refined poses are a thick dark-blue line with dots, online poses a thin light-blue line.
   - No line crosses a gap, a map boundary or an invalid window.
   - Event lines as in the status strip.

Per sequence: `<dataset>/<sequence>/statusRuns.png` (code: `eval/plots/status_runs.py`, written by `eval.runs.aggregate` unless `--no-status-plots`, or `python -m eval.plots.status_runs --results-root results/orbslam3 [--dataset] [--sequence]`).
- The ORB status strip of every run, stacked, one row per run: tracking state colours as in the timeline, the online map id inside wide-enough OK segments, a thin black line at each online map change, and a blue line at each map merge, labelled in black with the maps it joined (`merge 0→1`, from the run's `eval/scale_drift.json`).
- Right of each row: ATE_kf, largest-map coverage and number of maps from `eval/metrics.json`, or the run status (e.g. `failed (exit 134)`, `no_trajectory`).
- Time in seconds at the bottom, frame index at the top.

### Scale drift

Code: `eval/plots/scale_drift.py`, run by `eval.runs.postprocess` (also with `--plots-only`). It writes two files per run to `eval/`, next to `frames_eval.csv`: `scale_windows.csv` (one row per window) and `scale_drift.json` (S_run and the other scalars, map scales, online → final map). `metrics.json`, `frames_eval.csv` and the old column `scale_t` stay as they are.

- **Windows:** 4 s long, starting every 1.6 s (60 % overlap), on the image timestamps. A sequence can get its own window length in `WINDOW_BY_SEQUENCE` (`scale_drift.py`, same 60 % overlap; empty now). The window used is in `scale_drift.json` (`window_s`, `step_s`) and in the figure legends.
  - A window never spans a frame without a pose or a map boundary. The poses are first cut into segments (consecutive frames with a pose in one map), and the windows are laid out in each segment; the last one ends at the segment end.
  - Online poses are also cut at `map_merge` and `loop_closure`. Both move the active map by a Sim(3) while its id stays the same. The correction reaches the online poses 0–2 frames after the logged event, so the cut goes at the largest online pose step among the event frame and the 3 frames after it.
- **Scale per window:** s_k is the scale of a Sim(3) (Umeyama, positions) from the window's poses to GT, fitted on the poses that have GT.
  - A window is invalid with fewer than 10 such poses (`few_poses`), a GT path under 0.5 m (`short_path`) or a final map without its own Sim(3) (`map_not_aligned`).
  - It is also invalid when the estimate barely moves (`static_estimate`): its path, in metres via s_map (column `est_path_m`), is under 20 % of the GT path. Those are collapsed maps, not scale drift: they gave r_k of 10–100.
  - The reason is in the `reason` column.
- **Normalisation:** r_k = s_k / s_map. s_map is the scale of the map's global Sim(3), fitted on its keyframes ↔ GT (the alignment of the figures).
  - Refined poses use their final map's s_map. Without a merge, each map is normalised by itself, so a map whose scale is consistent sits around 1. A merged map is one final map, so all its refined poses share its s_map.
  - Online poses use the s_map of the final map that their online map's frames end up in (the most frequent final map id of its frames). An online map that was merged into another one keeps the pre-merge scale in its online poses, so the merge shows as a step in the online line.
  - The direction is GT = s · est. So r > 1 means the estimate is locally smaller than its map's average, and r < 1 means larger.
- **Caveat: distorted maps.** The global Umeyama scale shrinks when a map's shape fits GT poorly. A map with ATE comparable to its extent therefore lies off 1 as a whole (e.g. fr1_desk2, map 1 of runs 1/2: r ≈ 1.2–2.8). This is real inconsistency of the map, not an offset to remove.
- **Per run** (`scale_drift.json`, refined poses; `traj_final` for runs without them; the same block for the online poses):
  - `S_run`: the 95th percentile of |log2 r_k| over the valid windows. 0.14 ≈ 10 % and 1 = a factor of 2.
  - `max_abs_log2_r`: the largest |log2 r_k|.
  - `valid_share`: the share of windows that are valid.
  - `drift_share`: the share of valid windows with |r_k − 1| > 10 %.

`<dataset>/<sequence>/scaleRuns.png` and `scale_summary.csv` (code: `eval/plots/scale_runs.py`). They are written by `eval.runs.aggregate` unless `--no-status-plots`, for sequences whose runs have `eval/scale_windows.csv`. To draw them directly: `python -m eval.plots.scale_runs --results-root results/orbslam3 [--dataset] [--sequence]`.

- **Layout:** the run order, time origin, width and top frame axis are those of `statusRuns.png`, so the two figures can be read together.
- **One panel per run:** refined r (thick, dark blue) and online r (thin, light blue), with the ±10 % band and event lines. Above each panel are the event markers of the timeline (stacked when events are close together; map merges labelled `0→1`).
  - All panels share one log y-range, symmetric around 1 (1 in the middle): the larger of the 1st and 99th percentile of |log2 r| over all runs. Values beyond it are drawn on the edge as ▲/▼.
  - To the right: ATE_kf (largest map, from `eval/metrics.json`, as in `statusRuns.png`) and the share of valid windows. Runs that were not evaluated show their status instead. The other per-run scalars are in `scale_summary.csv`.
- **Title:** system · dataset/sequence · number of runs. S_run is not drawn in the figures; it is in `scale_drift.json` and `scale_summary.csv`.
- **`scale_summary.csv`:** one row per run with the refined and `online_*` scalars and the merged final maps, plus rows `median`, `min` and `max` over the runs.

## 6. Across runs and sequences

`python -m eval.runs.aggregate --results-root results/orbslam3` → `summary_runs.csv` (one row per
run) and `summary.csv` / `summary.md` (one row per sequence): median over runs of the metrics,
`x/N successful` (`ok`), N = number of runs found (5 in the benchmark, any N works).
Runs with refined poses (`mono_tum --refine`) add `ate_refined_rmse`, `ate_refined_scale`,
`ate_refined_pooled_rmse` (`ate.refined`, aligned like `traj_final`) and
`tracking_error_trans_m_median` / `tracking_error_rot_deg_median` (online vs refined pose); empty
for runs without refinement. `summary.md` shows `ate_refined_rmse` only if some run has it.
From `refined_eval` (3b): `kf_map_differs` (per sequence: share of runs), `sa_scale`,
`sa_ate_kf_rmse`, `sa_ate_refined_at_kf_rmse`, `sa_ate_{refined,final,interp}_nonkf_rmse` (shared
alignment), `anch_{refined,final,interp,online}_{trans,rot}_rmse` (anchored on the nearest keyframe),
`anchor_dt_median_s`, `refined_coverage`, `nonkf_common_share`. Compare `sa_ate_refined_nonkf_rmse`
with `sa_ate_kf_rmse`, and `anch_refined_*` with the `anch_final/interp/online_*` baselines.

Later (when more systems exist): conditional statistics (frames binned by angular speed, blur,
brightness change, texture → median normalised RPE, with counts per bin).

## 6b. Refined vs keyframes, per run and over all runs — `comp/`, `comp_summary/`

`python -m eval.comp_refined_vs_kf [--dataset tum] [--sequence fr2_desk] [--run 3] [--force] [--jobs 8]
[--only-successful] [--no-plots]` (filters optional; runs that already have `comp/metrics.json` are
skipped unless `--force`). Uses the alignment and anchoring of `refined_eval` (3b): every final map is
aligned on its own keyframes (>= 10 with GT, otherwise the map is skipped and the reason recorded);
the run metrics are those of the largest final map, so they equal the `sa_*` / `anch_*` columns of
`summary_runs.csv`. This is checked for every run (and against the run's own per-frame table); a
mismatch makes the run `check_failed` and the script exit with 1. Runs without `traj_refined.txt`,
without GT, never initialised, or whose largest map cannot be aligned are skipped with the reason in
`comp_summary/run_status.csv`; an error in one run never stops the batch. GT: the repo copy
`signals/<dataset>/<sequence>.csv` (or `--prepared-root`).

Per run, `results/orbslam3/<dataset>/<sequence>/run_<n>/comp/`:
- `frames_comp.csv`: one row per image (`frame_idx`):
  `is_kf` (in `traj_kf`), `map_id` (final map), `map_aligned`, `state`, `refine_status`,
  `refine_n_inliers`, `dt_prev_kf_s` / `dt_next_kf_s` (bracketing keyframes of the same map);
  `err_{kf,refined,online_abs,final,interp}_{t_m,r_deg}`: absolute error vs GT under the map's Sim(3)
  (`kf` at keyframes only; `interp` between the bracketing keyframes). `err_online_abs` applies the
  keyframe Sim(3) of the final map to the online pose: it includes the drift that loop closing / map
  merges removed later. `anch_err_{refined,final,interp,online}_*`: error relative to the nearest
  keyframe (as `anch_*`; online anchored on its own online pose). `excess_t_m`: refined error minus
  the error interpolated linearly in time between the two bracketing keyframes' errors (non-keyframes);
  `kf_band_lo_m` / `kf_band_hi_m` / `kf_band` (below / inside / above the band between those two
  errors); `in_common` (the common frame set of `sa_*`), `in_largest_map`; aligned positions
  `gt_*`, `kf_*`, `refined_*` for the top view.
- `metrics.json`: the 18 `sa_*` / `anch_*` / coverage values of `summary_runs.csv` under
  the same names, `ratio_refined_nonkf_vs_kf` (= `sa_ate_refined_nonkf_rmse / sa_ate_kf_rmse`),
  `coverage.{online, refined, largest_map}`, `n_maps`, `n_maps_aligned`, `excess.{median_m, p95_m}`
  and `excess.band.{below, inside, above, at_or_below_upper}` (headline: at or below the higher of the
  two bracketing keyframe errors), `max_err_refined_t_m`, `ok`, `success`, `dynamic`, per map
  (`maps`: frames, keyframes, time span, skipped + reason, scale, ATEs, excess) and `check`.
- `plots/unrolled_<sequence>_run<n>.png`: the largest map unrolled along GT. GT is the zero line, x = time
  since the first frame of the sequence (frame index on the top axis); lines break where the map has no
  frame for > 0.5 s. Three strips: error of the refined position (line, every frame) and the keyframe
  position (dots) in the GT's local frame, in cm: lateral (left +), vertical (up +), along-track
  (ahead +); the tangent is that of the smoothed GT path, "up" the normal of its best-fit plane. y
  limits: the run's 99th percentile. Bottom: |refined - GT| - |tracking - GT| (tracking = `traj_final`,
  same alignment): red above zero where the tracking pose is closer to GT, green below where the
  refined pose is. Title: RMSE of refined, keyframes and tracking on this map.
  `plots/traj_<sequence>_run<n>.png`: top view (GT, keyframes, refined).
- Absolute rotation errors depend on the Sim(3) rotation, which positions alone fix poorly when a map
  is short or the camera mostly rotates in place (e.g. the small maps of `fr2_360_hemisphere`: tens
  of degrees). The anchored rotation errors do not depend on the alignment.

Over all runs, `results/orbslam3/comp_summary/`: `comp_all_runs.csv` (one row per run,
everything of `metrics.json` + `within_20pct`), `run_status.csv`, `headline.json` (median ratio and
share within +-20 %, all / static / dynamic, successful runs), `scatter_kf_vs_refined.png`,
`anchor_methods.png` (anchored RMSE of refined / final / online / interpolated),
`excess_error_cdf.png` (pooled excess of all non-keyframes of successful runs, static vs dynamic),
`per_sequence_table.csv` / `.md` (median over runs of the ratio, share inside the keyframe band,
successful runs).

Two definitions of success: `ok` (eval/metrics.json, used for "x/N successful" in `summary.csv`): the
largest final map could be aligned. `success` (comp): the largest final map covers >= 50 % of the
images; used by `comp_summary/` (with `--only-successful` also for `anchor_methods.png` and the
per-sequence medians). `dynamic`: TUM sequences with `sitting`, `walking` or `person` in the name.

## 7. Checks

`python -m eval.runs.check_outputs <run dir>` validates the raw outputs before evaluation: row
count = processed images, `frame_idx` = 0, stride, 2 stride, ... and image file / timestamp equal
`rgb.txt` there, timestamps monotonic, quaternions unit norm, valid poses finite, `traj_final` /
`traj_kf` timestamps are images and match their map sidecars, keyframe poses equal `traj_final` at
the same timestamps, state-derived events consistent with the state sequence, only known events,
`traj_online` = the valid rows, totals equal `meta.json`. With `--refine`: refine columns at the
end, known `refine_status`, refined pose finite exactly for ok / one_sided / cross_map and only where
there is an online pose, `traj_refined` = those rows (sidecar, unit quaternions), counts equal
`meta.json` `refinement.counts`.

`python -m eval.runs.verify_refinement <run>` (on the folder as `mono_tum --refine` left it, before
`meta_setup` rewrites `meta.json`): recomputes the checksums stored before refining (existing files
unchanged; `poses_per_image.csv` without the refine columns, `meta.json` without the block),
compares refined keyframe poses with `traj_kf`, and summarises `refine_status`, the deltas vs
`traj_final` and the ATE of online / final / refined / kf.

`python -m eval.check_format --reference <ORB-SLAM3 run> <run> ...` compares the layout of other
systems' runs with an ORB-SLAM3 run: files, `poses_per_image.csv` header (then exactly the
documented extras), TUM files, sidecar headers, `meta.json` keys, `status.txt` keys.

`python -m eval.instrumentation_report --prepared <seq> <run> ... [--reference <run>=<tum>]`:
checks after changing the instrumentation (states histogram, events, valid-pose share, the
`pose_valid` rule of the system, ATE of the system's own trajectory, ATE of the unmodified code's
trajectory from `dpvo_run.py` / `mast3r_run.py --reference`).

## Commands

```bash
python -m eval.sequence_signals --prepared $PREPARED_ROOT/euroc/MH_04_difficult --copy-to signals/euroc/MH_04_difficult.csv
python -m eval.runs.check_outputs results/orbslam3/euroc/MH_04_difficult/run_1
python -m eval.runs.postprocess --run-dir results/orbslam3/euroc/MH_04_difficult/run_1 \
    --prepared $PREPARED_ROOT/euroc/MH_04_difficult
python -m eval.runs.aggregate --results-root results/orbslam3
python -m eval.comp_refined_vs_kf --jobs 8 --only-successful        # refined vs keyframes: comp/, comp_summary/
```
