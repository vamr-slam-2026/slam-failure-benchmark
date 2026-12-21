# slam-failure-benchmark

Benchmark of monocular SLAM failures (ORB-SLAM3, DROID-SLAM, MASt3R-SLAM; DPVO optional) on
sequences from TUM RGB-D, EuRoC, ETH3D, LaMAria, UZH-FPV and Bonn Dynamic.
Forks live in `systems/` (git submodules, `vamr` branch). All trajectories use TUM format
(`timestamp tx ty tz qx qy qz qw`).

## Layout

| path | content |
|---|---|
| `configs/sequences.yaml` | sequences: raw path, format, frame list, GT, calibration |
| `scripts/convert/prepare_sequence.py` | raw sequence -> links to the raw (distorted) images + `rgb.txt`, calibs with distortion, `gt_tum.txt` |
| `eval/prep/` | camera helpers: `camera.py` (`camera.json`, point undistortion), `fisheye.py` (fisheye undistortion for the DROID-SLAM / DPVO / MASt3R-SLAM wrappers) |
| `jobs/scripts/run_one.sh` | runs one system on one prepared sequence (and starts the evaluation when the eval env can be activated) |
| `jobs/common.sh` | paths, conda envs and system binaries used by `run_one.sh` (every variable can be overridden) |
| `jobs/scripts/{droid,mast3r,dpvo}_run.py` | wrappers that run DROID-SLAM / MASt3R-SLAM / DPVO and write a TUM trajectory |
| `eval/` | generic evaluation from a TUM trajectory (ATE/RPE/coverage, RPE timeline, spike frame export, aggregation) |
| `eval/runs/`, `eval/sequence_signals.py` | post-processing of every system (per-frame table, metrics, figures): see `eval/POSTPROCESSING.md` |
| `signals/<dataset>/<sequence>.csv` | per-sequence signals (GT motion, image statistics), copies of `<prepared>/sequence_signals.csv` |
| `results/<system>/<dataset>/<sequence>/run_<n>/` | one run: raw output of the system in `out/`, evaluation in `eval/` (and `comp/`); `results/old/` holds the runs of the previous pipeline |

## Pipeline overview

```
raw sequence ──prepare_sequence.py──> prepared sequence ──run_one.sh──> run folder ──post-processing──> eval/ + summary
$DATA_ROOT/raw/<path>                 $PREPARED_ROOT/<dataset>/<seq>/    results/<system>/<dataset>/<seq>/run_<n>/
```

1. **Prepare** (once per sequence): link the raw images, write the frame list, the calibration
   (with distortion) in the format of every system and the ground truth in TUM format. Nothing is
   undistorted here: every system undistorts itself.
2. **Run** a system on the prepared sequence: `run_one.sh` (5 runs per sequence, `RUN_ID=1..5`).
3. **Post-process** each run: ORB-SLAM3 has its own pipeline (`eval/runs/`), the other systems
   use the generic `eval/evaluate.py`.
4. **Aggregate** over runs and sequences.

### Paths

`jobs/common.sh` reads these variables. Its defaults point to `$SCRATCH` (a cluster variable), so
set them locally; `DATA_ROOT` must be set, otherwise `run_one.sh` stops with
`SCRATCH: unbound variable`.

| variable | meaning | example |
|---|---|---|
| `DATA_ROOT` | contains `raw/` (downloaded datasets) | `/mnt/d/VAMR - Monocular SLAM benchmark` |
| `PREPARED_ROOT` | prepared sequences, `<dataset>/<sequence>/` (default `$DATA_ROOT/prepared`) | `/mnt/d/VAMR - Monocular SLAM benchmark/Undistorted` |
| `RESULTS_ROOT` | run outputs (use the repo's `results/`) | `$PWD/results` |
| `LOG_ROOT` | job logs | any writable folder |

The prepared images can stay on an external drive: every step reads them in place, nothing is copied.

## Setup

```bash
git clone --recursive git@github.com:vamr-slam-2026/slam-failure-benchmark.git
cd slam-failure-benchmark

# evaluation + preparation (Python venv in the repo)
python3 -m venv .venv && .venv/bin/pip install -r requirements-eval.txt

# ORB-SLAM3 (vamr fork): builds the libraries, the vocabulary and Examples/Monocular/mono_tum
cd systems/ORB_SLAM3 && ./build.sh && cd ../..
```

DROID-SLAM, MASt3R-SLAM and DPVO need their own conda environments (names in `jobs/common.sh`:
`droidenv`, `mast3r-slam`, `dpvo`; conda root `CONDA_ROOT`, default `~/miniforge3`) and weights
(`DROID_WEIGHTS`, `DPVO_WEIGHTS`). Follow the install instructions of each fork.

## 1. Prepare a sequence

```bash
.venv/bin/python scripts/convert/prepare_sequence.py --data-root $DATA_ROOT --prepared-root $PREPARED_ROOT \
    --dataset euroc --sequence MH_04_difficult      # or --all; --force to overwrite
```

Reads `$DATA_ROOT/raw/<path>` as described by the sequence's entry in `configs/sequences.yaml`
(format, frame list, GT file, calibration, `T_body_cam`, fps; the file's header explains every
field). To add a sequence, add an entry there. Writes `<prepared root>/<dataset>/<sequence>/`, the folder
`run_one.sh` reads: `--prepared-root`, else `$PREPARED_ROOT`, else `$DATA_ROOT/prepared`. Re-preparing an
older version overwrites it in place, so point `PREPARED_ROOT` elsewhere to keep the old version:

| file | content | used by |
|---|---|---|
| `rgb/000000.png ...` | symlinks to the raw (distorted) dataset images | all systems |
| `rgb.txt` | `timestamp rgb/000000.png`, 3 header lines | all systems, evaluation |
| `camera.json` | model (`pinhole`, `radtan`, `equidistant`), size, K, D of the raw images | wrappers, evaluation |
| `orbslam3.yaml` | ORB-SLAM3 monocular settings: `PinHole` + k1 k2 p1 p2 [k3], or `KannalaBrandt8` k1..k4; fps | ORB-SLAM3 |
| `calib.txt` | `fx fy cx cy [k1 k2 p1 p2 [k3]]` (fisheye: K only) | DROID-SLAM, DPVO |
| `mast3r_calib.yaml` | width, height, calibration `[fx, fy, cx, cy, distortion...]` (fisheye: K only) | MASt3R-SLAM |
| `gt_tum.txt` | ground truth in TUM format, moved to the camera frame where an extrinsic is known (`eval/gt_convert.py`) | evaluation |
| `meta.yaml` | config entry, raw path, input calibration, `camera`, `K_out` (= K), `undistortion_version` (3), frame and GT counts | reference, `run_one.sh` |

Every system gets the same raw distorted images and the dataset calibration, and undistorts with its own
model (pixels must be square: prepare fails if |fx/fy − 1| ≥ 1 %):

| system | radial-tangential (EuRoC, TUM fr1/fr2, ...) | equidistant / fisheye (UZH-FPV Snapdragon) |
|---|---|---|
| ORB-SLAM3 | `PinHole` with k1 k2 p1 p2 [k3]: ORB extracted on the raw image (converted to grey), only the keypoints are undistorted | `KannalaBrandt8` k1..k4, native |
| DPVO | `calib.txt` with D: its `image_stream` does `cv2.undistort(image, K, D)` | `dpvo_run.fisheye_stream`: `eval/prep/fisheye.py`, then K with zero distortion |
| DROID-SLAM | `droid_run.py` does `cv2.undistort(image, K, D)` as DROID-SLAM's `demo.py` | `eval/prep/fisheye.py` in `droid_run.py` |
| MASt3R-SLAM | `mast3r_calib.yaml` with D: `Intrinsics.from_calib` remaps (`getOptimalNewCameraMatrix`, alpha 0, centred principal point) | `mast3r_run.py` `read_img`: `eval/prep/fisheye.py`, then MASt3R-SLAM's own remap / resize of a pinhole image |

`eval/prep/fisheye.py` remaps with `cv2.fisheye` to a pinhole image whose target K is the original K (the
convention of DPVO's `cv2.undistort` for radtan), asserts square pixels of that K, and writes into the run's
`meta.json` (`wrapper_undistortion`): who undistorted (wrapper, native-equivalent), target K, fx/fy and the
resulting horizontal / vertical FOV. Every run's `meta.json` also has `camera_model` and `undistortion`
(`system`, `wrapper` or `none`).

Sequences prepared by an older version (no or an older `undistortion_version` in `meta.yaml`; version 2
undistorted the images in the preparation, version 1 also made non-square pixels on EuRoC and zoomed ~5 % on
TUM) are prepared again automatically (the undistorted copies are replaced by links), their `sequence_signals.csv` is dropped, and `run_one.sh` refuses to run on them. `run_one.sh` also refuses an
ORB-SLAM3 build (`mono_tum` or `lib/libORB_SLAM3.so`) older than any of its sources (`reason=stale_build`;
`ORB_ALLOW_STALE=1` skips the check).

## 2. Run a system

```bash
export DATA_ROOT=... PREPARED_ROOT=... RESULTS_ROOT=$PWD/results LOG_ROOT=/tmp/slam-logs
for r in 1 2 3 4 5; do
  RUN_ID=$r bash jobs/scripts/run_one.sh orbslam3 euroc MH_04_difficult
done
```

`run_one.sh SYSTEM DATASET SEQUENCE` with `SYSTEM` in `orbslam3 | droid | mast3r | dpvo` reads
`$PREPARED_ROOT/<dataset>/<sequence>/` and writes to
`$RESULTS_ROOT/<system>/<dataset>/<sequence>/run_<RUN_ID>/` (without `RUN_ID` directly into the
sequence folder). Every run writes `status.txt` (`status=ok|failed|no_trajectory`, exit code,
runtime, host, system and repo commits, number of poses and frames). What the system itself writes
depends on the system:

| system | what runs | outputs in the run folder |
|---|---|---|
| `orbslam3` | `systems/ORB_SLAM3/Examples/Monocular/mono_tum --vocab --settings <prepared>/orbslam3.yaml --sequence_dir <prepared> --output_dir <run>/out --no_viewer`. Frames are fed at the camera rate, so a run takes about as long as the sequence. | `poses_per_image.csv` (per image: state, map id, online pose, keyframe flag, feature/match/inlier counts, track time, events), `traj_final.txt` + `traj_final_maps.csv` (all frames, all maps, after loop closing/BA), `traj_kf.txt` + `traj_kf_maps.csv` (keyframes), `meta.json` (totals; `run_one.sh` adds dataset, commits, settings hash, run id), `stdout.log`, ORB-SLAM3's own `KeyFrameTrajectory.txt` / `FrameTrajectory_euroc.txt`. With `ORB_REFINE=1` (`mono_tum --refine`, `ORB_REFINE_ARGS` e.g. `--refine_min_inliers 30`): every frame refined against the final map after the run, `traj_refined.txt` + `traj_refined_maps.csv`, refine columns appended to `poses_per_image.csv`, `refinement` block in `meta.json` (`eval/POSTPROCESSING.md`). Details: `systems/ORB_SLAM3/CHANGES.md`. |
| `droid` | `jobs/scripts/droid_run.py` (env `droidenv`): streams `rgb.txt` with `calib.txt` through DROID-SLAM (`DROID_STRIDE`, default 1), undistorting each image as DROID-SLAM's `demo.py` (fisheye: `eval/prep/fisheye.py`) | `traj.txt` (TUM, every processed frame, dataset timestamps), `log.txt` |
| `mast3r` | `jobs/scripts/mast3r_run.py` (env `mast3r-slam`): runs the fork's `main.py --vamr-log` with a loader for `rgb.txt` and `mast3r_calib.yaml`; config `MAST3R_CONFIG` (default `config/eval_calib.yaml`: single thread), `MAST3R_SUBSAMPLE` (default 1 = every image, overrides the config's 2) | same files as `orbslam3` plus `traj_online.txt`, `T_CkCf.csv`, `loop_closures.csv`; `stdout.log`. Mapping: `eval/POSTPROCESSING.md` |
| `dpvo` | `jobs/scripts/dpvo_run.py` (env `dpvo`): DPVO's `demo.run` loop with the fork's logging hooks; `DPVO_OPTS` (default `LOOP_CLOSURE True`, DPV-SLAM), `DPVO_STRIDE` (default 1), seed `RUN_ID - 1` | same files as `orbslam3` plus `traj_online.txt`, `loop_closures.csv`, `gauge_log.csv` (every `normalize()`: the eval maps online poses into the final gauge); `stdout.log` |

`events` in `poses_per_image.csv`: several events of one frame are separated by `;`, each `name` or
`name:detail` (e.g. `tracking_lost;new_map:0->1`, `loop_closure:120-860`). Vocabulary per system:
`eval/POSTPROCESSING.md`. `droid` is not instrumented: `run_one.sh` converts its `traj.txt` with
`eval/runs/adapt_droid.py` and evaluates it like the others (final trajectory only).

After the run, `run_one.sh` activates the conda env `slambench-eval` and starts the post-processing
of step 3 itself. Without conda (no `$CONDA_ROOT/etc/profile.d/conda.sh`) it prints
`no conda at ...` and stops after the run; then run step 3 with the `.venv`.

## 3. Post-processing

### ORB-SLAM3, DPV-SLAM, MASt3R-SLAM

Spec of every column, metric and figure: `eval/POSTPROCESSING.md`. The same commands work for
`results/dpvo` and `results/mast3r`; `run_one.sh` runs a) and b) itself, a) without the copy into the repo
(only `jobs/run_dataset.sh` and the manual command below write `signals/`).

```bash
SEQ=euroc/MH_04_difficult
P=$PREPARED_ROOT/$SEQ

# a) sequence signals, once per sequence (GT motion, image statistics);
#    writes $P/sequence_signals.csv and a copy into the repo
.venv/bin/python -m eval.sequence_signals --prepared $P --copy-to signals/$SEQ.csv

# b) per run: check the raw outputs, then evaluate
for d in results/orbslam3/$SEQ/run_*; do
  .venv/bin/python -m eval.runs.check_outputs "$d" --prepared $P
  .venv/bin/python -m eval.runs.postprocess --run-dir "$d" --prepared $P
done

# c) across runs and sequences
.venv/bin/python -m eval.runs.aggregate --results-root results/orbslam3
```

| step | writes |
|---|---|
| `check_outputs` | nothing; exit code 1 if a check fails (row counts, timestamps, quaternions, map sidecars, totals vs `meta.json`) |
| `postprocess` | `run_<n>/eval/`: `frames_eval.csv` (one row per image: state, map, ATE final/kf/online (/refined, tracking error online vs refined), RPE, windowed scale, counts, sequence signals), `metrics.json` (ATE per trajectory and map, coverage, RPE 1 s / 1 m, scale drift, event counts, `ok`); figures in `eval/plots/` (`trajectory_<sequence>_run<n>.png`, `timeline_<sequence>_run<n>.png`); `--plots-only` redraws the figures without rewriting the tables |
| `aggregate` | `results/orbslam3/`: `summary_runs.csv` (one row per run), `summary.csv` / `summary.md` (one row per sequence, median over runs, `x/N successful`); per sequence `statusRuns.png`, `scaleRuns.png`, `scale_summary.csv` |

ATE is computed on `traj_final` after a Sim(3) alignment per final map; the headline is the
largest map.

### DROID-SLAM (and runs made before the instrumentation)

```bash
SEQ=euroc/MH_04_difficult; P=$PREPARED_ROOT/$SEQ
for d in results/droid/$SEQ/run_*; do
  .venv/bin/python -m eval.evaluate --est $d/traj.txt --gt $P/gt_tum.txt --frames $P/rgb.txt \
      --out $d/results.json --system droid --dataset euroc --sequence MH_04_difficult --plot
  .venv/bin/python -m eval.plot_run --run-dir $d --prepared $P
done
.venv/bin/python -m eval.aggregate --results-root results
```

| step | writes |
|---|---|
| `eval.evaluate` | `results.json` (ATE, RPE, coverage; `raw` with all poses and `filtered` without lost poses and RPE spikes), `timeline.csv`, `timeline.png` with `--plot`. Add `--interpolate` for sparse GT (LaMAria). |
| `eval.plot_run` | `trajectory.png`, `ate_per_image.png`, `rpe_per_image.png`, `errors_per_image.csv` |
| `eval.aggregate` | `results/summary.csv` / `summary.md` (system x sequence table per metric) |
| `eval.export_frames --results-root results --prepared-root $PREPARED_ROOT --out labeling` | images around every RPE spike + `labels_todo.csv` per run, for manual labelling |

In this older path MASt3R-SLAM only saves keyframes, so its coverage counts keyframes, not frames.

## Results layout

```
results/
  orbslam3/
    summary.csv  summary.md  summary_runs.csv
    <dataset>/<sequence>/statusRuns.png   tracking state and map id of all runs, stacked
    <dataset>/<sequence>/run_<n>/
      out/   raw output of the run: status.txt  meta.json  stdout.log  poses_per_image.csv  traj_final.txt ...
      eval/  frames_eval.csv  metrics.json  scale_windows.csv  scale_drift.json
        plots/  trajectory_<sequence>_run<n>.png  timeline_<sequence>_run<n>.png
  <droid|mast3r|dpvo>/<dataset>/<sequence>/run_<n>/
      out/   status.txt  log.txt  traj.txt ...
      results.json  timeline.csv ...   (eval.evaluate, not instrumented systems)
  old/   runs of the previous pipeline (eval.evaluate + eval.run_summary), same layout (raw files in out/)
signals/<dataset>/<sequence>.csv
```

Failure notes per sequence: `results/<system>/failure_notes.csv` (measured columns from
`python -m eval.runs.failure_notes`, the rest by hand).

## Working with the SLAM systems (submodules)

The folders in `systems/` are git submodules. Each one points to a fork in our
organization (branch `vamr`), pinned to a specific commit:

| Folder | Fork | Upstream |
|---|---|---|
| `systems/ORB_SLAM3` | vamr-slam-2026/ORB_SLAM3 | UZ-SLAMLab/ORB_SLAM3 |
| `systems/DROID-SLAM` | vamr-slam-2026/DROID-SLAM | princeton-vl/DROID-SLAM |
| `systems/MASt3R-SLAM` | vamr-slam-2026/MASt3R-SLAM | rmurai0610/MASt3R-SLAM |
| `systems/DPVO` | vamr-slam-2026/DPVO | princeton-vl/DPVO (not used in current scope) |

The slam-failure-benchmark repo stores only *which commit* of each fork is used. The code itself
lives in the forks, with all changes documented in each fork's `CHANGES.md`.

### Clone everything

    git clone --recursive git@github.com:vamr-slam-2026/slam-failure-benchmark.git

Already cloned without `--recursive`, or after pulling changes from `main`:

    git submodule update --init --recursive

### Change code in a system

Changes to a system are made **in its fork**, not in the team repo:

    cd systems/DROID-SLAM
    git checkout vamr            # submodules start in "detached HEAD"; switch to the branch first
    git pull
    # ... edit, test ...
    git add <files>
    git commit -m "Add --seed flag"
    git push                     # pushes to the fork
    # add the change to the fork's CHANGES.md

### Use the new version in the slam-failure-benchmark repo

Pushing to the fork does **not** update the slam-failure-benchmark repo automatically. Update the
pointer on a branch and open a pull request:

    cd <repo root>
    git checkout -b systems/update-droid
    git submodule update --remote systems/DROID-SLAM   # moves pointer to latest vamr
    git add systems/DROID-SLAM
    git commit -m "Update DROID-SLAM to vamr@<short-hash>: seed flag"
    git push -u origin systems/update-droid

## Tests

```bash
.venv/bin/python -m pytest        # with ROS sourced: env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ...
```
