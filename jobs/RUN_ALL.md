# Full pipeline: `jobs/run_all.sh`

Runs steps 0–4 for the sequences of one sequence file, on a single machine without SLURM (snaga). Re-running
is safe: each step skips what is already done.

## What to run

On snaga, inside tmux, from the repo root:

```bash
git checkout original-distortion-pipeline && git pull
(cd systems/ORB_SLAM3 && ./build.sh)                         # if its sources changed since the last build
DRY_RUN=1 jobs/run_all.sh jobs/sequences/failure_notes.txt   # check the file, print the commands
jobs/run_all.sh jobs/sequences/failure_notes.txt             # everything
STEPS="2 3 4" jobs/run_all.sh jobs/sequences/failure_notes.txt   # only the post-processing (runs exist)
```

Once per environment, for the episode videos (step 4): `source jobs/common.sh && eval_activate && pip install
openpyxl imageio-ffmpeg`.

When it ends with "All steps ok", check the summaries and commit: `git add results signals && git commit`.

## Input: raw distorted images (preparation version 3)

The preparation no longer undistorts. `prepared/<dataset>/<sequence>/rgb/` holds symlinks to the raw images,
and each system undistorts with its own model, from the calibration in `orbslam3.yaml`, `calib.txt` and
`mast3r_calib.yaml`, which now carry the distortion:

| system | undistortion |
|---|---|
| ORB-SLAM3 | native: `PinHole` + k1 k2 p1 p2 [k3], or `KannalaBrandt8` for fisheye. ORB features are extracted on the raw image and only the keypoints are undistorted |
| DPVO | native `cv2.undistort` in its `image_stream`. Fisheye: `eval/prep/fisheye.py` in `dpvo_run.py` |
| MASt3R-SLAM | native remap (`Intrinsics.from_calib`). Fisheye: `eval/prep/fisheye.py` in `mast3r_run.py` |
| DROID-SLAM | `cv2.undistort` as in its `demo.py`. Fisheye: `eval/prep/fisheye.py` in `droid_run.py` |

Switching from an older checkout:

- **Step 0** prepares sequences of version 2 again (`meta.yaml undistortion_version` != 3). This takes
  seconds per sequence: the undistorted copies are replaced by links and `sequence_signals.csv` is rebuilt.
  The undistorted copies are deleted, so point `PREPARED_ROOT` elsewhere to keep them.
- **Step 1** redoes every run whose `out/status.txt` lacks `undistortion_version=3`, i.e. all runs made on
  version-2 input, even without `FORCE=1`. The summaries (`eval.runs.aggregate`) and steps 2–4 only use runs
  of the newest version, so old and new runs are never mixed.
- The raw datasets must be under `$DATA_ROOT/raw/` on the machine that runs the systems and steps 2 and 4:
  the links point there.
- The static check of step 0 skips its sections 2–4, which tested the old undistorted images. It now checks
  the distortion handed to each system (section 1), the DPVO stream (5) and MASt3R-SLAM's K_frame (7).

## Sequence file

One `<dataset> <sequence>` per line, names as in `configs/sequences.yaml`; blank lines and `#` comments are
ignored. Unknown names stop the script before anything runs. Example: `jobs/sequences/failure_notes.txt`
(the 21 sequences from the failure notes).

```
# my sequences
euroc V2_02_medium
tum fr1_desk
```

## Steps

| step | what | output |
|---|---|---|
| 0 verify | prepare missing or outdated sequences (`run_dataset.sh`, `PREPARE_ONLY=1`), static check `eval.checks.verify_pipeline --skip-prepare`; a FAIL row stops the pipeline | `results/checks/verify_static_<date>.md` |
| 1 runs | `jobs/run_dataset.sh SYSTEM DATASET` per system and dataset: prepare, sequence signals, `RUNS` runs per sequence with evaluation and plots (runs on an older preparation version are redone), aggregate. ORB-SLAM3 with `ORB_KEYPOINTS=1` | `run_<n>/out/`, `run_<n>/eval/plots/` (trajectory, timeline), `<seq>/statusRuns.png`, `scaleRuns.png`, `summary.*`, `signals/` |
| 2 causes | `jobs/causes/run_causes.sh` per sequence: cause signals (on the raw images; SIFT points undistorted before the epipolar geometry) and cause figures of every system | `results/signals_v2/`, `run_<n>/eval/plots/cause_*.png` |
| 3 comp | `eval.comp_refined_vs_kf` per dataset (ORB-SLAM3 only): refined vs keyframe poses | `run_<n>/comp/`, `results/orbslam3/comp_summary/` |
| 4 episodes | `jobs/episodes/run_episodes.sh` per sequence, then the global table (ORB-SLAM3 only). Clips show the raw image in grey, as ORB-SLAM3 sees it, with its keypoints: inliers green, outliers grey (unmatched not drawn); tracking state top right, time and frame bottom right | `<seq>/episodes/<seq>_epXX.mp4`, `<seq>_contact.png`, `results/orbslam3/episodes_orbslam3.{xlsx,csv}` |

Steps 2–4 need step 1's runs. Step 4 reads the prepared images (links to the raw data) and `out/keypoints.bin`
(not versioned), so it has to run on the machine that made the runs. `keypoints.bin` needs an ORB-SLAM3 build with
`--dump_keypoints` (fcc01b1 or later); an older build fails with `unknown argument --dump_keypoints`.

## Parameters (environment variables)

| variable | default | meaning |
|---|---|---|
| `STEPS` | `0 1 2 3 4` | steps to run |
| `SYSTEMS` | `orbslam3 dpvo mast3r` | systems of steps 1 and 2 (steps 3 and 4 only if `orbslam3` is in it) |
| `RUNS` | `5` | runs per sequence (step 1) |
| `JOBS` | run_dataset.sh: 1 for GPU systems, nproc/4 else | parallel runs in step 1 |
| `SEQ_JOBS` | nproc/4 | sequences at once in steps 2 and 4, workers in step 3 |
| `FORCE` | `0` | `1` redoes finished runs (1), cause signals (2) and comp (3) |
| `STRICT` | `1` | `0` goes on after FAIL rows in step 0 |
| `VERIFY_ORB` | `0` | `1` adds the CPU ORB-SLAM3 runs of verify_pipeline in step 0 (slow) |
| `KEEP_GOING` | `1` | `0` stops after the first step with a failure |
| `ORB_KEYPOINTS` | `1` | ORB-SLAM3 writes `keypoints.bin` for the episode videos |
| `DRY_RUN` | `0` | `1` prints the commands, runs nothing |

Paths (`DATA_ROOT`, `RESULTS_ROOT`, `PREPARED_ROOT`, `LOG_ROOT`) come from `jobs/common.sh`.

## Logs

`$LOG_ROOT/run_all/<date_time>/`: one log per step and item, `summary.txt` (step, item, ok/FAILED, log) and a
copy of the sequence file. The exit code is 1 if any item failed. After step 4, check that the printed clip
encoder is `libx264` and not the OpenCV fallback.
