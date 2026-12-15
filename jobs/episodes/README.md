# ORB-SLAM3 failure episodes on the cluster

Tables, clips and contact sheets of the ORB-SLAM3 failure episodes (`eval/episodes/`), CPU only, one task per
sequence, then one aggregate step for the global table. Only runs with the current `undistortion_version`
(meta.json) are used; sequences without such runs are skipped.

Paths come from `jobs/common.sh`: runs from `$RESULTS_ROOT/orbslam3/<dataset>/<sequence>/run_*/out`, images from
`$PREPARED_ROOT/<dataset>/<sequence>`. Outputs go next to the results:

| output | path |
|---|---|
| clips | `$RESULTS_ROOT/orbslam3/<dataset>/<sequence>/episodes/<sequence>_epXX.mp4` |
| contact sheet | `$RESULTS_ROOT/orbslam3/<dataset>/<sequence>/episodes/<sequence>_contact.png` |
| per-sequence tables | `.../episodes/episodes.csv`, `episodes_runs.csv`, `summary.csv`, `clips_rendered.csv` |
| global table | `$RESULTS_ROOT/orbslam3/episodes_orbslam3.xlsx` (sheets episodes, summary) + `.csv` |

## Once per environment

The eval environment needs `openpyxl` and `imageio-ffmpeg` (requirements-eval.txt):

```bash
cd <repo> && git checkout fixed-pipeline && git pull
source jobs/common.sh && eval_activate
pip install openpyxl imageio-ffmpeg
python -c "from eval.episodes.render_videos import find_ffmpeg; print(find_ffmpeg())"
```

ffmpeg is taken from `$FFMPEG`, else `ffmpeg` on PATH, else `module load ffmpeg` (if environment modules exist,
module name `$FFMPEG_MODULE`), else the static binary of imageio-ffmpeg (includes libx264). Only if none of them
exists, OpenCV's VideoWriter writes mp4v instead of H.264 and the log says so. Not verified on the cluster yet:
check the printed path above and the `encoder` column of one `clips_rendered.csv` after the first job.

## Euler (SLURM)

```bash
cd <repo>                                   # submit from the repo root
DRY_RUN=1 jobs/episodes/submit_episodes.sh  # writes the sequence list to $LOG_ROOT, prints the sbatch commands
jobs/episodes/submit_episodes.sh            # array (1 task per sequence, max 10 at once) + aggregate after it
squeue -u $USER
```

Options: `DATASETS=euroc,tum`, `MAX_PARALLEL=20`. Logs: `$LOG_ROOT/sb-episodes-<array>_<task>.out` and
`$LOG_ROOT/sb-episodes-agg-<job>.out`. One sequence by hand: `jobs/episodes/run_episodes.sh euroc V2_03_difficult`;
the global table alone: `jobs/episodes/run_episodes.sh aggregate`.

## snaga (no SLURM)

Inside tmux, from the repo root:

```bash
source jobs/common.sh && eval_activate
python -m eval.episodes.extract_episodes list --results-root "$RESULTS_ROOT" > /tmp/episode_sequences.txt
while read -r ds seq; do jobs/episodes/run_episodes.sh "$ds" "$seq"; done < /tmp/episode_sequences.txt
jobs/episodes/run_episodes.sh aggregate
```

Results are in the repo's `results/` on snaga: commit the `episodes/` folders and `episodes_orbslam3.*` with the
other results (about 1-3 MB per clip).

## Local tests

`--allow-version-mismatch` (extract_episodes, render_videos) uses runs of any `undistortion_version`; for local
tests only, every output then carries a warning. Use `--out-root` to write somewhere other than the results.
