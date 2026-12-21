#!/usr/bin/env bash
# ORB-SLAM3 failure episodes of one sequence (tables, clips, contact sheet), CPU only:
#   jobs/episodes/run_episodes.sh DATASET SEQUENCE
#   jobs/episodes/run_episodes.sh aggregate          # global table after all sequences
# Reads $RESULTS_ROOT/orbslam3/<dataset>/<sequence>/run_*/out and $PREPARED_ROOT/<dataset>/<sequence> (jobs/common.sh),
# writes next to the results: $RESULTS_ROOT/orbslam3/<dataset>/<sequence>/episodes/ and
# $RESULTS_ROOT/orbslam3/episodes_orbslam3.{xlsx,csv}. Only runs with the current undistortion_version.
#
# ffmpeg (H.264 encoding), first found wins (eval/episodes/render_videos.py find_ffmpeg):
#   1. $FFMPEG
#   2. `ffmpeg` on PATH; on a cluster with environment modules this script tries `module load $FFMPEG_MODULE`
#      (default "ffmpeg") when there is none on PATH
#   3. the static binary of the pip package imageio-ffmpeg in the eval environment (requirements-eval.txt;
#      includes libx264), so no module is needed: pip install imageio-ffmpeg
#   4. otherwise OpenCV's VideoWriter (mp4v, not H.264), with a warning in the log and in clips_rendered.csv
# The encoder used is printed below and written per clip to episodes/clips_rendered.csv.
set -euo pipefail
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"
eval_activate
cd "$REPO_ROOT"

if [[ "${1:-}" == aggregate ]]; then
    exec python -m eval.episodes.extract_episodes aggregate --results-root "$RESULTS_ROOT"
fi
if [[ $# -lt 2 ]]; then
    echo "usage: $0 DATASET SEQUENCE | aggregate" >&2
    exit 2
fi
DATASET="$1" SEQ="$2"

if [[ -z "${FFMPEG:-}" ]] && ! command -v ffmpeg >/dev/null 2>&1 && command -v module >/dev/null 2>&1; then
    module load "${FFMPEG_MODULE:-ffmpeg}" >/dev/null 2>&1 || true
fi
python - <<'EOF'
from eval.episodes.render_videos import find_ffmpeg
p = find_ffmpeg()
print(f"[run_episodes] ffmpeg: {p}" if p else "[run_episodes] WARNING: no ffmpeg; OpenCV mp4v fallback (not H.264)")
EOF

echo "[run_episodes] host=$(hostname) job=${SLURM_JOB_ID:-local} task=${SLURM_ARRAY_TASK_ID:-} $DATASET/$SEQ"
python -m eval.episodes.extract_episodes sequence --results-root "$RESULTS_ROOT" --dataset "$DATASET" --sequence "$SEQ"
# cause figures again, now with the sequence episode IDs (ep01, ...) of the table just written: step 2 of run_all.sh
# draws them before the table exists (IDs e1, e2, ...). The classification itself does not change.
python -m eval.causes.plot_causes --sequence-dir "$RESULTS_ROOT/orbslam3/$DATASET/$SEQ" \
    || echo "[run_episodes] WARNING: cause figures not relabelled (no cause signals?)"
python -m eval.episodes.render_videos --results-root "$RESULTS_ROOT" --prepared-root "$PREPARED_ROOT" \
    --dataset "$DATASET" --sequence "$SEQ"
