#!/usr/bin/env bash
# Submit the episode extraction: a SLURM array over every ORB-SLAM3 sequence in $RESULTS_ROOT/orbslam3 with at
# least one run of the current undistortion_version, then the aggregate step (global table) after the array.
#
#   jobs/episodes/submit_episodes.sh              # all such sequences
#   DATASETS=euroc,tum jobs/episodes/submit_episodes.sh
#   MAX_PARALLEL=20 jobs/episodes/submit_episodes.sh
#   DRY_RUN=1 jobs/episodes/submit_episodes.sh    # write the list, print the sbatch commands only
# Run from the repo root (SLURM_SUBMIT_DIR -> the job finds the repo). CPU only, no GPU flags.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"
eval_activate
cd "$REPO_ROOT"

DATASETS="${DATASETS:-}"
MAX_PARALLEL="${MAX_PARALLEL:-10}"
DRY_RUN="${DRY_RUN:-0}"
LIST="$LOG_ROOT/episode_sequences_$(date +%Y%m%d_%H%M%S).txt"

python -m eval.episodes.extract_episodes list --results-root "$RESULTS_ROOT" |
    awk -v ds="$DATASETS" 'BEGIN { n = split(ds, a, ","); for (i = 1; i <= n; i++) keep[a[i]] = 1 }
                           ds == "" || ($1 in keep)' > "$LIST"
N=$(wc -l < "$LIST")
echo "[submit_episodes] $N sequences -> $LIST"
[[ "$N" -gt 0 ]] || exit 0

arr=(sbatch --parsable --array="1-$N%$MAX_PARALLEL" --output="$LOG_ROOT/sb-episodes-%A_%a.out"
     "$REPO_ROOT/jobs/episodes/episodes.sbatch" "$LIST")
if [[ "$DRY_RUN" == 1 ]]; then
    echo "${arr[*]}"
    echo "sbatch --dependency=afterany:<array job> --job-name=sb-episodes-agg --time=00:20:00 --output=$LOG_ROOT/sb-episodes-agg-%j.out --wrap \"bash $REPO_ROOT/jobs/episodes/run_episodes.sh aggregate\""
    exit 0
fi
jid=$("${arr[@]}")
agg=$(sbatch --parsable --dependency="afterany:$jid" --job-name=sb-episodes-agg --time=00:20:00 \
      --cpus-per-task=1 --mem-per-cpu=4G --output="$LOG_ROOT/sb-episodes-agg-%j.out" \
      --wrap "bash $REPO_ROOT/jobs/episodes/run_episodes.sh aggregate")
echo "[submit_episodes] array $jid ($N tasks, max $MAX_PARALLEL at once), aggregate $agg (after the array)"
