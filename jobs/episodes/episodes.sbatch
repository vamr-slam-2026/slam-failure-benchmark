#!/usr/bin/env bash
# SLURM array task: one ORB-SLAM3 sequence per task, line $SLURM_ARRAY_TASK_ID (1-based) of LIST ('dataset sequence').
#   sbatch --array=1-N jobs/episodes/episodes.sbatch LIST
# Use jobs/episodes/submit_episodes.sh, which writes LIST, submits the array and the aggregate step.
#SBATCH --job-name=sb-episodes
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=4G
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.out
set -euo pipefail
LIST="${1:?usage: sbatch --array=1-N jobs/episodes/episodes.sbatch LIST}"
# Under SLURM the script runs from a spool copy: locate the repo via the submit dir.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
export REPO_ROOT
read -r DATASET SEQ < <(sed -n "${SLURM_ARRAY_TASK_ID:?not an array task}p" "$LIST")
exec bash "$REPO_ROOT/jobs/episodes/run_episodes.sh" "$DATASET" "$SEQ"
