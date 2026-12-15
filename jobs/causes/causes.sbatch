#!/usr/bin/env bash
# SLURM array task: one sequence per task, line $SLURM_ARRAY_TASK_ID (1-based) of LIST ('dataset sequence').
#   sbatch --array=1-N jobs/causes/causes.sbatch LIST
# Use jobs/causes/submit_causes.sh, which writes LIST and submits the array.
#SBATCH --job-name=sb-causes
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=4G
#SBATCH --output=%x-%A_%a.out
#SBATCH --error=%x-%A_%a.out
set -euo pipefail
LIST="${1:?usage: sbatch --array=1-N jobs/causes/causes.sbatch LIST}"
# Under SLURM the script runs from a spool copy: locate the repo via the submit dir.
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/../.." && pwd)}}"
export REPO_ROOT
read -r DATASET SEQ < <(sed -n "${SLURM_ARRAY_TASK_ID:?not an array task}p" "$LIST")
exec bash "$REPO_ROOT/jobs/causes/run_causes.sh" "$DATASET" "$SEQ"
