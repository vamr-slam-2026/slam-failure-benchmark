#!/usr/bin/env bash
# Submit the cause pipeline as a SLURM array: one task per sequence of configs/sequences.yaml that is prepared
# with the current undistortion version under $PREPARED_ROOT (eval/causes/README.md).
#
#   jobs/causes/submit_causes.sh                  # steps 1 + 2, every prepared sequence
#   DATASETS=euroc,tum jobs/causes/submit_causes.sh
#   STEPS=2 jobs/causes/submit_causes.sh          # figures only (signals already cached)
#   FORCE=1 jobs/causes/submit_causes.sh          # recompute the signals even if up to date
#   MAX_PARALLEL=20 DRY_RUN=1 jobs/causes/submit_causes.sh
# Run from the repo root (SLURM_SUBMIT_DIR -> the job finds the repo). CPU only, no GPU flags.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"
eval_activate
cd "$REPO_ROOT"
DATASETS="${DATASETS:-}" MAX_PARALLEL="${MAX_PARALLEL:-10}" DRY_RUN="${DRY_RUN:-0}"
LIST="$LOG_ROOT/cause_sequences_$(date +%Y%m%d_%H%M%S).txt"
python - "$DATASETS" > "$LIST" <<'PY'
import sys, yaml, os
from pathlib import Path
sys.path.insert(0, "scripts/convert")
import prepare_sequence as prep
keep = {d for d in sys.argv[1].split(",") if d}
root = Path(os.environ["PREPARED_ROOT"])
for e in prep.load_config():
    if keep and e["dataset"] not in keep:
        continue
    if prep.is_current(root / e["dataset"] / e["sequence"], e["format"]):
        print(e["dataset"], e["sequence"])
PY
N=$(wc -l < "$LIST")
echo "[submit_causes] $N prepared sequences (version current) -> $LIST"
[[ "$N" -gt 0 ]] || exit 0
arr=(sbatch --parsable --array="1-$N%$MAX_PARALLEL" --output="$LOG_ROOT/sb-causes-%A_%a.out"
     --export="ALL,STEPS=${STEPS:-1 2}${FORCE:+,FORCE=1}" "$REPO_ROOT/jobs/causes/causes.sbatch" "$LIST")
if [[ "$DRY_RUN" == 1 ]]; then
    echo "${arr[*]}"
    exit 0
fi
jid=$("${arr[@]}")
echo "[submit_causes] array $jid ($N tasks, max $MAX_PARALLEL at once)"
