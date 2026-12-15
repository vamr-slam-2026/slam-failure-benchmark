#!/usr/bin/env bash
# Failure-cause pipeline for one sequence, CPU only (eval/causes/README.md):
#   step 1  cause signals of the prepared (version-2) images -> $RESULTS_ROOT/signals_v2/<dataset>/<sequence>.csv
#           (skipped if up to date: same input fingerprint + code version; FORCE=1 to redo)
#   step 2  cause figures of every run of the sequence, for SYSTEMS (default: orbslam3 dpvo mast3r), from the
#           cached signals (cheap; also done by eval.runs.postprocess for new runs)
#   bash jobs/causes/run_causes.sh DATASET SEQUENCE
# Env: RAW_DIR (raw sequence dir for depth images; default $DATA_ROOT/raw/<path> via meta.yaml), STEPS ("1 2").
set -euo pipefail
DATASET="${1:?usage: run_causes.sh DATASET SEQUENCE}"
SEQ="${2:?usage: run_causes.sh DATASET SEQUENCE}"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"
eval_activate
cd "$REPO_ROOT"
STEPS="${STEPS:-1 2}"
SYSTEMS="${SYSTEMS:-orbslam3 dpvo mast3r}"
IN="$PREPARED_ROOT/$DATASET/$SEQ"
echo "[run_causes] job=${SLURM_JOB_ID:-local} host=$(hostname) $DATASET/$SEQ steps='$STEPS'"
if [[ " $STEPS " == *" 1 "* ]]; then
    python -m eval.causes.sequence_signals --prepared "$IN" --out-root "$RESULTS_ROOT/signals_v2" \
        ${RAW_DIR:+--raw "$RAW_DIR"} ${FORCE:+--force}
fi
if [[ " $STEPS " == *" 2 "* ]]; then
    for s in $SYSTEMS; do
        d="$RESULTS_ROOT/$s/$DATASET/$SEQ"
        [[ -d "$d" ]] || continue
        python -m eval.causes.plot_causes --sequence-dir "$d" --signals-root "$RESULTS_ROOT/signals_v2" \
            || echo "[run_causes] $s: cause figures failed" >&2
    done
fi
