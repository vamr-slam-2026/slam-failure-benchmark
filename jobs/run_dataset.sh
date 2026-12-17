#!/usr/bin/env bash
# Run one system on every sequence of one dataset, RUNS times each, on a single machine without
# SLURM (the snaga GPU server). Start it inside tmux; re-running it is safe (finished runs are
# skipped, interrupted ones are run again).
#
#   jobs/run_dataset.sh orbslam3 euroc
#   JOBS=8 jobs/run_dataset.sh orbslam3 tum                 # runs in parallel (default: nproc / 4)
#   SEQS="MH_01_easy V2_03_difficult" jobs/run_dataset.sh orbslam3 euroc
#   PREPARE_ONLY=1 jobs/run_dataset.sh orbslam3 lamaria     # preparation (links, calibs, GT) + checks, no SLAM run
#   FORCE=1 ...                                             # run again even if a run is finished
#
# Steps
#   1. checks: the system's checkout is the commit recorded in this repo and is built;
#      only sequences whose download finished (raw/<path>/.downloaded) are used
#   2. prepare missing sequences (scripts/convert/prepare_sequence.py) and their sequence signals
#   3. RUNS (default 5) runs per sequence, JOBS at a time: jobs/scripts/run_one.sh with RUN_ID=1..RUNS
#      (run + post-processing); one log per run in $LOG_ROOT/<system>/<dataset>/
#   4. aggregate $RESULTS_ROOT/<system>/ and print a summary
#
# ORB-SLAM3 runs with the a-posteriori refinement (ORB_REFINE=1, mono_tum --refine) unless
# ORB_REFINE=0 is set. A run counts as finished when it wrote status.txt (also failed runs:
# a failure is a result, it is not retried unless FORCE=1).
set -uo pipefail
if [[ $# -lt 2 ]]; then
    sed -n '2,24p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
SYSTEM="$1" DATASET="$2"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"

RUNS="${RUNS:-5}"
NPROC=$(getconf _NPROCESSORS_ONLN)   # not nproc: it honours OMP_NUM_THREADS (set in common.sh)
if is_gpu_system "$SYSTEM"; then DEFAULT_JOBS=1; else DEFAULT_JOBS=$(( NPROC / 4 > 0 ? NPROC / 4 : 1 )); fi
JOBS="${JOBS:-$DEFAULT_JOBS}"
FORCE="${FORCE:-0}"
PREPARE_ONLY="${PREPARE_ONLY:-0}"
CONFIG="${CONFIG:-$REPO_ROOT/configs/sequences.yaml}"
export ORB_REFINE="${ORB_REFINE:-1}"
RUN_LOGS="$LOG_ROOT/$SYSTEM/$DATASET"
mkdir -p "$RUN_LOGS"

die() { echo "[run_dataset] ERROR: $*" >&2; exit 1; }
say() { echo "[run_dataset] $*"; }

# ---------------------------------------------------------------- 1. checks
eval_activate || die "no evaluation env: create $EVAL_VENV (python3 -m venv .venv && .venv/bin/pip install -r requirements-eval.txt)"
[[ -d "$DATA_ROOT/raw" ]] || die "no $DATA_ROOT/raw (DATA_ROOT=$DATA_ROOT)"

case "$SYSTEM" in
    orbslam3) SYS_DIR="$SYSTEMS_DIR/ORB_SLAM3" ;;
    dpvo)     SYS_DIR="$SYSTEMS_DIR/DPVO" ;;
    mast3r)   SYS_DIR="$SYSTEMS_DIR/MASt3R-SLAM" ;;
    *)        die "unknown system '$SYSTEM' (orbslam3 | dpvo | mast3r)" ;;
esac
# the checkout must be exactly the commit this repo records (git submodule update --init)
want=$(git -C "$REPO_ROOT" ls-tree HEAD "${SYS_DIR#"$REPO_ROOT"/}" | awk '{print $3}')
have=$(git -C "$SYS_DIR" rev-parse HEAD 2>/dev/null)
if [[ "$PREPARE_ONLY" != 1 ]]; then   # preparing needs no system
[[ -n "$want" && "$want" == "$have" ]] \
    || die "$SYS_DIR is at '${have:-not checked out}', this repo expects '$want': run 'git submodule update --init ${SYS_DIR#"$REPO_ROOT"/}' and rebuild"
fi
if [[ "$SYSTEM" == orbslam3 && "$PREPARE_ONLY" != 1 ]]; then
    [[ -x "$ORB_MONO_BIN" ]] || die "$ORB_MONO_BIN missing: build ORB-SLAM3 first"
    [[ -f "$ORB_VOCAB" ]] || die "$ORB_VOCAB missing (build.sh extracts it)"
    # a source file newer than the binary or the library = checkout changed after the last build
    for bin in "$ORB_MONO_BIN" "$SYS_DIR/lib/libORB_SLAM3.so"; do
        [[ -e "$bin" ]] || die "$bin missing: build ORB-SLAM3 first (cd $SYS_DIR && ./build.sh)"
        newer=$(find "$SYS_DIR/src" "$SYS_DIR/include" "$SYS_DIR/Examples/Monocular" \
                     \( -name '*.cc' -o -name '*.cpp' -o -name '*.h' \) -newer "$bin" -print -quit)
        [[ -z "$newer" ]] || die "ORB-SLAM3 sources are newer than $bin ($newer): rebuild (cd $SYS_DIR && ./build.sh)"
    done
fi
say "$SYSTEM @ ${have:0:7} | dataset $DATASET | $RUNS runs/sequence | $JOBS in parallel ($NPROC cores) | ORB_REFINE=$ORB_REFINE"
say "data $DATA_ROOT | results $RESULTS_ROOT | logs $RUN_LOGS"

# sequences of the dataset: "<sequence> <raw path>" per line
mapfile -t ENTRIES < <(python - "$CONFIG" "$DATASET" <<'PY'
import sys, yaml
for e in yaml.safe_load(open(sys.argv[1]))["sequences"]:
    if e["dataset"] == sys.argv[2]:
        print(e["sequence"], e["path"])
PY
)
[[ ${#ENTRIES[@]} -gt 0 ]] || die "no sequences of '$DATASET' in $CONFIG"

SEQ_LIST=() MISSING=()
for line in "${ENTRIES[@]}"; do
    seq="${line%% *}" path="${line#* }"
    if [[ -n "${SEQS:-}" && " $SEQS " != *" $seq "* ]]; then continue; fi
    if [[ -f "$DATA_ROOT/raw/$path/.downloaded" ]]; then SEQ_LIST+=("$seq"); else MISSING+=("$seq"); fi
done
[[ ${#MISSING[@]} -eq 0 ]] || say "not downloaded yet, skipped: ${MISSING[*]}"
[[ ${#SEQ_LIST[@]} -gt 0 ]] || die "no downloaded sequence to run"
say "${#SEQ_LIST[@]} sequences: ${SEQ_LIST[*]}"

# ---------------------------------------------------------------- 2. prepare + sequence signals
prepare_one() {   # prepare_one SEQ  (exported for xargs)
    local seq="$1" p="$PREPARED_ROOT/$DATASET/$1" log="$RUN_LOGS/prepare_$1.log"
    (
        python "$REPO_ROOT/scripts/convert/prepare_sequence.py" --config "$CONFIG" --data-root "$DATA_ROOT" \
            --prepared-root "$PREPARED_ROOT" --dataset "$DATASET" --sequence "$seq" || exit 1
        if [[ ! -f "$p/sequence_signals.csv" ]]; then   # once per sequence, before the parallel runs
            cd "$REPO_ROOT" && python -m eval.sequence_signals --prepared "$p" \
                --copy-to "$REPO_ROOT/signals/$DATASET/$seq.csv" || exit 1
        fi
    ) >"$log" 2>&1 && echo "  prepared $seq" || { echo "  PREPARE FAILED $seq (see $log)"; return 1; }
    grep '^\[warn\]' "$log" | sed 's/^/  /'
    return 0
}
export -f prepare_one
export DATASET CONFIG RUN_LOGS
say "preparing (links to the raw images, calibrations, GT, sequence signals) ..."
printf '%s\n' "${SEQ_LIST[@]}" | xargs -P "$JOBS" -I{} bash -c 'prepare_one "$@"' _ {}
READY=()
for seq in "${SEQ_LIST[@]}"; do
    [[ -f "$PREPARED_ROOT/$DATASET/$seq/meta.yaml" && -f "$PREPARED_ROOT/$DATASET/$seq/sequence_signals.csv" ]] \
        && READY+=("$seq") || say "not prepared, skipped: $seq"
done
[[ "$PREPARE_ONLY" == 1 ]] && { say "PREPARE_ONLY=1: ${#READY[@]}/${#SEQ_LIST[@]} sequences prepared, stopping"; exit 0; }
[[ ${#READY[@]} -gt 0 ]] || die "no prepared sequence"

# ---------------------------------------------------------------- 3. runs
run_task() {   # run_task SEQ RUN_ID
    local seq="$1" r="$2" out="$RESULTS_ROOT/$SYSTEM/$DATASET/$1/run_$2"
    local log="$RUN_LOGS/${seq}_run$r.log" done="$RUN_LOGS/${seq}_run$r.done"
    # done = marker + status.txt of a run on the current preparation version (older runs, e.g. on the undistorted
    # images of version 2, are redone; their status.txt has no or an older undistortion_version)
    if [[ "$FORCE" != 1 && -f "$done" && -f "$out/out/status.txt" ]] \
        && grep -qx "undistortion_version=$PREP_VERSION" "$out/out/status.txt"; then return 0; fi
    rm -f "$done"
    RUN_ID="$r" bash "$REPO_ROOT/jobs/scripts/run_one.sh" "$SYSTEM" "$DATASET" "$seq" >"$log" 2>&1
    local state; state=$(sed -n 's/^status=//p' "$out/out/status.txt" 2>/dev/null)
    [[ -n "$state" ]] && touch "$done"
    echo "  $(date +%H:%M:%S) $seq run_$r: ${state:-NO STATUS (see $log)}"
}
export -f run_task
PREP_VERSION=$(sed -n 's/^UNDISTORTION_VERSION = \([0-9]*\).*/\1/p' "$REPO_ROOT/scripts/convert/prepare_sequence.py")
[[ -n "$PREP_VERSION" ]] || die "no UNDISTORTION_VERSION in scripts/convert/prepare_sequence.py"
export SYSTEM FORCE PREP_VERSION
TASKS=()
for seq in "${READY[@]}"; do for r in $(seq 1 "$RUNS"); do TASKS+=("$seq $r"); done; done
say "${#TASKS[@]} runs, started $(date '+%F %H:%M')"
START=$(date +%s)
printf '%s\n' "${TASKS[@]}" | xargs -P "$JOBS" -L1 bash -c 'run_task "$@"' _
say "runs finished after $(( ($(date +%s) - START) / 60 )) min"

# ---------------------------------------------------------------- 4. aggregate + summary
(cd "$REPO_ROOT" && python -m eval.runs.aggregate --results-root "$RESULTS_ROOT/$SYSTEM") \
    >"$RUN_LOGS/aggregate.log" 2>&1 && say "aggregated $RESULTS_ROOT/$SYSTEM (summary.md)" \
    || say "aggregation FAILED (see $RUN_LOGS/aggregate.log)"
echo
say "status of the runs of $SYSTEM/$DATASET:"
cat "$RESULTS_ROOT/$SYSTEM/$DATASET"/*/run_*/out/status.txt 2>/dev/null | sed -n 's/^status=//p' | sort | uniq -c
n_done=$(ls "$RESULTS_ROOT/$SYSTEM/$DATASET"/*/run_*/out/status.txt 2>/dev/null | wc -l)
say "$n_done / $(( ${#SEQ_LIST[@]} * RUNS )) runs finished; size $(du -sh "$RESULTS_ROOT/$SYSTEM/$DATASET" | cut -f1)"
[[ ${#MISSING[@]} -eq 0 ]] || say "still to download and run later: ${MISSING[*]}"
cat <<EOF

Next (after checking the summary), commit this dataset:
  cd $REPO_ROOT
  git add results signals
  git commit -m "results: $SYSTEM $DATASET ($RUNS runs per sequence, snaga)"
  git push
EOF
