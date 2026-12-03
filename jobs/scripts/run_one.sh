#!/usr/bin/env bash
# Run one system on one prepared sequence and evaluate it.
#
#   jobs/scripts/run_one.sh SYSTEM DATASET SEQUENCE
#   SYSTEM in: orbslam3 | droid | mast3r | dpvo
#   RUN_ID=<n> (optional): write to .../<sequence>/run_<n>/ (repeated runs)
#
# Input : $PREPARED_ROOT/<dataset>/<sequence>/ (scripts/convert/prepare_sequence.py)
# Output: $RESULTS_ROOT/<system>/<dataset>/<sequence>/
#           traj.txt      TUM trajectory (timestamps in the dataset time base)
#           status.txt    key=value: status (ok|failed|no_trajectory|timeout), exit_code, runtime_s, ...
#           log.txt       stdout/stderr of the system
#           results.json  eval/evaluate.py output (if GT is available)
# orbslam3 (vamr mono_tum, see eval/POSTPROCESSING.md): poses_per_image.csv, traj_final.txt, traj_kf.txt,
#           *_maps.csv, meta.json, stdout.log, ORB-SLAM3's own files; evaluation in eval/
set -uo pipefail
if [[ $# -lt 3 ]]; then
    echo "usage: $0 SYSTEM DATASET SEQUENCE" >&2
    exit 2
fi
SYSTEM="$1" DATASET="$2" SEQ="$3"

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"

IN="$PREPARED_ROOT/$DATASET/$SEQ"
OUT="$RESULTS_ROOT/$SYSTEM/$DATASET/$SEQ${RUN_ID:+/run_$RUN_ID}"
SCRIPTS="$REPO_ROOT/jobs/scripts"
mkdir -p "$OUT"
LOG="$OUT/log.txt"
STATUS="$OUT/status.txt"
TRAJ="$OUT/traj.txt"
if [[ "$SYSTEM" == orbslam3 ]]; then
    LOG="$OUT/stdout.log"
    TRAJ="$OUT/traj_final.txt"
fi
rm -f "$TRAJ" "$OUT/results.json"

if [[ ! -f "$IN/rgb.txt" ]]; then
    echo "[run_one] prepared input missing: $IN (run scripts/convert/prepare_sequence.py)" >&2
    printf 'status=failed\nreason=missing_input\n' > "$STATUS"
    exit 1
fi

sys_commit() { git -C "$1" rev-parse --short HEAD 2>/dev/null || echo unknown; }

write_status() {  # write_status STATUS EXIT_CODE
    local n_poses=0
    [[ -s "$TRAJ" ]] && n_poses=$(grep -vc '^#' "$TRAJ" || true)
    cat > "$STATUS" <<EOF
status=$1
exit_code=$2
system=$SYSTEM
dataset=$DATASET
sequence=$SEQ
runtime_s=$((END - START))
start=$(date -d "@$START" -Is 2>/dev/null || echo "$START")
host=$(hostname)
slurm_job_id=${SLURM_JOB_ID:-}
system_commit=$SYS_COMMIT
bench_commit=$(sys_commit "$REPO_ROOT")
n_poses=$n_poses
n_frames=$(grep -vc '^#' "$IN/rgb.txt")
EOF
}

# --------------------------------------------------------------------------- dispatch
START=$(date +%s)
RC=0
case "$SYSTEM" in
    orbslam3)
        SYS_COMMIT=$(sys_commit "$SYSTEMS_DIR/ORB_SLAM3")
        # mono_tum (vamr fork, headless): reads <seq>/rgb.txt, writes everything into $OUT.
        rm -rf "$OUT"/{poses_per_image.csv,traj_final.txt,traj_final_maps.csv,traj_kf.txt,traj_kf_maps.csv} \
               "$OUT"/{meta.json,KeyFrameTrajectory.txt,FrameTrajectory_euroc.txt} "$OUT/eval"
        "$ORB_MONO_BIN" --vocab "$ORB_VOCAB" --settings "$IN/orbslam3.yaml" --sequence_dir "$IN" \
            --output_dir "$OUT" --no_viewer 2>&1 | tee "$LOG"
        RC=${PIPESTATUS[0]}
        # add what mono_tum does not know to meta.json (standard library only)
        [[ -f "$OUT/meta.json" ]] && python3 - "$OUT/meta.json" "$DATASET" "$SEQ" "$SYS_COMMIT" \
            "$(sys_commit "$REPO_ROOT")" "$IN/orbslam3.yaml" "${SLURM_JOB_ID:-}" "${RUN_ID:-}" <<'PY'
import hashlib, json, sys
p, ds, seq, sc, bc, settings, job, run = sys.argv[1:]
m = json.load(open(p))
m.update(dataset=ds, sequence=seq, system_commit=sc, bench_commit=bc, slurm_job_id=job, run_id=run,
         settings_sha256=hashlib.sha256(open(settings, "rb").read()).hexdigest())
json.dump(m, open(p, "w"), indent=2)
PY
        ;;
    droid)
        SYS_COMMIT=$(sys_commit "$SYSTEMS_DIR/DROID-SLAM")
        conda_activate "$CONDA_ENV_DROID" || RC=$?
        [[ $RC == 0 ]] && python "$SCRIPTS/droid_run.py" --prepared "$IN" --out "$TRAJ" \
            --droid-dir "$SYSTEMS_DIR/DROID-SLAM" --weights "$DROID_WEIGHTS" \
            --stride "${DROID_STRIDE:-1}" >"$LOG" 2>&1 || RC=$?
        ;;
    mast3r)
        SYS_COMMIT=$(sys_commit "$SYSTEMS_DIR/MASt3R-SLAM")
        conda_activate "$CONDA_ENV_MAST3R" || RC=$?
        [[ $RC == 0 ]] && python "$SCRIPTS/mast3r_run.py" --prepared "$IN" --out "$TRAJ" \
            --mast3r-dir "$SYSTEMS_DIR/MASt3R-SLAM" --config "$MAST3R_CONFIG" >"$LOG" 2>&1 || RC=$?
        ;;
    dpvo)
        SYS_COMMIT=$(sys_commit "$SYSTEMS_DIR/DPVO")
        conda_activate "$CONDA_ENV_DPVO" || RC=$?
        [[ $RC == 0 ]] && python "$SCRIPTS/dpvo_run.py" --prepared "$IN" --out "$TRAJ" \
            --dpvo-dir "$SYSTEMS_DIR/DPVO" --weights "$DPVO_WEIGHTS" >"$LOG" 2>&1 || RC=$?
        ;;
    *)
        echo "[run_one] unknown system '$SYSTEM'" >&2
        exit 2
        ;;
esac
END=$(date +%s)

if [[ $RC != 0 ]]; then
    STATE=failed
elif [[ ! -s "$TRAJ" ]]; then
    STATE=no_trajectory
else
    STATE=ok
fi
write_status "$STATE" "$RC"
echo "[run_one] $SYSTEM $DATASET/$SEQ -> $STATE (rc=$RC, $((END - START)) s)"
tail -n 20 "$LOG" 2>/dev/null | sed 's/^/  | /'

# --------------------------------------------------------------------------- evaluate
if [[ "$SYSTEM" == orbslam3 && -f "$OUT/poses_per_image.csv" ]] && conda_activate "$CONDA_ENV_EVAL"; then
    # sequence signals once per sequence, next to the data, copied into the repo (signals/)
    if [[ ! -f "$IN/sequence_signals.csv" ]]; then
        (cd "$REPO_ROOT" && python -m eval.sequence_signals --prepared "$IN" \
            --copy-to "$REPO_ROOT/signals/$DATASET/$SEQ.csv") || echo "[run_one] sequence signals failed" >&2
    fi
    (cd "$REPO_ROOT" && python -m eval.orbslam3.check_outputs "$OUT" --prepared "$IN") \
        || echo "[run_one] output check failed" >&2
    (cd "$REPO_ROOT" && python -m eval.orbslam3.postprocess --run-dir "$OUT" --prepared "$IN") \
        || echo "[run_one] post-processing failed" >&2
elif [[ -f "$IN/gt_tum.txt" ]] && conda_activate "$CONDA_ENV_EVAL"; then
    EXTRA=()
    [[ -f "$OUT/lost.txt" ]] && EXTRA+=(--lost "$OUT/lost.txt")
    [[ "$DATASET" == lamaria ]] && EXTRA+=(--interpolate)   # sparse pseudo-GT
    (cd "$REPO_ROOT" && python -m eval.evaluate --est "$TRAJ" --gt "$IN/gt_tum.txt" \
        --frames "$IN/rgb.txt" --out "$OUT/results.json" \
        --system "$SYSTEM" --dataset "$DATASET" --sequence "$SEQ" --plot "${EXTRA[@]}") \
        || echo "[run_one] evaluation failed" >&2
fi
[[ "$STATE" == ok ]]
