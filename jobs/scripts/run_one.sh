#!/usr/bin/env bash
# Run one system on one prepared sequence and evaluate it.
#
#   jobs/scripts/run_one.sh SYSTEM DATASET SEQUENCE
#   SYSTEM in: orbslam3 | droid | mast3r | dpvo
#   RUN_ID=<n> (optional): write to .../<sequence>/run_<n>/ (repeated runs)
#
# Input : $PREPARED_ROOT/<dataset>/<sequence>/ (scripts/convert/prepare_sequence.py): raw distorted images,
#         calibration with distortion; each system undistorts itself (fisheye: eval/prep/fisheye.py in the wrappers)
# Output: run folder RUN_DIR = $RESULTS_ROOT/<system>/<dataset>/<sequence>[/run_<n>]/
#         raw output of the run in RUN_DIR/out/ (OUT), derived outputs next to it (RUN_DIR/eval/, results.json):
#         out/
#           traj.txt      TUM trajectory (timestamps in the dataset time base)
#           status.txt    key=value: status (ok|failed|no_trajectory|timeout), exit_code, runtime_s, ...,
#                         undistortion_version (preparation version of the input; jobs/run_dataset.sh redoes older runs)
#           log.txt       stdout/stderr of the system
#         results.json  eval/evaluate.py output in RUN_DIR (if GT is available)
# orbslam3, dpvo, mast3r (vamr forks, format eval/run_format.py, see eval/POSTPROCESSING.md):
#           poses_per_image.csv, traj_final/kf(/online).txt, *_maps.csv, meta.json, stdout.log,
#           ORB-SLAM3's own trajectory files (all in out/); evaluation in RUN_DIR/eval/ (check_outputs + postprocess)
#           dpvo: seed = RUN_ID - 1 (0 without RUN_ID), DPVO_OPTS (default 'LOOP_CLOSURE True'), DPVO_STRIDE
#           mast3r: MAST3R_CONFIG (default config/eval_calib.yaml), MAST3R_SUBSAMPLE (default 1 from common.sh; empty: the config's)
#           orbslam3: ORB_REFINE=1 adds mono_tum --refine (a-posteriori refinement of every frame after the run:
#           traj_refined.txt, refine columns, meta.json refinement block); ORB_REFINE_ARGS e.g. '--refine_min_inliers 30';
#           ORB_KEYPOINTS=1 adds mono_tum --dump_keypoints (out/keypoints.bin: keypoints + tracking status of every
#           image, read by eval/episodes/keypoints.py for the episode videos; ~6 bytes per keypoint)
# droid (not instrumented): traj.txt -> common format (eval/runs/adapt_droid.py), then the same evaluation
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
RUN_DIR="$RESULTS_ROOT/$SYSTEM/$DATASET/$SEQ${RUN_ID:+/run_$RUN_ID}"
OUT="$RUN_DIR/out"                 # raw output of the run (eval/run_format.py: OUT_DIR)
SCRIPTS="$REPO_ROOT/jobs/scripts"
if [[ ! -d "$OUT" ]] && compgen -G "$RUN_DIR/*.txt" >/dev/null; then
    echo "[run_one] $RUN_DIR has raw files in the old layout; move them first: python scripts/migrate_run_layout.py $RUN_DIR" >&2
    exit 2
fi
mkdir -p "$OUT"
LOG="$OUT/log.txt"
STATUS="$OUT/status.txt"
TRAJ="$OUT/traj.txt"
INSTRUMENTED=0
if [[ "$SYSTEM" == orbslam3 || "$SYSTEM" == dpvo || "$SYSTEM" == mast3r ]]; then
    INSTRUMENTED=1
    LOG="$OUT/stdout.log"
    TRAJ="$OUT/traj_final.txt"
    rm -rf "$OUT"/{poses_per_image.csv,traj_final.txt,traj_final_maps.csv,traj_kf.txt,traj_kf_maps.csv,traj_online.txt} \
           "$OUT"/{traj_refined.txt,traj_refined_maps.csv} \
           "$OUT"/{meta.json,KeyFrameTrajectory.txt,FrameTrajectory_euroc.txt,loop_closures.csv,T_CkCf.csv,raw} "$RUN_DIR/eval"
fi
rm -f "$TRAJ" "$RUN_DIR/results.json"

if [[ ! -f "$IN/rgb.txt" ]]; then
    echo "[run_one] prepared input missing: $IN (run scripts/convert/prepare_sequence.py)" >&2
    printf 'status=failed\nreason=missing_input\n' > "$STATUS"
    exit 1
fi
# prepared with the current version (3: raw distorted images, every system undistorts itself):
# = UNDISTORTION_VERSION of prepare_sequence.py
if ! grep -qx 'undistortion_version: 3' "$IN/meta.yaml" 2>/dev/null || [[ ! -f "$IN/camera.json" ]]; then
    echo "[run_one] $IN was prepared with an older version: run scripts/convert/prepare_sequence.py again" >&2
    printf 'status=failed\nreason=stale_input\n' > "$STATUS"
    exit 1
fi
# ORB-SLAM3: the build must be newer than every source file (a checkout or submodule update after the last build
# would otherwise run old code, e.g. without --refine / --dump_keypoints). ORB_ALLOW_STALE=1 skips the check.
if [[ "$SYSTEM" == orbslam3 && "${ORB_ALLOW_STALE:-0}" != 1 ]]; then
    ORB_DIR="$SYSTEMS_DIR/ORB_SLAM3"
    ORB_LIB="${ORB_LIB:-$ORB_DIR/lib/libORB_SLAM3.so}"
    for bin in "$ORB_MONO_BIN" "$ORB_LIB"; do
        [[ -e "$bin" ]] || { echo "[run_one] $bin missing: build ORB-SLAM3 (cd $ORB_DIR && ./build.sh)" >&2
                             printf 'status=failed\nreason=missing_build\n' > "$STATUS"; exit 1; }
        newer=$(find "$ORB_DIR/src" "$ORB_DIR/include" "$ORB_DIR/Examples/Monocular" \
                     \( -name '*.cc' -o -name '*.cpp' -o -name '*.h' \) -newer "$bin" -print -quit 2>/dev/null)
        if [[ -n "$newer" ]]; then
            echo "[run_one] ORB-SLAM3 build is older than its sources ($newer newer than $bin): rebuild" \
                 "(cd $ORB_DIR && ./build.sh), or ORB_ALLOW_STALE=1" >&2
            printf 'status=failed\nreason=stale_build\n' > "$STATUS"
            exit 1
        fi
    done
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
undistortion_version=$(sed -n 's/^undistortion_version: *//p' "$IN/meta.yaml")
EOF
}

# --------------------------------------------------------------------------- dispatch
START=$(date +%s)
RC=0
case "$SYSTEM" in
    orbslam3)
        SYS_COMMIT=$(sys_commit "$SYSTEMS_DIR/ORB_SLAM3")
        # mono_tum (vamr fork, headless): reads <seq>/rgb.txt, writes everything into $OUT.
        REFINE=()
        # ORB_REFINE_ARGS: list of words (split on purpose)
        # shellcheck disable=SC2206
        [[ "${ORB_REFINE:-0}" == 1 ]] && REFINE=(--refine ${ORB_REFINE_ARGS:-})
        [[ "${ORB_KEYPOINTS:-0}" == 1 ]] && REFINE+=(--dump_keypoints)
        "$ORB_MONO_BIN" --vocab "$ORB_VOCAB" --settings "$IN/orbslam3.yaml" --sequence_dir "$IN" \
            --output_dir "$OUT" --no_viewer "${REFINE[@]}" 2>&1 | tee "$LOG"
        RC=${PIPESTATUS[0]}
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
        [[ $RC == 0 ]] && python "$SCRIPTS/mast3r_run.py" --prepared "$IN" --output_dir "$OUT" \
            --mast3r-dir "$SYSTEMS_DIR/MASt3R-SLAM" --config "$MAST3R_CONFIG" \
            ${MAST3R_SUBSAMPLE:+--subsample "$MAST3R_SUBSAMPLE"} >"$LOG" 2>&1 || RC=$?
        ;;
    dpvo)
        SYS_COMMIT=$(sys_commit "$SYSTEMS_DIR/DPVO")
        conda_activate "$CONDA_ENV_DPVO" || RC=$?
        # DPVO_OPTS: list of KEY VALUE words (unquoted on purpose)
        # shellcheck disable=SC2086
        [[ $RC == 0 ]] && python "$SCRIPTS/dpvo_run.py" --prepared "$IN" --output_dir "$OUT" \
            --dpvo-dir "$SYSTEMS_DIR/DPVO" --weights "$DPVO_WEIGHTS" --stride "${DPVO_STRIDE:-1}" \
            --seed $(( ${RUN_ID:-1} - 1 )) --opts ${DPVO_OPTS-LOOP_CLOSURE True} >"$LOG" 2>&1 || RC=$?
        ;;
    *)
        echo "[run_one] unknown system '$SYSTEM'" >&2
        exit 2
        ;;
esac
END=$(date +%s)

# add what the runner does not know to meta.json: commits, run id, hardware, input setup
if [[ $INSTRUMENTED == 1 && -f "$OUT/meta.json" ]]; then
    python3 "$SCRIPTS/meta_setup.py" "$OUT/meta.json" "$SYSTEM" "$DATASET" "$SEQ" "$SYS_COMMIT" \
        "$(sys_commit "$REPO_ROOT")" "${SLURM_JOB_ID:-}" "${RUN_ID:-}" "$IN" || echo "[run_one] meta.json update failed" >&2
fi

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
# DROID-SLAM is not instrumented: its traj.txt is turned into the common format, then evaluated the same way
if [[ "$SYSTEM" == droid && -s "$OUT/traj.txt" ]] && eval_activate; then
    if (cd "$REPO_ROOT" && python -m eval.runs.adapt_droid "$RUN_DIR" --prepared "$IN"); then
        INSTRUMENTED=1
        python3 "$SCRIPTS/meta_setup.py" "$OUT/meta.json" "$SYSTEM" "$DATASET" "$SEQ" "$SYS_COMMIT" \
            "$(sys_commit "$REPO_ROOT")" "${SLURM_JOB_ID:-}" "${RUN_ID:-}" "$IN" || echo "[run_one] meta.json update failed" >&2
    else
        echo "[run_one] DROID-SLAM adapter failed" >&2
    fi
fi
if [[ $INSTRUMENTED == 1 && -f "$OUT/poses_per_image.csv" ]] && eval_activate; then
    # sequence signals once per sequence, next to the data only ($IN/sequence_signals.csv; never into the repo's
    # signals/, which jobs/run_dataset.sh fills explicitly). Runs of one sequence started together: the first one
    # computes the file under a lock, the others wait and reuse it; the file is written via temp file + rename.
    if [[ ! -f "$IN/sequence_signals.csv" ]]; then
        signals_once() {
            [[ -f "$IN/sequence_signals.csv" ]] || (cd "$REPO_ROOT" && python -m eval.sequence_signals --prepared "$IN")
        }
        if command -v flock >/dev/null 2>&1; then
            ( flock -w 3600 9 || { echo "[run_one] no lock on $IN/.sequence_signals.lock after 1 h" >&2; exit 1; }
              signals_once ) 9>"$IN/.sequence_signals.lock"
        else
            signals_once
        fi || echo "[run_one] sequence signals failed" >&2
    fi
    if [[ "$SYSTEM" == orbslam3 ]]; then   # mono_tum has the online poses only in poses_per_image.csv
        (cd "$REPO_ROOT" && python -m eval.runs.derive_online "$RUN_DIR") || echo "[run_one] traj_online failed" >&2
    fi
    (cd "$REPO_ROOT" && python -m eval.runs.check_outputs "$RUN_DIR" --prepared "$IN") \
        || echo "[run_one] output check failed" >&2
    (cd "$REPO_ROOT" && python -m eval.runs.postprocess --run-dir "$RUN_DIR" --prepared "$IN") \
        || echo "[run_one] post-processing failed" >&2
elif [[ -f "$IN/gt_tum.txt" ]] && eval_activate; then
    EXTRA=()
    [[ -f "$OUT/lost.txt" ]] && EXTRA+=(--lost "$OUT/lost.txt")
    [[ "$DATASET" == lamaria ]] && EXTRA+=(--interpolate)   # sparse pseudo-GT
    (cd "$REPO_ROOT" && python -m eval.evaluate --est "$TRAJ" --gt "$IN/gt_tum.txt" \
        --frames "$IN/rgb.txt" --out "$RUN_DIR/results.json" \
        --system "$SYSTEM" --dataset "$DATASET" --sequence "$SEQ" --plot "${EXTRA[@]}") \
        || echo "[run_one] evaluation failed" >&2
fi
[[ "$STATE" == ok ]]
