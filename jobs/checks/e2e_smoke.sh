#!/usr/bin/env bash
# End-to-end smoke test of the pipeline (not a benchmark): minimal runs on short sequences, ~20 min of compute.
# Everything is written below SMOKE_ROOT (default <repo>/results_smoke); the real data is only read, the real
# results / prepared / signals folders are never written. Report: $SMOKE_ROOT/report.md + report.json.
#
#   bash jobs/checks/e2e_smoke.sh                      # on the GPU server (snaga), inside tmux
#   SMOKE_ROOT=/data/storage/.../smoke bash jobs/checks/e2e_smoke.sh
#   CLEAN=1 ...           wipe an earlier SMOKE_ROOT first (only if it carries the .e2e_smoke marker)
#   C_SEQS="euroc/MH_01_easy bonn/balloon ..."   choose the part-C sequences (default: first one on disk per dataset)
#   SKIP_GPU=1 ...        no DPV-SLAM / MASt3R-SLAM runs (cells become SKIPPED)
#   SRC_DATA_ROOT=...     the real data root holding raw/ (default: what jobs/common.sh resolves on this machine)
#   REPORT_ONLY=1 ...     only rebuild the report from an earlier smoke run
#   MAX_JOBS=N THREADS=T  CPU budget: N jobs at once (default nproc/4) with T threads each (default 2)
#   MIN_FREE_MB=M         RAM guard: no new CPU job while less than M MB are available (default 3072)
#
# Scope (see the task): A) tum/fr1_desk: ORB-SLAM3 x2 (--refine), DPV-SLAM x1, MASt3R-SLAM x1, full length;
# B) ORB-SLAM3 x1 on tum/fr1_floor and tum/fr3_nostructure_notexture_far; C) EuRoC, Bonn, ETH3D, LaMAria, UZH-FPV:
# first 100 frames, preparation + GT + cause signals only.
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export REPO_ROOT
SMOKE_ROOT="${SMOKE_ROOT:-$REPO_ROOT/results_smoke}"
SMOKE_ROOT="$(mkdir -p "$SMOKE_ROOT" && cd "$SMOKE_ROOT" && pwd)"
N_SUBSET="${N_SUBSET:-100}"
A_SEQ="tum/fr1_desk"
B_SEQS="tum/fr1_floor tum/fr3_nostructure_notexture_far"
C_DATASETS="euroc bonn eth3d lamaria uzhfpv"

# ---------------------------------------------------------------- real data root (read only)
# Same rule as jobs/common.sh, without sourcing it with the real roots (it would mkdir them).
if [[ -z "${SRC_DATA_ROOT:-}" ]]; then
    SNAGA_STORAGE="${SNAGA_STORAGE:-/data/storage/vamr_2026_1}"
    if [[ -n "${DATA_ROOT:-}" ]]; then SRC_DATA_ROOT="$DATA_ROOT"
    elif [[ -z "${SCRATCH:-}" && -d "$SNAGA_STORAGE/vamr_data" ]]; then SRC_DATA_ROOT="$SNAGA_STORAGE/vamr_data"
    else SRC_DATA_ROOT="${SCRATCH:-/nonexistent}/data"
    fi
fi
REAL_RESULTS_ROOT="${RESULTS_ROOT:-$REPO_ROOT/results}"

# ---------------------------------------------------------------- guards
case "$SMOKE_ROOT/" in
    "$REPO_ROOT/results/"*|"$REAL_RESULTS_ROOT/"*|"$SRC_DATA_ROOT/"*)
        echo "[e2e] refusing SMOKE_ROOT=$SMOKE_ROOT: inside a real results/data folder" >&2; exit 2 ;;
esac
[[ -d "$SRC_DATA_ROOT/raw" ]] || { echo "[e2e] no raw data at $SRC_DATA_ROOT/raw (set SRC_DATA_ROOT)" >&2; exit 2; }
if [[ "${REPORT_ONLY:-0}" != 1 ]]; then
    if [[ -n "$(ls -A "$SMOKE_ROOT" 2>/dev/null)" ]]; then
        if [[ "${CLEAN:-0}" == 1 && -f "$SMOKE_ROOT/.e2e_smoke" ]]; then
            rm -rf "${SMOKE_ROOT:?}"/* "$SMOKE_ROOT/.e2e_smoke"
        else
            echo "[e2e] $SMOKE_ROOT is not empty: use CLEAN=1 (only works on an earlier smoke root) or another SMOKE_ROOT" >&2
            exit 2
        fi
    fi
    touch "$SMOKE_ROOT/.e2e_smoke"
fi

# ---------------------------------------------------------------- smoke environment
export DATA_ROOT="$SMOKE_ROOT/data"              # raw/ = links into the real raw data, prepared/ = smoke output
export PREPARED_ROOT="$DATA_ROOT/prepared"
export RESULTS_ROOT="$SMOKE_ROOT/results"
export LOG_ROOT="$SMOKE_ROOT/logs/system"
export ORB_REFINE=1
mkdir -p "$DATA_ROOT/raw" "$PREPARED_ROOT" "$RESULTS_ROOT" "$LOG_ROOT" "$SMOKE_ROOT/logs"
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"
cd "$REPO_ROOT"
TIMINGS="$SMOKE_ROOT/timings.tsv"
REPORT_PY="$REPO_ROOT/eval/checks/e2e_report.py"

say() { echo "[e2e] $(date +%H:%M:%S) $*"; }
timed() {   # timed STEP SYSTEM SEQ CMD...  -> logs/<step>__<system>__<seq>.log, one row in timings.tsv
    local step="$1" sys="$2" seq="$3"; shift 3
    local log="$SMOKE_ROOT/logs/${step}__${sys}__${seq//\//_}.log" t0 t1 rc
    t0=$(date +%s.%N)
    "$@" >"$log" 2>&1; rc=$?
    t1=$(date +%s.%N)
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$step" "$sys" "$seq" "$t0" "$t1" "$rc" "$log" >>"$TIMINGS"
    say "step $step $sys $seq: rc=$rc ($(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.0f", b-a}') s)"
    return $rc
}
py() { ( eval_activate && python "$@" ); }       # the eval env (repo .venv or conda slambench-eval)

# CPU budget: at most MAX_JOBS CPU jobs at once (default nproc / 4, as jobs/run_dataset.sh), THREADS threads each.
# The GPU chain (DPV-SLAM, then MASt3R-SLAM) is not counted.
NPROC=$(getconf _NPROCESSORS_ONLN)
MAX_JOBS="${MAX_JOBS:-$(( NPROC / 4 > 0 ? NPROC / 4 : 1 ))}"
export OMP_NUM_THREADS="${THREADS:-2}" OPENBLAS_NUM_THREADS="${THREADS:-2}" MKL_NUM_THREADS="${THREADS:-2}"
MIN_FREE_MB="${MIN_FREE_MB:-3072}"
mem_avail_mb() { awk '/^MemAvailable:/ {print int($2 / 1024)}' /proc/meminfo; }
CPU_PIDS=()
bg() {   # bg CMD...: start CMD in the background once fewer than MAX_JOBS CPU jobs are running
    local p alive
    while :; do
        alive=()
        for p in ${CPU_PIDS[@]+"${CPU_PIDS[@]}"}; do kill -0 "$p" 2>/dev/null && alive+=("$p"); done
        CPU_PIDS=(${alive[@]+"${alive[@]}"})
        # RAM guard: also wait while less than MIN_FREE_MB is available (one job may always run)
        if (( ${#CPU_PIDS[@]} < MAX_JOBS )) && { (( ${#CPU_PIDS[@]} == 0 )) || (( $(mem_avail_mb) >= MIN_FREE_MB )); }; then
            break
        fi
        sleep 2
    done
    "$@" &
    CPU_PIDS+=($!)
}

if [[ "${REPORT_ONLY:-0}" == 1 ]]; then
    py "$REPORT_PY" report --smoke-root "$SMOKE_ROOT" --real-results "$REAL_RESULTS_ROOT"
    exit $?
fi
printf 'step\tsystem\tsequence\tt_start\tt_end\trc\tlog\n' >"$TIMINGS"
T_ALL=$(date +%s)
# available RAM every 5 s (the report gives the minimum)
( while :; do printf '%s\t%s\n' "$(date +%s)" "$(mem_avail_mb)"; sleep 5; done ) >"$SMOKE_ROOT/mem.tsv" &
MEM_PID=$!
disown "$MEM_PID"        # never waited for by the bare `wait`s below
trap 'kill $MEM_PID 2>/dev/null' EXIT

# ---------------------------------------------------------------- 0. commits, environment, snapshots
{
    echo "date: $(date -Is)"
    echo "host: $(hostname)"
    echo "repo: $(git -C "$REPO_ROOT" rev-parse HEAD) ($(git -C "$REPO_ROOT" rev-parse --abbrev-ref HEAD))"
    echo "repo dirty files: $(git -C "$REPO_ROOT" status --porcelain --untracked-files=no | wc -l)"
    for s in DPVO DROID-SLAM MASt3R-SLAM ORB_SLAM3; do
        want=$(git -C "$REPO_ROOT" ls-tree HEAD "systems/$s" | awk '{print $3}')
        have=$(git -C "$REPO_ROOT/systems/$s" rev-parse HEAD 2>/dev/null || echo "not checked out")
        echo "submodule systems/$s: checked out $have | recorded $want | $([[ "$want" == "$have" ]] && echo match || echo MISMATCH)"
    done
    echo "SRC_DATA_ROOT: $SRC_DATA_ROOT"
    echo "SMOKE_ROOT: $SMOKE_ROOT"
    echo "CONDA_ROOT: $CONDA_ROOT"
    echo "EVAL_VENV: $EVAL_VENV ($([[ -f "$EVAL_VENV/bin/activate" ]] && echo present || echo 'absent -> conda '"$CONDA_ENV_EVAL"))"
    echo "ORB_MONO_BIN: $ORB_MONO_BIN ($([[ -x "$ORB_MONO_BIN" ]] && echo present || echo MISSING))"
    newer=$(find "$SYSTEMS_DIR/ORB_SLAM3/src" "$SYSTEMS_DIR/ORB_SLAM3/include" "$SYSTEMS_DIR/ORB_SLAM3/Examples/Monocular" \
                 \( -name '*.cc' -o -name '*.cpp' -o -name '*.h' \) -newer "$ORB_MONO_BIN" -print -quit 2>/dev/null)
    echo "ORB build up to date: $([[ -z "$newer" ]] && echo yes || echo "NO ($newer newer than the binary)")"
    echo "ORB_VOCAB: $([[ -f "$ORB_VOCAB" ]] && echo present || echo MISSING)"
    echo "DPVO_WEIGHTS: $DPVO_WEIGHTS ($([[ -f "$DPVO_WEIGHTS" ]] && echo present || echo MISSING))"
    echo "MASt3R checkpoints: $(ls "$SYSTEMS_DIR/MASt3R-SLAM/checkpoints" 2>/dev/null | tr '\n' ' ')"
    echo "GPU: $(nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader 2>/dev/null | tr '\n' ';' || echo none)"
    echo "conda envs: $( (source "$CONDA_ROOT/etc/profile.d/conda.sh" && conda env list) 2>/dev/null | awk '!/^#/ && NF {print $1}' | tr '\n' ' ')"
    echo "nproc: $(getconf _NPROCESSORS_ONLN)"
} >"$SMOKE_ROOT/environment.txt" 2>&1
cat "$SMOKE_ROOT/environment.txt"
# state of everything outside SMOKE_ROOT, compared at the end ("not mixed with the real results")
git_state() {   # repo status without SMOKE_ROOT (when it lies inside the repo)
    local ex=()
    [[ "$SMOKE_ROOT/" == "$REPO_ROOT/"* ]] && ex=(":(exclude)${SMOKE_ROOT#"$REPO_ROOT"/}")
    git -C "$REPO_ROOT" status --porcelain --untracked-files=all -- . "${ex[@]}" 2>/dev/null
}
git_state >"$SMOKE_ROOT/git_status_start.txt"
py "$REPORT_PY" snapshot --real-results "$REAL_RESULTS_ROOT" --src-prepared "$SRC_DATA_ROOT/prepared" \
    --repo "$REPO_ROOT" --out "$SMOKE_ROOT/snapshot_start.json"

# ---------------------------------------------------------------- setup: raw tree of the smoke data root
# A/B: links to the real raw sequences; C: mirror of the sequence with the frame list cut to N_SUBSET frames.
py "$REPORT_PY" setup --src-raw "$SRC_DATA_ROOT/raw" --dst-raw "$DATA_ROOT/raw" --n-subset "$N_SUBSET" \
    --full "$A_SEQ" $B_SEQS --subset-datasets $C_DATASETS ${C_SEQS:+--subset-seqs $C_SEQS} \
    --out "$SMOKE_ROOT/sequences.json" || { say "setup failed"; exit 1; }
mapfile -t ALL_SEQS < <(py -c "import json,sys; [print(s['id']) for s in json.load(open(sys.argv[1])) if s['status']=='ok']" \
    "$SMOKE_ROOT/sequences.json")
mapfile -t C_OK < <(py -c "import json,sys; [print(s['id']) for s in json.load(open(sys.argv[1])) if s['status']=='ok' and s['group']=='C']" \
    "$SMOKE_ROOT/sequences.json")
# A/B sequences whose raw data exists (SKIPPED ones get no runs)
ok_seq() { [[ " ${ALL_SEQS[*]} " == *" $1 "* ]]; }
RUN_A=""; ok_seq "$A_SEQ" && RUN_A="$A_SEQ"
RUN_B=""; for id in $B_SEQS; do ok_seq "$id" && RUN_B+="$id "; done
RUN_AB="$RUN_A $RUN_B"
say "sequences: ${ALL_SEQS[*]} | runs on: $RUN_AB"

# ---------------------------------------------------------------- 1+2. prepare (images, calibrations, GT) in parallel
prepare_one() {   # images + GT (step 1/2); A/B also the per-sequence signals of frames_eval.csv (prepared folder
    local id="$1" ds="${1%%/*}" seq="${1#*/}"   # only), before the parallel runs as jobs/run_dataset.sh does
    timed 1 - "$id" py scripts/convert/prepare_sequence.py --data-root "$DATA_ROOT" --prepared-root "$PREPARED_ROOT" --dataset "$ds" --sequence "$seq" \
        || return 1
    if [[ " $RUN_AB " == *" $id "* ]]; then
        timed 1sig - "$id" py -m eval.sequence_signals --prepared "$PREPARED_ROOT/$id"
    fi
}
say "1/2 preparing ${#ALL_SEQS[@]} sequences"
for id in "${ALL_SEQS[@]}"; do bg prepare_one "$id"; done
wait

# ---------------------------------------------------------------- 3 (+4, 5 inside run_one.sh), 8, verify: in parallel
run_sys() {   # run_sys SYSTEM ID RUN_ID [ENV...]: jobs/scripts/run_one.sh = run + check_outputs + postprocess + figures
    local sys="$1" id="$2" r="$3"; shift 3
    timed 3 "$sys" "$id#run_$r" env RUN_ID="$r" "$@" bash "$REPO_ROOT/jobs/scripts/run_one.sh" "$sys" "${id%%/*}" "${id#*/}"
}
say "3 runs, 8 cause signals and the static verification, in parallel"
say "CPU budget: $MAX_JOBS jobs x $OMP_NUM_THREADS threads ($NPROC cores)"
# GPU: one after the other on the one GPU (not counted in the CPU budget)
if [[ "${SKIP_GPU:-0}" != 1 && -n "$RUN_A" ]]; then
    ( run_sys dpvo "$A_SEQ" 1; run_sys mast3r "$A_SEQ" 1 ) &
fi
# CPU, longest first: ORB-SLAM3 (fed at the camera rate), then cause signals (step 8), then the static verification
if [[ -n "$RUN_A" ]]; then bg run_sys orbslam3 "$A_SEQ" 1; bg run_sys orbslam3 "$A_SEQ" 2; fi
for id in $RUN_B; do bg run_sys orbslam3 "$id" 1; done
for id in $RUN_AB "${C_OK[@]}"; do
    bg timed 8 - "$id" py -m eval.causes.sequence_signals --prepared "$PREPARED_ROOT/$id" --out-root "$RESULTS_ROOT/signals_v2"
done
# no re-preparation, no ORB-SLAM3 runs of its own
bg timed 1v - all py -m eval.checks.verify_pipeline --static-only --data-root "$DATA_ROOT" --sequences "${ALL_SEQS[@]}" \
    --skip-prepare --skip-orb --pixel-frames "${VERIFY_PIXEL_FRAMES:-60}" --jobs "$OMP_NUM_THREADS" \
    --out "$SMOKE_ROOT/checks" --work "$SMOKE_ROOT/work"
wait

# ---------------------------------------------------------------- 7 episodes, 5 cause figures, 9 aggregation, 6 comparison
say "7 episodes and videos (ORB-SLAM3)"
for id in $RUN_AB; do
    bg timed 7 orbslam3 "$id" bash "$REPO_ROOT/jobs/episodes/run_episodes.sh" "${id%%/*}" "${id#*/}"
done
wait
say "5 cause figures of every run (after the episodes: the figures use their ids)"
for id in $RUN_AB; do
    bg timed 5c all "$id" env STEPS=2 bash "$REPO_ROOT/jobs/causes/run_causes.sh" "${id%%/*}" "${id#*/}"
done
wait
say "9 aggregation"
for sys in orbslam3 dpvo mast3r; do
    [[ -d "$RESULTS_ROOT/$sys" ]] && bg timed 9 "$sys" all py -m eval.runs.aggregate --results-root "$RESULTS_ROOT/$sys"
done
bg timed 9 orbslam3 episodes bash "$REPO_ROOT/jobs/episodes/run_episodes.sh" aggregate
wait
say "6 ORB-SLAM3 refined vs keyframes (reads summary_runs.csv, so after the aggregation)"
timed 6 orbslam3 all py -m eval.comp_refined_vs_kf --results-root "$RESULTS_ROOT/orbslam3" \
    --prepared-root "$PREPARED_ROOT" --force --jobs "$MAX_JOBS"

# ---------------------------------------------------------------- report
git_state >"$SMOKE_ROOT/git_status_end.txt"
py "$REPORT_PY" snapshot --real-results "$REAL_RESULTS_ROOT" --src-prepared "$SRC_DATA_ROOT/prepared" \
    --repo "$REPO_ROOT" --out "$SMOKE_ROOT/snapshot_end.json"
echo "wall_s=$(( $(date +%s) - T_ALL ))" >"$SMOKE_ROOT/wall.txt"
say "total $(( ($(date +%s) - T_ALL) / 60 )) min; writing the report"
py "$REPORT_PY" report --smoke-root "$SMOKE_ROOT" --real-results "$REAL_RESULTS_ROOT"
