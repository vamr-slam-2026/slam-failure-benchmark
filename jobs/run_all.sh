#!/usr/bin/env bash
# The whole pipeline for the sequences of one sequence file, on a single machine without SLURM (snaga).
# Start it inside tmux from anywhere; re-running it is safe: every step skips what is already done.
#
#   jobs/run_all.sh jobs/sequences/failure_notes.txt
#   SYSTEMS="orbslam3" jobs/run_all.sh FILE          # only some systems (default: orbslam3 dpvo mast3r)
#   STEPS="2 3 4" jobs/run_all.sh FILE               # only some steps (default: 0 1 2 3 4)
#   DRY_RUN=1 jobs/run_all.sh FILE                   # check the file, print the commands, run nothing
#
# Sequence file: one "<dataset> <sequence>" per line, names as in configs/sequences.yaml; blank lines and
# everything after '#' are ignored (example: jobs/sequences/failure_notes.txt).
#
# Steps
#   0  verify   prepare missing or outdated sequences (run_dataset.sh PREPARE_ONLY=1; version 3: links to the raw
#               distorted images, every system undistorts itself), then the static check of the prepared
#               input (eval.checks.verify_pipeline --static-only --skip-prepare, report in $RESULTS_ROOT/checks/).
#               Any FAIL row stops the pipeline unless STRICT=0. VERIFY_ORB=1 adds its CPU ORB-SLAM3 runs (slow).
#   1  runs     jobs/run_dataset.sh SYSTEM DATASET per system and dataset, with SEQS = the file's sequences:
#               prepare, sequence signals (signals/), RUNS runs per sequence (run_one.sh: run + eval + plots; runs
#               on an older preparation version are redone),
#               aggregate (summary.md). ORB-SLAM3 runs with ORB_KEYPOINTS=1 (keypoints.bin for step 4).
#   2  causes   jobs/causes/run_causes.sh per sequence: cause signals ($RESULTS_ROOT/signals_v2/) and the cause
#               figures (cause_*.png) of every run of SYSTEMS
#   3  comp     eval.comp_refined_vs_kf (ORB-SLAM3 only): run_<n>/comp/ and $RESULTS_ROOT/orbslam3/comp_summary/
#   4  episodes jobs/episodes/run_episodes.sh per sequence (ORB-SLAM3 only): episodes/ tables, cause figures of step 2
#               redrawn with the sequence episode IDs (ep01, ...), <seq>_epXX.mp4 clips,
#               contact sheet; then the global table $RESULTS_ROOT/orbslam3/episodes_orbslam3.{xlsx,csv}
#
# Env (all optional):
#   SYSTEMS    systems of steps 1 and 2, space or comma separated   (orbslam3 dpvo mast3r)
#   STEPS      steps to run                                         (0 1 2 3 4)
#   RUNS       runs per sequence in step 1                          (5)
#   JOBS       parallel runs in step 1, passed to run_dataset.sh    (its default: 1 for GPU systems, nproc/4 else)
#   SEQ_JOBS   sequences at once in steps 2 and 4, workers of step 3 (nproc/4)
#   FORCE=1    redo finished work: runs (1), cause signals (2), comp (3)
#   STRICT=0   go on after FAIL rows in step 0
#   KEEP_GOING=0  stop at the first step that has a failure (default: go on, report at the end)
# Logs: $LOG_ROOT/run_all/<date_time>/ (one per step and item) and the summary printed at the end.
# Instructions: jobs/RUN_ALL.md
set -uo pipefail
if [[ $# -lt 1 || "$1" == -h || "$1" == --help ]]; then
    sed -n '2,38p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
fi
SEQ_FILE="$(realpath "$1")"
REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
export REPO_ROOT
# shellcheck disable=SC1091
source "$REPO_ROOT/jobs/common.sh"

SYSTEMS="${SYSTEMS:-orbslam3 dpvo mast3r}"
SYSTEMS="${SYSTEMS//,/ }"
STEPS="${STEPS:-0 1 2 3 4}"
STEPS="${STEPS//,/ }"
NPROC=$(getconf _NPROCESSORS_ONLN)
SEQ_JOBS="${SEQ_JOBS:-$(( NPROC / 4 > 0 ? NPROC / 4 : 1 ))}"
FORCE="${FORCE:-0}"
STRICT="${STRICT:-1}"
KEEP_GOING="${KEEP_GOING:-1}"
DRY_RUN="${DRY_RUN:-0}"
CONFIG="${CONFIG:-$REPO_ROOT/configs/sequences.yaml}"
export ORB_KEYPOINTS="${ORB_KEYPOINTS:-1}"
export CONFIG

LOGS="$LOG_ROOT/run_all/$(date +%Y%m%d_%H%M%S)"
SUMMARY="$LOGS/summary.txt"
mkdir -p "$LOGS"
: >"$SUMMARY"

say() { echo "[run_all $(date +%H:%M:%S)] $*"; }
die() { echo "[run_all] ERROR: $*" >&2; exit 1; }
has_step() { [[ " $STEPS " == *" $1 "* ]]; }
has_system() { [[ " $SYSTEMS " == *" $1 "* ]]; }
record() { printf '%-9s %-40s %-7s %s\n' "$1" "$2" "$3" "$4" >>"$SUMMARY"; }   # step item status log

# run STEP ITEM LOG CMD...: run CMD with its output in LOG, record ok / FAILED in the summary
run() {
    local step="$1" item="$2" log="$3"; shift 3
    if [[ "$DRY_RUN" == 1 ]]; then
        echo "  [$step] $item: $*"
        return 0
    fi
    if "$@" >"$log" 2>&1; then
        record "$step" "$item" ok "$log"; say "  $step $item: ok"
    else
        record "$step" "$item" FAILED "$log"; say "  $step $item: FAILED (see $log)"
        return 1
    fi
}

# parallel FN ITEMS...: FN ITEM for every item, at most SEQ_JOBS at once; returns 1 if any failed
parallel() {
    local fn="$1" fail=0 n=0; shift
    for item in "$@"; do
        "$fn" "$item" &
        n=$((n + 1))
        if (( n >= SEQ_JOBS )); then wait -n || fail=1; n=$((n - 1)); fi
    done
    while (( n > 0 )); do wait -n || fail=1; n=$((n - 1)); done
    return "$fail"
}

STEP_FAILED=0
end_step() {   # end_step STEP STATUS
    if [[ "$2" != 0 ]]; then
        STEP_FAILED=1
        [[ "$KEEP_GOING" == 1 ]] || { say "step $1 had failures and KEEP_GOING=0: stopping"; finish; }
    fi
}

finish() {
    echo
    if [[ "$DRY_RUN" == 1 ]]; then say "DRY_RUN=1: nothing was run"; exit 0; fi
    say "summary ($SUMMARY):"
    cat "$SUMMARY"
    if grep -q ' FAILED ' "$SUMMARY"; then
        say "$(grep -c ' FAILED ' "$SUMMARY") item(s) FAILED"; exit 1
    fi
    cat <<EOF

All steps ok. Check the summaries, then commit:
  cd $REPO_ROOT && git add results signals && git commit
EOF
    exit 0
}

# ---------------------------------------------------------------- sequence file
eval_activate || die "no evaluation env: create $EVAL_VENV (python3 -m venv .venv && .venv/bin/pip install -r requirements-eval.txt)"
[[ -f "$SEQ_FILE" ]] || die "no sequence file $SEQ_FILE"
for s in $SYSTEMS; do
    case "$s" in orbslam3|dpvo|mast3r) ;; *) die "unknown system '$s' (orbslam3 | dpvo | mast3r)" ;; esac
done
for st in $STEPS; do
    case "$st" in 0|1|2|3|4) ;; *) die "unknown step '$st' (0 1 2 3 4)" ;; esac
done

# "<dataset> <sequence>" per line, checked against configs/sequences.yaml (unknown names are an error)
PAIRS_TXT=$(python - "$CONFIG" "$SEQ_FILE" <<'PY'
import sys, yaml
known = {(e["dataset"], e["sequence"]) for e in yaml.safe_load(open(sys.argv[1]))["sequences"]}
seen, bad = [], []
for n, line in enumerate(open(sys.argv[2]), 1):
    f = line.split("#", 1)[0].split()
    if not f:
        continue
    if len(f) != 2:
        bad.append(f"line {n}: expected '<dataset> <sequence>', got '{line.strip()}'")
    elif (f[0], f[1]) not in known:
        bad.append(f"line {n}: {f[0]} {f[1]} is not in {sys.argv[1]}")
    elif (f[0], f[1]) not in seen:
        seen.append((f[0], f[1]))
for b in bad:
    print(f"[run_all] {b}", file=sys.stderr)
if bad:
    sys.exit(1)
for d, s in seen:
    print(d, s)
PY
) || die "invalid sequence file $SEQ_FILE"
mapfile -t PAIRS <<<"$PAIRS_TXT"
[[ -n "$PAIRS_TXT" && ${#PAIRS[@]} -gt 0 ]] || die "no sequence in $SEQ_FILE"

DATASETS=()
for p in "${PAIRS[@]}"; do
    d="${p%% *}"
    [[ " ${DATASETS[*]} " == *" $d "* ]] || DATASETS+=("$d")
done
seqs_of() { local p out=(); for p in "${PAIRS[@]}"; do [[ "${p%% *}" == "$1" ]] && out+=("${p#* }"); done; echo "${out[*]}"; }

say "${#PAIRS[@]} sequences from $SEQ_FILE (datasets: ${DATASETS[*]})"
say "systems: $SYSTEMS | steps: $STEPS | SEQ_JOBS=$SEQ_JOBS | FORCE=$FORCE | ORB_KEYPOINTS=$ORB_KEYPOINTS"
say "data $DATA_ROOT | results $RESULTS_ROOT | logs $LOGS"
cp "$SEQ_FILE" "$LOGS/sequences.txt"
FORCE_ENV=(env -u FORCE)          # run_causes.sh passes --force whenever FORCE is set, also FORCE=0
[[ "$FORCE" == 1 ]] && FORCE_ENV=(env FORCE=1)

# ---------------------------------------------------------------- 0. verify
if has_step 0; then
    say "step 0: prepare missing sequences + static verification"
    st=0
    first_system="${SYSTEMS%% *}"
    for d in "${DATASETS[@]}"; do
        run 0 "prepare $d" "$LOGS/0_prepare_$d.log" \
            env PREPARE_ONLY=1 SEQS="$(seqs_of "$d")" FORCE=0 bash "$REPO_ROOT/jobs/run_dataset.sh" "$first_system" "$d" || st=1
    done
    ids=(); for p in "${PAIRS[@]}"; do ids+=("${p%% *}/${p#* }"); done
    vargs=(--static-only --skip-prepare --data-root "$DATA_ROOT" --out "$RESULTS_ROOT/checks" --jobs "$NPROC"
           --sequences "${ids[@]}")
    [[ "${VERIFY_ORB:-0}" == 1 ]] || vargs+=(--skip-orb)
    marker="$LOGS/.verify_start"; touch "$marker"
    if run 0 "verify_pipeline" "$LOGS/0_verify.log" python -m eval.checks.verify_pipeline "${vargs[@]}" \
        && [[ "$DRY_RUN" != 1 ]]; then
        report=$(find "$RESULTS_ROOT/checks" -maxdepth 1 -name 'verify_static_*.json' -newer "$marker" | sort | tail -1)
        if [[ -z "$report" ]]; then
            record 0 "verify report" FAILED "$LOGS/0_verify.log"; say "  no verify report written"; st=1
        else
            nfail=$(python -c 'import json,sys; print(sum(r.get("status") == "FAIL" for r in json.load(open(sys.argv[1]))["rows"]))' "$report")
            say "  verify report ${report%.json}.md: $nfail FAIL row(s)"
            if [[ "$nfail" != 0 ]]; then
                record 0 "verify FAIL rows: $nfail" FAILED "${report%.json}.md"
                [[ "$STRICT" == 1 ]] && { say "STRICT=1: fix the FAIL rows (or STRICT=0) before running"; finish; }
            else
                record 0 "verify FAIL rows: 0" ok "${report%.json}.md"
            fi
        fi
    elif [[ "$DRY_RUN" != 1 ]]; then
        st=1
    fi
    end_step 0 "$st"
fi

# ---------------------------------------------------------------- 1. runs
if has_step 1; then
    say "step 1: SLAM runs ($SYSTEMS)"
    st=0
    for s in $SYSTEMS; do
        for d in "${DATASETS[@]}"; do
            run 1 "$s $d" "$LOGS/1_runs_${s}_$d.log" \
                env SEQS="$(seqs_of "$d")" FORCE="$FORCE" bash "$REPO_ROOT/jobs/run_dataset.sh" "$s" "$d" || st=1
        done
    done
    end_step 1 "$st"
fi

# ---------------------------------------------------------------- 2. causes
causes_one() {   # causes_one "<dataset> <sequence>"
    # STEPS="1 2": run_causes.sh reads STEPS too; without it, STEPS="2 3 4" here would skip its step 1 (signals)
    local d="${1%% *}" q="${1#* }"
    run 2 "$d/$q" "$LOGS/2_causes_${d}_$q.log" \
        "${FORCE_ENV[@]}" SYSTEMS="$SYSTEMS" STEPS="1 2" bash "$REPO_ROOT/jobs/causes/run_causes.sh" "$d" "$q"
}
if has_step 2; then
    say "step 2: cause signals + figures ($SEQ_JOBS sequences at once)"
    parallel causes_one "${PAIRS[@]}"
    end_step 2 $?
fi

# ---------------------------------------------------------------- 3. comp
if has_step 3; then
    if has_system orbslam3; then
        say "step 3: refined vs keyframes (comp/)"
        st=0
        for d in "${DATASETS[@]}"; do
            # shellcheck disable=SC2046
            run 3 "comp $d" "$LOGS/3_comp_$d.log" \
                python -m eval.comp_refined_vs_kf --results-root "$RESULTS_ROOT/orbslam3" --dataset "$d" \
                --sequence $(seqs_of "$d") --jobs "$SEQ_JOBS" $([[ "$FORCE" == 1 ]] && echo --force) || st=1
        done
        end_step 3 "$st"
    else
        say "step 3: skipped (orbslam3 not in SYSTEMS)"
    fi
fi

# ---------------------------------------------------------------- 4. episodes
episodes_one() {   # episodes_one "<dataset> <sequence>"
    local d="${1%% *}" q="${1#* }"
    run 4 "$d/$q" "$LOGS/4_episodes_${d}_$q.log" bash "$REPO_ROOT/jobs/episodes/run_episodes.sh" "$d" "$q"
}
if has_step 4; then
    if has_system orbslam3; then
        say "step 4: failure episodes + videos ($SEQ_JOBS sequences at once)"
        parallel episodes_one "${PAIRS[@]}"; st=$?
        run 4 "aggregate" "$LOGS/4_episodes_aggregate.log" bash "$REPO_ROOT/jobs/episodes/run_episodes.sh" aggregate || st=1
        if [[ "$DRY_RUN" != 1 ]]; then   # H.264 or the OpenCV fallback (README: not verified on the cluster yet)
            enc=$(python - "$RESULTS_ROOT/orbslam3" "${PAIRS[@]}" <<'PY' 2>/dev/null
import collections, csv, sys
from pathlib import Path
root, c = Path(sys.argv[1]), collections.Counter()
for p in sys.argv[2:]:
    f = root / p.split()[0] / p.split()[1] / "episodes" / "clips_rendered.csv"
    if f.exists():
        c.update(r.get("encoder") or "?" for r in csv.DictReader(open(f)))
print(", ".join(f"{k}: {v}" for k, v in c.items()))
PY
)
            [[ -n "$enc" ]] && say "  clip encoders: $enc"
        fi
        end_step 4 "$st"
    else
        say "step 4: skipped (orbslam3 not in SYSTEMS)"
    fi
fi

finish
