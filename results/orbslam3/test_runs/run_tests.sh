#!/usr/bin/env bash
# Test runs of the a-posteriori refinement (mono_tum --refine), local machine.
# Same steps as jobs/scripts/run_one.sh for orbslam3, with the output in test_runs/<sequence>/<run>/ and
# eval.runs.verify_refinement right after mono_tum (before meta_setup.py rewrites meta.json).
#
#   results/orbslam3/test_runs/run_tests.sh DATASET SEQUENCE PREPARED_DIR RUN [refine|norefine]
#   e.g. ... euroc V2_01_easy /home/daniel/slam/data/prepared/euroc/V2_01_easy run_1 refine
set -uo pipefail
DATASET="$1" SEQ="$2" IN="$3" RUN="$4" MODE="${5:-refine}"
REPO_ROOT="$(cd "$(dirname "$0")/../../.." && pwd)"
ORB="$REPO_ROOT/systems/ORB_SLAM3"
OUT="$REPO_ROOT/results/orbslam3/test_runs/$SEQ/$RUN"
PY="$REPO_ROOT/.venv/bin/python"
rm -rf "$OUT" && mkdir -p "$OUT"

REFINE=()
[[ "$MODE" == refine ]] && REFINE=(--refine)
START=$(date +%s)
"$ORB/Examples/Monocular/mono_tum" --vocab "$ORB/Vocabulary/ORBvoc.txt" --settings "$IN/orbslam3.yaml" \
    --sequence_dir "$IN" --output_dir "$OUT" --no_viewer "${REFINE[@]}" > "$OUT/stdout.log" 2>&1
RC=$?
END=$(date +%s)

cd "$REPO_ROOT" || exit 1
if [[ "$MODE" == refine ]]; then   # on the files as mono_tum left them
    "$PY" -m eval.runs.verify_refinement "$OUT" --json "$OUT/verify_refinement.json" > /dev/null \
        && echo "[test] $SEQ/$RUN checksums ok" || echo "[test] $SEQ/$RUN CHECKSUM MISMATCH"
fi
SYS_COMMIT=$(git -C "$ORB" rev-parse --short HEAD)
python3 jobs/scripts/meta_setup.py "$OUT/meta.json" orbslam3 "$DATASET" "$SEQ" "$SYS_COMMIT" \
    "$(git rev-parse --short HEAD)" "" "${RUN#run_}" "$IN"
N_POSES=$(grep -vc '^#' "$OUT/traj_final.txt" 2>/dev/null || echo 0)
cat > "$OUT/status.txt" <<EOF
status=$([[ $RC == 0 && -s "$OUT/traj_final.txt" ]] && echo ok || echo failed)
exit_code=$RC
system=orbslam3
dataset=$DATASET
sequence=$SEQ
runtime_s=$((END - START))
start=$(date -d "@$START" -Is)
host=$(hostname)
slurm_job_id=
system_commit=$SYS_COMMIT
bench_commit=$(git rev-parse --short HEAD)
n_poses=$N_POSES
n_frames=$(grep -vc '^#' "$IN/rgb.txt")
EOF
"$PY" -m eval.runs.derive_online "$OUT"
"$PY" -m eval.runs.check_outputs "$OUT" --prepared "$IN" || echo "[test] $SEQ/$RUN output check failed"
"$PY" -m eval.runs.postprocess --run-dir "$OUT" --prepared "$IN" --signals "signals/$DATASET/$SEQ.csv"
