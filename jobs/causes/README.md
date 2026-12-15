# jobs/causes: failure-cause signals and figures (CPU only)

Details of the signals and figures: `eval/causes/README.md`.

From the repo root on the cluster:

```bash
jobs/causes/submit_causes.sh                         # every prepared sequence (current undistortion version)
DATASETS=euroc,tum jobs/causes/submit_causes.sh       # some datasets
STEPS=2 jobs/causes/submit_causes.sh                  # figures only (signals cached)
FORCE=1 jobs/causes/submit_causes.sh                  # recompute signals even if up to date
DRY_RUN=1 jobs/causes/submit_causes.sh                # write the list, print the sbatch command
```

`submit_causes.sh` writes `$LOG_ROOT/cause_sequences_<date>.txt` ('dataset sequence' per line) and submits

```bash
sbatch --parsable --array=1-N%10 --output=$LOG_ROOT/sb-causes-%A_%a.out \
       --export=ALL,STEPS="1 2" jobs/causes/causes.sbatch $LOG_ROOT/cause_sequences_<date>.txt
```

Each task runs `jobs/causes/run_causes.sh DATASET SEQUENCE`:
step 1 `python -m eval.causes.sequence_signals --prepared $PREPARED_ROOT/<ds>/<seq> --out-root $RESULTS_ROOT/signals_v2`
(skipped when up to date), step 2 `python -m eval.causes.plot_causes --sequence-dir $RESULTS_ROOT/<system>/<ds>/<seq>`
for orbslam3, dpvo, mast3r (`SYSTEMS`). Resources: 4 CPUs, 16 GB, 2 h per sequence.
New runs get the figures from `eval.runs.postprocess` (run_one.sh) once the signals exist.
