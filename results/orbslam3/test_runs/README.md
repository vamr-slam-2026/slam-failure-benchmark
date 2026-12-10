# Test runs: a-posteriori refinement (`mono_tum --refine`)

Local runs (WSL, CPU) of the ORB-SLAM3 fork branch `vamr-refine` with the benchmark branch
`eval/refined-poses`. 5 runs per sequence with `--refine` (`run_1` … `run_5`) and one run without
it (`run_norefine`; fr1_desk: only the 5 refined runs). Folder layout as in `results/orbslam3/<dataset>/<sequence>/run_<n>/`, plus
`verify_refinement.json` in the refined runs.

## Commands

```bash
# prepare (once; config with local paths)
.venv/bin/python scripts/convert/prepare_sequence.py --config configs/sequences_local.yaml \
    --data-root /home/daniel/slam/data --dataset euroc --sequence V2_01_easy
.venv/bin/python scripts/convert/prepare_sequence.py --config configs/sequences_local.yaml \
    --data-root /home/daniel/slam/data --dataset tumRGBD --sequence fr1_desk2   # same for fr1_desk
# runs: mono_tum [--refine] -> verify_refinement (before meta_setup rewrites meta.json)
#       -> meta_setup -> status.txt -> derive_online -> check_outputs -> postprocess
P=/home/daniel/slam/data/prepared
for r in run_1 run_2 run_3 run_4 run_5; do
    results/orbslam3/test_runs/run_tests.sh euroc V2_01_easy $P/euroc/V2_01_easy $r refine
    results/orbslam3/test_runs/run_tests.sh tum fr1_desk2 $P/tumRGBD/fr1_desk2 $r refine
    results/orbslam3/test_runs/run_tests.sh tum fr1_desk $P/tumRGBD/fr1_desk $r refine
done
results/orbslam3/test_runs/run_tests.sh euroc V2_01_easy $P/euroc/V2_01_easy run_norefine norefine
results/orbslam3/test_runs/run_tests.sh tum fr1_desk2 $P/tumRGBD/fr1_desk2 run_norefine norefine
# tables below
PYTHONPATH=. .venv/bin/python results/orbslam3/test_runs/summarize.py
```

ATE of every run and the mean per sequence (online / keyframes / final / refined, all frames and
keyframe / non-keyframe subsets): `ate_summary.md`, `ate_summary.csv` (`ate_summary.py`).

## Validation

- **Existing outputs unchanged (flag on)**: mono_tum stores FNV-1a 64 checksums of every existing
  file right after writing it, before refining (`meta.json` → `refinement.existing_files_fnv1a64`).
  `eval.runs.verify_refinement` recomputes them on the files mono_tum left behind,
  `poses_per_image.csv` without the 14 appended columns and `meta.json` without the `refinement`
  block: **equal in all 15 runs** (column "checksums").
- **Flag off**: no `traj_refined*`, `poses_per_image.csv` header = the usual columns, no
  `refinement` key in `meta.json`, no refined ATE / tracking error in `eval/metrics.json` (line
  below each table). Without the flag mono_tum takes the same code path as before (the refinement
  block is skipped).
- **Keyframes**: refined keyframe pose vs its `traj_kf` pose: median 0.01–0.03 % of the map extent
  and 0.02–0.04° (column "KF"), i.e. the refinement reproduces the optimised keyframes.
- `check_outputs` passes on all 17 runs.

ATE: RMSE [m] of the largest map after Sim(3) alignment (online: per online map; final, refined:
per final map; kf: keyframes, own alignment). Δ: refined vs `traj_final` pose of the same frame
(map units, monocular scale). Tracking error: aligned online vs aligned refined pose.

### V2_01_easy

| run | checksums | ok | one_sided | cross_map | failed | skipped | Δ trans med / p95 [map units] | Δ rot med / p95 [deg] | inliers med | reproj RMSE med [px] | KF: refined vs traj_kf pos med (rel. extent) / rot med [deg] | ATE online | ATE final | ATE refined | ATE kf | tracking error med [m] / [deg] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | ok | 1994 | 82 | 0 | 1 | 203 | 0.0007 / 0.0032 | 0.044 / 0.204 | 511 | 1.82 | 0.0002 (1.5e-04) / 0.020 | 0.0252 | 0.0182 | 0.0175 | 0.0171 | 0.0154 / 0.37 |
| run_2 | ok | 1945 | 130 | 0 | 2 | 203 | 0.0007 / 0.0030 | 0.044 / 0.212 | 507 | 1.82 | 0.0002 (1.3e-04) / 0.019 | 0.0230 | 0.0116 | 0.0110 | 0.0108 | 0.0137 / 0.32 |
| run_3 | ok | 1997 | 78 | 0 | 2 | 203 | 0.0007 / 0.0034 | 0.046 / 0.229 | 498 | 1.83 | 0.0003 (1.6e-04) / 0.020 | 0.0233 | 0.0235 | 0.0221 | 0.0220 | 0.0146 / 0.36 |
| run_4 | ok | 1981 | 94 | 0 | 1 | 204 | 0.0007 / 0.0027 | 0.045 / 0.202 | 493 | 1.83 | 0.0002 (1.5e-04) / 0.019 | 0.0192 | 0.0136 | 0.0131 | 0.0134 | 0.0105 / 0.17 |
| run_5 | ok | 2009 | 68 | 0 | 0 | 203 | 0.0007 / 0.0031 | 0.044 / 0.234 | 504 | 1.83 | 0.0003 (1.6e-04) / 0.019 | 0.0235 | 0.0129 | 0.0115 | 0.0117 | 0.0145 / 0.32 |

Flag off (`run_norefine`): poses_per_image.csv columns == FRAME_COLUMNS: True; refine files present: none; meta.json 'refinement' key: False; metrics.json 'refined' / 'tracking_error': False / False; ATE final 0.0141 m

### fr1_desk

| run | checksums | ok | one_sided | cross_map | failed | skipped | Δ trans med / p95 [map units] | Δ rot med / p95 [deg] | inliers med | reproj RMSE med [px] | KF: refined vs traj_kf pos med (rel. extent) / rot med [deg] | ATE online | ATE final | ATE refined | ATE kf | tracking error med [m] / [deg] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | ok | 569 | 10 | 0 | 0 | 34 | 0.0011 / 0.0054 | 0.107 / 0.471 | 449 | 2.34 | 0.0003 (2.9e-04) / 0.034 | 0.0265 | 0.0181 | 0.0177 | 0.0297 | 0.0068 / 0.46 |
| run_2 | ok | 570 | 9 | 0 | 0 | 34 | 0.0015 / 0.0055 | 0.107 / 0.394 | 453 | 2.35 | 0.0005 (3.4e-04) / 0.038 | 0.0315 | 0.0144 | 0.0138 | 0.0160 | 0.0090 / 0.64 |
| run_3 | ok | 573 | 6 | 0 | 0 | 34 | 0.0013 / 0.0058 | 0.098 / 0.418 | 458 | 2.33 | 0.0004 (3.0e-04) / 0.031 | 0.0287 | 0.0147 | 0.0141 | 0.0155 | 0.0084 / 0.47 |
| run_4 | ok | 571 | 8 | 0 | 0 | 34 | 0.0014 / 0.0061 | 0.103 / 0.405 | 457 | 2.31 | 0.0005 (3.9e-04) / 0.040 | 0.0279 | 0.0139 | 0.0138 | 0.0148 | 0.0076 / 0.41 |
| run_5 | ok | 570 | 9 | 0 | 0 | 34 | 0.0013 / 0.0072 | 0.109 / 0.557 | 450 | 2.33 | 0.0004 (3.2e-04) / 0.036 | 0.0518 | 0.0171 | 0.0147 | 0.0190 | 0.0185 / 1.00 |

### fr1_desk2

| run | checksums | ok | one_sided | cross_map | failed | skipped | Δ trans med / p95 [map units] | Δ rot med / p95 [deg] | inliers med | reproj RMSE med [px] | KF: refined vs traj_kf pos med (rel. extent) / rot med [deg] | ATE online | ATE final | ATE refined | ATE kf | tracking error med [m] / [deg] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| run_1 | ok | 497 | 35 | 1 | 0 | 107 | 0.0046 / 0.0375 | 0.116 / 0.663 | 341 | 2.53 | 0.0014 (2.1e-04) / 0.040 | 0.4271 | 0.4332 | 0.4334 | 0.4416 | 0.0151 / 1.94 |
| run_2 | ok | 405 | 33 | 1 | 1 | 200 | 0.0018 / 0.0106 | 0.116 / 0.586 | 373 | 2.44 | 0.0006 (2.7e-04) / 0.039 | 0.4825 | 0.4822 | 0.4764 | 0.4908 | 0.0128 / 10.76 |
| run_3 | ok | 435 | 4 | 1 | 1 | 199 | 0.0016 / 0.0164 | 0.100 / 0.605 | 280 | 2.46 | 0.0006 (2.0e-04) / 0.039 | 0.4295 | 0.4293 | 0.4295 | 0.4800 | 0.0098 / 1.38 |
| run_4 | ok | 406 | 4 | 3 | 1 | 226 | 0.0015 / 0.0141 | 0.111 / 0.701 | 255 | 2.52 | 0.0005 (1.9e-04) / 0.033 | 0.4067 | 0.4084 | 0.4087 | 0.4813 | 0.0097 / 1.10 |
| run_5 | ok | 518 | 0 | 0 | 1 | 121 | 0.0029 / 0.0177 | 0.109 / 0.478 | 378 | 2.49 | 0.0008 (2.8e-04) / 0.039 | 0.0635 | 0.0533 | 0.0526 | 0.0506 | 0.0221 / 1.66 |

Flag off (`run_norefine`): poses_per_image.csv columns == FRAME_COLUMNS: True; refine files present: none; meta.json 'refinement' key: False; metrics.json 'refined' / 'tracking_error': False / False; ATE final 0.2790 m

## Observations

- V2_01_easy (1 map per run): refined ATE is 0.5–1.4 mm (4–11 %) lower than final in every run and
  equal to the keyframe ATE; ~91 % of the frames are refined, ~4 % one-sided (start / end of the
  map), 0–2 failed (< 30 inliers). Median correction vs `traj_final`: 0.0007 map units,
  0.04°.
- fr1_desk2 (2–3 maps, losses): refined ≈ final (≤ 6 mm); the large ATE of runs 1–4 is a map /
  scale problem that refinement cannot fix. `cross_map`: 0–3 frames per run. The large median
  rotation tracking error of run_2 (10.8°) most likely comes from frames whose online map differs from their
  final map (aligned separately).
- fr1_desk (1 map per run): refined ATE is 0.1–2.5 mm lower than final in every run (mean 15.7 →
  14.8 mm), below the keyframe ATE (19.0 mm, own alignment); non-keyframes 14.7 → 13.6 mm.
  ~93 % ok, 6–10 one-sided, none failed.
- Runtime of the refinement: ~80–105 s for V2_01_easy (2280 images), ~30 s for fr1_desk2.
