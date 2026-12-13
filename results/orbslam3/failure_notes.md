# ORB-SLAM3: failure notes per sequence

Observations from the per-sequence `statusRuns.png` and the per-run figures in `run_<n>/eval/plots/`.
Sequences in parentheses are possibly not failures (see note). *Runs ok*: runs whose `out/status.txt` is `ok`, out of all runs. Not ok means `failed` (crash, exit 134) or `no_trajectory` (never initialised). `summary.csv` leaves crashed runs out.

| dataset | sequence | runs ok | observations | status of all runs |
|---|---|---|---|---|
| euroc | V1_03_difficult | 4/5 | 1 **failed** run, high variance between runs, map merging discrepancy | [statusRuns.png](euroc/V1_03_difficult/statusRuns.png) |
| euroc | V2_01_easy | 5/5 | landing failure, always the same | [statusRuns.png](euroc/V2_01_easy/statusRuns.png) |
| euroc | V2_02_medium | 4/5 | 1 **failed** run, high variance between runs, map merging discrepancy | [statusRuns.png](euroc/V2_02_medium/statusRuns.png) |
| euroc | V2_03_difficult | 5/5 | never merging maps, similar failure moments | [statusRuns.png](euroc/V2_03_difficult/statusRuns.png) |
| tum | fr1_360 | 5/5 | almost never tracking | [statusRuns.png](tum/fr1_360/statusRuns.png) |
| tum | fr1_desk | 5/5 | extremely high variability in ATE (maybe more runs?) | [statusRuns.png](tum/fr1_desk/statusRuns.png) |
| tum | fr1_desk2 | 5/5 | map merging discrepancy, high variability in ATE, coverage variability (maybe more runs?) | [statusRuns.png](tum/fr1_desk2/statusRuns.png) |
| tum | (fr1_floor) | 5/5 | quite systematic behaviour, maps always merged; the **paper** says failure, but for us not necessarily if a coverage above 90% is ok | [statusRuns.png](tum/fr1_floor/statusRuns.png) |
| tum | fr1_room | 5/5 | a lot of new maps (4–5), never merging, coverage around 30–40% | [statusRuns.png](tum/fr1_room/statusRuns.png) |
| tum | (fr1_rpy) | 5/5 | quite systematic behaviour, maps always merged; the **paper** says failure, but for us not necessarily if a coverage above 91% is ok | [statusRuns.png](tum/fr1_rpy/statusRuns.png) |
| tum | fr1_teddy | 5/5 | high ATE for all runs, variable coverage, maps never merged | [statusRuns.png](tum/fr1_teddy/statusRuns.png) |
| tum | fr2_360_hemisphere | 5/5 | lots of new maps (max 10), variable coverage (8% up to 56%) | [statusRuns.png](tum/fr2_360_hemisphere/statusRuns.png) |
| tum | fr2_360_kidnap | 5/5 | 2 maps, no variance, no merging, very high ATE | [statusRuns.png](tum/fr2_360_kidnap/statusRuns.png) |
| tum | fr2_large_no_loop | 5/5 | several maps without merging, constant ATE, several tracking losses | [statusRuns.png](tum/fr2_large_no_loop/statusRuns.png) |
| tum | fr2_large_with_loop | 4/5 | 1 **failed** run, high coverage variance, several maps without merging | [statusRuns.png](tum/fr2_large_with_loop/statusRuns.png) |
| tum | fr2_metallic_sphere2 | 5/5 | variance in merging and tracking losses, 2 events | [statusRuns.png](tum/fr2_metallic_sphere2/statusRuns.png) |
| tum | fr2_pioneer_360 | 5/5 | systematic failure, several maps, sometimes merging | [statusRuns.png](tum/fr2_pioneer_360/statusRuns.png) |
| tum | fr2_pioneer_slam | 5/5 | hard sequence, lots of maps, low variability | [statusRuns.png](tum/fr2_pioneer_slam/statusRuns.png) |
| tum | fr3_cabinet | 5/5 | hard time reinitialising | [statusRuns.png](tum/fr3_cabinet/statusRuns.png) |
| tum | fr3_nostructure_notexture_far | 0/5 | never initialised | [statusRuns.png](tum/fr3_nostructure_notexture_far/statusRuns.png) |
| tum | fr3_structure_notexture_near | 0/5 | never initialised | [statusRuns.png](tum/fr3_structure_notexture_near/statusRuns.png) |
