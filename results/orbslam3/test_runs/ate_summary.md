# ATE of the test runs [mm]

RMSE on the largest final map, Sim(3)-aligned (eval/metrics.json, eval/frames_eval.csv); csv in m, md in mm:
- online_all:   pose returned by tracking for each frame (before any optimisation), per online map
- online_kf:    the same, only keyframe frames (keyframes BEFORE optimisation)
- kf:           traj_kf, keyframes at the end of the run (AFTER local BA / loop closing / GBA), own alignment
- final_all:    traj_final, all frames (keyframes optimised, other frames re-anchored on their keyframe)
- final_nonkf:  traj_final, frames that are not in traj_kf
- refined_all:  traj_refined, all frames after the a-posteriori refinement
- refined_kf:   traj_refined at keyframes (alignment of refined_all)
- refined_nonkf: traj_refined, frames that are not in traj_kf
The subset columns use the alignment of their trajectory (computed on all its frames of the map).

## Mean per sequence

| sequence | run | maps | online_all | online_kf | kf | final_all | final_nonkf | refined_all | refined_kf | refined_nonkf |
|---|---|---|---|---|---|---|---|---|---|---|
| V2_01_easy | **mean (5 runs)** | 1.0 | 22.8 | 22.3 | 15.0 | 16.0 | 16.1 | 15.0 | 15.1 | 15.0 |
| fr1_desk | **mean (5 runs)** | 1.0 | 33.3 | 35.5 | 19.0 | 15.7 | 14.7 | 14.8 | 18.6 | 13.6 |
| fr1_desk2 | **mean (5 runs)** | 2.6 | 361.9 | 405.9 | 388.9 | 361.3 | 334.7 | 360.1 | 404.8 | 333.2 |

## Every run

| sequence | run | maps | online_all | online_kf | kf | final_all | final_nonkf | refined_all | refined_kf | refined_nonkf |
|---|---|---|---|---|---|---|---|---|---|---|
| V2_01_easy | run_1 | 1 | 25.2 | 24.8 | 17.1 | 18.2 | 18.3 | 17.5 | 17.2 | 17.6 |
| V2_01_easy | run_2 | 1 | 23.0 | 23.1 | 10.8 | 11.6 | 11.7 | 11.0 | 10.9 | 11.0 |
| V2_01_easy | run_3 | 1 | 23.3 | 21.8 | 22.0 | 23.5 | 23.7 | 22.1 | 22.1 | 22.1 |
| V2_01_easy | run_4 | 1 | 19.2 | 18.9 | 13.4 | 13.6 | 13.6 | 13.1 | 13.6 | 13.0 |
| V2_01_easy | run_5 | 1 | 23.5 | 22.8 | 11.7 | 12.9 | 13.1 | 11.5 | 11.7 | 11.5 |
| fr1_desk | run_1 | 1 | 26.5 | 35.1 | 29.7 | 18.1 | 14.4 | 17.7 | 28.9 | 13.7 |
| fr1_desk | run_2 | 1 | 31.5 | 30.8 | 16.0 | 14.4 | 14.0 | 13.8 | 15.7 | 13.3 |
| fr1_desk | run_3 | 1 | 28.7 | 31.2 | 15.5 | 14.7 | 14.5 | 14.1 | 15.2 | 13.9 |
| fr1_desk | run_4 | 1 | 27.9 | 28.9 | 14.8 | 13.9 | 13.7 | 13.8 | 14.5 | 13.7 |
| fr1_desk | run_5 | 1 | 51.8 | 51.3 | 19.0 | 17.1 | 16.6 | 14.7 | 18.8 | 13.5 |
| fr1_desk2 | run_1 | 2 | 427.1 | 442.9 | 441.6 | 433.2 | 425.7 | 433.4 | 449.2 | 426.1 |
| fr1_desk2 | run_2 | 3 | 482.5 | 527.2 | 490.8 | 482.2 | 462.0 | 476.4 | 521.8 | 455.1 |
| fr1_desk2 | run_3 | 3 | 429.5 | 505.8 | 480.0 | 429.3 | 383.5 | 429.5 | 506.3 | 383.3 |
| fr1_desk2 | run_4 | 3 | 406.7 | 492.6 | 481.3 | 408.4 | 348.3 | 408.7 | 495.8 | 348.5 |
| fr1_desk2 | run_5 | 2 | 63.5 | 60.9 | 50.6 | 53.3 | 54.2 | 52.6 | 50.9 | 53.3 |
