ORB-SLAM3, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, Sim(3), traj_final / traj_kf / traj_refined. Input preparation: undistortion version 3. sa_*: one Sim(3) fitted on the keyframes of the largest final map, shared by all trajectories (non-keyframes on a common frame set); anch_*: non-keyframe error relative to the nearest keyframe; see eval/POSTPROCESSING.md.

| dataset | sequence | successful | ate_final_rmse | ate_kf_rmse | ate_refined_rmse | sa_ate_kf_rmse | sa_ate_refined_nonkf_rmse | sa_ate_interp_nonkf_rmse | anch_refined_trans_rmse | anch_interp_trans_rmse | refined_coverage | coverage_final | coverage_largest_map | maps_final | tracking_lost | loop_closures |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| euroc | V1_03_difficult | 5/5 | 0.036 | 0.043 | 0.024 | 0.043 | 0.026 | 0.096 | 0.019 | 0.094 | 0.992 | 0.897 | 0.897 | 1.000 | 0.000 | 1.000 |
| euroc | V2_01_easy | 4/4 | 0.015 | 0.014 | 0.014 | 0.014 | 0.014 | 0.045 | 0.003 | 0.042 | 1.000 | 0.910 | 0.910 | 1.000 | 0.000 | 0.500 |
| euroc | V2_02_medium | 5/5 | 0.025 | 0.022 | 0.017 | 0.022 | 0.017 | 0.103 | 0.012 | 0.102 | 1.000 | 0.945 | 0.945 | 1.000 | 0.000 | 1.000 |
| euroc | V2_03_difficult | 5/5 | 0.186 | 0.215 | 0.181 | 0.215 | 0.176 | 0.280 | 0.061 | 0.140 | 0.997 | 0.842 | 0.802 | 2.000 | 0.000 | 2.000 |
