DPV-SLAM, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, Sim(3), traj_final / traj_kf. Input preparation: undistortion version 1. Online metrics (ate_online_rmse, anch_online_*): DPV-SLAM gauge not corrected for all runs; not comparable with corrected runs.

| dataset | sequence | successful | ate_final_rmse | ate_kf_rmse | coverage_final | coverage_largest_map | maps_final | tracking_lost | loop_closures |
|---|---|---|---|---|---|---|---|---|---|
| euroc | V1_03_difficult | 5/5 | 0.017 | 0.018 | 0.937 | 0.937 | 1.000 | 0.000 | 26.000 |
| euroc | V2_01_easy | 5/5 | 0.023 | 0.024 | 0.955 | 0.955 | 1.000 | 0.000 | 6.000 |
| euroc | V2_02_medium | 5/5 | 0.014 | 0.015 | 0.970 | 0.970 | 1.000 | 0.000 | 20.000 |
| euroc | V2_03_difficult | 5/5 | 0.021 | 0.020 | 0.937 | 0.937 | 1.000 | 0.000 | 26.000 |
| tum | fr1_360 | 5/5 | 0.147 | 0.137 | 1.000 | 1.000 | 1.000 | 0.000 | 5.000 |
| tum | fr1_desk | 5/5 | 0.018 | 0.018 | 0.998 | 0.998 | 1.000 | 0.000 | 4.000 |
| tum | fr1_desk2 | 5/5 | 0.030 | 0.031 | 1.000 | 1.000 | 1.000 | 0.000 | 6.000 |
| tum | fr1_floor | 5/5 | 0.244 | 0.236 | 0.998 | 0.998 | 1.000 | 0.000 | 5.000 |
| tum | fr1_room | 5/5 | 0.396 | 0.400 | 1.000 | 1.000 | 1.000 | 0.000 | 6.000 |
| tum | fr1_rpy | 5/5 | 0.022 | 0.027 | 1.000 | 1.000 | 1.000 | 0.000 | 6.000 |
| tum | fr1_teddy | 5/5 | 0.090 | 0.094 | 0.999 | 0.999 | 1.000 | 0.000 | 5.000 |
| tum | fr2_360_hemisphere | 5/5 | 0.899 | 1.006 | 0.992 | 0.992 | 1.000 | 0.000 | 9.000 |
| tum | fr2_360_kidnap | 5/5 | 1.116 | 1.086 | 0.989 | 0.989 | 1.000 | 0.000 | 0.000 |
| tum | fr2_large_no_loop | 5/5 | 0.244 | 0.218 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| tum | fr2_large_with_loop | 5/5 | 1.160 | 1.109 | 1.000 | 1.000 | 1.000 | 0.000 | 10.000 |
| tum | fr2_metallic_sphere2 | 5/5 | 0.041 | 0.046 | 0.980 | 0.980 | 1.000 | 0.000 | 4.000 |
| tum | fr2_pioneer_360 | 5/5 | 0.024 | 0.019 | 0.968 | 0.968 | 1.000 | 0.000 | 3.000 |
| tum | fr2_pioneer_slam | 5/5 | 0.209 | 0.218 | 0.991 | 0.991 | 1.000 | 0.000 | 11.000 |
| tum | fr3_cabinet | 5/5 | 0.009 | 0.009 | 0.996 | 0.996 | 1.000 | 0.000 | 2.000 |
| tum | fr3_nostructure_notexture_far | 5/5 | 0.025 | 0.021 | 0.949 | 0.949 | 1.000 | 0.000 | 0.000 |
| tum | fr3_structure_notexture_near | 5/5 | 0.013 | 0.013 | 0.990 | 0.990 | 1.000 | 0.000 | 0.000 |
