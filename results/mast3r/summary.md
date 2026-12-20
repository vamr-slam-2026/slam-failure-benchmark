MASt3R-SLAM, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, Sim(3), traj_final / traj_kf. Input preparation: undistortion version 3.

| dataset | sequence | successful | ate_final_rmse | ate_kf_rmse | coverage_final | coverage_largest_map | maps_final | tracking_lost | loop_closures |
|---|---|---|---|---|---|---|---|---|---|
| euroc | V1_03_difficult | 5/5 | 0.038 | 0.031 | 1.000 | 1.000 | 1.000 | 0.000 | 66.000 |
| euroc | V2_01_easy | 5/5 | 0.033 | 0.023 | 1.000 | 1.000 | 1.000 | 0.000 | 16.000 |
| euroc | V2_02_medium | 5/5 | 0.034 | 0.030 | 1.000 | 1.000 | 1.000 | 0.000 | 68.000 |
| euroc | V2_03_difficult | 5/5 | 0.045 | 0.035 | 1.000 | 1.000 | 1.000 | 0.000 | 51.000 |
| lamaria | R_05_medium | 0/5 | nan | nan | 0.000 | 0.000 | 1.000 | 1.000 | 0.000 |
| tum | fr1_360 | 5/5 | 0.051 | 0.046 | 1.000 | 1.000 | 1.000 | 0.000 | 28.000 |
| tum | fr1_desk | 5/5 | 0.026 | 0.016 | 1.000 | 1.000 | 1.000 | 0.000 | 6.000 |
| tum | fr1_desk2 | 5/5 | 0.028 | 0.026 | 1.000 | 1.000 | 1.000 | 0.000 | 12.000 |
| tum | fr1_floor | 5/5 | 0.017 | 0.025 | 1.000 | 1.000 | 1.000 | 0.000 | 16.000 |
| tum | fr1_room | 5/5 | 0.065 | 0.065 | 1.000 | 1.000 | 1.000 | 0.000 | 20.000 |
| tum | fr1_rpy | 5/5 | 0.022 | 0.022 | 1.000 | 1.000 | 1.000 | 0.000 | 16.000 |
| tum | fr1_teddy | 5/5 | 0.042 | 0.042 | 0.996 | 0.996 | 1.000 | 1.000 | 30.000 |
| tum | fr2_360_hemisphere | 5/5 | 0.066 | 0.077 | 1.000 | 1.000 | 1.000 | 0.000 | 49.000 |
| tum | fr2_360_kidnap | 0/5 | nan | nan | nan | nan | nan | nan | nan |
| tum | fr2_large_no_loop | 5/5 | 0.387 | 0.289 | 1.000 | 1.000 | 1.000 | 0.000 | 33.000 |
| tum | fr2_large_with_loop | 5/5 | 0.060 | 0.056 | 1.000 | 1.000 | 1.000 | 0.000 | 59.000 |
| tum | fr2_metallic_sphere2 | 5/5 | 0.033 | 0.018 | 1.000 | 1.000 | 1.000 | 0.000 | 91.000 |
| tum | fr2_pioneer_360 | 5/5 | 0.027 | 0.039 | 1.000 | 1.000 | 1.000 | 0.000 | 24.000 |
| tum | fr2_pioneer_slam | 5/5 | 0.043 | 0.046 | 1.000 | 1.000 | 1.000 | 0.000 | 79.000 |
| tum | fr3_cabinet | 5/5 | 0.013 | 0.014 | 0.999 | 0.999 | 1.000 | 0.000 | 7.000 |
| tum | fr3_nostructure_notexture_far | 5/5 | 0.046 | nan | 1.000 | 1.000 | 1.000 | 0.000 | 3.000 |
| tum | fr3_structure_notexture_near | 5/5 | 0.053 | nan | 1.000 | 1.000 | 1.000 | 0.000 | 1.000 |
