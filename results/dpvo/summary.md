DPV-SLAM, median over runs (ATE/RPE/scale over successful runs only). ATE: largest final map, Sim(3), traj_final / traj_kf. Input preparation: undistortion version 2.

| dataset | sequence | successful | ate_final_rmse | ate_kf_rmse | coverage_final | coverage_largest_map | maps_final | tracking_lost | loop_closures |
|---|---|---|---|---|---|---|---|---|---|
| euroc | V1_03_difficult | 5/5 | 0.015 | 0.016 | 0.937 | 0.937 | 1.000 | 0.000 | 29.000 |
| euroc | V2_01_easy | 5/5 | 0.021 | 0.021 | 0.956 | 0.956 | 1.000 | 0.000 | 6.000 |
| euroc | V2_02_medium | 5/5 | 0.013 | 0.014 | 0.970 | 0.970 | 1.000 | 0.000 | 22.000 |
| euroc | V2_03_difficult | 5/5 | 0.022 | 0.022 | 0.939 | 0.939 | 1.000 | 0.000 | 28.000 |
| tum | fr1_360 | 5/5 | 0.151 | 0.141 | 1.000 | 1.000 | 1.000 | 0.000 | 4.000 |
| tum | fr1_desk | 5/5 | 0.017 | 0.018 | 0.998 | 0.998 | 1.000 | 0.000 | 4.000 |
| tum | fr1_desk2 | 5/5 | 0.027 | 0.030 | 1.000 | 1.000 | 1.000 | 0.000 | 7.000 |
| tum | fr1_floor | 5/5 | 0.137 | 0.153 | 0.998 | 0.998 | 1.000 | 0.000 | 4.000 |
| tum | fr1_room | 5/5 | 0.435 | 0.440 | 1.000 | 1.000 | 1.000 | 0.000 | 7.000 |
| tum | fr1_rpy | 5/5 | 0.024 | 0.029 | 1.000 | 1.000 | 1.000 | 0.000 | 6.000 |
| tum | fr1_teddy | 5/5 | 0.077 | 0.079 | 0.997 | 0.997 | 1.000 | 0.000 | 5.000 |
| tum | fr2_360_hemisphere | 5/5 | 0.898 | 0.961 | 0.992 | 0.992 | 1.000 | 0.000 | 9.000 |
| tum | fr2_360_kidnap | 5/5 | 1.135 | 1.117 | 0.989 | 0.989 | 1.000 | 0.000 | 0.000 |
| tum | fr2_large_no_loop | 5/5 | 0.295 | 0.260 | 1.000 | 1.000 | 1.000 | 0.000 | 0.000 |
| tum | fr2_large_with_loop | 5/5 | 1.229 | 1.165 | 1.000 | 1.000 | 1.000 | 0.000 | 9.000 |
| tum | fr2_metallic_sphere2 | 5/5 | 0.053 | 0.055 | 0.977 | 0.977 | 1.000 | 0.000 | 4.000 |
| tum | fr2_pioneer_360 | 5/5 | 0.025 | 0.022 | 0.968 | 0.968 | 1.000 | 0.000 | 3.000 |
| tum | fr2_pioneer_slam | 5/5 | 0.262 | 0.270 | 0.991 | 0.991 | 1.000 | 0.000 | 11.000 |
| tum | fr3_cabinet | 5/5 | 0.012 | 0.012 | 0.996 | 0.996 | 1.000 | 0.000 | 2.000 |
| tum | fr3_nostructure_notexture_far | 5/5 | 0.025 | 0.022 | 0.949 | 0.949 | 1.000 | 0.000 | 0.000 |
| tum | fr3_structure_notexture_near | 5/5 | 0.010 | 0.010 | 0.990 | 0.990 | 1.000 | 0.000 | 0.000 |
