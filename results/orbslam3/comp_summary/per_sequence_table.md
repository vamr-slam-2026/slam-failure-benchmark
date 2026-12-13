# Refined vs keyframes, per sequence (ORB-SLAM3)

Median over successful runs (largest final map covers >= 50 % of the images). ratio = sa_ate_refined_nonkf_rmse / sa_ate_kf_rmse (one Sim(3) fitted on the keyframes of the largest map; ~1 or below: non-keyframe poses as accurate as the keyframes). kf_band_at_or_below_upper: share of non-keyframes whose refined error is at most the higher error of their two bracketing keyframes. See eval/POSTPROCESSING.md.

Headline (successful runs): all: median ratio 0.962, within +-20 % 0.84 (n=222); static: median ratio 0.953, within +-20 % 0.88 (n=178); dynamic: median ratio 0.988, within +-20 % 0.70 (n=44)

| dataset | sequence | dynamic | n_runs | n_successful | ratio_refined_nonkf_vs_kf | share_runs_within_20pct | kf_band_at_or_below_upper | sa_ate_kf_rmse | sa_ate_refined_nonkf_rmse | anch_refined_trans_rmse | excess_median_m | excess_p95_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| euroc | MH_01_easy | False | 5 | 5 | 0.798 | 0.400 | 0.723 | 0.0237 | 0.0199 | 0.0059 | 0.0000 | 0.0041 |
| euroc | MH_02_easy | False | 5 | 5 | 1.011 | 1.000 | 0.725 | 0.0174 | 0.0176 | 0.0072 | -0.0000 | 0.0047 |
| euroc | MH_03_medium | False | 5 | 5 | 0.943 | 1.000 | 0.765 | 0.0307 | 0.0292 | 0.0121 | -0.0003 | 0.0084 |
| euroc | MH_04_difficult | False | 5 | 5 | 1.047 | 1.000 | 0.782 | 0.0875 | 0.0909 | 0.0139 | -0.0002 | 0.0076 |
| euroc | MH_05_difficult | False | 5 | 5 | 0.935 | 1.000 | 0.737 | 0.0519 | 0.0485 | 0.0127 | 0.0001 | 0.0068 |
| euroc | V1_01_easy | False | 5 | 5 | 0.943 | 0.800 | 0.764 | 0.0352 | 0.0331 | 0.0177 | -0.0000 | 0.0037 |
| euroc | V1_02_medium | False | 5 | 5 | 1.033 | 1.000 | 0.723 | 0.0115 | 0.0121 | 0.0102 | -0.0002 | 0.0057 |
| euroc | V1_03_difficult | False | 4 | 4 | 0.902 | 1.000 | 0.741 | 0.2684 | 0.2478 | 0.1208 | -0.0003 | 0.0211 |
| euroc | V2_01_easy | False | 5 | 5 | 1.029 | 1.000 | 0.740 | 0.0149 | 0.0153 | 0.0039 | -0.0001 | 0.0032 |
| euroc | V2_02_medium | False | 4 | 4 | 0.841 | 0.750 | 0.743 | 0.0543 | 0.0369 | 0.0161 | -0.0001 | 0.0067 |
| euroc | V2_03_difficult | False | 5 | 5 | 0.910 | 1.000 | 0.743 | 0.1683 | 0.1483 | 0.0598 | 0.0002 | 0.0155 |
| tum | fr1_360 | False | 5 | 0 |  |  |  |  |  |  |  |  |
| tum | fr1_desk | False | 5 | 5 | 0.844 | 0.600 | 0.757 | 0.0443 | 0.0298 | 0.0131 | -0.0003 | 0.0086 |
| tum | fr1_desk2 | False | 5 | 2 | 1.033 | 1.000 | 0.849 | 0.1950 | 0.2007 | 0.0220 | 0.0001 | 0.0113 |
| tum | fr1_floor | False | 5 | 5 | 1.115 | 0.600 | 0.720 | 0.0154 | 0.0197 | 0.0054 | 0.0001 | 0.0034 |
| tum | fr1_plant | False | 5 | 5 | 0.964 | 1.000 | 0.772 | 0.0822 | 0.0825 | 0.0191 | -0.0003 | 0.0088 |
| tum | fr1_room | False | 5 | 0 |  |  |  |  |  |  |  |  |
| tum | fr1_rpy | False | 5 | 5 | 0.852 | 0.800 | 0.867 | 0.0585 | 0.0507 | 0.0361 | -0.0011 | 0.0155 |
| tum | fr1_teddy | False | 5 | 5 | 0.946 | 1.000 | 0.851 | 0.3019 | 0.2894 | 0.0379 | -0.0002 | 0.0135 |
| tum | fr1_xyz | False | 5 | 5 | 1.062 | 1.000 | 0.680 | 0.0096 | 0.0102 | 0.0113 | -0.0006 | 0.0104 |
| tum | fr2_360_hemisphere | False | 5 | 1 | 0.915 | 1.000 | 0.810 | 0.1576 | 0.1442 | 0.0401 | -0.0007 | 0.0161 |
| tum | fr2_360_kidnap | False | 5 | 5 | 0.934 | 0.800 | 0.884 | 1.3441 | 1.2400 | 0.1258 | 0.0001 | 0.0557 |
| tum | fr2_coke | False | 5 | 5 | 0.977 | 1.000 | 0.763 | 0.1300 | 0.1384 | 0.0603 | -0.0003 | 0.0083 |
| tum | fr2_desk | False | 5 | 5 | 0.938 | 1.000 | 0.710 | 0.0105 | 0.0099 | 0.0045 | 0.0001 | 0.0036 |
| tum | fr2_desk_with_person | True | 5 | 5 | 0.939 | 0.600 | 0.675 | 0.0068 | 0.0064 | 0.0050 | -0.0000 | 0.0036 |
| tum | fr2_dishes | False | 5 | 5 | 0.985 | 0.800 | 0.871 | 0.4005 | 0.3947 | 0.0360 | -0.0001 | 0.0165 |
| tum | fr2_flowerbouquet | False | 5 | 5 | 1.001 | 1.000 | 0.905 | 0.7522 | 0.7491 | 0.0594 | -0.0003 | 0.0043 |
| tum | fr2_flowerbouquet_brownbackground | False | 5 | 5 | 1.007 | 1.000 | 0.920 | 0.8073 | 0.7981 | 0.0706 | -0.0002 | 0.0124 |
| tum | fr2_large_no_loop | False | 5 | 0 |  |  |  |  |  |  |  |  |
| tum | fr2_large_with_loop | False | 4 | 1 | 2.422 | 0.000 | 0.747 | 0.0726 | 0.1759 | 0.1770 | -0.0019 | 0.1631 |
| tum | fr2_metallic_sphere | False | 5 | 5 | 1.028 | 0.800 | 0.794 | 0.4080 | 0.4050 | 0.1315 | -0.0003 | 0.0128 |
| tum | fr2_metallic_sphere2 | False | 5 | 5 | 0.807 | 0.800 | 0.770 | 0.1446 | 0.1161 | 0.0173 | -0.0001 | 0.0070 |
| tum | fr2_pioneer_360 | False | 5 | 5 | 1.031 | 0.600 | 0.714 | 0.1484 | 0.1950 | 0.1245 | -0.0004 | 0.0411 |
| tum | fr2_pioneer_slam | False | 5 | 2 | 0.918 | 1.000 | 0.715 | 0.2564 | 0.2336 | 0.1146 | 0.0001 | 0.0585 |
| tum | fr2_pioneer_slam2 | False | 5 | 1 | 0.877 | 1.000 | 0.791 | 0.3482 | 0.3052 | 0.0727 | 0.0002 | 0.0154 |
| tum | fr2_pioneer_slam3 | False | 5 | 1 | 0.772 | 0.000 | 0.854 | 0.6891 | 0.5322 | 0.0552 | -0.0003 | 0.0057 |
| tum | fr2_rpy | False | 5 | 5 | 0.709 | 0.200 | 0.821 | 0.0160 | 0.0107 | 0.0060 | -0.0006 | 0.0022 |
| tum | fr2_xyz | False | 5 | 5 | 0.915 | 1.000 | 0.742 | 0.0025 | 0.0022 | 0.0042 | -0.0002 | 0.0015 |
| tum | fr3_cabinet | False | 5 | 0 |  |  |  |  |  |  |  |  |
| tum | fr3_large_cabinet | False | 5 | 2 | 1.038 | 1.000 | 0.831 | 0.7485 | 0.7969 | 0.0293 | 0.0001 | 0.0173 |
| tum | fr3_long_office_household | False | 5 | 5 | 0.964 | 1.000 | 0.722 | 0.0162 | 0.0153 | 0.0058 | -0.0001 | 0.0049 |
| tum | fr3_nostructure_texture_far | False | 5 | 5 | 0.857 | 1.000 | 0.874 | 0.4922 | 0.4149 | 0.0975 | 0.0010 | 0.0294 |
| tum | fr3_nostructure_texture_near_withloop | False | 5 | 5 | 1.015 | 1.000 | 0.640 | 0.0125 | 0.0123 | 0.0102 | 0.0002 | 0.0088 |
| tum | fr3_sitting_halfsphere | True | 5 | 5 | 0.924 | 1.000 | 0.894 | 0.1933 | 0.1786 | 0.0561 | -0.0004 | 0.0083 |
| tum | fr3_sitting_rpy | True | 5 | 5 | 1.480 | 0.400 | 0.730 | 0.0326 | 0.0489 | 0.0452 | -0.0005 | 0.0345 |
| tum | fr3_sitting_static | True | 5 | 5 | 0.978 | 0.600 | 0.662 | 0.0093 | 0.0091 | 0.0098 | 0.0005 | 0.0081 |
| tum | fr3_sitting_xyz | True | 5 | 5 | 1.047 | 1.000 | 0.661 | 0.0085 | 0.0089 | 0.0108 | 0.0001 | 0.0076 |
| tum | fr3_structure_texture_far | False | 5 | 5 | 1.059 | 1.000 | 0.699 | 0.0090 | 0.0095 | 0.0128 | -0.0004 | 0.0080 |
| tum | fr3_structure_texture_near | False | 5 | 5 | 0.999 | 1.000 | 0.697 | 0.0128 | 0.0121 | 0.0086 | -0.0002 | 0.0066 |
| tum | fr3_teddy | False | 5 | 5 | 0.876 | 1.000 | 0.695 | 0.0128 | 0.0112 | 0.0086 | -0.0001 | 0.0062 |
| tum | fr3_walking_halfsphere | True | 5 | 5 | 1.514 | 0.200 | 0.724 | 0.0180 | 0.0361 | 0.0300 | -0.0007 | 0.0163 |
| tum | fr3_walking_rpy | True | 5 | 4 | 0.943 | 0.750 | 0.792 | 0.0657 | 0.0682 | 0.0535 | -0.0024 | 0.0440 |
| tum | fr3_walking_static | True | 5 | 5 | 1.022 | 1.000 | 0.687 | 0.0164 | 0.0180 | 0.0125 | -0.0003 | 0.0113 |
| tum | fr3_walking_xyz | True | 5 | 5 | 1.112 | 0.800 | 0.698 | 0.0119 | 0.0129 | 0.0150 | 0.0000 | 0.0113 |
