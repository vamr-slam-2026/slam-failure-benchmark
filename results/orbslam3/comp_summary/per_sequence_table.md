# Refined vs keyframes, per sequence (ORB-SLAM3)

Median over all runs. ratio = sa_ate_refined_nonkf_rmse / sa_ate_kf_rmse (one Sim(3) fitted on the keyframes of the largest map; ~1 or below: non-keyframe poses as accurate as the keyframes). kf_band_at_or_below_upper: share of non-keyframes whose refined error is at most the higher error of their two bracketing keyframes. See eval/POSTPROCESSING.md.

Headline (successful runs): all: median ratio 0.981, within +-20 % 0.72 (n=134); static: median ratio 0.981, within +-20 % 0.72 (n=134); dynamic: median ratio , within +-20 %  (n=0)

| dataset | sequence | dynamic | n_runs | n_successful | ratio_refined_nonkf_vs_kf | share_runs_within_20pct | kf_band_at_or_below_upper | sa_ate_kf_rmse | sa_ate_refined_nonkf_rmse | anch_refined_trans_rmse | excess_median_m | excess_p95_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| bonn | balloon2 | False | 5 | 5 | 1.053 | 0.800 | 0.742 | 0.1953 | 0.1986 | 0.0641 | -0.0005 | 0.0314 |
| bonn | crowd3 | False | 5 | 5 | 0.929 | 0.800 | 0.775 | 0.0587 | 0.0553 | 0.0404 | -0.0039 | 0.0255 |
| bonn | moving_nonobstructing_box | False | 5 | 5 | 1.024 | 1.000 | 0.751 | 0.0162 | 0.0166 | 0.0138 | -0.0010 | 0.0097 |
| bonn | moving_obstructing_box | False | 5 | 4 | 1.163 | 0.800 | 0.859 | 0.3536 | 0.4183 | 0.0382 | -0.0002 | 0.0157 |
| bonn | moving_obstructing_box2 | False | 5 | 4 | 0.792 | 0.400 | 0.786 | 0.1609 | 0.1388 | 0.0833 | -0.0006 | 0.0150 |
| bonn | person_tracking | False | 5 | 2 | 0.915 | 1.000 | 0.832 | 0.1013 | 0.0903 | 0.0221 | -0.0008 | 0.0088 |
| bonn | person_tracking2 | False | 5 | 5 | 0.976 | 1.000 | 0.769 | 0.0299 | 0.0292 | 0.0144 | -0.0004 | 0.0103 |
| bonn | placing_nonobstructing_box | False | 5 | 5 | 1.016 | 0.800 | 0.624 | 0.0167 | 0.0171 | 0.0151 | 0.0005 | 0.0119 |
| bonn | placing_obstructing_box | False | 5 | 5 | 1.038 | 0.800 | 0.861 | 0.1925 | 0.2029 | 0.0154 | -0.0000 | 0.0173 |
| bonn | removing_obstructing_box | False | 5 | 5 | 1.256 | 0.200 | 0.879 | 0.1426 | 0.1769 | 0.0340 | 0.0006 | 0.0575 |
| eth3d | cables_1 | False | 5 | 4 | 1.032 | 1.000 | 0.904 | 0.3979 | 0.4028 | 0.0278 | -0.0006 | 0.0110 |
| eth3d | desk_changing_1 | False | 5 | 2 | 0.955 | 0.800 | 0.933 | 0.7785 | 0.7508 | 0.0177 | -0.0001 | 0.0038 |
| eth3d | mannequin_head | False | 5 | 4 | 1.342 | 0.200 | 0.806 | 0.0309 | 0.0459 | 0.0548 | -0.0008 | 0.0242 |
| eth3d | repetitive | False | 5 | 5 | 0.847 | 1.000 | 0.791 | 0.0166 | 0.0134 | 0.0055 | -0.0001 | 0.0020 |
| euroc | V1_03_difficult | False | 5 | 5 | 0.736 | 0.400 | 0.710 | 0.0426 | 0.0262 | 0.0188 | -0.0002 | 0.0118 |
| euroc | V2_01_easy | False | 4 | 4 | 0.995 | 1.000 | 0.709 | 0.0144 | 0.0142 | 0.0035 | 0.0000 | 0.0026 |
| euroc | V2_02_medium | False | 5 | 5 | 0.868 | 0.800 | 0.750 | 0.0217 | 0.0167 | 0.0125 | -0.0003 | 0.0058 |
| euroc | V2_03_difficult | False | 5 | 5 | 0.761 | 0.400 | 0.837 | 0.2151 | 0.1760 | 0.0615 | -0.0005 | 0.0149 |
| lamaria | R_05_medium | False | 5 | 0 | 0.988 | 1.000 | 0.964 | 16.7121 | 19.1374 | 0.2613 | -0.0004 | 0.0247 |
| tum | fr1_360 | False | 5 | 0 | 0.998 | 1.000 | 0.882 | 0.0958 | 0.0956 | 0.0113 | -0.0006 | 0.0043 |
| tum | fr1_desk | False | 5 | 5 | 0.958 | 1.000 | 0.742 | 0.0171 | 0.0160 | 0.0124 | -0.0006 | 0.0094 |
| tum | fr1_desk2 | False | 5 | 1 | 0.999 | 1.000 | 0.944 | 0.3084 | 0.3081 | 0.0255 | -0.0007 | 0.0062 |
| tum | fr1_floor | False | 5 | 5 | 1.161 | 0.600 | 0.721 | 0.0158 | 0.0200 | 0.0056 | 0.0001 | 0.0038 |
| tum | fr1_room | False | 5 | 1 | 0.969 | 0.800 | 0.799 | 0.1496 | 0.1156 | 0.0294 | -0.0000 | 0.0110 |
| tum | fr1_rpy | False | 5 | 5 | 0.838 | 0.600 | 0.764 | 0.0256 | 0.0203 | 0.0202 | -0.0010 | 0.0128 |
| tum | fr1_teddy | False | 5 | 5 | 0.923 | 1.000 | 0.844 | 0.3477 | 0.3284 | 0.0328 | -0.0007 | 0.0142 |
| tum | fr2_360_hemisphere | False | 5 | 0 | 0.949 | 0.600 | 0.741 | 0.0248 | 0.0232 | 0.0154 | -0.0006 | 0.0151 |
| tum | fr2_360_kidnap | False | 5 | 5 | 0.920 | 0.800 | 0.892 | 0.9217 | 0.8475 | 0.1391 | -0.0002 | 0.0337 |
| tum | fr2_large_no_loop | False | 5 | 1 | 0.993 | 1.000 | 0.650 | 0.0412 | 0.0413 | 0.0247 | 0.0008 | 0.0248 |
| tum | fr2_large_with_loop | False | 5 | 3 | 1.103 | 0.800 | 0.833 | 0.3309 | 0.3428 | 0.0696 | -0.0001 | 0.0291 |
| tum | fr2_metallic_sphere2 | False | 5 | 5 | 0.974 | 0.800 | 0.829 | 0.3948 | 0.3697 | 0.1437 | -0.0005 | 0.0104 |
| tum | fr2_pioneer_360 | False | 5 | 5 | 1.127 | 0.400 | 0.739 | 0.1265 | 0.1512 | 0.1038 | -0.0005 | 0.0181 |
| tum | fr2_pioneer_slam | False | 5 | 5 | 0.890 | 0.600 | 0.729 | 0.2293 | 0.1678 | 0.0683 | -0.0002 | 0.0139 |
| tum | fr3_cabinet | False | 5 | 0 | 0.964 | 0.400 | 0.810 | 0.1301 | 0.1007 | 0.0597 | 0.0001 | 0.0287 |
| uzhfpv | indoor_45_4 | False | 2 | 0 | 1.444 | 0.500 | 0.845 | 0.0178 | 0.0270 | 0.0047 | -0.0000 | 0.0017 |
| uzhfpv | indoor_forward_7 | False | 5 | 4 | 1.152 | 0.600 | 0.789 | 0.0546 | 0.0862 | 0.0735 | 0.0002 | 0.0151 |
| uzhfpv | outdoor_forward_1 | False | 5 | 5 | 1.118 | 0.600 | 0.961 | 12.2625 | 13.7148 | 1.0966 | 0.0005 | 0.0948 |
| uzhfpv | outdoor_forward_3 | False | 5 | 0 | 1.493 | 0.200 | 0.892 | 3.1390 | 4.0107 | 0.2433 | -0.0003 | 0.1754 |
