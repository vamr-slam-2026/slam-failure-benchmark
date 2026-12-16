# Refined vs keyframes, per sequence (ORB-SLAM3)

Median over all runs. ratio = sa_ate_refined_nonkf_rmse / sa_ate_kf_rmse (one Sim(3) fitted on the keyframes of the largest map; ~1 or below: non-keyframe poses as accurate as the keyframes). kf_band_at_or_below_upper: share of non-keyframes whose refined error is at most the higher error of their two bracketing keyframes. See eval/POSTPROCESSING.md.

Headline (successful runs): all: median ratio 0.947, within +-20 % 0.79 (n=66); static: median ratio 0.947, within +-20 % 0.79 (n=66); dynamic: median ratio , within +-20 %  (n=0)

| dataset | sequence | dynamic | n_runs | n_successful | ratio_refined_nonkf_vs_kf | share_runs_within_20pct | kf_band_at_or_below_upper | sa_ate_kf_rmse | sa_ate_refined_nonkf_rmse | anch_refined_trans_rmse | excess_median_m | excess_p95_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| euroc | V1_03_difficult | False | 5 | 5 | 1.019 | 1.000 | 0.825 | 0.4947 | 0.5622 | 0.1523 | -0.0003 | 0.0843 |
| euroc | V2_01_easy | False | 5 | 5 | 1.007 | 1.000 | 0.856 | 0.3579 | 0.3432 | 0.0584 | -0.0001 | 0.0104 |
| euroc | V2_02_medium | False | 5 | 5 | 0.806 | 0.400 | 0.800 | 0.1046 | 0.0643 | 0.0265 | -0.0003 | 0.0095 |
| euroc | V2_03_difficult | False | 5 | 5 | 0.760 | 0.400 | 0.846 | 0.7179 | 0.4787 | 0.1700 | -0.0004 | 0.0360 |
| tum | fr1_360 | False | 5 | 1 | 0.954 | 1.000 | 0.838 | 0.0966 | 0.0921 | 0.0331 | -0.0006 | 0.0103 |
| tum | fr1_desk | False | 5 | 5 | 1.051 | 1.000 | 0.713 | 0.0156 | 0.0163 | 0.0126 | -0.0001 | 0.0116 |
| tum | fr1_desk2 | False | 5 | 2 | 0.987 | 1.000 | 0.916 | 0.3445 | 0.3381 | 0.0305 | -0.0003 | 0.0063 |
| tum | fr1_floor | False | 5 | 5 | 1.332 | 0.200 | 0.725 | 0.0149 | 0.0185 | 0.0130 | 0.0000 | 0.0027 |
| tum | fr1_room | False | 5 | 2 | 0.960 | 0.600 | 0.709 | 0.0739 | 0.0538 | 0.0244 | 0.0000 | 0.0166 |
| tum | fr1_rpy | False | 5 | 5 | 0.853 | 1.000 | 0.785 | 0.0268 | 0.0248 | 0.0201 | -0.0011 | 0.0131 |
| tum | fr1_teddy | False | 5 | 5 | 0.921 | 1.000 | 0.857 | 0.3172 | 0.3110 | 0.0332 | -0.0003 | 0.0133 |
| tum | fr2_360_hemisphere | False | 5 | 0 | 0.955 | 0.400 | 0.803 | 0.0680 | 0.0820 | 0.0497 | -0.0009 | 0.0100 |
| tum | fr2_360_kidnap | False | 3 | 3 | 0.950 | 0.667 | 0.862 | 0.5181 | 0.3995 | 0.0617 | -0.0000 | 0.0317 |
| tum | fr2_large_no_loop | False | 5 | 2 | 0.964 | 1.000 | 0.769 | 0.0336 | 0.0324 | 0.0226 | -0.0012 | 0.0149 |
| tum | fr2_large_with_loop | False | 4 | 2 | 0.965 | 0.750 | 0.778 | 0.2512 | 0.2312 | 0.0691 | -0.0000 | 0.0277 |
| tum | fr2_metallic_sphere2 | False | 4 | 4 | 0.853 | 0.750 | 0.808 | 0.1609 | 0.1280 | 0.0159 | -0.0001 | 0.0064 |
| tum | fr2_pioneer_360 | False | 5 | 5 | 0.940 | 1.000 | 0.766 | 0.3263 | 0.2651 | 0.1157 | -0.0001 | 0.0306 |
| tum | fr2_pioneer_slam | False | 5 | 5 | 0.830 | 0.800 | 0.765 | 0.3676 | 0.3039 | 0.1106 | -0.0002 | 0.0187 |
| tum | fr3_cabinet | False | 5 | 0 | 0.900 | 1.000 | 0.825 | 0.1507 | 0.1283 | 0.0331 | -0.0001 | 0.0156 |
