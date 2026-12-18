# Refined vs keyframes, per sequence (ORB-SLAM3)

Median over all runs. ratio = sa_ate_refined_nonkf_rmse / sa_ate_kf_rmse (one Sim(3) fitted on the keyframes of the largest map; ~1 or below: non-keyframe poses as accurate as the keyframes). kf_band_at_or_below_upper: share of non-keyframes whose refined error is at most the higher error of their two bracketing keyframes. See eval/POSTPROCESSING.md.

Headline (successful runs): all: median ratio 0.868, within +-20 % 0.63 (n=19); static: median ratio 0.868, within +-20 % 0.63 (n=19); dynamic: median ratio , within +-20 %  (n=0)

| dataset | sequence | dynamic | n_runs | n_successful | ratio_refined_nonkf_vs_kf | share_runs_within_20pct | kf_band_at_or_below_upper | sa_ate_kf_rmse | sa_ate_refined_nonkf_rmse | anch_refined_trans_rmse | excess_median_m | excess_p95_m |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| euroc | V1_03_difficult | False | 5 | 5 | 0.736 | 0.400 | 0.710 | 0.0426 | 0.0262 | 0.0188 | -0.0002 | 0.0118 |
| euroc | V2_01_easy | False | 4 | 4 | 0.995 | 1.000 | 0.709 | 0.0144 | 0.0142 | 0.0035 | 0.0000 | 0.0026 |
| euroc | V2_02_medium | False | 5 | 5 | 0.868 | 0.800 | 0.750 | 0.0217 | 0.0167 | 0.0125 | -0.0003 | 0.0058 |
| euroc | V2_03_difficult | False | 5 | 5 | 0.761 | 0.400 | 0.837 | 0.2151 | 0.1760 | 0.0615 | -0.0005 | 0.0149 |
