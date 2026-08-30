# KKFWP permutation benchmark

All hyperparameters were selected on validation seeds 1709 and 3413 at horizon 16,384,
then frozen for five disjoint test seeds. Each permutation is
`a v^T - b [W^T c]^T` with `a,b,c in {k,k1}`. Evaluation is before writing.

## Selected configurations

| Method | Validation MSE | Configuration |
|---|---:|---|
| s3 | 0.822891 | `s3__eta-0.4__long-16384__ratio-0.25` |
| wk1_ek1_qk | 0.908071 | `wk1_ek1_qk__eta-0.2__trace-0.2__hl-16384` |
| wk1_ek1_qk1 | 0.916961 | `wk1_ek1_qk1__eta-0.1__trace-0.2__hl-16384` |
| wk1_ek_qk | 0.894499 | `wk1_ek_qk__eta-0.2__trace-0.2__hl-16384` |
| wk1_ek_qk1 | 0.909286 | `wk1_ek_qk1__eta-0.2__trace-0.2__hl-16384` |
| wk_ek1_qk | 0.912203 | `wk_ek1_qk__eta-0.1__trace-0.2__hl-16384` |
| wk_ek1_qk1 | 0.630186 | `wk_ek1_qk1__eta-1__trace-0.95__hl-16384` |
| wk_ek_qk | 0.894190 | `wk_ek_qk__eta-0.2__trace-0__hl-16384` |
| wk_ek_qk1 | 0.912669 | `wk_ek_qk1__eta-0.1__trace-0.2__hl-16384` |

## Test summary

### Horizon 4,096

| Environment | Method | MSE mean | SD | Stable seeds |
|---|---|---:|---:|---:|
| smooth_static | wk_ek1_qk1 | 0.129038 | 0.019745 | 5/5 |
| smooth_static | s3 | 0.532501 | 0.036739 | 5/5 |
| smooth_static | wk_ek_qk | 0.651707 | 0.024699 | 5/5 |
| smooth_static | wk1_ek_qk | 0.683365 | 0.031165 | 5/5 |
| smooth_static | wk1_ek1_qk | 0.688759 | 0.031105 | 5/5 |
| smooth_static | wk1_ek_qk1 | 0.694805 | 0.032819 | 5/5 |
| smooth_static | wk_ek1_qk | 0.747827 | 0.018400 | 5/5 |
| smooth_static | wk_ek_qk1 | 0.750490 | 0.019666 | 5/5 |
| smooth_static | wk1_ek1_qk1 | 0.769352 | 0.022777 | 5/5 |
| smooth_drift | wk_ek1_qk1 | 0.126201 | 0.014358 | 5/5 |
| smooth_drift | s3 | 0.541409 | 0.035603 | 5/5 |
| smooth_drift | wk_ek_qk | 0.667129 | 0.034446 | 5/5 |
| smooth_drift | wk1_ek_qk | 0.701304 | 0.038852 | 5/5 |
| smooth_drift | wk1_ek1_qk | 0.706597 | 0.039193 | 5/5 |
| smooth_drift | wk1_ek_qk1 | 0.713207 | 0.039985 | 5/5 |
| smooth_drift | wk_ek1_qk | 0.764092 | 0.033290 | 5/5 |
| smooth_drift | wk_ek_qk1 | 0.766792 | 0.033723 | 5/5 |
| smooth_drift | wk1_ek1_qk1 | 0.787095 | 0.035879 | 5/5 |
| mixed_static | wk_ek1_qk1 | 0.783157 | 0.081409 | 5/5 |
| mixed_static | s3 | 0.956576 | 0.036658 | 5/5 |
| mixed_static | wk_ek_qk1 | 0.997610 | 0.020261 | 5/5 |
| mixed_static | wk_ek1_qk | 0.998200 | 0.020187 | 5/5 |
| mixed_static | wk1_ek1_qk1 | 1.001331 | 0.019598 | 5/5 |
| mixed_static | wk1_ek_qk | 1.002584 | 0.026853 | 5/5 |
| mixed_static | wk_ek_qk | 1.008269 | 0.030230 | 5/5 |
| mixed_static | wk1_ek_qk1 | 1.020634 | 0.027359 | 5/5 |
| mixed_static | wk1_ek1_qk | 1.022277 | 0.027523 | 5/5 |
| mixed_drift | wk_ek1_qk1 | 0.748437 | 0.137308 | 5/5 |
| mixed_drift | s3 | 0.930371 | 0.084888 | 5/5 |
| mixed_drift | wk_ek_qk1 | 0.970379 | 0.070508 | 5/5 |
| mixed_drift | wk_ek1_qk | 0.970967 | 0.070979 | 5/5 |
| mixed_drift | wk1_ek1_qk1 | 0.975856 | 0.068050 | 5/5 |
| mixed_drift | wk1_ek_qk | 0.977919 | 0.075183 | 5/5 |
| mixed_drift | wk_ek_qk | 0.979949 | 0.082777 | 5/5 |
| mixed_drift | wk1_ek_qk1 | 0.995271 | 0.076020 | 5/5 |
| mixed_drift | wk1_ek1_qk | 0.996625 | 0.077218 | 5/5 |
| jump_static | wk_ek1_qk1 | 1.034024 | 0.024106 | 5/5 |
| jump_static | wk1_ek1_qk1 | 1.036455 | 0.006895 | 5/5 |
| jump_static | s3 | 1.037394 | 0.007980 | 5/5 |
| jump_static | wk_ek_qk1 | 1.046582 | 0.006944 | 5/5 |
| jump_static | wk_ek1_qk | 1.047096 | 0.007043 | 5/5 |
| jump_static | wk1_ek_qk | 1.051160 | 0.008220 | 5/5 |
| jump_static | wk1_ek_qk1 | 1.069681 | 0.008538 | 5/5 |
| jump_static | wk1_ek1_qk | 1.070481 | 0.009076 | 5/5 |
| jump_static | wk_ek_qk | 1.081763 | 0.009505 | 5/5 |
| jump_drift | wk1_ek1_qk1 | 1.023365 | 0.029676 | 5/5 |
| jump_drift | s3 | 1.026239 | 0.025937 | 5/5 |
| jump_drift | wk_ek_qk1 | 1.032631 | 0.029825 | 5/5 |
| jump_drift | wk_ek1_qk | 1.032933 | 0.029631 | 5/5 |
| jump_drift | wk_ek1_qk1 | 1.035832 | 0.031555 | 5/5 |
| jump_drift | wk1_ek_qk | 1.038799 | 0.029268 | 5/5 |
| jump_drift | wk1_ek_qk1 | 1.056648 | 0.030610 | 5/5 |
| jump_drift | wk1_ek1_qk | 1.057095 | 0.030720 | 5/5 |
| jump_drift | wk_ek_qk | 1.066990 | 0.031750 | 5/5 |

### Horizon 16,384

| Environment | Method | MSE mean | SD | Stable seeds |
|---|---|---:|---:|---:|
| smooth_static | wk_ek1_qk1 | 0.129777 | 0.017678 | 5/5 |
| smooth_static | s3 | 0.563412 | 0.066950 | 5/5 |
| smooth_static | wk_ek_qk | 0.687257 | 0.062392 | 5/5 |
| smooth_static | wk1_ek_qk | 0.721048 | 0.070032 | 5/5 |
| smooth_static | wk1_ek1_qk | 0.726575 | 0.070735 | 5/5 |
| smooth_static | wk1_ek_qk1 | 0.732251 | 0.070881 | 5/5 |
| smooth_static | wk_ek1_qk | 0.780224 | 0.055042 | 5/5 |
| smooth_static | wk_ek_qk1 | 0.782632 | 0.055013 | 5/5 |
| smooth_static | wk1_ek1_qk1 | 0.802803 | 0.059114 | 5/5 |
| smooth_drift | wk_ek1_qk1 | 0.127548 | 0.012128 | 5/5 |
| smooth_drift | s3 | 0.570975 | 0.061501 | 5/5 |
| smooth_drift | wk_ek_qk | 0.692237 | 0.053845 | 5/5 |
| smooth_drift | wk1_ek_qk | 0.727211 | 0.060176 | 5/5 |
| smooth_drift | wk1_ek1_qk | 0.732939 | 0.060845 | 5/5 |
| smooth_drift | wk1_ek_qk1 | 0.738075 | 0.060809 | 5/5 |
| smooth_drift | wk_ek1_qk | 0.782438 | 0.039966 | 5/5 |
| smooth_drift | wk_ek_qk1 | 0.784578 | 0.039941 | 5/5 |
| smooth_drift | wk1_ek1_qk1 | 0.805515 | 0.043215 | 5/5 |
| mixed_static | wk_ek1_qk1 | 0.781252 | 0.078643 | 5/5 |
| mixed_static | s3 | 0.965184 | 0.042071 | 5/5 |
| mixed_static | wk_ek_qk1 | 1.008053 | 0.022061 | 5/5 |
| mixed_static | wk_ek1_qk | 1.008926 | 0.022218 | 5/5 |
| mixed_static | wk1_ek1_qk1 | 1.012914 | 0.021682 | 5/5 |
| mixed_static | wk1_ek_qk | 1.017146 | 0.033505 | 5/5 |
| mixed_static | wk_ek_qk | 1.021142 | 0.035964 | 5/5 |
| mixed_static | wk1_ek_qk1 | 1.034938 | 0.033301 | 5/5 |
| mixed_static | wk1_ek1_qk | 1.037125 | 0.034126 | 5/5 |
| mixed_drift | wk_ek1_qk1 | 0.751697 | 0.136921 | 5/5 |
| mixed_drift | s3 | 0.942858 | 0.083374 | 5/5 |
| mixed_drift | wk_ek_qk1 | 0.983235 | 0.068700 | 5/5 |
| mixed_drift | wk_ek1_qk | 0.983933 | 0.069109 | 5/5 |
| mixed_drift | wk1_ek1_qk1 | 0.988413 | 0.067041 | 5/5 |
| mixed_drift | wk1_ek_qk | 0.993141 | 0.074901 | 5/5 |
| mixed_drift | wk_ek_qk | 0.995797 | 0.081259 | 5/5 |
| mixed_drift | wk1_ek_qk1 | 1.010537 | 0.075818 | 5/5 |
| mixed_drift | wk1_ek1_qk | 1.012333 | 0.077009 | 5/5 |
| jump_static | wk_ek1_qk1 | 1.038125 | 0.022802 | 5/5 |
| jump_static | wk1_ek1_qk1 | 1.038245 | 0.007540 | 5/5 |
| jump_static | s3 | 1.039046 | 0.006224 | 5/5 |
| jump_static | wk_ek_qk1 | 1.048422 | 0.007278 | 5/5 |
| jump_static | wk_ek1_qk | 1.048570 | 0.007333 | 5/5 |
| jump_static | wk1_ek_qk | 1.055250 | 0.007436 | 5/5 |
| jump_static | wk1_ek_qk1 | 1.073586 | 0.008189 | 5/5 |
| jump_static | wk1_ek1_qk | 1.073826 | 0.008362 | 5/5 |
| jump_static | wk_ek_qk | 1.085326 | 0.008205 | 5/5 |
| jump_drift | wk1_ek1_qk1 | 1.024658 | 0.026578 | 5/5 |
| jump_drift | s3 | 1.026521 | 0.023712 | 5/5 |
| jump_drift | wk_ek1_qk1 | 1.032997 | 0.032987 | 5/5 |
| jump_drift | wk_ek_qk1 | 1.034153 | 0.026047 | 5/5 |
| jump_drift | wk_ek1_qk | 1.034403 | 0.026065 | 5/5 |
| jump_drift | wk1_ek_qk | 1.041486 | 0.027321 | 5/5 |
| jump_drift | wk1_ek_qk1 | 1.059180 | 0.028305 | 5/5 |
| jump_drift | wk1_ek1_qk | 1.059688 | 0.028597 | 5/5 |
| jump_drift | wk_ek_qk | 1.069645 | 0.028876 | 5/5 |

### Horizon 65,536

| Environment | Method | MSE mean | SD | Stable seeds |
|---|---|---:|---:|---:|
| smooth_static | wk_ek1_qk1 | 0.131240 | 0.018567 | 5/5 |
| smooth_static | s3 | 0.581322 | 0.074504 | 5/5 |
| smooth_static | wk_ek_qk | 0.705840 | 0.066883 | 5/5 |
| smooth_static | wk1_ek_qk | 0.740447 | 0.075204 | 5/5 |
| smooth_static | wk1_ek1_qk | 0.746181 | 0.075742 | 5/5 |
| smooth_static | wk1_ek_qk1 | 0.751138 | 0.076076 | 5/5 |
| smooth_static | wk_ek1_qk | 0.795352 | 0.055516 | 5/5 |
| smooth_static | wk_ek_qk1 | 0.797334 | 0.055713 | 5/5 |
| smooth_static | wk1_ek1_qk1 | 0.817796 | 0.060038 | 5/5 |
| smooth_drift | wk_ek1_qk1 | 0.128339 | 0.008765 | 5/5 |
| smooth_drift | s3 | 0.574691 | 0.058901 | 5/5 |
| smooth_drift | wk_ek_qk | 0.699122 | 0.048211 | 5/5 |
| smooth_drift | wk1_ek_qk | 0.734641 | 0.053822 | 5/5 |
| smooth_drift | wk1_ek1_qk | 0.740135 | 0.054751 | 5/5 |
| smooth_drift | wk1_ek_qk1 | 0.745993 | 0.054389 | 5/5 |
| smooth_drift | wk_ek1_qk | 0.792237 | 0.034396 | 5/5 |
| smooth_drift | wk_ek_qk1 | 0.794650 | 0.034340 | 5/5 |
| smooth_drift | wk1_ek1_qk1 | 0.815787 | 0.037413 | 5/5 |
| mixed_static | wk_ek1_qk1 | 0.783718 | 0.076867 | 5/5 |
| mixed_static | s3 | 0.971651 | 0.036021 | 5/5 |
| mixed_static | wk_ek_qk1 | 1.011889 | 0.019981 | 5/5 |
| mixed_static | wk_ek1_qk | 1.012755 | 0.020252 | 5/5 |
| mixed_static | wk1_ek1_qk1 | 1.016258 | 0.019423 | 5/5 |
| mixed_static | wk1_ek_qk | 1.024169 | 0.028376 | 5/5 |
| mixed_static | wk_ek_qk | 1.028495 | 0.031439 | 5/5 |
| mixed_static | wk1_ek_qk1 | 1.041386 | 0.028604 | 5/5 |
| mixed_static | wk1_ek1_qk | 1.043614 | 0.029503 | 5/5 |
| mixed_drift | wk_ek1_qk1 | 0.757199 | 0.134833 | 5/5 |
| mixed_drift | s3 | 0.952671 | 0.071876 | 5/5 |
| mixed_drift | wk_ek_qk1 | 0.993454 | 0.055066 | 5/5 |
| mixed_drift | wk_ek1_qk | 0.994302 | 0.055174 | 5/5 |
| mixed_drift | wk1_ek1_qk1 | 0.998094 | 0.052693 | 5/5 |
| mixed_drift | wk1_ek_qk | 1.004811 | 0.062045 | 5/5 |
| mixed_drift | wk_ek_qk | 1.008352 | 0.068625 | 5/5 |
| mixed_drift | wk1_ek_qk1 | 1.021810 | 0.062515 | 5/5 |
| mixed_drift | wk1_ek1_qk | 1.023923 | 0.063189 | 5/5 |
| jump_static | wk1_ek1_qk1 | 1.038663 | 0.006113 | 5/5 |
| jump_static | wk_ek1_qk1 | 1.038705 | 0.023571 | 5/5 |
| jump_static | s3 | 1.041080 | 0.006072 | 5/5 |
| jump_static | wk_ek_qk1 | 1.049114 | 0.005916 | 5/5 |
| jump_static | wk_ek1_qk | 1.049343 | 0.005942 | 5/5 |
| jump_static | wk1_ek_qk | 1.057304 | 0.007048 | 5/5 |
| jump_static | wk1_ek_qk1 | 1.075172 | 0.007279 | 5/5 |
| jump_static | wk1_ek1_qk | 1.075589 | 0.007467 | 5/5 |
| jump_static | wk_ek_qk | 1.087763 | 0.007518 | 5/5 |
| jump_drift | wk1_ek1_qk1 | 1.028033 | 0.018701 | 5/5 |
| jump_drift | s3 | 1.030481 | 0.015633 | 5/5 |
| jump_drift | wk_ek1_qk1 | 1.033772 | 0.033217 | 5/5 |
| jump_drift | wk_ek_qk1 | 1.037544 | 0.018222 | 5/5 |
| jump_drift | wk_ek1_qk | 1.037864 | 0.018259 | 5/5 |
| jump_drift | wk1_ek_qk | 1.046288 | 0.019267 | 5/5 |
| jump_drift | wk1_ek_qk1 | 1.063849 | 0.020059 | 5/5 |
| jump_drift | wk1_ek1_qk | 1.064404 | 0.020391 | 5/5 |
| jump_drift | wk_ek_qk | 1.074649 | 0.020386 | 5/5 |

### Horizon 262,144

| Environment | Method | MSE mean | SD | Stable seeds |
|---|---|---:|---:|---:|
| smooth_static | wk_ek1_qk1 | 0.132463 | 0.019581 | 5/5 |
| smooth_static | s3 | 0.589483 | 0.071435 | 5/5 |
| smooth_static | wk_ek_qk | 0.714352 | 0.061981 | 5/5 |
| smooth_static | wk1_ek_qk | 0.749290 | 0.070135 | 5/5 |
| smooth_static | wk1_ek1_qk | 0.755046 | 0.070809 | 5/5 |
| smooth_static | wk1_ek_qk1 | 0.759933 | 0.070815 | 5/5 |
| smooth_static | wk_ek1_qk | 0.803260 | 0.049945 | 5/5 |
| smooth_static | wk_ek_qk1 | 0.805244 | 0.049947 | 5/5 |
| smooth_static | wk1_ek1_qk1 | 0.825932 | 0.054122 | 5/5 |
| smooth_drift | wk_ek1_qk1 | 0.123960 | 0.016933 | 5/5 |
| smooth_drift | s3 | 0.587883 | 0.078937 | 5/5 |
| smooth_drift | wk_ek_qk | 0.713858 | 0.070316 | 5/5 |
| smooth_drift | wk1_ek_qk | 0.750747 | 0.074304 | 5/5 |
| smooth_drift | wk1_ek1_qk | 0.756249 | 0.075573 | 5/5 |
| smooth_drift | wk1_ek_qk1 | 0.761898 | 0.074163 | 5/5 |
| smooth_drift | wk_ek1_qk | 0.805091 | 0.052702 | 5/5 |
| smooth_drift | wk_ek_qk1 | 0.807357 | 0.052146 | 5/5 |
| smooth_drift | wk1_ek1_qk1 | 0.829181 | 0.054098 | 5/5 |
| mixed_static | wk_ek1_qk1 | 0.786383 | 0.076750 | 5/5 |
| mixed_static | s3 | 0.977447 | 0.034893 | 5/5 |
| mixed_static | wk_ek_qk1 | 1.016406 | 0.018747 | 5/5 |
| mixed_static | wk_ek1_qk | 1.017299 | 0.018989 | 5/5 |
| mixed_static | wk1_ek1_qk1 | 1.020830 | 0.018228 | 5/5 |
| mixed_static | wk1_ek_qk | 1.031039 | 0.027058 | 5/5 |
| mixed_static | wk_ek_qk | 1.035256 | 0.029923 | 5/5 |
| mixed_static | wk1_ek_qk1 | 1.047952 | 0.027289 | 5/5 |
| mixed_static | wk1_ek1_qk | 1.050410 | 0.028071 | 5/5 |
| mixed_drift | wk_ek1_qk1 | 0.763447 | 0.128374 | 5/5 |
| mixed_drift | s3 | 0.970070 | 0.043287 | 5/5 |
| mixed_drift | wk_ek_qk1 | 1.011804 | 0.022062 | 5/5 |
| mixed_drift | wk_ek1_qk | 1.012625 | 0.022243 | 5/5 |
| mixed_drift | wk1_ek1_qk1 | 1.016430 | 0.019399 | 5/5 |
| mixed_drift | wk1_ek_qk | 1.024724 | 0.029542 | 5/5 |
| mixed_drift | wk_ek_qk | 1.028398 | 0.036005 | 5/5 |
| mixed_drift | wk1_ek_qk1 | 1.041933 | 0.029479 | 5/5 |
| mixed_drift | wk1_ek1_qk | 1.044142 | 0.030019 | 5/5 |
| jump_static | wk_ek1_qk1 | 1.039049 | 0.022908 | 5/5 |
| jump_static | wk1_ek1_qk1 | 1.040461 | 0.005900 | 5/5 |
| jump_static | s3 | 1.042694 | 0.005436 | 5/5 |
| jump_static | wk_ek_qk1 | 1.050850 | 0.005875 | 5/5 |
| jump_static | wk_ek1_qk | 1.051094 | 0.005899 | 5/5 |
| jump_static | wk1_ek_qk | 1.059632 | 0.006421 | 5/5 |
| jump_static | wk1_ek_qk1 | 1.077440 | 0.006682 | 5/5 |
| jump_static | wk1_ek1_qk | 1.077934 | 0.006809 | 5/5 |
| jump_static | wk_ek_qk | 1.090161 | 0.007088 | 5/5 |
| jump_drift | wk1_ek1_qk1 | 1.031425 | 0.012550 | 5/5 |
| jump_drift | wk_ek1_qk1 | 1.033654 | 0.031041 | 5/5 |
| jump_drift | s3 | 1.035337 | 0.012149 | 5/5 |
| jump_drift | wk_ek_qk1 | 1.041662 | 0.012712 | 5/5 |
| jump_drift | wk_ek1_qk | 1.041941 | 0.012738 | 5/5 |
| jump_drift | wk1_ek_qk | 1.050586 | 0.013617 | 5/5 |
| jump_drift | wk1_ek_qk1 | 1.067998 | 0.013983 | 5/5 |
| jump_drift | wk1_ek1_qk | 1.068484 | 0.014209 | 5/5 |
| jump_drift | wk_ek_qk | 1.080044 | 0.015111 | 5/5 |

## Interpretation guardrails

- `k1` is the one-step, time-decayed lagged key used by the current prototype; it is not a recursive eligibility trace.
- A method with fewer than five stable seeds is not a viable main method even if its finite runs are accurate.
- The same stream prefixes provide the four horizons, so horizon comparisons are paired but not independent.
- This benchmark tests streaming function recall on randomized routes; it is not a language-model result.
