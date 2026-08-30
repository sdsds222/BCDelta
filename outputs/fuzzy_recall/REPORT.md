# Corrected fuzzy-recall permutation benchmark

Every environment uses the S3 objective: pre-write recall of the Gaussian-weighted
latest historical observations around the current coordinate. Current clean field
prediction is never used as the target.

## Selected configurations

| Method | Validation MSE | Config |
|---|---:|---|
| s3 | 0.305179 | `s3__eta-0.05__long-65536__ratio-0.5` |
| wk1_ek1_qk | 0.322761 | `wk1_ek1_qk__eta-0.05__trace-0.2__hl-65536` |
| wk1_ek1_qk1 | 0.325685 | `wk1_ek1_qk1__eta-0.05__trace-0.2__hl-65536` |
| wk1_ek_qk | 0.319283 | `wk1_ek_qk__eta-0.05__trace-0.2__hl-1e+30` |
| wk1_ek_qk1 | 0.323137 | `wk1_ek_qk1__eta-0.05__trace-0.2__hl-65536` |
| wk_ek1_qk | 0.325942 | `wk_ek1_qk__eta-0.05__trace-0.2__hl-16384` |
| wk_ek1_qk1 | 0.319270 | `wk_ek1_qk1__eta-0.05__trace-0.95__hl-1e+30` |
| wk_ek_qk | 0.320918 | `wk_ek_qk__eta-0.05__trace-0__hl-65536` |
| wk_ek_qk1 | 0.326053 | `wk_ek_qk1__eta-0.05__trace-0.2__hl-16384` |

## 262K ranking

### simple_static

| Rank | Method | MSE | Stable |
|---:|---|---:|---:|
| 1 | s3_official | 0.281274 | 5/5 |
| 2 | s3_tuned | 0.293309 | 5/5 |
| 3 | wk_ek1_qk1 | 0.295249 | 5/5 |
| 4 | delta_official | 0.297060 | 5/5 |
| 5 | wk_ek_qk | 0.297186 | 5/5 |
| 6 | wk1_ek_qk | 0.299270 | 5/5 |
| 7 | wk1_ek1_qk | 0.300571 | 5/5 |
| 8 | wk1_ek_qk1 | 0.301049 | 5/5 |
| 9 | wk1_ek1_qk1 | 0.301448 | 5/5 |
| 10 | wk_ek1_qk | 0.304531 | 5/5 |
| 11 | wk_ek_qk1 | 0.304855 | 5/5 |

### simple_dynamic

| Rank | Method | MSE | Stable |
|---:|---|---:|---:|
| 1 | s3_official | 0.320554 | 5/5 |
| 2 | s3_tuned | 0.331880 | 5/5 |
| 3 | wk_ek1_qk1 | 0.337229 | 5/5 |
| 4 | wk_ek_qk | 0.339210 | 5/5 |
| 5 | delta_official | 0.339548 | 5/5 |
| 6 | wk1_ek_qk | 0.341783 | 5/5 |
| 7 | wk1_ek1_qk | 0.342957 | 5/5 |
| 8 | wk1_ek_qk1 | 0.343415 | 5/5 |
| 9 | wk1_ek1_qk1 | 0.344017 | 5/5 |
| 10 | wk_ek1_qk | 0.345621 | 5/5 |
| 11 | wk_ek_qk1 | 0.345947 | 5/5 |

### mixed_static

| Rank | Method | MSE | Stable |
|---:|---|---:|---:|
| 1 | s3_tuned | 0.252895 | 5/5 |
| 2 | s3_official | 0.253244 | 5/5 |
| 3 | wk1_ek_qk | 0.261784 | 5/5 |
| 4 | wk_ek1_qk1 | 0.261838 | 5/5 |
| 5 | delta_official | 0.263169 | 5/5 |
| 6 | wk_ek_qk | 0.264424 | 5/5 |
| 7 | wk1_ek1_qk | 0.266572 | 5/5 |
| 8 | wk1_ek_qk1 | 0.266964 | 5/5 |
| 9 | wk1_ek1_qk1 | 0.269382 | 5/5 |
| 10 | wk_ek1_qk | 0.274300 | 5/5 |
| 11 | wk_ek_qk1 | 0.274303 | 5/5 |

### mixed_dynamic

| Rank | Method | MSE | Stable |
|---:|---|---:|---:|
| 1 | s3_tuned | 0.254907 | 5/5 |
| 2 | s3_official | 0.258641 | 5/5 |
| 3 | wk1_ek_qk | 0.271502 | 5/5 |
| 4 | wk_ek1_qk1 | 0.273303 | 5/5 |
| 5 | wk_ek_qk | 0.274678 | 5/5 |
| 6 | delta_official | 0.275007 | 5/5 |
| 7 | wk1_ek1_qk | 0.276609 | 5/5 |
| 8 | wk1_ek_qk1 | 0.276942 | 5/5 |
| 9 | wk1_ek1_qk1 | 0.280497 | 5/5 |
| 10 | wk_ek_qk1 | 0.283228 | 5/5 |
| 11 | wk_ek1_qk | 0.283240 | 5/5 |

### complex_static

| Rank | Method | MSE | Stable |
|---:|---|---:|---:|
| 1 | s3_tuned | 0.255433 | 5/5 |
| 2 | s3_official | 0.255995 | 5/5 |
| 3 | wk1_ek_qk | 0.264959 | 5/5 |
| 4 | wk_ek1_qk1 | 0.266085 | 5/5 |
| 5 | delta_official | 0.267126 | 5/5 |
| 6 | wk_ek_qk | 0.267250 | 5/5 |
| 7 | wk1_ek1_qk | 0.269178 | 5/5 |
| 8 | wk1_ek_qk1 | 0.269695 | 5/5 |
| 9 | wk1_ek1_qk1 | 0.272834 | 5/5 |
| 10 | wk_ek1_qk | 0.277628 | 5/5 |
| 11 | wk_ek_qk1 | 0.277750 | 5/5 |

### complex_dynamic

| Rank | Method | MSE | Stable |
|---:|---|---:|---:|
| 1 | s3_tuned | 0.204117 | 5/5 |
| 2 | s3_official | 0.209418 | 5/5 |
| 3 | wk1_ek_qk | 0.223013 | 5/5 |
| 4 | wk_ek_qk | 0.226383 | 5/5 |
| 5 | wk_ek1_qk1 | 0.227012 | 5/5 |
| 6 | wk1_ek1_qk | 0.227614 | 5/5 |
| 7 | wk1_ek_qk1 | 0.228032 | 5/5 |
| 8 | delta_official | 0.228178 | 5/5 |
| 9 | wk_ek1_qk | 0.232499 | 5/5 |
| 10 | wk_ek_qk1 | 0.232522 | 5/5 |
| 11 | wk1_ek1_qk1 | 0.232809 | 5/5 |

## Best permutation versus baselines at 262K

| Environment | Best permutation | vs tuned Delta | vs official S3 |
|---|---|---:|---:|
| simple_static | wk_ek1_qk1 | 0.59% (5/5) | -5.41% (0/5) |
| simple_dynamic | wk_ek1_qk1 | 0.63% (5/5) | -4.74% (0/5) |
| mixed_static | wk1_ek_qk | 1.48% (4/5) | -2.91% (1/5) |
| mixed_dynamic | wk1_ek_qk | 1.36% (5/5) | -4.84% (0/5) |
| complex_static | wk1_ek_qk | 0.80% (5/5) | -4.07% (0/5) |
| complex_dynamic | wk1_ek_qk | 1.52% (5/5) | -6.65% (0/5) |
