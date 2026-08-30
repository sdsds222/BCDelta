# S3 complex-interference external test

This is a test-only seventh scenario copied from the S3 benchmark generator.
No TP-Delta/permutation hyperparameter was selected on these cases.
It combines multiscale RBF and Voronoi fields, local changes, persistent moves,
teleports, forced revisits, Fourier cross-location interference, and historical
Gaussian-neighbourhood targets. Evaluation is pre-write on the second half.

`s3_official` uses the paper setting (eta=.10, long HL=65536, short/long=.25);
`s3_frozen` is the S3 setting selected previously on the six KKFWP environments.

## Mean MSE

| Horizon | Regime | Method | MSE | Exact | Near | Stable |
|---:|---|---|---:|---:|---:|---:|
| 16,384 | slow_dynamic | delta_official | 0.227621 | 0.222595 | 0.249165 | 5/5 |
| 16,384 | slow_dynamic | s3_frozen | 0.268845 | 0.275345 | 0.240996 | 5/5 |
| 16,384 | slow_dynamic | s3_official | 0.211926 | 0.210077 | 0.219769 | 5/5 |
| 16,384 | slow_dynamic | wk_ek1_qk | 0.259546 | 0.257468 | 0.268478 | 5/5 |
| 16,384 | slow_dynamic | wk_ek1_qk1 | 0.493929 | 0.515331 | 0.403152 | 5/5 |
| 16,384 | slow_dynamic | wk_ek_qk | 0.285185 | 0.288149 | 0.272517 | 5/5 |
| 16,384 | static | delta_official | 0.267890 | 0.261496 | 0.293591 | 5/5 |
| 16,384 | static | s3_frozen | 0.273439 | 0.281166 | 0.242057 | 5/5 |
| 16,384 | static | s3_official | 0.254571 | 0.252197 | 0.264002 | 5/5 |
| 16,384 | static | wk_ek1_qk | 0.280644 | 0.278127 | 0.290668 | 5/5 |
| 16,384 | static | wk_ek1_qk1 | 0.505152 | 0.540839 | 0.359937 | 5/5 |
| 16,384 | static | wk_ek_qk | 0.289943 | 0.293023 | 0.277353 | 5/5 |
| 65,536 | slow_dynamic | delta_official | 0.228839 | 0.228683 | 0.242984 | 5/5 |
| 65,536 | slow_dynamic | s3_frozen | 0.260151 | 0.260548 | 0.225367 | 5/5 |
| 65,536 | slow_dynamic | s3_official | 0.208750 | 0.208692 | 0.213936 | 5/5 |
| 65,536 | slow_dynamic | wk_ek1_qk | 0.255655 | 0.255599 | 0.260173 | 5/5 |
| 65,536 | slow_dynamic | wk_ek1_qk1 | 0.468249 | 0.469295 | 0.376928 | 5/5 |
| 65,536 | slow_dynamic | wk_ek_qk | 0.277396 | 0.277616 | 0.257424 | 5/5 |
| 65,536 | static | delta_official | 0.265917 | 0.265558 | 0.298254 | 5/5 |
| 65,536 | static | s3_frozen | 0.282108 | 0.282333 | 0.259836 | 5/5 |
| 65,536 | static | s3_official | 0.254804 | 0.254580 | 0.274549 | 5/5 |
| 65,536 | static | wk_ek1_qk | 0.286495 | 0.286261 | 0.307409 | 5/5 |
| 65,536 | static | wk_ek1_qk1 | 0.509451 | 0.510718 | 0.397607 | 5/5 |
| 65,536 | static | wk_ek_qk | 0.298746 | 0.298751 | 0.297164 | 5/5 |
| 262,144 | slow_dynamic | delta_official | 0.228178 | 0.228178 | N/A | 5/5 |
| 262,144 | slow_dynamic | s3_frozen | 0.256706 | 0.256706 | N/A | 5/5 |
| 262,144 | slow_dynamic | s3_official | 0.209418 | 0.209418 | N/A | 5/5 |
| 262,144 | slow_dynamic | wk_ek1_qk | 0.252460 | 0.252460 | N/A | 5/5 |
| 262,144 | slow_dynamic | wk_ek1_qk1 | 0.459641 | 0.459641 | N/A | 5/5 |
| 262,144 | slow_dynamic | wk_ek_qk | 0.273086 | 0.273086 | N/A | 5/5 |
| 262,144 | static | delta_official | 0.267126 | 0.267126 | N/A | 5/5 |
| 262,144 | static | s3_frozen | 0.282794 | 0.282794 | N/A | 5/5 |
| 262,144 | static | s3_official | 0.255995 | 0.255995 | N/A | 5/5 |
| 262,144 | static | wk_ek1_qk | 0.288081 | 0.288081 | N/A | 5/5 |
| 262,144 | static | wk_ek1_qk1 | 0.510392 | 0.510392 | N/A | 5/5 |
| 262,144 | static | wk_ek_qk | 0.299704 | 0.299704 | N/A | 5/5 |

## TP-Delta paired gain

Positive gain means TP-Delta has lower MSE.

| Horizon | Regime | Baseline | Gain | 95% bootstrap CI | Wins |
|---:|---|---|---:|---:|---:|
| 16,384 | static | s3_official | -132.68% | [-218.68%, -59.19%] | 0/5 |
| 16,384 | static | s3_frozen | -111.58% | [-185.94%, -49.58%] | 0/5 |
| 16,384 | static | delta_official | -119.57% | [-194.93%, -51.26%] | 0/5 |
| 16,384 | static | wk_ek_qk | -99.61% | [-167.30%, -40.78%] | 0/5 |
| 16,384 | slow_dynamic | s3_official | -142.24% | [-180.85%, -103.62%] | 0/5 |
| 16,384 | slow_dynamic | s3_frozen | -88.62% | [-113.13%, -64.15%] | 0/5 |
| 16,384 | slow_dynamic | delta_official | -124.87% | [-159.63%, -90.11%] | 0/5 |
| 16,384 | slow_dynamic | wk_ek_qk | -77.50% | [-100.13%, -54.87%] | 0/5 |
| 65,536 | static | s3_official | -130.20% | [-210.50%, -62.03%] | 0/5 |
| 65,536 | static | s3_frozen | -105.19% | [-168.44%, -47.06%] | 0/5 |
| 65,536 | static | delta_official | -118.11% | [-191.30%, -55.82%] | 0/5 |
| 65,536 | static | wk_ek_qk | -92.85% | [-150.08%, -39.24%] | 0/5 |
| 65,536 | slow_dynamic | s3_official | -131.90% | [-166.91%, -96.89%] | 0/5 |
| 65,536 | slow_dynamic | s3_frozen | -84.36% | [-107.99%, -60.72%] | 0/5 |
| 65,536 | slow_dynamic | delta_official | -110.64% | [-140.25%, -81.04%] | 0/5 |
| 65,536 | slow_dynamic | wk_ek_qk | -72.83% | [-94.74%, -50.93%] | 0/5 |
| 262,144 | static | s3_official | -131.81% | [-217.36%, -59.74%] | 0/5 |
| 262,144 | static | s3_frozen | -106.45% | [-179.21%, -45.78%] | 0/5 |
| 262,144 | static | delta_official | -119.17% | [-197.03%, -53.83%] | 0/5 |
| 262,144 | static | wk_ek_qk | -93.78% | [-160.71%, -37.98%] | 0/5 |
| 262,144 | slow_dynamic | s3_official | -127.12% | [-162.91%, -91.34%] | 0/5 |
| 262,144 | slow_dynamic | s3_frozen | -83.56% | [-108.07%, -59.06%] | 0/5 |
| 262,144 | slow_dynamic | delta_official | -107.66% | [-138.41%, -76.91%] | 0/5 |
| 262,144 | slow_dynamic | wk_ek_qk | -72.46% | [-95.08%, -49.83%] | 0/5 |

At horizon 262,144 the second-half near-only count is zero because the finite
96x96 grid has saturated; the near-only metric is therefore N/A, not zero error.
