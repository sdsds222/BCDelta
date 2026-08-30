# TP causal-estimation value test

The current clean target is unavailable at prediction time. Historical measurements
arrive with controlled delay, dropout, and noise. Positive gain means lower MSE.

## Selected configurations

- delta: `wk_ek_qk__eta-0.05__trace-0__hl-16384` (validation MSE 0.939899)
- s3: `s3__eta-0.1__long-16384__ratio-0.25` (validation MSE 0.920422)
- tp: `wk_ek1_qk1__eta-1__trace-0.95__hl-16384` (validation MSE 0.836463)
- variant2: `wk_ek1_qk__eta-0.05__trace-0.2__hl-16384` (validation MSE 0.947280)

## TP results

| Scenario | TP MSE | Delta MSE | Zero MSE | Last-value MSE | TP vs Delta | TP vs Last |
|---|---:|---:|---:|---:|---:|---:|
| smooth_dense | 0.115674 | 0.836579 | 1.000000 | 0.162125 | 86.14% (5/5) | 28.50% (5/5) |
| smooth_delay16 | 0.979119 | 1.022214 | 1.000000 | 1.721287 | 4.15% (4/5) | 43.02% (5/5) |
| smooth_missing50 | 0.313753 | 0.894942 | 1.000000 | 0.365425 | 64.94% (5/5) | 13.07% (4/5) |
| smooth_hard | 0.980085 | 0.994482 | 1.000000 | 1.748466 | 1.39% (4/5) | 43.85% (5/5) |
| mixed_dense | 0.750560 | 0.973634 | 1.000000 | 0.908212 | 23.09% (5/5) | 17.54% (5/5) |
| mixed_delay16 | 1.022583 | 0.996546 | 1.000000 | 1.964020 | -2.63% (0/5) | 47.93% (5/5) |
| mixed_missing50 | 0.881663 | 0.983740 | 1.000000 | 1.297268 | 10.45% (5/5) | 32.08% (5/5) |
| mixed_hard | 1.024515 | 0.994497 | 1.000000 | 1.963089 | -3.03% (0/5) | 47.81% (5/5) |
| jump_dense | 1.033245 | 0.997608 | 1.000000 | 1.795869 | -3.57% (0/5) | 42.43% (5/5) |
| jump_delay16 | 1.029932 | 0.999407 | 1.000000 | 1.981001 | -3.06% (0/5) | 48.01% (5/5) |
| jump_missing50 | 1.032334 | 0.999407 | 1.000000 | 1.882824 | -3.29% (0/5) | 45.16% (5/5) |
| jump_hard | 1.031721 | 1.000780 | 1.000000 | 1.979935 | -3.10% (0/5) | 47.89% (5/5) |
