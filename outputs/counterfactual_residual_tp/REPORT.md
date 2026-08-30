# Counterfactual residual-TP test

One shared learning rate; no learned gate or additional scalar is fitted.

| Environment | Delta | Residual TP raw | Residual TP + CF | CF gain | Final gate | Kernel block |
|---|---:|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.195451 | 0.191929 | +2.50% | 0.651 | 0.189564 |
| dense_dynamic | 0.245239 | 0.312567 | 0.286400 | -16.78% | 0.715 | 0.230236 |
| mixed_static | 0.210323 | 0.217814 | 0.212583 | -1.07% | 0.653 | 0.200762 |
| mixed_dynamic | 0.240815 | 0.268031 | 0.253795 | -5.39% | 0.615 | 0.222953 |
| complex_static | 0.268250 | 0.279078 | 0.272322 | -1.52% | 0.620 | 0.256194 |
| complex_dynamic | 0.212166 | 0.238466 | 0.223972 | -5.56% | 0.560 | 0.190011 |

| Method | Mean MSE | Gain | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| residual_tp_raw | 0.251901 | -10.03% | 1/6 | 3/18 |
| residual_tp_cf | 0.240167 | -4.90% | 1/6 | 4/18 |
| kernel_block_delta | 0.214953 | +6.11% | 6/6 | 18/18 |
