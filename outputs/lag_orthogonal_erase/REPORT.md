# Lag-orthogonal erase test

All methods use the same learning rate `0.025`; the new rule has no extra tuned scalar.

| Environment | Delta | c^3 | Orthogonal KKFWP | Kernel block | Lag-orthogonal erase | Gain vs Delta |
|---|---:|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.192489 | 0.191534 | 0.189564 | 0.198071 | -0.62% |
| dense_dynamic | 0.245239 | 0.239082 | 0.237406 | 0.230236 | 0.240851 | +1.79% |
| mixed_static | 0.210323 | 0.209417 | 0.207665 | 0.200762 | 0.209835 | +0.23% |
| mixed_dynamic | 0.240815 | 0.239729 | 0.236599 | 0.222953 | 0.240140 | +0.28% |
| complex_static | 0.268250 | 0.267261 | 0.265030 | 0.256194 | 0.267813 | +0.16% |
| complex_dynamic | 0.212166 | 0.211425 | 0.207463 | 0.190011 | 0.211637 | +0.25% |

| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| cubic_compensation | 0.226567 | +1.04% | 6/6 | 18/18 |
| orthogonal_kkfwp_residual | 0.224283 | +2.03% | 6/6 | 18/18 |
| kernel_block_delta | 0.214953 | +6.11% | 6/6 | 18/18 |
| lag_orthogonal_erase | 0.228058 | +0.38% | 5/6 | 14/18 |
