# Orthogonal KKFWP-residual test

Shared Delta learning rate: `0.025`

| Environment | Delta | c^3 | Query transport | Combined residual | Gain vs Delta |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.192489 | 0.195743 | 0.191534 | +2.70% |
| dense_dynamic | 0.245239 | 0.239082 | 0.243373 | 0.237406 | +3.19% |
| mixed_static | 0.210323 | 0.209417 | 0.208488 | 0.207665 | +1.26% |
| mixed_dynamic | 0.240815 | 0.239729 | 0.237594 | 0.236599 | +1.75% |
| complex_static | 0.268250 | 0.267261 | 0.265922 | 0.265030 | +1.20% |
| complex_dynamic | 0.212166 | 0.211425 | 0.208122 | 0.207463 | +2.22% |

| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| cubic_compensation | 0.226567 | +1.04% | 6/6 | 18/18 |
| orthogonal_query_transport | 0.226540 | +1.05% | 6/6 | 18/18 |
| orthogonal_kkfwp_residual | 0.224283 | +2.03% | 6/6 | 18/18 |
