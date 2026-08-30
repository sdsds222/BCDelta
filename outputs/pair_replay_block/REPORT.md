# Pair-replay block test

Shared Delta learning rate: `0.025`

| Environment | Delta | Orthogonal KKFWP | Kernel block | Pair replay | Gain vs Delta |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.191534 | 0.189564 | 0.193718 | +1.59% |
| dense_dynamic | 0.245239 | 0.237406 | 0.230236 | 0.241302 | +1.61% |
| mixed_static | 0.210323 | 0.207665 | 0.200762 | 0.207295 | +1.44% |
| mixed_dynamic | 0.240815 | 0.236599 | 0.222953 | 0.243212 | -1.00% |
| complex_static | 0.268250 | 0.265030 | 0.256194 | 0.265522 | +1.02% |
| complex_dynamic | 0.212166 | 0.207463 | 0.190011 | 0.218384 | -2.93% |

| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| orthogonal_kkfwp_residual | 0.224283 | +2.03% | 6/6 | 18/18 |
| kernel_block_delta | 0.214953 | +6.11% | 6/6 | 18/18 |
| pair_replay_block | 0.228239 | +0.31% | 4/6 | 12/18 |
