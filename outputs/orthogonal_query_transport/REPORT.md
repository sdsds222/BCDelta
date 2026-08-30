# Orthogonal query-transport test

Shared Delta learning rate: `0.025`

| Environment | Delta | c^3 | c^5 | Query transport | Gain vs Delta |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.192489 | 0.189119 | 0.195743 | +0.56% |
| dense_dynamic | 0.245239 | 0.239082 | 0.234071 | 0.243373 | +0.76% |
| mixed_static | 0.210323 | 0.209417 | 0.209205 | 0.208488 | +0.87% |
| mixed_dynamic | 0.240815 | 0.239729 | 0.239612 | 0.237594 | +1.34% |
| complex_static | 0.268250 | 0.267261 | 0.267081 | 0.265922 | +0.87% |
| complex_dynamic | 0.212166 | 0.211425 | 0.211466 | 0.208122 | +1.91% |

| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| cubic_compensation | 0.226567 | +1.04% | 6/6 | 18/18 |
| quintic_compensation | 0.225092 | +1.68% | 6/6 | 18/18 |
| orthogonal_query_transport | 0.226540 | +1.05% | 6/6 | 18/18 |
