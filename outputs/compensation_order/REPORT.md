# Compensation-order test

Shared Delta learning rate: `0.025`

| Environment | Delta | c^3 | c^5 | c^7 | Best gain |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.192489 | 0.189119 | 0.186505 | septic_compensation +5.25% |
| dense_dynamic | 0.245239 | 0.239082 | 0.234071 | 0.229970 | septic_compensation +6.23% |
| mixed_static | 0.210323 | 0.209417 | 0.209205 | 0.209494 | quintic_compensation +0.53% |
| mixed_dynamic | 0.240815 | 0.239729 | 0.239612 | 0.240198 | quintic_compensation +0.50% |
| complex_static | 0.268250 | 0.267261 | 0.267081 | 0.267468 | quintic_compensation +0.44% |
| complex_dynamic | 0.212166 | 0.211425 | 0.211466 | 0.212107 | cubic_compensation +0.35% |

| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| cubic_compensation | 0.226567 | +1.04% | 6/6 | 18/18 |
| quintic_compensation | 0.225092 | +1.68% | 6/6 | 18/18 |
| septic_compensation | 0.224290 | +2.03% | 6/6 | 15/18 |
