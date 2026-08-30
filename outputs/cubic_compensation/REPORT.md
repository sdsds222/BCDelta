# Cubic-overlap compensated Delta test

## Selected

- cubic_compensation: `cubic_compensation__eta-0.05__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.372751)
- delta: `delta__eta-0.025__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.377606)
- exact_global: `exact_global__eta-0.4__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.344032)
- isometric_global: `isometric_global__eta-0.4__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.346584)

| Environment | Delta | Scheme 1 | Isometric | Cubic compensation | Gain vs Delta |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.154110 | 0.094269 | 0.175102 | +11.04% |
| dense_dynamic | 0.245239 | 0.217649 | 0.214905 | 0.256707 | -4.68% |
| mixed_static | 0.210323 | 0.200025 | 0.217329 | 0.208833 | +0.71% |
| mixed_dynamic | 0.240815 | 0.259802 | 0.301422 | 0.248702 | -3.27% |
| complex_static | 0.268250 | 0.263966 | 0.285175 | 0.268564 | -0.12% |
| complex_dynamic | 0.212166 | 0.247254 | 0.290653 | 0.222535 | -4.89% |

| Family | Mean MSE | Gain vs Delta | Conditions won | Seed wins |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| exact_global | 0.223801 | +2.24% | 4/6 | 9/18 |
| isometric_global | 0.233959 | -2.19% | 2/6 | 7/18 |
| cubic_compensation | 0.230074 | -0.50% | 2/6 | 6/18 |

## Structurally matched learning-rate check

The cubic operator preserves Delta's current-query gain exactly, so its principled
comparison shares Delta's independently selected `eta=0.025` rather than tuning a
separate learning rate. At 65K with the same three held-out seeds:

| Environment | Delta | Cubic compensation | Gain vs Delta | Seed wins |
|---|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.192489 | +2.21% | 3/3 |
| dense_dynamic | 0.245239 | 0.239082 | +2.51% | 3/3 |
| mixed_static | 0.210323 | 0.209417 | +0.43% | 3/3 |
| mixed_dynamic | 0.240815 | 0.239729 | +0.45% | 3/3 |
| complex_static | 0.268250 | 0.267261 | +0.37% | 3/3 |
| complex_dynamic | 0.212166 | 0.211425 | +0.35% | 3/3 |
| **Mean** | **0.228939** | **0.226567** | **+1.04%** | **18/18** |
