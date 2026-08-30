# Isometric null-space Delta test

## Selected

- delta: `delta__eta-0.025__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.377606)
- exact_global: `exact_global__eta-0.4__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.344032)
- isometric_global: `isometric_global__eta-0.4__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.346584)

| Environment | Delta | Scheme 1 | Isometric null | Gain vs Delta | Gain vs Scheme 1 |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.154110 | 0.094269 | +52.11% | +38.83% |
| dense_dynamic | 0.245239 | 0.217649 | 0.214905 | +12.37% | +1.26% |
| mixed_static | 0.210323 | 0.200025 | 0.217329 | -3.33% | -8.65% |
| mixed_dynamic | 0.240815 | 0.259802 | 0.301422 | -25.17% | -16.02% |
| complex_static | 0.268250 | 0.263966 | 0.285175 | -6.31% | -8.03% |
| complex_dynamic | 0.212166 | 0.247254 | 0.290653 | -36.99% | -17.55% |

| Family | Mean MSE | Gain vs Delta | Conditions won |
|---|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 |
| exact_global | 0.223801 | +2.24% | 4/6 |
| isometric_global | 0.233959 | -2.19% | 2/6 |
