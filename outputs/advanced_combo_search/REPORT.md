# Advanced combination search

## Selected

- current_boost: `current_boost__main-0.025__aux-0.025__trace-0__mainhl-65536__auxhl-4096__protect-0` (0.402804)
- delta: `delta__main-0.025__aux-0__trace-0__mainhl-1e+30__auxhl-1e+30__protect-0` (0.377606)
- query_protect: `query_protect__main-0.05__aux-0__trace-0.95__mainhl-1e+30__auxhl-1e+30__protect-0.75` (0.368103)
- transition_boost: `transition_boost__main-0.025__aux-0.1__trace-0.8__mainhl-65536__auxhl-4096__protect-0` (0.380378)

## Frozen 65K test

| Environment | Delta | Query protect | Current boost | Transition boost | Best gain |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.199269 | 0.192492 | 0.162809 | transition_boost +17.29% |
| dense_dynamic | 0.245239 | 0.216421 | 0.284761 | 0.285124 | query_protect +11.75% |
| mixed_static | 0.210323 | 0.205680 | 0.221982 | 0.222690 | query_protect +2.21% |
| mixed_dynamic | 0.240815 | 0.233960 | 0.263774 | 0.268805 | query_protect +2.85% |
| complex_static | 0.268250 | 0.262123 | 0.282280 | 0.274964 | query_protect +2.28% |
| complex_dynamic | 0.212166 | 0.207511 | 0.231403 | 0.232762 | query_protect +2.19% |

## Family means

| Family | Mean MSE | Mean gain | Conditions won |
|---|---:|---:|---:|
| current_boost | 0.246115 | -7.50% | 1/6 |
| delta | 0.228939 | +0.00% | 0/6 |
| query_protect | 0.220827 | +3.54% | 5/6 |
| transition_boost | 0.241192 | -5.35% | 1/6 |
