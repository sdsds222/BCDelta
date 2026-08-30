# Parameter-light structural geometry test

## Selected

- band_fraction_protect: `band_fraction_protect__eta-0.2__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.349636)
- delta: `delta__eta-0.025__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.377606)
- query_protect: `query_protect__eta-0.05__rate-1__long-1e+30__decay-1__protect-0.75__power-0` (0.368103)
- structural_global: `structural_global__eta-0.2__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.350587)
- structural_spectral: `structural_spectral__eta-0.2__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.351312)

| Environment | Delta | Fixed query protect | Structural global | Structural spectral | Band-fraction protect |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.199269 | 0.179555 | 0.185940 | 0.163539 |
| dense_dynamic | 0.245239 | 0.216421 | 0.229648 | 0.229861 | 0.241637 |
| mixed_static | 0.210323 | 0.205680 | 0.196538 | 0.199661 | 0.196926 |
| mixed_dynamic | 0.240815 | 0.233960 | 0.241294 | 0.242046 | 0.241305 |
| complex_static | 0.268250 | 0.262123 | 0.255989 | 0.258464 | 0.256721 |
| complex_dynamic | 0.212166 | 0.207511 | 0.222244 | 0.221776 | 0.222059 |

| Family | Mean MSE | Gain vs Delta | Conditions won |
|---|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 |
| query_protect | 0.220827 | +3.54% | 5/6 |
| structural_global | 0.220878 | +3.52% | 4/6 |
| structural_spectral | 0.222958 | +2.61% | 4/6 |
| band_fraction_protect | 0.220364 | +3.75% | 4/6 |
