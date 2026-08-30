# No-band geometric protection test

## Selected

- coherence_blend: `coherence_blend__eta-0.3__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.368020)
- delta: `delta__eta-0.025__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.377606)
- energy_blend: `energy_blend__eta-0.3__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.368020)
- exact_global: `exact_global__eta-0.4__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.344032)
- exact_pair: `exact_pair__eta-0.4__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.390859)

| Environment | Delta | Exact global | Exact pair | Energy blend | Coherence blend |
|---|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.154110 | 0.201865 | 0.181464 | 0.181464 |
| dense_dynamic | 0.245239 | 0.217649 | 0.204104 | 0.208374 | 0.208374 |
| mixed_static | 0.210323 | 0.200025 | 0.223898 | 0.215084 | 0.215084 |
| mixed_dynamic | 0.240815 | 0.259802 | 0.280276 | 0.263875 | 0.263875 |
| complex_static | 0.268250 | 0.263966 | 0.291029 | 0.278702 | 0.278702 |
| complex_dynamic | 0.212166 | 0.247254 | 0.265557 | 0.246171 | 0.246171 |

| Family | Mean MSE | Gain vs Delta | Conditions won |
|---|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 |
| exact_global | 0.223801 | +2.24% | 4/6 |
| exact_pair | 0.244455 | -6.78% | 1/6 |
| energy_blend | 0.232278 | -1.46% | 2/6 |
| coherence_blend | 0.232278 | -1.46% | 2/6 |
