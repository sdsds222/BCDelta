# Residual combination search

## Selected configurations

- delta: `delta__eta-0.025__aux-0.025__trace-0__hl-1e+30` (0.377606)
- dual_address: `dual_address__eta-0.05__aux-0.01__trace-0.95__hl-1e+30` (0.383531)
- dual_rate: `dual_rate__eta-0.1__aux-0.125__trace-0__hl-1e+30` (0.373426)
- query_difference: `query_difference__eta-0.05__aux--0.5__trace-0.95__hl-1e+30` (0.376449)
- shared_residual: `shared_residual__eta-0.05__aux-0.01__trace-0.8__hl-65536` (0.386160)
- smooth_residual: `smooth_residual__eta-0.05__aux-0.025__trace-0.8__hl-1e+30` (0.376010)

## Frozen 65K test

| Environment | Delta | Best combination | MSE | Gain | Wins |
|---|---:|---|---:|---:|---:|
| dense_static | 0.196842 | dual_address | 0.181662 | +7.71% | 3/3 |
| dense_dynamic | 0.245239 | dual_rate | 0.244419 | +0.33% | 2/3 |
| mixed_static | 0.210323 | query_difference | 0.208152 | +1.03% | 1/3 |
| mixed_dynamic | 0.240815 | smooth_residual | 0.241872 | -0.44% | 1/3 |
| complex_static | 0.268250 | query_difference | 0.266749 | +0.56% | 1/3 |
| complex_dynamic | 0.212166 | smooth_residual | 0.212972 | -0.38% | 1/3 |

## Family means

| Family | Mean MSE | Mean gain vs Delta | Condition wins |
|---|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 |
| dual_address | 0.234597 | -2.47% | 1/6 |
| dual_rate | 0.237199 | -3.61% | 2/6 |
| query_difference | 0.229579 | -0.28% | 3/6 |
| shared_residual | 0.237562 | -3.77% | 1/6 |
| smooth_residual | 0.229449 | -0.22% | 2/6 |
