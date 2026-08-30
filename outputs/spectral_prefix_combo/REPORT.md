# Spectral prefix-compatible combination search

## Selected

- band_residual: `band_residual__eta-0.1__rate-0.5__long-65536__decay-0.25__protect-0__power-1` (0.392743)
- combined_protect: `combined_protect__eta-0.06__rate-0.65__long-1e+30__decay-1__protect-0.25__power-1` (0.363393)
- delta: `delta__eta-0.025__rate-1__long-1e+30__decay-1__protect-0__power-1` (0.377606)
- hybrid_protect: `hybrid_protect__eta-0.06__rate-0.25__long-1e+30__decay-1__protect-1__power-1` (0.365757)
- query_protect: `query_protect__eta-0.05__rate-1__long-1e+30__decay-1__protect-0.75__power-0` (0.368103)
- spectral_protect: `spectral_protect__eta-0.05__rate-1__long-65536__decay-0.25__protect-1__power-1` (0.366491)
- wavelength_delta: `wavelength_delta__eta-0.05__rate-0.5__long-65536__decay-0.125__protect-0__power-1` (0.373518)

## Frozen 65K test

| Environment | Delta | Query protect | Wavelength Delta | Spectral protect | Hybrid protect | Combined protect | Band residual | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| dense_static | 0.196842 | 0.199269 | 0.194912 | 0.198242 | 0.192888 | 0.195839 | 0.190227 | band_residual +3.36% |
| dense_dynamic | 0.245239 | 0.216421 | 0.259984 | 0.254712 | 0.252823 | 0.229637 | 0.292467 | query_protect +11.75% |
| mixed_static | 0.210323 | 0.205680 | 0.211258 | 0.207075 | 0.205111 | 0.203958 | 0.218855 | combined_protect +3.03% |
| mixed_dynamic | 0.240815 | 0.233960 | 0.241583 | 0.234292 | 0.235311 | 0.233170 | 0.265626 | combined_protect +3.17% |
| complex_static | 0.268250 | 0.262123 | 0.267481 | 0.262753 | 0.261737 | 0.259914 | 0.277983 | combined_protect +3.11% |
| complex_dynamic | 0.212166 | 0.207511 | 0.208306 | 0.203232 | 0.209517 | 0.207637 | 0.231259 | spectral_protect +4.21% |

## Family means

| Family | Mean MSE | Mean gain | Conditions won |
|---|---:|---:|---:|
| band_residual | 0.246069 | -7.48% | 1/6 |
| combined_protect | 0.221693 | +3.17% | 6/6 |
| delta | 0.228939 | +0.00% | 0/6 |
| hybrid_protect | 0.226231 | +1.18% | 5/6 |
| query_protect | 0.220827 | +3.54% | 5/6 |
| spectral_protect | 0.226718 | +0.97% | 4/6 |
| wavelength_delta | 0.230587 | -0.72% | 3/6 |
