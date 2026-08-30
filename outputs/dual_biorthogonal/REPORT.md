# Dual-biorthogonal Delta test

Shared Delta learning rate: `0.025`

| Environment | Delta | Scheme 1 | Isometric | Dual | Gain vs Delta | Stable seeds |
|---|---:|---:|---:|---:|---:|---:|
| dense_static | 0.196842 | 0.335217 | 0.251693 | 0.189917 | +3.52% | 3/3 |
| dense_dynamic | 0.245239 | 0.285383 | 0.207993 | 0.213604 | +12.90% | 3/3 |
| mixed_static | 0.210323 | 0.217783 | 0.218639 | 0.260668 | -23.94% | 3/3 |
| mixed_dynamic | 0.240815 | 0.233618 | 0.241979 | 0.315482 | -31.01% | 3/3 |
| complex_static | 0.268250 | 0.274184 | 0.276569 | 0.323471 | -20.59% | 3/3 |
| complex_dynamic | 0.212166 | 0.199087 | 0.208944 | 0.275765 | -29.98% | 3/3 |

| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |
|---|---:|---:|---:|---:|
| delta | 0.228939 | +0.00% | 0/6 | -/18 |
| exact_global | 0.257545 | -12.50% | 2/6 | 7/18 |
| isometric_global | 0.234303 | -2.34% | 2/6 | 7/18 |
| dual_biorthogonal | 0.263151 | -14.94% | 2/6 | 5/18 |
