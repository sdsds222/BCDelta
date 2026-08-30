# Transition residual replay quick test

## Selected

- delta: `delta__eta-0.05__mu-0__trace-0__hl-1e+30` (0.374595)
- delta_x2: `delta_x2__eta-0.05__mu-0.1__trace-0__hl-1e+30` (0.360954)
- prev_replay: `prev_replay__eta-0.05__mu-0.025__trace-1__hl-1e+30` (0.375148)
- trr_delta: `trr_delta__eta-0.05__mu-0.025__trace-0.8__hl-1e+30` (0.374471)

## Frozen test at 65,536

| Environment | Delta | Delta x2 | Previous replay | TRR-Delta | TRR gain | Wins |
|---|---:|---:|---:|---:|---:|---:|
| dense_static | 0.183514 | 0.159379 | 0.180780 | 0.179942 | +1.95% | 3/3 |
| dense_dynamic | 0.266152 | 0.286308 | 0.279006 | 0.278375 | -4.59% | 0/3 |
| mixed_static | 0.210805 | 0.225158 | 0.216533 | 0.216341 | -2.63% | 0/3 |
| mixed_dynamic | 0.250960 | 0.284163 | 0.262952 | 0.262537 | -4.61% | 0/3 |
| complex_static | 0.270695 | 0.292089 | 0.279286 | 0.278956 | -3.05% | 0/3 |
| complex_dynamic | 0.224184 | 0.259355 | 0.236546 | 0.235993 | -5.27% | 0/3 |
