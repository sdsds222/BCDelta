# Realistic raw-TP test

No gate, reorder buffer, learned motion model, or complex baseline is used.

## async_current

| Motion | Condition | Best | MSE | TP MSE | Best Delta | TP vs best Delta |
|---|---|---|---:|---:|---:|---:|
| cruise | busy | last_received | 0.275291 | 0.830848 | 1.054198 | +21.19% |
| cruise | mild | last_received | 0.063041 | 0.345604 | 0.999705 | +65.43% |
| cruise | severe | last_received | 0.594864 | 0.964560 | 1.050548 | +8.19% |
| maneuver | busy | last_received | 0.281565 | 0.835735 | 1.035410 | +19.28% |
| maneuver | mild | last_received | 0.073437 | 0.439730 | 0.990532 | +55.61% |
| maneuver | severe | last_received | 0.564993 | 0.955846 | 1.042025 | +8.27% |

## next_step

| Motion | Condition | Best | MSE | TP MSE | Best Delta | TP vs best Delta |
|---|---|---|---:|---:|---:|---:|
| cruise | constant_velocity | current_value | 0.008993 | 0.023058 | 0.744058 | +96.90% |
| maneuver | constant_velocity | current_value | 0.010694 | 0.029524 | 0.745313 | +96.04% |
