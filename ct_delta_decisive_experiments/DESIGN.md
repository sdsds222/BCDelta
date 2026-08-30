# Frozen decisive design

## Question

Does coherence-transport, rather than generic data reuse or Gram
preconditioning, improve fixed-capacity historical fuzzy spatial recall?

## Protocol

- Reuse the S3 query-before-write historical Gaussian-neighborhood target.
- Six routes: simple, mixed, and original complex; static and dynamic.
- Five fixed S3 comparison seeds plus five blind seeds unused in development.
- 16K and 65K for all routes; 262K only for the original complex routes.
- One frozen CT learning rate (`0.025`), shared by all mechanism ablations.
- Report seed-paired MSE, wins, bootstrap confidence intervals, exact/near recall,
  and low/mid/high transition-coherence strata.

## Necessary controls only

- `delta_matched`: same learning rate and state budget.
- `delta_official`: stronger predefined Delta rate.
- `apa2_history`: two addresses with their historical observed targets.
- `repeat_current`: two addresses, unconditionally sharing the current target.
- `transport_no_gram`: coherence transport without joint projection.
- `local_preconditioned`: local Gram write direction with only one residual;
  this is a structural control, not an implementation of trained PDN.
- `s3_official`: external reference, not a component ablation.

## Interpretation rule

The mechanism claim is supported only if BC-Delta improves on both Delta
controls and the four structural alternatives, with the advantage concentrated
in coherent transitions and without instability in low-coherence transitions.
