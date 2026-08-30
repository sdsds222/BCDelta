# Frozen-test findings

## Main result

The strongest permutation is `k v^T - k1 [W^T k1]^T` (TP-Delta), not the original Variant 2 `k v^T - k1 [W^T k]^T`.
Validation selected `eta=1`, `trace=0.95`, and state half-life 16,384 for TP-Delta.
All selected methods remained finite on all five test seeds through 262,144 events.

Across all 120 seed-environment-horizon comparisons, TP-Delta beat tuned Delta in **118/120** cases; mean paired improvement was **36.54%**.

## 262K paired improvements

| Environment | TP-Delta vs Delta | TP-Delta vs S3-Delta | Delta seed wins | S3 seed wins |
|---|---:|---:|---:|---:|
| smooth_static | 81.22% [78.22, 84.22] | 77.03% [72.78, 81.27] | 5/5 | 5/5 |
| smooth_drift | 82.66% [81.75, 83.72] | 78.86% [77.58, 80.08] | 5/5 | 5/5 |
| mixed_static | 24.15% [19.82, 28.48] | 19.67% [15.43, 23.91] | 5/5 | 5/5 |
| mixed_drift | 26.04% [18.65, 34.78] | 21.65% [14.29, 30.38] | 5/5 | 5/5 |
| jump_static | 4.69% [3.34, 5.94] | 0.35% [-1.08, 1.72] | 5/5 | 3/5 |
| jump_drift | 4.31% [2.79, 5.65] | 0.18% [-1.60, 1.66] | 5/5 | 3/5 |

## Original Variant 2

With one configuration frozen across all route types, the original Variant 2 was worse than Delta on smooth routes and only slightly better on mixed/jump routes. Its mean paired change over all 120 comparisons was a **2.97% degradation**. It should remain an ablation, not the paper's main method.

## Mechanistic interpretation

TP-Delta has homogeneous transition `I - eta k1 k1^T`, a symmetric rank-one contraction when `0 <= eta ||k1||^2 <= 2`. The original Variant 2 uses the oblique transition `I - eta k1 k^T`, which does not share the same norm guarantee. TP-Delta therefore combines a stable erase at the lagged address with a write at the current address.

## Remaining work before submission

- Confirm the result with a second key encoder and a real continuous-stream dataset.
- Ablate whether the gain comes from lagged erasure, current writing, or high `eta`.
- Compare with an explicit nearest-neighbor/replay baseline and a temporally convolved Delta baseline.
- Add runtime and memory measurements; no speed claim is currently supported.
