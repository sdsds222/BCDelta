# BC-Delta decisive benchmark

Frozen S3-style historical fuzzy-recall protocol; five fixed S3 comparison seeds.
The 262K test is restricted to the original complex environments.

## Horizon 16,384

| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| complex_dynamic | 0.212902 | 0.198895 | +7.03% | 0.221540 | 0.221777 | 0.225992 | 0.284541 | 0.211926 |
| complex_static | 0.267890 | 0.264547 | +2.11% | 0.268171 | 0.288146 | 0.272519 | 0.346553 | 0.254571 |
| mixed_dynamic | 0.249428 | 0.238333 | +4.64% | 0.254970 | 0.256831 | 0.262661 | 0.342199 | 0.251068 |
| mixed_static | 0.246150 | 0.240690 | +1.91% | 0.245504 | 0.263170 | 0.249250 | 0.319763 | 0.234584 |
| simple_dynamic | 0.332607 | 0.318747 | +4.33% | 0.334504 | 0.329521 | 0.390546 | 0.383498 | 0.413877 |
| simple_static | 0.274523 | 0.288212 | -5.53% | 0.287510 | 0.294555 | 0.282267 | 0.357638 | 0.257591 |

## Horizon 65,536

| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| complex_dynamic | 0.216650 | 0.196271 | +9.70% | 0.222741 | 0.215548 | 0.228062 | 0.275911 | 0.208750 |
| complex_static | 0.261819 | 0.250600 | +4.79% | 0.259922 | 0.273052 | 0.268366 | 0.313064 | 0.254804 |
| mixed_dynamic | 0.263901 | 0.246576 | +6.79% | 0.266589 | 0.259892 | 0.276618 | 0.335971 | 0.257536 |
| mixed_static | 0.258990 | 0.248988 | +4.06% | 0.256556 | 0.269125 | 0.265344 | 0.311062 | 0.250989 |
| simple_dynamic | 0.354619 | 0.340790 | +4.10% | 0.350834 | 0.345470 | 0.379077 | 0.390340 | 0.362182 |
| simple_static | 0.299610 | 0.292257 | +2.49% | 0.296267 | 0.300191 | 0.306211 | 0.330846 | 0.285054 |

## Horizon 262,144

| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| complex_dynamic | 0.218048 | 0.197958 | +9.46% | 0.221804 | 0.217329 | 0.228204 | 0.274241 | 0.209418 |
| complex_static | 0.259962 | 0.248022 | +5.15% | 0.259226 | 0.271173 | 0.268941 | 0.305478 | 0.255995 |

## Mechanism ablation

Positive values favor CT-Delta; intervals are paired bootstrap 95% CIs.

| Comparison | Gain | 95% CI | Wins |
|---|---:|---:|---:|
| ct_delta_vs_delta_matched | +5.18% | [+4.38, +5.95] | 70/70 |
| ct_delta_vs_delta_official | +8.13% | [+6.48, +9.86] | 61/70 |
| ct_delta_vs_s3_official | +3.13% | [+1.46, +4.84] | 49/70 |
| ct_delta_vs_apa2_history | +5.32% | [+4.20, +6.31] | 65/70 |
| ct_delta_vs_repeat_current | +7.21% | [+5.73, +8.69] | 69/70 |
| ct_delta_vs_transport_no_gram | +8.80% | [+7.40, +10.13] | 66/70 |
| ct_delta_vs_local_preconditioned | +22.92% | [+20.32, +25.00] | 70/70 |

## Coherence boundary

Errors are stratified by squared key cosine: low < .25, mid < .75, high >= .75.

| Method | Low | Mid | High |
|---|---:|---:|---:|
| delta_matched | 0.280567 | 0.227312 | 0.251033 |
| ct_delta | 0.269989 | 0.217556 | 0.236416 |
| CT gain | +3.77% | +4.29% | +5.82% |
