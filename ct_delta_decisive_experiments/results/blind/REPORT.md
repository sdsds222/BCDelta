# BC-Delta decisive benchmark

Frozen S3-style historical fuzzy-recall protocol; five blind seeds unused in development.
The 262K test is restricted to the original complex environments.

## Horizon 16,384

| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| complex_dynamic | 0.264254 | 0.249144 | +5.75% | 0.270958 | 0.267803 | 0.274147 | 0.345577 | 0.255644 |
| complex_static | 0.252486 | 0.249936 | +1.22% | 0.251990 | 0.272050 | 0.256689 | 0.325544 | 0.239805 |
| mixed_dynamic | 0.299623 | 0.287409 | +4.51% | 0.308377 | 0.302151 | 0.315602 | 0.393995 | 0.302351 |
| mixed_static | 0.309997 | 0.309272 | +1.21% | 0.310629 | 0.328045 | 0.315286 | 0.392124 | 0.297600 |
| simple_dynamic | 0.385000 | 0.371967 | +3.52% | 0.382822 | 0.377625 | 0.416917 | 0.454246 | 0.407821 |
| simple_static | 0.393479 | 0.403206 | -2.12% | 0.404617 | 0.409915 | 0.403731 | 0.477967 | 0.372342 |

## Horizon 65,536

| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| complex_dynamic | 0.259566 | 0.238176 | +8.35% | 0.263728 | 0.254303 | 0.271874 | 0.319721 | 0.248757 |
| complex_static | 0.245367 | 0.235296 | +4.16% | 0.243687 | 0.257220 | 0.251994 | 0.290376 | 0.239529 |
| mixed_dynamic | 0.305433 | 0.287546 | +6.15% | 0.308828 | 0.299326 | 0.319122 | 0.384053 | 0.299226 |
| mixed_static | 0.321661 | 0.312428 | +3.16% | 0.319274 | 0.330750 | 0.330610 | 0.388775 | 0.315723 |
| simple_dynamic | 0.400586 | 0.383884 | +4.19% | 0.393863 | 0.387688 | 0.420199 | 0.440930 | 0.391348 |
| simple_static | 0.421871 | 0.411990 | +2.23% | 0.417748 | 0.419542 | 0.431612 | 0.456792 | 0.398229 |

## Horizon 262,144

| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| complex_dynamic | 0.261136 | 0.239865 | +8.24% | 0.264282 | 0.255927 | 0.272541 | 0.320152 | 0.250139 |
| complex_static | 0.246658 | 0.235646 | +4.56% | 0.245195 | 0.257610 | 0.255059 | 0.286968 | 0.242201 |

## Mechanism ablation

Positive values favor CT-Delta; intervals are paired bootstrap 95% CIs.

| Comparison | Gain | 95% CI | Wins |
|---|---:|---:|---:|
| ct_delta_vs_delta_matched | +4.51% | [+4.18, +4.92] | 70/70 |
| ct_delta_vs_delta_official | +6.64% | [+5.66, +7.61] | 61/70 |
| ct_delta_vs_s3_official | +1.35% | [+0.15, +2.30] | 49/70 |
| ct_delta_vs_apa2_history | +4.38% | [+3.86, +4.96] | 65/70 |
| ct_delta_vs_repeat_current | +5.38% | [+4.26, +6.64] | 70/70 |
| ct_delta_vs_transport_no_gram | +7.47% | [+6.56, +8.24] | 66/70 |
| ct_delta_vs_local_preconditioned | +20.78% | [+19.68, +21.89] | 70/70 |

## Coherence boundary

Errors are stratified by squared key cosine: low < .25, mid < .75, high >= .75.

| Method | Low | Mid | High |
|---|---:|---:|---:|
| delta_matched | 0.331040 | 0.270882 | 0.293840 |
| ct_delta | 0.320323 | 0.261771 | 0.278227 |
| CT gain | +3.24% | +3.36% | +5.31% |
