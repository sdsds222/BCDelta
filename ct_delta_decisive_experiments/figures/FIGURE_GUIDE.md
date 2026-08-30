# BC-Delta figure guide

1. `fig01_gaussian_fuzzy_recall` — place after the task definition. It shows
   the Gaussian neighborhood, the Fourier-key approximation, and the weighted
   historical target used by the benchmark.
2. `fig02_blind_long_horizon` — main results figure. It uses only the blind
   seeds and reports paired improvement over the stronger predefined Delta.
3. `fig03_mechanism_and_coherence` — ablation figure. It separates trajectory
   transport from APA-style reuse, unconditional transport, Gram removal, and
   one-residual Gram correction; panel B tests the predicted coherence trend.

PDF is the vector version for LaTeX. PNG is a 220-dpi preview. Chinese and
English variants use the same geometry, axes, and data.
