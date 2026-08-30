# BC-Delta decisive experiments

This folder is independent of earlier exploratory searches. It contains no
figure-generation code and freezes a minimal S3-style proof/ablation protocol.

```text
python test_invariants.py
python run.py --full --workers 6
python analyze.py
python run.py --full --blind --workers 6
python analyze.py --results-dir results/blind
```

Comparison-seed outputs are written to `results/`; blind-confirmation outputs
use `results/blind/`. Each contains `per_seed.csv`, `summary.csv`,
`ablation.csv`, and a compact `REPORT.md`. These tables are the sole inputs
intended for later paper figures.
