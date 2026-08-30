# Block-Coherent Delta (BC-Delta)

## Overview
This repository contains the core implementation of **BC-Delta**, a spatial memory module designed to solve geometric continuity in spatial trajectories. 

Unlike traditional methods, BC-Delta introduces a **coherent transport mechanism** leveraging **2-Block Gram dual decoupling**. This ensures that the memory state aligns smoothly across local spatial neighborhoods.

## Key Mechanisms
* **Coherent Transport:** Utilizes 2-Block Gram dual decoupling for spatial geometric continuity.
* **Dual Address Contraction:** Mathematically guarantees that the current address contracts by `(1 - eta)`, while the previous address contracts by `(1 - eta * rho_t)`.
* **Parallel Execution:** Structured as a Rank-2 update, natively supporting low-rank associative parallel prefix scan for efficient computation.

## Layout

- `experiments/operators.py`: all eight `a v^T - b [W^T c]^T` permutations for `a,b,c in {k,k1}`, plus S3-Delta.
- `experiments/benchmark.py`: randomized-route validation and frozen short-to-ultralong tests.
- `experiments/s3_interference_test.py`: external, test-only replication of the S3 complex-interference scene.
- `experiments/fuzzy_recall_benchmark.py`: corrected simple-to-complex benchmark in which every target is historical Gaussian-neighborhood recall.
- `experiments/tp_value_benchmark.py`: causal continuous-state estimation with delayed, missing, and noisy measurements plus simple baselines.
- `outputs/`: selected parameters, per-seed results, summaries, and the generated evidence report.
- `paper/`: manuscript sources after the benchmark has established the defensible claim.

The current `k1` is a one-step time-decayed lagged key. It must not be described as a recursive eligibility trace.

## Corrected primary result

The primary task is now the original S3 objective: pre-write recall of the Gaussian-weighted latest historical observations near the current coordinate. Across simple, mixed, and original-complex environments, S3 was best in all 18 horizon-environment conditions. The best lagged-key permutations improved on Delta by only about 0.6%--1.5% at 262K and did not beat S3. See `outputs/fuzzy_recall/FINDINGS_ZH.md` and `outputs/fuzzy_recall/REPORT.md`.

The older six-environment experiment used the current clean field as its target. It is retained only as an online-tracking diagnostic and must not be cited as fuzzy-recall evidence.

The focused TP value test shows a narrower positive result: TP beats Delta and simple predictors under short-delay continuous/mixed streams and 50% random missingness, but fails under jump-dominated routes or long delay. See `outputs/tp_value/FINDINGS_ZH.md`.

## Reproduction

```text
python experiments/benchmark.py --phase validation --workers 6
python experiments/benchmark.py --phase full --workers 6
python experiments/analyze.py
python experiments/s3_interference_test.py --workers 6
python experiments/fuzzy_recall_benchmark.py --phase full --workers 6
python experiments/tp_value_benchmark.py --workers 6
```
