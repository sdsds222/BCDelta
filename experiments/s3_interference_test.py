from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmark import (
    TEST_SEEDS,
    decode_selected,
    validation_permutation_specs,
    validation_s3_specs,
)
from operators import PermutationBank, PermutationSpec, S3Bank, S3Spec


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
S3_BENCHMARK = ROOT.parent / "S3-Delta-final" / "reproducibility_code" / "benchmark.py"
HORIZONS = (16384, 65536, 262144)
REGIMES = ("static", "slow_dynamic")
TP_DELTA = "wk_ek1_qk1"
ORIGINAL_V2 = "wk_ek1_qk"
TUNED_DELTA = "wk_ek_qk"


def load_s3_benchmark():
    name = "s3_external_benchmark"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, S3_BENCHMARK)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {S3_BENCHMARK}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def frozen_methods():
    selected = json.loads((OUT / "selected_params.json").read_text(encoding="utf-8"))
    selected_perm, selected_s3 = decode_selected(
        selected, validation_permutation_specs(), validation_s3_specs()
    )
    permutation_labels = [spec.family for spec in selected_perm]
    permutation_specs = list(selected_perm)

    # Exact dense-Delta setting used by the S3 paper: eta=.05, no forgetting.
    permutation_labels.append("delta_official")
    permutation_specs.append(PermutationSpec(0, 0, 0, 0.05, 0.0, 1e30))

    s3_labels = ["s3_frozen", "s3_official"]
    s3_specs = [selected_s3[0], S3Spec(0.10, 65536.0, 0.25)]
    return tuple(permutation_labels), tuple(permutation_specs), tuple(s3_labels), tuple(s3_specs)


def run_case(regime, seed, horizon):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case = external.build_case(cfg, regime, seed, horizon)
    intervals = external.variable_intervals(horizon, seed)
    scale = external.frequency_scale(case, cfg)
    perm_labels, perm_specs, s3_labels, s3_specs = frozen_methods()
    key_dim = int(case.keys.shape[1])
    value_dim = int(case.observations.shape[1])
    perm = PermutationBank(perm_specs, key_dim, value_dim)
    s3 = S3Bank(s3_specs, key_dim, value_dim, scale)

    labels = perm_labels + s3_labels
    totals = {label: {group: 0.0 for group in ("all", "exact", "near")} for label in labels}
    counts = {label: {group: 0 for group in ("all", "exact", "near")} for label in labels}

    for step, index_value in enumerate(case.path):
        index = int(index_value)
        key = case.keys[index]
        perm.advance(float(intervals[step]))
        s3.advance(float(intervals[step]))
        kind = int(case.kinds[step])
        if step >= horizon // 2 and case.eval_mask[step] and kind in (1, 2):
            target = case.targets[step]
            group = "exact" if kind == 1 else "near"
            perm_error = np.sum((perm.read_current(key) - target[None, :]) ** 2, axis=1)
            s3_error = np.sum((s3.read_current(key) - target[None, :]) ** 2, axis=1)
            for label, error in zip(perm_labels, perm_error):
                value = float(error)
                totals[label]["all"] += value
                totals[label][group] += value
                counts[label]["all"] += 1
                counts[label][group] += 1
            for label, error in zip(s3_labels, s3_error):
                value = float(error)
                totals[label]["all"] += value
                totals[label][group] += value
                counts[label]["all"] += 1
                counts[label][group] += 1
        value = case.observations[step]
        perm.observe(key, value)
        s3.observe(key, value)

    active = dict(zip(perm_labels, perm.active.tolist()))
    active.update(zip(s3_labels, s3.active.tolist()))
    rows = []
    for label in labels:
        def average(group):
            count = counts[label][group]
            return totals[label][group] / count if count else float("nan")

        rows.append({
            "seed": seed,
            "horizon": horizon,
            "regime": regime,
            "method": label,
            "mse": average("all"),
            "exact_mse": average("exact"),
            "near_mse": average("near"),
            "eval_count": counts[label]["all"],
            "exact_count": counts[label]["exact"],
            "near_count": counts[label]["near"],
            "stable": bool(active[label]),
        })
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    def available_mean(items, field):
        values = np.asarray([row[field] for row in items], dtype=np.float64)
        finite = values[np.isfinite(values)]
        return float(finite.mean()) if len(finite) else float("nan")

    groups = {}
    for row in rows:
        groups.setdefault((row["horizon"], row["regime"], row["method"]), []).append(row)
    output = []
    for (horizon, regime, method), items in sorted(groups.items()):
        values = np.asarray([row["mse"] for row in items], dtype=np.float64)
        output.append({
            "horizon": horizon,
            "regime": regime,
            "method": method,
            "seed_count": len(items),
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "exact_mse": available_mean(items, "exact_mse"),
            "near_mse": available_mean(items, "near_mse"),
            "stable_seeds": int(sum(row["stable"] for row in items)),
            "eval_count_mean": float(np.mean([row["eval_count"] for row in items])),
            "exact_count_mean": float(np.mean([row["exact_count"] for row in items])),
            "near_count_mean": float(np.mean([row["near_count"] for row in items])),
        })
    return output


def bootstrap_interval(values, seed=20260830, samples=20000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def paired_results(rows):
    lookup = {
        (row["horizon"], row["regime"], row["seed"], row["method"]): row["mse"]
        for row in rows
    }
    baselines = ("s3_official", "s3_frozen", "delta_official", TUNED_DELTA, ORIGINAL_V2)
    output = []
    for horizon in sorted({row["horizon"] for row in rows}):
        for regime in REGIMES:
            seeds = sorted({row["seed"] for row in rows if row["horizon"] == horizon and row["regime"] == regime})
            target = np.asarray([lookup[(horizon, regime, seed, TP_DELTA)] for seed in seeds])
            for baseline in baselines:
                reference = np.asarray([lookup[(horizon, regime, seed, baseline)] for seed in seeds])
                gains = 100.0 * (reference - target) / reference
                low, high = bootstrap_interval(gains, seed=20260830 + horizon + len(baseline))
                output.append({
                    "horizon": horizon,
                    "regime": regime,
                    "target": TP_DELTA,
                    "baseline": baseline,
                    "gain_percent": float(gains.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "wins": int(np.sum(target < reference)),
                    "ties": int(np.sum(target == reference)),
                    "seed_count": len(seeds),
                })
    return output


def make_findings(summary, paired):
    def metric(value):
        return f"{value:.6f}" if np.isfinite(value) else "N/A"

    lines = [
        "# S3 complex-interference external test",
        "",
        "This is a test-only seventh scenario copied from the S3 benchmark generator.",
        "No TP-Delta/permutation hyperparameter was selected on these cases.",
        "It combines multiscale RBF and Voronoi fields, local changes, persistent moves,",
        "teleports, forced revisits, Fourier cross-location interference, and historical",
        "Gaussian-neighbourhood targets. Evaluation is pre-write on the second half.",
        "",
        "`s3_official` uses the paper setting (eta=.10, long HL=65536, short/long=.25);",
        "`s3_frozen` is the S3 setting selected previously on the six KKFWP environments.",
        "",
        "## Mean MSE",
        "",
        "| Horizon | Regime | Method | MSE | Exact | Near | Stable |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    key_methods = (TP_DELTA, "s3_official", "s3_frozen", TUNED_DELTA, "delta_official", ORIGINAL_V2)
    for row in summary:
        if row["method"] in key_methods:
            lines.append(
                f"| {row['horizon']:,} | {row['regime']} | {row['method']} | "
                f"{row['mse_mean']:.6f} | {metric(row['exact_mse'])} | {metric(row['near_mse'])} | "
                f"{row['stable_seeds']}/{row['seed_count']} |"
            )
    lines.extend([
        "",
        "## TP-Delta paired gain",
        "",
        "Positive gain means TP-Delta has lower MSE.",
        "",
        "| Horizon | Regime | Baseline | Gain | 95% bootstrap CI | Wins |",
        "|---:|---|---|---:|---:|---:|",
    ])
    for row in paired:
        if row["baseline"] in ("s3_official", "s3_frozen", TUNED_DELTA, "delta_official"):
            lines.append(
                f"| {row['horizon']:,} | {row['regime']} | {row['baseline']} | "
                f"{row['gain_percent']:.2f}% | [{row['ci95_low']:.2f}%, {row['ci95_high']:.2f}%] | "
                f"{row['wins']}/{row['seed_count']} |"
            )
    lines.extend([
        "",
        "At horizon 262,144 the second-half near-only count is zero because the finite",
        "96x96 grid has saturated; the near-only metric is therefore N/A, not zero error.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() or 1)))
    args = parser.parse_args()
    if not S3_BENCHMARK.exists():
        raise FileNotFoundError(S3_BENCHMARK)
    seeds = TEST_SEEDS[:1] if args.smoke else TEST_SEEDS
    horizons = (4096,) if args.smoke else HORIZONS
    tasks = [(regime, seed, horizon) for horizon in horizons for regime in REGIMES for seed in seeds]
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    rows.sort(key=lambda row: (row["horizon"], row["regime"], row["seed"], row["method"]))
    prefix = "s3_interference_smoke" if args.smoke else "s3_interference"
    write_csv(OUT / f"{prefix}_per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / f"{prefix}_summary.csv", summary)
    paired = paired_results(rows)
    write_csv(OUT / f"{prefix}_paired.csv", paired)
    if not args.smoke:
        (OUT / "S3_INTERFERENCE_FINDINGS.md").write_text(
            make_findings(summary, paired), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
