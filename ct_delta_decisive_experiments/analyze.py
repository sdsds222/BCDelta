from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
BASELINES = ("delta_matched", "delta_official")
METHOD_ORDER = (
    "delta_matched", "delta_official", "s3_official", "ct_delta",
    "apa2_history", "repeat_current", "transport_no_gram",
    "local_preconditioned",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bootstrap_ci(values, seed):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(20000, len(values)))
    means = values[indices].mean(axis=1)
    return np.quantile(means, (0.025, 0.975))


def clustered_ci(seed_and_gain, seed):
    grouped = {}
    for seed_value, gain in seed_and_gain:
        grouped.setdefault(seed_value, []).append(gain)
    seed_means = np.asarray([
        np.mean(grouped[key]) for key in sorted(grouped)
    ], dtype=np.float64)
    return bootstrap_ci(seed_means, seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", type=Path, default=HERE / "results")
    args = parser.parse_args()
    out = args.results_dir.resolve()
    rows = read_csv(out / "per_seed.csv")
    numeric_metrics = {
        "mse", "exact_mse", "near_mse", "coh_low", "coh_mid", "coh_high"
    }
    for row in rows:
        for key in numeric_metrics:
            row[key] = float(row[key])
        row["horizon"] = int(row["horizon"])
        row["seed"] = int(row["seed"])

    lookup = {
        (r["horizon"], r["environment"], r["seed"], r["method"]): r
        for r in rows
    }
    groups = {}
    for row in rows:
        groups.setdefault(
            (row["horizon"], row["environment"], row["method"]), []
        ).append(row)

    summary = []
    for (horizon, environment, method), items in sorted(groups.items()):
        values = np.asarray([item["mse"] for item in items])
        baseline_means = {
            baseline: np.mean([
                lookup[(horizon, environment, item["seed"], baseline)]["mse"]
                for item in items
            ])
            for baseline in BASELINES
        }
        best_baseline = min(baseline_means, key=baseline_means.get)
        baseline_values = np.asarray([
            lookup[(horizon, environment, item["seed"], best_baseline)]["mse"]
            for item in items
        ])
        paired_gain = 100.0 * (baseline_values - values) / baseline_values
        low, high = bootstrap_ci(
            paired_gain, 260831 + horizon + sum(map(ord, environment + method))
        )
        summary.append({
            "horizon": horizon,
            "environment": environment,
            "method": method,
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)),
            "delta_reference": best_baseline,
            "gain_vs_strong_delta_pct": float(paired_gain.mean()),
            "gain_ci_low": float(low),
            "gain_ci_high": float(high),
            "wins_vs_strong_delta": int(np.sum(values < baseline_values)),
            "seed_count": len(items),
        })
    write_csv(out / "summary.csv", summary)

    ct_rows = [row for row in rows if row["method"] == "ct_delta"]
    ablations = []
    for comparator in (
        "delta_matched", "delta_official", "s3_official", "apa2_history",
        "repeat_current", "transport_no_gram", "local_preconditioned",
    ):
        seed_and_gain = []
        for row in ct_rows:
            other = lookup[(row["horizon"], row["environment"], row["seed"], comparator)]
            seed_and_gain.append((
                row["seed"], 100.0 * (other["mse"] - row["mse"]) / other["mse"]
            ))
        gains = np.asarray([item[1] for item in seed_and_gain])
        low, high = clustered_ci(
            seed_and_gain, 91007 + sum(map(ord, comparator))
        )
        ablations.append({
            "comparison": f"ct_delta_vs_{comparator}",
            "paired_gain_pct": float(np.mean(gains)),
            "ci_low": float(low),
            "ci_high": float(high),
            "wins": int(np.sum(np.asarray(gains) > 0.0)),
            "pairs": len(gains),
        })
    write_csv(out / "ablation.csv", ablations)

    by_key = {(r["horizon"], r["environment"], r["method"]): r for r in summary}
    lines = [
        "# CT-Delta decisive benchmark", "",
        (
            "Frozen S3-style historical fuzzy-recall protocol; five blind seeds "
            "unused in development." if out.name == "blind" else
            "Frozen S3-style historical fuzzy-recall protocol; five fixed S3 comparison seeds."
        ),
        "The 262K test is restricted to the original complex environments.", "",
    ]
    for horizon in sorted({row["horizon"] for row in summary}):
        environments = sorted({
            row["environment"] for row in summary if row["horizon"] == horizon
        })
        lines.extend([
            f"## Horizon {horizon:,}", "",
            "| Environment | Strong Delta | CT-Delta | Gain | APA-2 | Repeat | No Gram | Gram-1R | S3 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for environment in environments:
            ct = by_key[(horizon, environment, "ct_delta")]
            ref = ct["delta_reference"]
            values = {
                method: by_key[(horizon, environment, method)]["mse_mean"]
                for method in METHOD_ORDER
            }
            lines.append(
                f"| {environment} | {values[ref]:.6f} | {values['ct_delta']:.6f} | "
                f"{ct['gain_vs_strong_delta_pct']:+.2f}% | {values['apa2_history']:.6f} | "
                f"{values['repeat_current']:.6f} | {values['transport_no_gram']:.6f} | "
                f"{values['local_preconditioned']:.6f} | {values['s3_official']:.6f} |"
            )
        lines.append("")

    coherence_rows = {}
    for method in ("delta_matched", "ct_delta"):
        selected = [row for row in rows if row["method"] == method]
        coherence_rows[method] = [
            float(np.mean([
                row[metric] for row in selected if np.isfinite(row[metric])
            ]))
            for metric in ("coh_low", "coh_mid", "coh_high")
        ]
    coherence_gain = 100.0 * (
        np.asarray(coherence_rows["delta_matched"])
        - np.asarray(coherence_rows["ct_delta"])
    ) / np.asarray(coherence_rows["delta_matched"])

    lines.extend([
        "## Mechanism ablation", "",
        "Positive values favor CT-Delta; intervals are paired bootstrap 95% CIs.", "",
        "| Comparison | Gain | 95% CI | Wins |",
        "|---|---:|---:|---:|",
    ])
    for row in ablations:
        lines.append(
            f"| {row['comparison']} | {row['paired_gain_pct']:+.2f}% | "
            f"[{row['ci_low']:+.2f}, {row['ci_high']:+.2f}] | "
            f"{row['wins']}/{row['pairs']} |"
        )

    lines.extend([
        "", "## Coherence boundary", "",
        "Errors are stratified by squared key cosine: low < .25, mid < .75, high >= .75.", "",
        "| Method | Low | Mid | High |",
        "|---|---:|---:|---:|",
    ])
    for method in ("delta_matched", "ct_delta"):
        cells = coherence_rows[method]
        lines.append(f"| {method} | {cells[0]:.6f} | {cells[1]:.6f} | {cells[2]:.6f} |")
    lines.append(
        f"| CT gain | {coherence_gain[0]:+.2f}% | {coherence_gain[1]:+.2f}% | "
        f"{coherence_gain[2]:+.2f}% |"
    )
    (out / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
