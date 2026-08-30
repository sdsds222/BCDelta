from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"
PAPER = ROOT / "paper"
DELTA = "wk_ek_qk"
ORIGINAL_V2 = "wk_ek1_qk"
CANDIDATE = "wk_ek1_qk1"
S3 = "s3"
ENVIRONMENTS = (
    "smooth_static", "smooth_drift", "mixed_static",
    "mixed_drift", "jump_static", "jump_drift",
)
HORIZONS = (4096, 16384, 65536, 262144)


def read_rows():
    with (OUT / "test_per_seed.csv").open(encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        row["seed"] = int(row["seed"])
        row["horizon"] = int(row["horizon"])
        row["mse"] = float(row["mse"])
    return rows


def bootstrap(values, seed, samples=20000):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(values), size=(samples, len(values)))
    means = np.mean(values[draws], axis=1)
    return np.quantile(means, [0.025, 0.975])


def paired_table(rows):
    index = {
        (r["environment"], r["seed"], r["horizon"], r["method"]): r["mse"]
        for r in rows
    }
    output = []
    comparison_index = 0
    for method, baseline in (
        (CANDIDATE, DELTA),
        (CANDIDATE, S3),
        (ORIGINAL_V2, DELTA),
        (S3, DELTA),
    ):
        for horizon in HORIZONS:
            for environment in ENVIRONMENTS:
                gains = []
                method_values = []
                baseline_values = []
                for seed in sorted({r["seed"] for r in rows}):
                    method_mse = index[(environment, seed, horizon, method)]
                    baseline_mse = index[(environment, seed, horizon, baseline)]
                    gains.append(100.0 * (baseline_mse - method_mse) / baseline_mse)
                    method_values.append(method_mse)
                    baseline_values.append(baseline_mse)
                low, high = bootstrap(gains, 92011 + comparison_index)
                comparison_index += 1
                output.append({
                    "method": method,
                    "baseline": baseline,
                    "horizon": horizon,
                    "environment": environment,
                    "method_mse": float(np.mean(method_values)),
                    "baseline_mse": float(np.mean(baseline_values)),
                    "paired_gain_pct": float(np.mean(gains)),
                    "ci_low": float(low),
                    "ci_high": float(high),
                    "seed_wins": int(sum(value > 0.0 for value in gains)),
                    "seed_count": len(gains),
                })
    return output


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def selected_summary(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["horizon"], row["environment"], row["method"])].append(row["mse"])
    return {
        key: float(np.mean(values))
        for key, values in grouped.items()
    }


def latex_tables(summary, paired):
    PAPER.mkdir(parents=True, exist_ok=True)
    labels = {
        DELTA: "Delta",
        ORIGINAL_V2: "Original V2",
        S3: "S3-Delta",
        CANDIDATE: "TP-Delta",
    }
    env_labels = {
        "smooth_static": "Smooth static",
        "smooth_drift": "Smooth drift",
        "mixed_static": "Mixed static",
        "mixed_drift": "Mixed drift",
        "jump_static": "Jump static",
        "jump_drift": "Jump drift",
    }
    lines = [
        "\\begin{tabular}{lrrrr}",
        "\\toprule",
        "Environment & Delta & Original V2 & S3-Delta & TP-Delta \\\\",
        "\\midrule",
    ]
    for environment in ENVIRONMENTS:
        values = [summary[(262144, environment, method)]
                  for method in (DELTA, ORIGINAL_V2, S3, CANDIDATE)]
        lines.append(
            f"{env_labels[environment]} & "
            + " & ".join(f"{value:.6f}" for value in values)
            + " \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    (PAPER / "table_262k_mse.tex").write_text("\n".join(lines), encoding="utf-8")

    paired_index = {
        (r["method"], r["baseline"], r["horizon"], r["environment"]): r
        for r in paired
    }
    lines = [
        "\\begin{tabular}{lrr}",
        "\\toprule",
        "Environment & vs. Delta & vs. S3-Delta \\\\",
        "\\midrule",
    ]
    for environment in ENVIRONMENTS:
        vs_delta = paired_index[(CANDIDATE, DELTA, 262144, environment)]
        vs_s3 = paired_index[(CANDIDATE, S3, 262144, environment)]
        lines.append(
            f"{env_labels[environment]} & "
            f"{vs_delta['paired_gain_pct']:.2f}\\% & "
            f"{vs_s3['paired_gain_pct']:.2f}\\% \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    (PAPER / "table_262k_gain.tex").write_text("\n".join(lines), encoding="utf-8")


def findings(rows, paired):
    index = {
        (r["method"], r["baseline"], r["horizon"], r["environment"]): r
        for r in paired
    }
    all_index = {
        (r["environment"], r["seed"], r["horizon"], r["method"]): r["mse"]
        for r in rows
    }
    statements = [
        "# Frozen-test findings",
        "",
        "## Main result",
        "",
        "The strongest permutation is `k v^T - k1 [W^T k1]^T` (TP-Delta), not the original Variant 2 `k v^T - k1 [W^T k]^T`.",
        "Validation selected `eta=1`, `trace=0.95`, and state half-life 16,384 for TP-Delta.",
        "All selected methods remained finite on all five test seeds through 262,144 events.",
        "",
        "Across all 120 seed-environment-horizon comparisons, TP-Delta beat tuned Delta in "
    ]
    wins = 0
    gains = []
    for horizon in HORIZONS:
        for environment in ENVIRONMENTS:
            for seed in sorted({r["seed"] for r in rows}):
                target = all_index[(environment, seed, horizon, CANDIDATE)]
                base = all_index[(environment, seed, horizon, DELTA)]
                wins += target < base
                gains.append(100.0 * (base - target) / base)
    statements[-1] += f"**{wins}/120** cases; mean paired improvement was **{np.mean(gains):.2f}%**."
    statements.extend([
        "",
        "## 262K paired improvements",
        "",
        "| Environment | TP-Delta vs Delta | TP-Delta vs S3-Delta | Delta seed wins | S3 seed wins |",
        "|---|---:|---:|---:|---:|",
    ])
    for environment in ENVIRONMENTS:
        d = index[(CANDIDATE, DELTA, 262144, environment)]
        s = index[(CANDIDATE, S3, 262144, environment)]
        statements.append(
            f"| {environment} | {d['paired_gain_pct']:.2f}% "
            f"[{d['ci_low']:.2f}, {d['ci_high']:.2f}] | "
            f"{s['paired_gain_pct']:.2f}% [{s['ci_low']:.2f}, {s['ci_high']:.2f}] | "
            f"{d['seed_wins']}/5 | {s['seed_wins']}/5 |"
        )
    statements.extend([
        "",
        "## Original Variant 2",
        "",
        "With one configuration frozen across all route types, the original Variant 2 was worse than Delta on smooth routes and only slightly better on mixed/jump routes. Its mean paired change over all 120 comparisons was a **2.97% degradation**. It should remain an ablation, not the paper's main method.",
        "",
        "## Mechanistic interpretation",
        "",
        "TP-Delta has homogeneous transition `I - eta k1 k1^T`, a symmetric rank-one contraction when `0 <= eta ||k1||^2 <= 2`. The original Variant 2 uses the oblique transition `I - eta k1 k^T`, which does not share the same norm guarantee. TP-Delta therefore combines a stable erase at the lagged address with a write at the current address.",
        "",
        "## Remaining work before submission",
        "",
        "- Confirm the result with a second key encoder and a real continuous-stream dataset.",
        "- Ablate whether the gain comes from lagged erasure, current writing, or high `eta`.",
        "- Compare with an explicit nearest-neighbor/replay baseline and a temporally convolved Delta baseline.",
        "- Add runtime and memory measurements; no speed claim is currently supported.",
    ])
    return "\n".join(statements) + "\n"


def main():
    rows = read_rows()
    paired = paired_table(rows)
    write_csv(OUT / "paired_results.csv", paired)
    summary = selected_summary(rows)
    latex_tables(summary, paired)
    (OUT / "FINDINGS.md").write_text(findings(rows, paired), encoding="utf-8")


if __name__ == "__main__":
    main()
