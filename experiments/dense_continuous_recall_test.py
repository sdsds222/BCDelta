from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from benchmark import TEST_SEEDS
from fuzzy_recall_benchmark import (
    OUT as FUZZY_OUT,
    parallel,
    run_case,
    selected_specs,
)


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "dense_continuous_recall"
ENVIRONMENTS = ("dense_static", "dense_dynamic")
HORIZONS = (16384, 65536, 262144)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["environment"], row["horizon"], row["method"]), []).append(row)
    output = []
    for (environment, horizon, method), items in sorted(grouped.items()):
        values = np.asarray([x["mse"] for x in items], dtype=np.float64)
        output.append({
            "environment": environment,
            "horizon": horizon,
            "method": method,
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)),
            "stable_seeds": int(sum(x["stable"] for x in items)),
            "seed_count": len(items),
            "eval_count_mean": float(np.mean([x["eval_count"] for x in items])),
            "near_count_mean": float(np.mean([x["near_count"] for x in items])),
        })
    return output


def make_report(summary):
    lines = [
        "# Dense continuous fuzzy-recall test", "",
        "Frozen configurations from the corrected fuzzy-recall validation were used.",
        "Route: 97% local steps, 0.5% teleports, 2.5% forced log-uniform revisits,",
        "with 0.97 directional persistence on a 96x96 grid.", "",
    ]
    for environment in ENVIRONMENTS:
        for horizon in HORIZONS:
            items = sorted(
                [x for x in summary if x["environment"] == environment and x["horizon"] == horizon],
                key=lambda x: x["mse_mean"],
            )
            baseline = next(x for x in items if x["method"] == "wk_ek_qk")["mse_mean"]
            lines.extend([
                f"## {environment}, {horizon:,}", "",
                "| Rank | Method | MSE | vs tuned Delta | Stable |",
                "|---:|---|---:|---:|---:|",
            ])
            for rank, item in enumerate(items, 1):
                gain = 100.0 * (baseline - item["mse_mean"]) / baseline
                lines.append(
                    f"| {rank} | {item['method']} | {item['mse_mean']:.6f} | "
                    f"{gain:+.2f}% | {item['stable_seeds']}/{item['seed_count']} |"
                )
            lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    selected = json.loads((FUZZY_OUT / "selected_params.json").read_text(encoding="utf-8"))
    perm_labels, perm_specs, s3_labels, s3_specs = selected_specs(selected)
    tasks = [
        (environment, seed, horizon, perm_labels, perm_specs, s3_labels, s3_specs)
        for environment in ENVIRONMENTS
        for horizon in HORIZONS
        for seed in TEST_SEEDS[: args.seeds]
    ]
    rows = parallel(tasks, args.workers)
    summary = summarize(rows)
    write_csv(OUT / "per_seed.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(make_report(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
