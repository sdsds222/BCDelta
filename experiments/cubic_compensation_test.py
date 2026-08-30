from __future__ import annotations

import json

from benchmark import TEST_SEEDS
from spectral_prefix_combo_search import (
    ENVS, OUT as SPECTRAL_OUT, Spec, parallel, select, summarize, write_csv,
)


OUT = SPECTRAL_OUT.parent / "cubic_compensation"
VAL_SEEDS = (1709, 3413)
FAMILIES = ("delta", "exact_global", "isometric_global", "cubic_compensation")


def specs():
    return tuple(
        Spec(family, eta, 1.0, 1e30, 1.0)
        for eta in (0.005, 0.01, 0.025, 0.05, 0.1, 0.2, 0.4)
        for family in FAMILIES
    )


def report(selected, summary):
    table = {(x["environment"], x["family"]): x for x in summary}
    lines = ["# Cubic-overlap compensated Delta test", "", "## Selected", ""]
    for family, info in sorted(selected.items()):
        lines.append(f"- {family}: `{info['config']}` ({info['validation_mse']:.6f})")
    lines.extend([
        "", "| Environment | Delta | Scheme 1 | Isometric | Cubic compensation | Gain vs Delta |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for env in ENVS:
        delta = table[(env, "delta")]["mse_mean"]
        cubic = table[(env, "cubic_compensation")]["mse_mean"]
        lines.append(
            f"| {env} | {delta:.6f} | {table[(env, 'exact_global')]['mse_mean']:.6f} | "
            f"{table[(env, 'isometric_global')]['mse_mean']:.6f} | {cubic:.6f} | "
            f"{100.0 * (delta - cubic) / delta:+.2f}% |"
        )
    lines.extend(["", "| Family | Mean MSE | Gain vs Delta | Conditions won | Seed wins |", "|---|---:|---:|---:|---:|"])
    delta_mean = sum(table[(env, "delta")]["mse_mean"] for env in ENVS) / len(ENVS)
    for family in FAMILIES:
        mean = sum(table[(env, family)]["mse_mean"] for env in ENVS) / len(ENVS)
        gain = 100.0 * (delta_mean - mean) / delta_mean
        wins = sum(table[(env, family)]["mse_mean"] < table[(env, "delta")]["mse_mean"] for env in ENVS)
        seed_wins = "-" if family == "delta" else sum(table[(env, family)]["wins_vs_delta"] for env in ENVS)
        lines.append(f"| {family} | {mean:.6f} | {gain:+.2f}% | {wins}/6 | {seed_wins}/18 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    all_specs = specs()
    validation = parallel([(env, seed, 16384, all_specs) for env in ENVS for seed in VAL_SEEDS])
    write_csv(OUT / "validation.csv", validation)
    selected = select(validation)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    by_name = {x.name: x for x in all_specs}
    frozen = tuple(by_name[selected[family]["config"]] for family in FAMILIES)
    test = parallel([(env, seed, 65536, frozen) for env in ENVS for seed in TEST_SEEDS[:3]])
    write_csv(OUT / "per_seed.csv", test)
    summary = summarize(test)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(report(selected, summary), encoding="utf-8")


if __name__ == "__main__":
    main()
