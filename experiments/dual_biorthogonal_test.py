from __future__ import annotations

from benchmark import TEST_SEEDS
from spectral_prefix_combo_search import (
    ENVS, OUT as SPECTRAL_OUT, Spec, parallel, summarize, write_csv,
)


OUT = SPECTRAL_OUT.parent / "dual_biorthogonal"
ETA = 0.025
FAMILIES = ("delta", "exact_global", "isometric_global", "dual_biorthogonal")


def report(summary):
    table = {(x["environment"], x["family"]): x for x in summary}
    lines = [
        "# Dual-biorthogonal Delta test", "", f"Shared Delta learning rate: `{ETA}`", "",
        "| Environment | Delta | Scheme 1 | Isometric | Dual | Gain vs Delta | Stable seeds |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for env in ENVS:
        delta = table[(env, "delta")]["mse_mean"]
        dual = table[(env, "dual_biorthogonal")]["mse_mean"]
        lines.append(
            f"| {env} | {delta:.6f} | {table[(env, 'exact_global')]['mse_mean']:.6f} | "
            f"{table[(env, 'isometric_global')]['mse_mean']:.6f} | {dual:.6f} | "
            f"{100.0 * (delta - dual) / delta:+.2f}% | "
            f"{table[(env, 'dual_biorthogonal')]['stable_seeds']}/3 |"
        )
    lines.extend(["", "| Family | Mean MSE | Gain vs Delta | Conditions | Seeds |", "|---|---:|---:|---:|---:|"])
    delta_mean = sum(table[(env, "delta")]["mse_mean"] for env in ENVS) / len(ENVS)
    for family in FAMILIES:
        mean = sum(table[(env, family)]["mse_mean"] for env in ENVS) / len(ENVS)
        gain = 100.0 * (delta_mean - mean) / delta_mean
        conditions = sum(table[(env, family)]["mse_mean"] < table[(env, "delta")]["mse_mean"] for env in ENVS)
        seeds = "-" if family == "delta" else sum(table[(env, family)]["wins_vs_delta"] for env in ENVS)
        lines.append(f"| {family} | {mean:.6f} | {gain:+.2f}% | {conditions}/6 | {seeds}/18 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = tuple(Spec(family, ETA, 1.0, 1e30, 1.0) for family in FAMILIES)
    rows = parallel([(env, seed, 65536, specs) for env in ENVS for seed in TEST_SEEDS[:3]])
    write_csv(OUT / "per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(report(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
