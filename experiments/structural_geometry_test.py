from __future__ import annotations

import json
from pathlib import Path

from benchmark import TEST_SEEDS
from spectral_prefix_combo_search import (
    ENVS, OUT as SPECTRAL_OUT, Spec, parallel, select, summarize, write_csv,
)


OUT = SPECTRAL_OUT.parent / "structural_geometry"
VAL_SEEDS = (1709, 3413)


def make_specs():
    specs = []
    for eta in (0.025, 0.05, 0.075, 0.1):
        specs.append(Spec("delta", eta, 1.0, 1e30, 1.0))
    for eta in (0.075, 0.1, 0.125, 0.15, 0.2):
        specs.append(Spec("structural_global", eta, 1.0, 1e30, 1.0))
        specs.append(Spec("structural_spectral", eta, 1.0, 1e30, 1.0))
    for eta in (0.05, 0.075, 0.1, 0.125, 0.15, 0.2):
        specs.append(Spec("band_fraction_protect", eta, 1.0, 1e30, 1.0))
    specs.append(Spec("query_protect", 0.05, 1.0, 1e30, 1.0, 0.75, 0.0))
    return tuple(specs)


def report(selected, summary):
    table = {(x["environment"], x["family"]): x for x in summary}
    lines = ["# Parameter-light structural geometry test", "", "## Selected", ""]
    for family, info in sorted(selected.items()):
        lines.append(f"- {family}: `{info['config']}` ({info['validation_mse']:.6f})")
    lines.extend(["", "| Environment | Delta | Fixed query protect | Structural global | Structural spectral | Band-fraction protect |", "|---|---:|---:|---:|---:|---:|"])
    for env in ENVS:
        lines.append(
            f"| {env} | {table[(env, 'delta')]['mse_mean']:.6f} | "
            f"{table[(env, 'query_protect')]['mse_mean']:.6f} | "
            f"{table[(env, 'structural_global')]['mse_mean']:.6f} | "
            f"{table[(env, 'structural_spectral')]['mse_mean']:.6f} | "
            f"{table[(env, 'band_fraction_protect')]['mse_mean']:.6f} |"
        )
    lines.extend(["", "| Family | Mean MSE | Gain vs Delta | Conditions won |", "|---|---:|---:|---:|"])
    delta_mean = sum(table[(env, "delta")]["mse_mean"] for env in ENVS) / len(ENVS)
    for family in ("delta", "query_protect", "structural_global", "structural_spectral", "band_fraction_protect"):
        mean = sum(table[(env, family)]["mse_mean"] for env in ENVS) / len(ENVS)
        gain = 100.0 * (delta_mean - mean) / delta_mean
        wins = sum(table[(env, family)]["mse_mean"] < table[(env, "delta")]["mse_mean"] for env in ENVS)
        lines.append(f"| {family} | {mean:.6f} | {gain:+.2f}% | {wins}/6 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = make_specs()
    val_rows = parallel([(env, seed, 16384, specs) for env in ENVS for seed in VAL_SEEDS])
    write_csv(OUT / "validation.csv", val_rows)
    selected = select(val_rows)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    by_name = {x.name: x for x in specs}
    frozen = tuple(by_name[selected[family]["config"]] for family in sorted(selected))
    test_rows = parallel([(env, seed, 65536, frozen) for env in ENVS for seed in TEST_SEEDS[:3]])
    write_csv(OUT / "per_seed.csv", test_rows)
    summary = summarize(test_rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(report(selected, summary), encoding="utf-8")


if __name__ == "__main__":
    main()
