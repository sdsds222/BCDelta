from __future__ import annotations

import argparse
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark import TEST_SEEDS, build_stream
from operators import PermutationBank, PermutationSpec, S3Bank, S3Spec


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs" / "tp_value"
VALIDATION_SEEDS = (1709, 3413)
ROUTES = ("smooth", "mixed", "jump")
HORIZON = 65536


@dataclass(frozen=True)
class SensorProfile:
    delay: int
    dropout: float
    noise: float


SENSORS = {
    "dense": SensorProfile(1, 0.0, 0.03),
    "delay16": SensorProfile(16, 0.0, 0.03),
    "missing50": SensorProfile(1, 0.5, 0.03),
    "hard": SensorProfile(16, 0.5, 0.10),
}
SCENARIOS = tuple(f"{route}_{sensor}" for route in ROUTES for sensor in SENSORS)


def candidate_specs():
    delta = tuple(
        PermutationSpec(0, 0, 0, eta, 0.0, half_life)
        for eta in (0.025, 0.05, 0.1, 0.2, 0.4)
        for half_life in (16384.0, 65536.0, 1e30)
    )
    tp = tuple(
        PermutationSpec(0, 1, 1, eta, trace, half_life)
        for eta in (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
        for trace in (0.2, 0.5, 0.8, 0.95)
        for half_life in (16384.0, 65536.0, 1e30)
    )
    variant2 = tuple(
        PermutationSpec(0, 1, 0, eta, trace, half_life)
        for eta in (0.05, 0.1, 0.2, 0.4, 0.8, 1.0)
        for trace in (0.2, 0.5, 0.8, 0.95)
        for half_life in (16384.0, 65536.0, 1e30)
    )
    s3 = tuple(
        S3Spec(eta, half_life, ratio)
        for eta in (0.05, 0.1, 0.2, 0.4)
        for half_life in (16384.0, 65536.0)
        for ratio in (0.25, 0.5)
    )
    return delta + tp + variant2, s3


def method_label(spec):
    if spec.family == "wk_ek_qk":
        return "delta"
    if spec.family == "wk_ek1_qk1":
        return "tp"
    if spec.family == "wk_ek1_qk":
        return "variant2"
    raise ValueError(spec.family)


class SimplePredictors:
    def __init__(self, value_dim):
        self.last = np.zeros(value_dim, dtype=np.float64)
        self.ema = np.zeros(value_dim, dtype=np.float64)
        self.previous = np.zeros(value_dim, dtype=np.float64)
        self.last_time = -1
        self.previous_time = -1
        self.count = 0

    def observe(self, value, source_time):
        if self.count:
            self.previous[:] = self.last
            self.previous_time = self.last_time
        self.last[:] = value
        self.last_time = source_time
        if self.count == 0:
            self.ema[:] = value
        else:
            self.ema[:] = 0.2 * value + 0.8 * self.ema
        self.count += 1

    def predictions(self, current_time):
        last = self.last.copy()
        ema = self.ema.copy()
        linear = last.copy()
        if self.count >= 2 and self.last_time > self.previous_time:
            scale = min(16.0, max(0.0, (current_time - self.last_time) / (self.last_time - self.previous_time)))
            linear = last + scale * (last - self.previous)
            norm = float(np.linalg.norm(linear))
            if norm > 1e-12:
                linear /= norm
        return {
            "zero_predictor": np.zeros_like(last),
            "last_value": last,
            "ema": ema,
            "linear_extrapolation": linear,
        }


def make_observations(clean, profile, seed, scenario):
    rng = np.random.default_rng(seed + 400009 + 7919 * SCENARIOS.index(scenario))
    observations = clean + profile.noise * rng.normal(size=clean.shape)
    observations /= np.maximum(np.linalg.norm(observations, axis=1, keepdims=True), 1e-12)
    delivered = rng.random(len(clean)) >= profile.dropout
    return observations, delivered


def run_case(scenario, seed, length, perm_specs, s3_specs, validation):
    route, sensor_name = scenario.split("_", 1)
    profile = SENSORS[sensor_name]
    keys, clean, _, intervals, frequency_scale, adjacent = build_stream(
        f"{route}_drift", seed, length
    )
    observations, delivered = make_observations(clean, profile, seed, scenario)
    perm = PermutationBank(perm_specs, keys.shape[1], clean.shape[1])
    s3 = S3Bank(s3_specs, keys.shape[1], clean.shape[1], frequency_scale)
    simple = SimplePredictors(clean.shape[1])
    perm_total = np.zeros(len(perm_specs), dtype=np.float64)
    s3_total = np.zeros(len(s3_specs), dtype=np.float64)
    simple_total = {name: 0.0 for name in (
        "zero_predictor", "last_value", "ema", "linear_extrapolation",
        "current_noisy_oracle",
    )}
    count = 0
    start = length // 2

    for step in range(length):
        perm.advance(float(intervals[step]))
        s3.advance(float(intervals[step]))
        source = step - profile.delay
        if source >= 0 and delivered[source]:
            perm.observe(keys[source], observations[source])
            s3._contributions = None
            s3.observe(keys[source], observations[source])
            simple.observe(observations[source], source)

        if step >= start:
            target = clean[step]
            perm_error = np.sum((perm.read_current(keys[step]) - target[None, :]) ** 2, axis=1)
            s3_error = np.sum((s3.read_current(keys[step]) - target[None, :]) ** 2, axis=1)
            perm_total += perm_error
            s3_total += s3_error
            for name, prediction in simple.predictions(step).items():
                simple_total[name] += float(np.sum((prediction - target) ** 2))
            simple_total["current_noisy_oracle"] += float(np.sum((observations[step] - target) ** 2))
            count += 1

    rows = []
    for spec, total, active in zip(perm_specs, perm_total, perm.active):
        rows.append({
            "scenario": scenario, "route": route, "sensor": sensor_name,
            "seed": seed, "horizon": length, "method": method_label(spec),
            "config": spec.name, "mse": float(total / count),
            "stable": bool(active), "adjacent_key_cosine": adjacent,
            "validation": validation,
        })
    for spec, total, active in zip(s3_specs, s3_total, s3.active):
        rows.append({
            "scenario": scenario, "route": route, "sensor": sensor_name,
            "seed": seed, "horizon": length, "method": "s3",
            "config": spec.name, "mse": float(total / count),
            "stable": bool(active), "adjacent_key_cosine": adjacent,
            "validation": validation,
        })
    if not validation:
        for name, total in simple_total.items():
            rows.append({
                "scenario": scenario, "route": route, "sensor": sensor_name,
                "seed": seed, "horizon": length, "method": name,
                "config": name, "mse": float(total / count), "stable": True,
                "adjacent_key_cosine": adjacent, "validation": False,
            })
    return rows


def parallel(tasks, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select_configs(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["method"], row["config"]), []).append(row)
    selected = {}
    for (method, config), items in grouped.items():
        stable = all(row["stable"] and np.isfinite(row["mse"]) for row in items)
        score = float(np.mean([row["mse"] for row in items])) if stable else math.inf
        if method not in selected or score < selected[method]["validation_mse"]:
            selected[method] = {"config": config, "validation_mse": score, "stable": stable}
    return selected


def decode_selected(selected):
    perm_candidates, s3_candidates = candidate_specs()
    perm_map = {spec.name: spec for spec in perm_candidates}
    s3_map = {spec.name: spec for spec in s3_candidates}
    return (
        tuple(perm_map[selected[name]["config"]] for name in ("delta", "tp", "variant2")),
        (s3_map[selected["s3"]["config"]],),
    )


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["scenario"], row["method"]), []).append(row)
    output = []
    for (scenario, method), items in sorted(grouped.items()):
        values = np.asarray([row["mse"] for row in items])
        output.append({
            "scenario": scenario, "method": method,
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "wins_vs_delta": "", "seed_count": len(items),
            "adjacent_key_cosine": float(np.mean([row["adjacent_key_cosine"] for row in items])),
        })
    lookup = {(row["scenario"], row["seed"], row["method"]): row["mse"] for row in rows}
    for row in output:
        if row["method"] != "delta":
            seeds = sorted({item["seed"] for item in rows if item["scenario"] == row["scenario"]})
            wins = sum(
                lookup[(row["scenario"], seed, row["method"])] < lookup[(row["scenario"], seed, "delta")]
                for seed in seeds
            )
            row["wins_vs_delta"] = wins
    return output


def paired(rows):
    lookup = {(row["scenario"], row["seed"], row["method"]): row["mse"] for row in rows}
    output = []
    for scenario in SCENARIOS:
        for target in (
            "tp", "variant2", "s3", "zero_predictor", "last_value", "ema",
            "linear_extrapolation",
        ):
            target_values = np.asarray([lookup[(scenario, seed, target)] for seed in TEST_SEEDS])
            for baseline in ("delta", "last_value"):
                base_values = np.asarray([lookup[(scenario, seed, baseline)] for seed in TEST_SEEDS])
                gains = 100.0 * (base_values - target_values) / base_values
                rng = np.random.default_rng(20260830 + len(scenario) * 101 + len(target))
                index = rng.integers(0, len(gains), size=(20000, len(gains)))
                means = gains[index].mean(axis=1)
                output.append({
                    "scenario": scenario, "target": target, "baseline": baseline,
                    "gain_percent": float(gains.mean()),
                    "ci95_low": float(np.quantile(means, 0.025)),
                    "ci95_high": float(np.quantile(means, 0.975)),
                    "wins": int(np.sum(target_values < base_values)), "seed_count": len(TEST_SEEDS),
                })
    return output


def make_report(selected, summary, paired_rows):
    lines = [
        "# TP causal-estimation value test", "",
        "The current clean target is unavailable at prediction time. Historical measurements",
        "arrive with controlled delay, dropout, and noise. Positive gain means lower MSE.", "",
        "## Selected configurations", "",
    ]
    for method, info in sorted(selected.items()):
        lines.append(f"- {method}: `{info['config']}` (validation MSE {info['validation_mse']:.6f})")
    lines.extend(["", "## TP results", "", "| Scenario | TP MSE | Delta MSE | Zero MSE | Last-value MSE | TP vs Delta | TP vs Last |", "|---|---:|---:|---:|---:|---:|---:|"])
    smap = {(row["scenario"], row["method"]): row for row in summary}
    pmap = {(row["scenario"], row["target"], row["baseline"]): row for row in paired_rows}
    for scenario in SCENARIOS:
        tp = smap[(scenario, "tp")]["mse_mean"]
        delta = smap[(scenario, "delta")]["mse_mean"]
        zero = smap[(scenario, "zero_predictor")]["mse_mean"]
        last = smap[(scenario, "last_value")]["mse_mean"]
        gd = pmap[(scenario, "tp", "delta")]
        gl = pmap[(scenario, "tp", "last_value")]
        lines.append(
            f"| {scenario} | {tp:.6f} | {delta:.6f} | {zero:.6f} | {last:.6f} | "
            f"{gd['gain_percent']:.2f}% ({gd['wins']}/5) | {gl['gain_percent']:.2f}% ({gl['wins']}/5) |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reuse-selection", action="store_true")
    parser.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() or 1)))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.reuse_selection and not args.smoke:
        selected = json.loads((OUT / "selected_params.json").read_text(encoding="utf-8"))
    else:
        perm_candidates, s3_candidates = candidate_specs()
        validation_scenarios = SCENARIOS[:2] if args.smoke else SCENARIOS
        validation_seeds = VALIDATION_SEEDS[:1] if args.smoke else VALIDATION_SEEDS
        validation_length = 4096 if args.smoke else 16384
        validation_tasks = [
            (scenario, seed, validation_length, perm_candidates, s3_candidates, True)
            for scenario in validation_scenarios for seed in validation_seeds
        ]
        validation_rows = parallel(validation_tasks, args.workers)
        selected = select_configs(validation_rows)
        write_csv(OUT / ("validation_smoke.csv" if args.smoke else "validation_raw.csv"), validation_rows)
        if not args.smoke:
            (OUT / "selected_params.json").write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")
    perm_specs, s3_specs = decode_selected(selected)
    test_scenarios = SCENARIOS[:2] if args.smoke else SCENARIOS
    test_seeds = TEST_SEEDS[:1] if args.smoke else TEST_SEEDS
    test_length = 4096 if args.smoke else HORIZON
    test_tasks = [
        (scenario, seed, test_length, perm_specs, s3_specs, False)
        for scenario in test_scenarios for seed in test_seeds
    ]
    rows = parallel(test_tasks, args.workers)
    prefix = "test_smoke" if args.smoke else "test"
    write_csv(OUT / f"{prefix}_per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / f"{prefix}_summary.csv", summary)
    if not args.smoke:
        paired_rows = paired(rows)
        write_csv(OUT / "paired_results.csv", paired_rows)
        (OUT / "REPORT.md").write_text(make_report(selected, summary, paired_rows), encoding="utf-8")


if __name__ == "__main__":
    main()
