from __future__ import annotations

import argparse
import csv
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from operators import (
    PermutationBank,
    PermutationSpec,
    S3Bank,
    S3Spec,
    permutation_families,
)


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs"

VALIDATION_SEEDS = (1709, 3413)
TEST_SEEDS = (6827, 13649, 27329, 40961, 54713)
ENVIRONMENTS = (
    "smooth_static",
    "smooth_drift",
    "mixed_static",
    "mixed_drift",
    "jump_static",
    "jump_drift",
)
CHECKPOINTS = (4096, 16384, 65536, 262144)
KEY_DIM = 32
VALUE_DIM = 6
GLOBAL_LIMIT = 1e250


@dataclass(frozen=True)
class RouteConfig:
    local_probability: float
    revisit_probability: float
    step_scale: float
    velocity_memory: float


ROUTES = {
    "smooth": RouteConfig(0.94, 0.05, 0.006, 0.97),
    "mixed": RouteConfig(0.70, 0.20, 0.020, 0.82),
    "jump": RouteConfig(0.25, 0.25, 0.040, 0.45),
}


def normalize_rows(values):
    return values / np.maximum(
        np.linalg.norm(values, axis=1, keepdims=True), 1e-12
    )


def reflect(position):
    position = np.mod(position, 2.0)
    return np.where(position <= 1.0, position, 2.0 - position)


def random_route(length, cfg, rng):
    coordinates = np.empty((length, 2), dtype=np.float64)
    coordinates[0] = rng.uniform(0.0, 1.0, size=2)
    velocity = rng.normal(size=2)
    velocity /= max(float(np.linalg.norm(velocity)), 1e-12)
    for step in range(1, length):
        draw = float(rng.random())
        if draw < cfg.local_probability:
            innovation = rng.normal(size=2)
            velocity = cfg.velocity_memory * velocity + (1.0 - cfg.velocity_memory) * innovation
            velocity /= max(float(np.linalg.norm(velocity)), 1e-12)
            coordinates[step] = reflect(
                coordinates[step - 1] + cfg.step_scale * velocity
            )
        elif draw < cfg.local_probability + cfg.revisit_probability:
            if step < 16:
                lag = int(rng.integers(1, step + 1))
            else:
                lag = int(round(math.exp(rng.uniform(math.log(8.0), math.log(step + 1.0)))))
                lag = min(step, max(1, lag))
            coordinates[step] = coordinates[step - lag]
            if rng.random() < 0.35:
                coordinates[step] = reflect(
                    coordinates[step] + 0.25 * cfg.step_scale * rng.normal(size=2)
                )
        else:
            coordinates[step] = rng.uniform(0.0, 1.0, size=2)
            velocity = rng.normal(size=2)
            velocity /= max(float(np.linalg.norm(velocity)), 1e-12)
    return coordinates


def make_fourier_keys(coordinates, seed):
    rng = np.random.default_rng(seed + 70103)
    count = KEY_DIM // 2
    frequencies = rng.normal(size=(count, 2)) / 0.09
    order = np.argsort(np.linalg.norm(frequencies, axis=1))
    frequencies = frequencies[order]
    phases = 2.0 * np.pi * (coordinates @ frequencies.T)
    keys = np.empty((len(coordinates), KEY_DIM), dtype=np.float64)
    scale = 1.0 / math.sqrt(count)
    keys[:, 0::2] = scale * np.cos(phases)
    keys[:, 1::2] = scale * np.sin(phases)
    log_norm = np.log(np.maximum(np.linalg.norm(frequencies, axis=1), 1e-12))
    frequency_scale = (log_norm - log_norm.min()) / max(
        float(log_norm.max() - log_norm.min()), 1e-12
    )
    return keys, frequency_scale


def field_values(coordinates, rng):
    features = 24
    omega = rng.normal(size=(features, 2)) * rng.uniform(1.5, 9.0, size=(features, 1))
    phase = rng.uniform(0.0, 2.0 * np.pi, size=features)
    coefficients = rng.normal(size=(features, VALUE_DIM))
    hidden = np.sin(2.0 * np.pi * (coordinates @ omega.T) + phase)
    values = np.tanh(hidden @ coefficients / math.sqrt(features))
    return normalize_rows(values)


def build_stream(environment, seed, length):
    route_name, regime = environment.split("_", 1)
    rng = np.random.default_rng(seed + 1000003 * ENVIRONMENTS.index(environment))
    coordinates = random_route(length, ROUTES[route_name], rng)
    keys, frequency_scale = make_fourier_keys(coordinates, seed)
    clean_a = field_values(coordinates, rng)
    if regime == "drift":
        clean_b = field_values(coordinates, rng)
        clean_c = field_values(coordinates, rng)
        progress = np.linspace(0.0, 2.0, length)[:, None]
        first = np.minimum(progress, 1.0)
        second = np.maximum(progress - 1.0, 0.0)
        clean = np.where(
            progress <= 1.0,
            (1.0 - first) * clean_a + first * clean_b,
            (1.0 - second) * clean_b + second * clean_c,
        )
        clean = normalize_rows(clean)
        noise = 0.025
    else:
        clean = clean_a
        noise = 0.015
    observations = normalize_rows(clean + noise * rng.normal(size=clean.shape))
    intervals = np.clip(rng.lognormal(-0.5, 1.0, size=length), 0.05, 8.0)
    intervals[0] = 0.0
    intervals[1:] /= float(np.mean(intervals[1:]))
    adjacent_cosine = float(np.mean(np.sum(keys[1:] * keys[:-1], axis=1)))
    return keys, clean, observations, intervals, frequency_scale, adjacent_cosine


def validation_permutation_specs():
    specs = []
    for write_key, erase_key, read_key in permutation_families():
        uses_k1 = bool(write_key or erase_key or read_key)
        traces = (0.2, 0.5, 0.8, 0.95) if uses_k1 else (0.0,)
        for eta in (0.1, 0.2, 0.4, 0.8, 1.0):
            for trace in traces:
                for half_life in (16384.0, 65536.0):
                    specs.append(PermutationSpec(
                        write_key, erase_key, read_key,
                        eta, trace, half_life,
                    ))
    return tuple(specs)


def validation_s3_specs():
    return tuple(
        S3Spec(eta, half_life, ratio)
        for eta in (0.05, 0.1, 0.2, 0.4)
        for half_life in (16384.0, 65536.0)
        for ratio in (0.25, 0.5)
    )


def run_case(environment, seed, length, permutation_specs, s3_specs, checkpoints):
    keys, clean, observations, intervals, frequency_scale, adjacent = build_stream(
        environment, seed, length
    )
    perm = PermutationBank(permutation_specs, KEY_DIM, VALUE_DIM)
    s3 = S3Bank(s3_specs, KEY_DIM, VALUE_DIM, frequency_scale)
    total_perm = np.zeros(len(permutation_specs), dtype=np.float64)
    total_s3 = np.zeros(len(s3_specs), dtype=np.float64)
    milestones = set(checkpoints) | {item // 2 for item in checkpoints}
    snapshots = {}
    for step in range(length):
        dt = float(intervals[step])
        key = keys[step]
        target = clean[step]
        value = observations[step]
        perm.advance(dt)
        s3.advance(dt)
        perm_error = np.sum((perm.read_current(key) - target[None, :]) ** 2, axis=1)
        s3_error = np.sum((s3.read_current(key) - target[None, :]) ** 2, axis=1)
        total_perm += np.minimum(perm_error, GLOBAL_LIMIT)
        total_s3 += np.minimum(s3_error, GLOBAL_LIMIT)
        perm.observe(key, value)
        s3.observe(key, value)
        position = step + 1
        if position in milestones:
            snapshots[position] = (total_perm.copy(), total_s3.copy())

    rows = []
    for horizon in checkpoints:
        perm_tail = (snapshots[horizon][0] - snapshots[horizon // 2][0]) / (horizon // 2)
        s3_tail = (snapshots[horizon][1] - snapshots[horizon // 2][1]) / (horizon // 2)
        for spec, mse, active in zip(permutation_specs, perm_tail, perm.active):
            rows.append({
                "environment": environment,
                "seed": seed,
                "horizon": horizon,
                "method": spec.family,
                "config": spec.name,
                "mse": float(mse),
                "stable": bool(active and np.isfinite(mse) and mse < GLOBAL_LIMIT / horizon),
                "adjacent_key_cosine": adjacent,
            })
        for spec, mse, active in zip(s3_specs, s3_tail, s3.active):
            rows.append({
                "environment": environment,
                "seed": seed,
                "horizon": horizon,
                "method": "s3",
                "config": spec.name,
                "mse": float(mse),
                "stable": bool(active and np.isfinite(mse) and mse < GLOBAL_LIMIT / horizon),
                "adjacent_key_cosine": adjacent,
            })
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def parallel_cases(tasks, workers):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.extend(future.result())
            print(f"finished {completed}/{len(futures)}", flush=True)
    return rows


def select_configs(rows):
    grouped = {}
    for row in rows:
        key = (row["method"], row["config"])
        grouped.setdefault(key, []).append(row)
    by_method = {}
    for (method, config), items in grouped.items():
        stable = all(item["stable"] for item in items)
        score = float(np.mean([item["mse"] for item in items])) if stable else math.inf
        by_method.setdefault(method, []).append((score, config, stable))
    selected = {}
    for method, candidates in by_method.items():
        score, config, stable = min(candidates, key=lambda item: item[0])
        selected[method] = {"config": config, "validation_mse": score, "stable": stable}
    return selected


def decode_selected(selected, perm_specs, s3_specs):
    perm_by_name = {item.name: item for item in perm_specs}
    s3_by_name = {item.name: item for item in s3_specs}
    selected_perm = [perm_by_name[selected[f"w{w}_e{e}_q{q}"]["config"]]
                     for w, e, q in [
                         (("k", "k1")[a], ("k", "k1")[b], ("k", "k1")[c])
                         for a, b, c in permutation_families()
                     ]]
    selected_s3 = [s3_by_name[selected["s3"]["config"]]]
    return tuple(selected_perm), tuple(selected_s3)


def summarize(rows):
    groups = {}
    for row in rows:
        key = (row["horizon"], row["environment"], row["method"])
        groups.setdefault(key, []).append(row)
    output = []
    for (horizon, environment, method), items in sorted(groups.items()):
        values = np.asarray([item["mse"] for item in items], dtype=np.float64)
        output.append({
            "horizon": horizon,
            "environment": environment,
            "method": method,
            "mse_mean": float(np.mean(values)),
            "mse_std": float(np.std(values, ddof=1)),
            "stable_seeds": int(sum(item["stable"] for item in items)),
            "seed_count": len(items),
            "adjacent_key_cosine": float(np.mean([
                item["adjacent_key_cosine"] for item in items
            ])),
        })
    return output


def make_report(selected, summary):
    delta_name = "wk_ek_qk"
    lines = [
        "# KKFWP permutation benchmark",
        "",
        "All hyperparameters were selected on validation seeds 1709 and 3413 at horizon 16,384,",
        "then frozen for five disjoint test seeds. Each permutation is",
        "`a v^T - b [W^T c]^T` with `a,b,c in {k,k1}`. Evaluation is before writing.",
        "",
        "## Selected configurations",
        "",
        "| Method | Validation MSE | Configuration |",
        "|---|---:|---|",
    ]
    for method, info in sorted(selected.items()):
        lines.append(f"| {method} | {info['validation_mse']:.6f} | `{info['config']}` |")
    lines.extend(["", "## Test summary", ""])
    for horizon in CHECKPOINTS:
        lines.extend([
            f"### Horizon {horizon:,}", "",
            "| Environment | Method | MSE mean | SD | Stable seeds |",
            "|---|---|---:|---:|---:|",
        ])
        section = [row for row in summary if row["horizon"] == horizon]
        for environment in ENVIRONMENTS:
            env_rows = [row for row in section if row["environment"] == environment]
            env_rows.sort(key=lambda row: row["mse_mean"])
            for row in env_rows:
                lines.append(
                    f"| {environment} | {row['method']} | {row['mse_mean']:.6f} | "
                    f"{row['mse_std']:.6f} | {row['stable_seeds']}/{row['seed_count']} |"
                )
        lines.append("")
    lines.extend([
        "## Interpretation guardrails", "",
        "- `k1` is the one-step, time-decayed lagged key used by the current prototype; it is not a recursive eligibility trace.",
        "- A method with fewer than five stable seeds is not a viable main method even if its finite runs are accurate.",
        "- The same stream prefixes provide the four horizons, so horizon comparisons are paired but not independent.",
        "- This benchmark tests streaming function recall on randomized routes; it is not a language-model result.",
    ])
    return "\n".join(lines) + "\n"


def run_validation(workers):
    perm_specs = validation_permutation_specs()
    s3_specs = validation_s3_specs()
    tasks = [
        (environment, seed, 16384, perm_specs, s3_specs, (16384,))
        for environment in ENVIRONMENTS
        for seed in VALIDATION_SEEDS
    ]
    rows = parallel_cases(tasks, workers)
    write_csv(OUT / "validation_raw.csv", rows)
    selected = select_configs(rows)
    (OUT / "selected_params.json").write_text(
        json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8"
    )
    return selected, perm_specs, s3_specs


def run_test(selected, perm_specs, s3_specs, workers, smoke=False):
    selected_perm, selected_s3 = decode_selected(selected, perm_specs, s3_specs)
    checkpoints = (4096, 16384) if smoke else CHECKPOINTS
    length = checkpoints[-1]
    seeds = TEST_SEEDS[:2] if smoke else TEST_SEEDS
    environments = ENVIRONMENTS[:2] if smoke else ENVIRONMENTS
    tasks = [
        (environment, seed, length, selected_perm, selected_s3, checkpoints)
        for environment in environments
        for seed in seeds
    ]
    rows = parallel_cases(tasks, workers)
    write_csv(OUT / ("test_smoke.csv" if smoke else "test_per_seed.csv"), rows)
    summary = summarize(rows)
    write_csv(OUT / ("test_smoke_summary.csv" if smoke else "test_summary.csv"), summary)
    if not smoke:
        (OUT / "REPORT.md").write_text(
            make_report(selected, summary), encoding="utf-8"
        )
        manifest = {
            "validation_seeds": list(VALIDATION_SEEDS),
            "test_seeds": list(TEST_SEEDS),
            "environments": list(ENVIRONMENTS),
            "checkpoints": list(CHECKPOINTS),
            "key_dim": KEY_DIM,
            "value_dim": VALUE_DIM,
            "selected": selected,
        }
        (OUT / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("validation", "smoke", "full"), default="full")
    parser.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() or 1)))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "validation":
        run_validation(args.workers)
        return
    if (OUT / "selected_params.json").exists():
        selected = json.loads((OUT / "selected_params.json").read_text(encoding="utf-8"))
        perm_specs = validation_permutation_specs()
        s3_specs = validation_s3_specs()
    else:
        selected, perm_specs, s3_specs = run_validation(args.workers)
    run_test(selected, perm_specs, s3_specs, args.workers, smoke=args.phase == "smoke")


if __name__ == "__main__":
    main()
