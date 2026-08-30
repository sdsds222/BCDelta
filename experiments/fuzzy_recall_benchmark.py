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

from benchmark import TEST_SEEDS
from operators import (
    PermutationBank,
    PermutationSpec,
    S3Bank,
    S3Spec,
    permutation_families,
)
from s3_interference_test import load_s3_benchmark


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs" / "fuzzy_recall"
VALIDATION_SEEDS = (1709, 3413)
HORIZONS = (16384, 65536, 262144)
ENVIRONMENTS = (
    "simple_static",
    "simple_dynamic",
    "mixed_static",
    "mixed_dynamic",
    "complex_static",
    "complex_dynamic",
)
VALUE_DIM = 6


@dataclass(frozen=True)
class RouteProfile:
    local: float
    teleport: float
    persistence: float
    offset: int


PROFILES = {
    "simple": RouteProfile(0.90, 0.02, 0.90, 110003),
    "mixed": RouteProfile(0.76, 0.08, 0.80, 230003),
    # Focused dense-continuous route: almost all steps are adjacent and highly
    # persistent, while a small fraction force short-to-ultralong revisits.
    "dense": RouteProfile(0.97, 0.005, 0.97, 310003),
}


def normalize_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def smooth_field(points, value_dim, rng):
    count = 14
    centers = rng.uniform(0.0, 1.0, size=(count, 2))
    radii = rng.uniform(0.10, 0.30, size=count)
    codes = normalize_rows(rng.normal(size=(count, value_dim)))
    squared = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    return normalize_rows(np.exp(-squared / (2.0 * radii[None, :] ** 2)) @ codes)


def make_profile_path(length, grid, rng, profile):
    path = np.empty(length, dtype=np.int32)
    forced = np.zeros(length, dtype=bool)
    last_seen = np.full(grid * grid, -1, dtype=np.int64)
    row, col = int(rng.integers(grid)), int(rng.integers(grid))
    path[0] = row * grid + col
    last_seen[int(path[0])] = 0
    dr, dc = 0, 1
    moves = np.asarray([
        (-1, -1), (-1, 0), (-1, 1), (0, -1),
        (0, 1), (1, -1), (1, 0), (1, 1),
    ], dtype=np.int32)
    for step in range(1, length):
        draw = float(rng.random())
        if draw < profile.local:
            if rng.random() >= profile.persistence:
                dr, dc = map(int, moves[int(rng.integers(len(moves)))])
            row = min(grid - 1, max(0, row + dr))
            col = min(grid - 1, max(0, col + dc))
        elif draw < profile.local + profile.teleport:
            row, col = int(rng.integers(grid)), int(rng.integers(grid))
        else:
            forced[step] = True
            candidates = []
            for _ in range(8):
                if step < 8:
                    lag = int(rng.integers(1, step + 1))
                else:
                    lag = int(round(math.exp(rng.uniform(math.log(8.0), math.log(step + 1.0)))))
                lag = min(step, max(1, lag))
                target = int(path[step - lag])
                candidates.append((step - int(last_seen[target]), target))
            _, target = max(candidates)
            row, col = divmod(target, grid)
            if rng.random() < 0.35:
                move_r, move_c = moves[int(rng.integers(len(moves)))]
                row = min(grid - 1, max(0, row + int(move_r)))
                col = min(grid - 1, max(0, col + int(move_c)))
        path[step] = row * grid + col
        last_seen[int(path[step])] = step
    return path, forced


def construct_historical_case(cfg, environment, seed, length):
    external = load_s3_benchmark()
    level, regime = environment.split("_", 1)
    if level == "complex":
        original_regime = "static" if regime == "static" else "slow_dynamic"
        return external.build_case(cfg, original_regime, seed, length), seed

    profile = PROFILES[level]
    encoder_seed = seed + profile.offset
    rng = np.random.default_rng(encoder_seed + (0 if regime == "static" else 900001))
    points = external.coordinates(cfg.grid)
    keys = external.make_keys(cfg, encoder_seed, points)
    if level in ("simple", "dense"):
        fields = [smooth_field(points, cfg.value_dim, rng)]
        if regime == "dynamic":
            fields.extend([
                smooth_field(points, cfg.value_dim, rng),
                smooth_field(points, cfg.value_dim, rng),
            ])
    else:
        fields = [external.random_field(points, cfg.value_dim, rng)]
        if regime == "dynamic":
            fields.extend([
                external.changed_field(fields[-1], points, rng),
                external.changed_field(fields[-1], points, rng),
            ])

    path, forced = make_profile_path(length, cfg.grid, rng, profile)
    observations = np.empty((length, cfg.value_dim), dtype=np.float64)
    eval_mask = np.zeros(length, dtype=bool)
    targets = np.zeros((length, cfg.value_dim), dtype=np.float64)
    kinds = np.zeros(length, dtype=np.uint8)
    latest = np.zeros((len(points), cfg.value_dim), dtype=np.float64)
    visited = np.zeros(len(points), dtype=bool)
    offset_r, offset_c, offset_weight = external.kernel_offsets(cfg)

    for step, index_value in enumerate(path):
        index = int(index_value)
        if regime == "static":
            clean = fields[0][index]
        elif level in ("simple", "dense"):
            progress = 2.0 * step / max(1, length - 1)
            epoch = min(1, int(progress))
            fraction = progress - epoch
            clean = (1.0 - fraction) * fields[epoch][index] + fraction * fields[epoch + 1][index]
        else:
            epoch = min(2, (3 * step) // max(1, length))
            clean = fields[epoch][index]
        observation = clean + cfg.observation_noise * rng.normal(size=cfg.value_dim)
        observation /= max(float(np.linalg.norm(observation)), 1e-12)
        observations[step] = observation

        row, col = divmod(index, cfg.grid)
        rr = row + offset_r
        cc = col + offset_c
        valid = (rr >= 0) & (rr < cfg.grid) & (cc >= 0) & (cc < cfg.grid)
        indices = (rr[valid] * cfg.grid + cc[valid]).astype(np.int32)
        kernel = offset_weight[valid]
        mask = visited[indices]
        if step % cfg.eval_stride == 0 or forced[step]:
            eval_mask[step] = True
            if np.any(mask):
                active_indices = indices[mask]
                active_kernel = kernel[mask]
                targets[step] = np.sum(
                    active_kernel[:, None] * latest[active_indices], axis=0
                ) / max(float(np.sum(active_kernel)), 1e-12)
                kinds[step] = 1 if visited[index] else 2
            else:
                kinds[step] = 3
        latest[index] = observation
        visited[index] = True

    case = external.Case(regime, encoder_seed, keys, path, observations, eval_mask, targets, kinds)
    return case, encoder_seed


def permutation_candidates():
    specs = []
    for write_key, erase_key, read_key in permutation_families():
        traces = (0.2, 0.5, 0.8, 0.95) if (write_key or erase_key or read_key) else (0.0,)
        for eta in (0.05, 0.1, 0.2, 0.4, 0.8, 1.0):
            for trace in traces:
                for half_life in (16384.0, 65536.0):
                    specs.append(PermutationSpec(
                        write_key, erase_key, read_key, eta, trace, half_life
                    ))
        for eta in (0.05, 0.1, 0.2):
            for trace in traces:
                specs.append(PermutationSpec(
                    write_key, erase_key, read_key, eta, trace, 1e30
                ))
    return tuple(specs)


def s3_candidates():
    return tuple(
        S3Spec(eta, half_life, ratio)
        for eta in (0.05, 0.1, 0.2, 0.4)
        for half_life in (16384.0, 32768.0, 65536.0)
        for ratio in (0.25, 0.5)
    )


def run_case(environment, seed, horizon, perm_labels, perm_specs, s3_labels, s3_specs):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(cfg, environment, seed, horizon)
    intervals = external.variable_intervals(horizon, interval_seed)
    scale = external.frequency_scale(case, cfg)
    key_dim = int(case.keys.shape[1])
    value_dim = int(case.observations.shape[1])
    perm = PermutationBank(perm_specs, key_dim, value_dim)
    s3 = S3Bank(s3_specs, key_dim, value_dim, scale)
    perm_total = np.zeros((len(perm_specs), 3), dtype=np.float64)
    s3_total = np.zeros((len(s3_specs), 3), dtype=np.float64)
    counts = np.zeros(3, dtype=np.int64)

    for step, index_value in enumerate(case.path):
        key = case.keys[int(index_value)]
        dt = float(intervals[step])
        perm.advance(dt)
        s3.advance(dt)
        kind = int(case.kinds[step])
        if step >= horizon // 2 and case.eval_mask[step] and kind in (1, 2):
            target = case.targets[step]
            group = 1 if kind == 1 else 2
            perm_error = np.sum((perm.read_current(key) - target[None, :]) ** 2, axis=1)
            s3_error = np.sum((s3.read_current(key) - target[None, :]) ** 2, axis=1)
            perm_total[:, 0] += perm_error
            perm_total[:, group] += perm_error
            s3_total[:, 0] += s3_error
            s3_total[:, group] += s3_error
            counts[0] += 1
            counts[group] += 1
        value = case.observations[step]
        perm.observe(key, value)
        s3.observe(key, value)

    rows = []
    group_names = ("mse", "exact_mse", "near_mse")
    for label, spec, total, active in zip(perm_labels, perm_specs, perm_total, perm.active):
        row = {
            "environment": environment, "seed": seed, "horizon": horizon,
            "method": label, "config": spec.name, "stable": bool(active),
            "eval_count": int(counts[0]), "exact_count": int(counts[1]),
            "near_count": int(counts[2]),
        }
        row.update({name: float(total[i] / counts[i]) if counts[i] else float("nan")
                    for i, name in enumerate(group_names)})
        rows.append(row)
    for label, spec, total, active in zip(s3_labels, s3_specs, s3_total, s3.active):
        row = {
            "environment": environment, "seed": seed, "horizon": horizon,
            "method": label, "config": spec.name, "stable": bool(active),
            "eval_count": int(counts[0]), "exact_count": int(counts[1]),
            "near_count": int(counts[2]),
        }
        row.update({name: float(total[i] / counts[i]) if counts[i] else float("nan")
                    for i, name in enumerate(group_names)})
        rows.append(row)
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
        candidate = {"config": config, "validation_mse": score, "stable": stable}
        if method not in selected or score < selected[method]["validation_mse"]:
            selected[method] = candidate
    return selected


def selected_specs(selected):
    perm_map = {spec.name: spec for spec in permutation_candidates()}
    s3_map = {spec.name: spec for spec in s3_candidates()}
    families = tuple(
        f"w{('k', 'k1')[w]}_e{('k', 'k1')[e]}_q{('k', 'k1')[q]}"
        for w, e, q in permutation_families()
    )
    perm_labels = list(families)
    perm_specs = [perm_map[selected[label]["config"]] for label in families]
    perm_labels.append("delta_official")
    perm_specs.append(PermutationSpec(0, 0, 0, 0.05, 0.0, 1e30))
    s3_labels = ["s3_tuned", "s3_official"]
    s3_specs = [s3_map[selected["s3"]["config"]], S3Spec(0.1, 65536.0, 0.25)]
    return tuple(perm_labels), tuple(perm_specs), tuple(s3_labels), tuple(s3_specs)


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["horizon"], row["environment"], row["method"]), []).append(row)
    output = []
    for (horizon, environment, method), items in sorted(grouped.items()):
        values = np.asarray([row["mse"] for row in items], dtype=np.float64)
        output.append({
            "horizon": horizon, "environment": environment, "method": method,
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            "stable_seeds": int(sum(row["stable"] for row in items)),
            "seed_count": len(items),
            "eval_count_mean": float(np.mean([row["eval_count"] for row in items])),
            "near_count_mean": float(np.mean([row["near_count"] for row in items])),
        })
    return output


def paired(rows, samples=10000):
    lookup = {(row["horizon"], row["environment"], row["seed"], row["method"]): row["mse"] for row in rows}
    families = [f"w{('k', 'k1')[w]}_e{('k', 'k1')[e]}_q{('k', 'k1')[q]}" for w, e, q in permutation_families()]
    output = []
    for horizon in HORIZONS:
        for environment in ENVIRONMENTS:
            seeds = TEST_SEEDS
            for target in families:
                target_values = np.asarray([lookup[(horizon, environment, seed, target)] for seed in seeds])
                for baseline in ("wk_ek_qk", "delta_official", "s3_official", "s3_tuned"):
                    base_values = np.asarray([lookup[(horizon, environment, seed, baseline)] for seed in seeds])
                    gains = 100.0 * (base_values - target_values) / base_values
                    rng = np.random.default_rng(20260830 + horizon + len(target) * 31 + len(baseline))
                    index = rng.integers(0, len(gains), size=(samples, len(gains)))
                    means = gains[index].mean(axis=1)
                    output.append({
                        "horizon": horizon, "environment": environment,
                        "target": target, "baseline": baseline,
                        "gain_percent": float(gains.mean()),
                        "ci95_low": float(np.quantile(means, 0.025)),
                        "ci95_high": float(np.quantile(means, 0.975)),
                        "wins": int(np.sum(target_values < base_values)),
                        "seed_count": len(seeds),
                    })
    return output


def make_report(selected, summary, paired_rows):
    lines = [
        "# Corrected fuzzy-recall permutation benchmark", "",
        "Every environment uses the S3 objective: pre-write recall of the Gaussian-weighted",
        "latest historical observations around the current coordinate. Current clean field",
        "prediction is never used as the target.", "", "## Selected configurations", "",
        "| Method | Validation MSE | Config |", "|---|---:|---|",
    ]
    for method, info in sorted(selected.items()):
        lines.append(f"| {method} | {info['validation_mse']:.6f} | `{info['config']}` |")
    lines.extend(["", "## 262K ranking", ""])
    for environment in ENVIRONMENTS:
        lines.extend([f"### {environment}", "", "| Rank | Method | MSE | Stable |", "|---:|---|---:|---:|"])
        items = sorted(
            [row for row in summary if row["horizon"] == 262144 and row["environment"] == environment],
            key=lambda row: row["mse_mean"],
        )
        for rank, row in enumerate(items, start=1):
            lines.append(f"| {rank} | {row['method']} | {row['mse_mean']:.6f} | {row['stable_seeds']}/{row['seed_count']} |")
        lines.append("")
    lines.extend(["## Best permutation versus baselines at 262K", "", "| Environment | Best permutation | vs tuned Delta | vs official S3 |", "|---|---|---:|---:|"])
    for environment in ENVIRONMENTS:
        candidates = [row for row in summary if row["horizon"] == 262144 and row["environment"] == environment and row["method"].startswith("w")]
        best = min(candidates, key=lambda row: row["mse_mean"])["method"]
        delta = next(row for row in paired_rows if row["horizon"] == 262144 and row["environment"] == environment and row["target"] == best and row["baseline"] == "wk_ek_qk")
        s3 = next(row for row in paired_rows if row["horizon"] == 262144 and row["environment"] == environment and row["target"] == best and row["baseline"] == "s3_official")
        lines.append(f"| {environment} | {best} | {delta['gain_percent']:.2f}% ({delta['wins']}/5) | {s3['gain_percent']:.2f}% ({s3['wins']}/5) |")
    return "\n".join(lines) + "\n"


def run_validation(workers, smoke=False):
    perm_specs = permutation_candidates()
    s3_specs = s3_candidates()
    horizon = 4096 if smoke else 16384
    seeds = VALIDATION_SEEDS[:1] if smoke else VALIDATION_SEEDS
    environments = ENVIRONMENTS[:2] if smoke else ENVIRONMENTS
    tasks = [
        (environment, seed, horizon,
         tuple(spec.family for spec in perm_specs), perm_specs,
         tuple("s3" for _ in s3_specs), s3_specs)
        for environment in environments for seed in seeds
    ]
    rows = parallel(tasks, workers)
    write_csv(OUT / ("validation_smoke.csv" if smoke else "validation_raw.csv"), rows)
    return select_configs(rows)


def run_test(selected, workers, smoke=False):
    perm_labels, perm_specs, s3_labels, s3_specs = selected_specs(selected)
    horizons = (4096,) if smoke else HORIZONS
    seeds = TEST_SEEDS[:1] if smoke else TEST_SEEDS
    environments = ENVIRONMENTS[:2] if smoke else ENVIRONMENTS
    tasks = [
        (environment, seed, horizon, perm_labels, perm_specs, s3_labels, s3_specs)
        for horizon in horizons for environment in environments for seed in seeds
    ]
    rows = parallel(tasks, workers)
    prefix = "test_smoke" if smoke else "test"
    write_csv(OUT / f"{prefix}_per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / f"{prefix}_summary.csv", summary)
    if not smoke:
        paired_rows = paired(rows)
        write_csv(OUT / "paired_results.csv", paired_rows)
        (OUT / "REPORT.md").write_text(make_report(selected, summary, paired_rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("smoke", "validation", "test", "full"), default="full")
    parser.add_argument("--workers", type=int, default=max(1, min(6, os.cpu_count() or 1)))
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.phase == "smoke":
        selected = run_validation(args.workers, smoke=True)
        run_test(selected, args.workers, smoke=True)
        return
    if args.phase in ("validation", "full"):
        selected = run_validation(args.workers)
        (OUT / "selected_params.json").write_text(json.dumps(selected, indent=2, sort_keys=True), encoding="utf-8")
        if args.phase == "validation":
            return
    else:
        selected = json.loads((OUT / "selected_params.json").read_text(encoding="utf-8"))
    run_test(selected, args.workers)


if __name__ == "__main__":
    main()
