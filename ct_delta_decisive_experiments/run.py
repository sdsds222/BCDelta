from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "experiments"
sys.path.insert(0, str(SOURCE))

from fuzzy_recall_benchmark import construct_historical_case  # noqa: E402
from operators import S3Bank, S3Spec  # noqa: E402
from s3_interference_test import load_s3_benchmark  # noqa: E402

from ct_operators import local_geometry, make_operators  # noqa: E402


OUT = HERE / "results"
SEEDS = (6827, 13649, 27329, 40961, 54713)
BLIND_SEEDS = (82009, 98299, 114689, 131101, 147481)
ENVIRONMENTS = (
    "simple_static", "simple_dynamic",
    "mixed_static", "mixed_dynamic",
    "complex_static", "complex_dynamic",
)
COHERENCE_GROUPS = ("coh_low", "coh_mid", "coh_high")


def group_index(coherence):
    if coherence < 0.25:
        return 0
    if coherence < 0.75:
        return 1
    return 2


def run_case(environment, seed, horizon):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(
        cfg, environment, seed, horizon
    )
    intervals = external.variable_intervals(horizon, interval_seed)
    scale = external.frequency_scale(case, cfg)
    key_dim = int(case.keys.shape[1])
    value_dim = int(case.observations.shape[1])
    methods = make_operators(key_dim, value_dim)
    s3 = S3Bank((S3Spec(0.10, 65536.0, 0.25),), key_dim, value_dim, scale)
    names = tuple(methods) + ("s3_official",)
    totals = {name: np.zeros(6, dtype=np.float64) for name in names}
    counts = np.zeros(6, dtype=np.int64)
    previous_key = None
    previous_value = None

    for step, index_value in enumerate(case.path):
        key = case.keys[int(index_value)]
        geometry = local_geometry(key, previous_key)
        s3.advance(float(intervals[step]))
        kind = int(case.kinds[step])
        evaluate = (
            step >= horizon // 2
            and bool(case.eval_mask[step])
            and kind in (1, 2)
        )
        predictions = {name: method.read(key) for name, method in methods.items()}
        predictions["s3_official"] = s3.read_current(key)[0]
        if evaluate:
            target = case.targets[step]
            exact_or_near = 1 if kind == 1 else 2
            coherence_slot = 3 + group_index(geometry.coherence)
            for name, prediction in predictions.items():
                error = prediction - target
                squared = float(error @ error)
                totals[name][0] += squared
                totals[name][exact_or_near] += squared
                totals[name][coherence_slot] += squared
            counts[0] += 1
            counts[exact_or_near] += 1
            counts[coherence_slot] += 1

        value = case.observations[step]
        for method in methods.values():
            method.observe(geometry, value, previous_value)
        s3.observe(key, value)
        previous_key = np.asarray(key, dtype=np.float64).copy()
        previous_value = np.asarray(value, dtype=np.float64).copy()

    rows = []
    metric_names = ("mse", "exact_mse", "near_mse") + COHERENCE_GROUPS
    stable = {name: method.active for name, method in methods.items()}
    stable["s3_official"] = bool(s3.active[0])
    for name in names:
        row = {
            "environment": environment,
            "seed": seed,
            "horizon": horizon,
            "method": name,
            "stable": stable[name],
            "eval_count": int(counts[0]),
        }
        for index, metric in enumerate(metric_names):
            row[metric] = (
                float(totals[name][index] / counts[index])
                if counts[index] else float("nan")
            )
            row[f"{metric}_count"] = int(counts[index])
        rows.append(row)
    return rows


def tasks(full, seeds):
    if not full:
        return [
            (environment, seed, 16384)
            for environment in ENVIRONMENTS
            for seed in seeds[:3]
        ]
    output = [
        (environment, seed, horizon)
        for horizon in (16384, 65536)
        for environment in ENVIRONMENTS
        for seed in seeds
    ]
    output.extend(
        (environment, seed, 262144)
        for environment in ("complex_static", "complex_dynamic")
        for seed in seeds
    )
    return output


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 1))
    args = parser.parse_args()
    planned = tasks(args.full, BLIND_SEEDS if args.blind else SEEDS)
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_case, *task) for task in planned]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    rows.sort(key=lambda row: (
        int(row["horizon"]), row["environment"], int(row["seed"]), row["method"]
    ))
    destination = OUT / "blind" if args.blind else OUT
    write_csv(destination / "per_seed.csv", rows)


if __name__ == "__main__":
    main()
