from __future__ import annotations

import argparse
import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark import TEST_SEEDS, reflect, validation_permutation_specs
from operators import PermutationBank, PermutationSpec


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = ROOT / "outputs" / "realistic_tp"
KEY_DIM = 32
VALUE_DIM = 6
MOTIONS = ("cruise", "maneuver")


@dataclass(frozen=True)
class Network:
    dropout: float
    short_max: int
    long_probability: float
    long_min: int
    long_max: int
    noise: float


NETWORKS = {
    "mild": Network(0.10, 4, 0.05, 8, 20, 0.03),
    "busy": Network(0.30, 10, 0.15, 20, 50, 0.05),
    "severe": Network(0.50, 20, 0.25, 40, 100, 0.08),
}


def normalize_rows(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def make_route(length, seed, motion):
    rng = np.random.default_rng(seed + (710003 if motion == "cruise" else 910003))
    points = np.empty((length, 2), dtype=np.float64)
    points[0] = rng.uniform(0.15, 0.85, size=2)
    heading = float(rng.uniform(-math.pi, math.pi))
    speed = 0.005
    turn_rate = 0.0
    for step in range(1, length):
        if motion == "cruise":
            turn_rate = 0.985 * turn_rate + 0.015 * rng.normal(0.0, 0.055)
            if rng.random() < 0.0015:
                turn_rate += rng.normal(0.0, 0.35)
            speed = float(np.clip(0.995 * speed + 0.005 * (0.005 + rng.normal(0.0, 0.0008)), 0.002, 0.009))
        else:
            turn_rate = 0.92 * turn_rate + 0.08 * rng.normal(0.0, 0.16)
            if rng.random() < 0.012:
                turn_rate += rng.normal(0.0, 0.9)
            speed = float(np.clip(0.97 * speed + 0.03 * (0.006 + rng.normal(0.0, 0.002)), 0.001, 0.012))
        heading += turn_rate
        proposal = points[step - 1] + speed * np.asarray([math.cos(heading), math.sin(heading)])
        reflected = reflect(proposal)
        if not np.allclose(reflected, proposal):
            heading += math.pi / 2.0 + rng.normal(0.0, 0.15)
        points[step] = reflected
    return points


def make_world(points, seed):
    rng = np.random.default_rng(seed + 1200007)
    centers = rng.uniform(0.0, 1.0, size=(30, 2))
    radii = np.exp(rng.uniform(np.log(0.035), np.log(0.22), size=30))
    codes = normalize_rows(rng.normal(size=(30, VALUE_DIM)))
    squared = np.sum((points[:, None, :] - centers[None, :, :]) ** 2, axis=2)
    base = np.exp(-squared / (2.0 * radii[None, :] ** 2)) @ codes
    omega = rng.normal(size=(10, 2)) * rng.uniform(1.0, 5.0, size=(10, 1))
    phase = rng.uniform(0.0, 2.0 * math.pi, size=10)
    coeff = rng.normal(size=(10, VALUE_DIM))
    texture = np.sin(2.0 * math.pi * (points @ omega.T) + phase) @ coeff / math.sqrt(10)
    drift_code = normalize_rows(rng.normal(size=(1, VALUE_DIM)))[0]
    time = np.arange(len(points), dtype=np.float64)
    drift = (0.12 * np.sin(2.0 * math.pi * time / 8192.0))[:, None] * drift_code[None, :]
    return normalize_rows(base + 0.30 * texture + drift)


def make_encoder(points, seed):
    rng = np.random.default_rng(seed + 70103)
    frequencies = rng.normal(size=(KEY_DIM // 2, 2)) / 0.09
    phases = 2.0 * math.pi * (points @ frequencies.T)
    keys = np.empty((len(points), KEY_DIM), dtype=np.float64)
    scale = 1.0 / math.sqrt(KEY_DIM // 2)
    keys[:, 0::2] = scale * np.cos(phases)
    keys[:, 1::2] = scale * np.sin(phases)
    return keys


def frozen_specs():
    selected = json.loads((ROOT / "outputs" / "selected_params.json").read_text(encoding="utf-8"))
    candidates = {spec.name: spec for spec in validation_permutation_specs()}
    labels, specs = [], []
    for family, info in sorted(selected.items()):
        if family == "s3":
            continue
        labels.append(family)
        specs.append(candidates[info["config"]])
    labels.append("delta_robust")
    specs.append(PermutationSpec(0, 0, 0, 0.05, 0.0, 16384.0))
    return tuple(labels), tuple(specs)


def noisy_values(clean, seed, noise):
    rng = np.random.default_rng(seed)
    return normalize_rows(clean + noise * rng.normal(size=clean.shape))


def async_case(points, keys, clean, motion, network_name, seed, labels, specs):
    profile = NETWORKS[network_name]
    rng = np.random.default_rng(seed + 300001 + 97 * list(NETWORKS).index(network_name))
    observations = noisy_values(clean, seed + 400003, profile.noise)
    arrivals = [[] for _ in range(len(points) + profile.long_max + 1)]
    delivered = 0
    inversions = 0
    last_source = -1
    for source in range(len(points)):
        if rng.random() < profile.dropout:
            continue
        if rng.random() < profile.long_probability:
            delay = int(rng.integers(profile.long_min, profile.long_max + 1))
        else:
            delay = int(rng.integers(1, profile.short_max + 1))
        arrivals[source + delay].append(source)
        delivered += 1
    bank = PermutationBank(specs, KEY_DIM, VALUE_DIM)
    totals = np.zeros(len(specs), dtype=np.float64)
    last_total = 0.0
    last_value = np.zeros(VALUE_DIM, dtype=np.float64)
    count = 0
    for step in range(len(points)):
        bank.advance(1.0)
        packet_sources = arrivals[step]
        rng.shuffle(packet_sources)
        for source in packet_sources:
            if source < last_source:
                inversions += 1
            last_source = source
            bank.observe(keys[source], observations[source])
            last_value[:] = observations[source]
        if step >= len(points) // 2:
            target = clean[step]
            totals += np.sum((bank.read_current(keys[step]) - target[None, :]) ** 2, axis=1)
            last_total += float(np.sum((last_value - target) ** 2))
            count += 1
    rows = []
    for label, spec, total, active in zip(labels, specs, totals, bank.active):
        rows.append({
            "task": "async_current", "motion": motion, "condition": network_name,
            "seed": seed, "method": label, "mse": float(total / count),
            "stable": bool(active), "dropout": profile.dropout,
            "mean_coordinate_error": "", "out_of_order_events": inversions,
            "delivered_packets": delivered,
        })
    rows.append({
        "task": "async_current", "motion": motion, "condition": network_name,
        "seed": seed, "method": "last_received", "mse": float(last_total / count),
        "stable": True, "dropout": profile.dropout, "mean_coordinate_error": "",
        "out_of_order_events": inversions, "delivered_packets": delivered,
    })
    return rows


def prediction_case(points, keys, clean, motion, seed, labels, specs):
    observations = noisy_values(clean, seed + 800011, 0.03)
    predicted_points = points.copy()
    predicted_points[1:] = reflect(points[:-1] + np.vstack((np.zeros((1, 2)), np.diff(points, axis=0)))[:-1])
    predicted_keys = make_encoder(predicted_points, seed)
    coordinate_error = np.linalg.norm(predicted_points[1:] - points[1:], axis=1)
    bank = PermutationBank(specs, KEY_DIM, VALUE_DIM)
    totals = np.zeros(len(specs), dtype=np.float64)
    last_total = 0.0
    linear_total = 0.0
    count = 0
    previous_value = observations[0].copy()
    for step in range(len(points) - 1):
        bank.advance(1.0)
        bank.observe(keys[step], observations[step])
        if step >= len(points) // 2:
            target = clean[step + 1]
            totals += np.sum((bank.read_current(predicted_keys[step + 1]) - target[None, :]) ** 2, axis=1)
            last_total += float(np.sum((observations[step] - target) ** 2))
            linear = observations[step] + (observations[step] - previous_value)
            linear /= max(float(np.linalg.norm(linear)), 1e-12)
            linear_total += float(np.sum((linear - target) ** 2))
            count += 1
        previous_value[:] = observations[step]
    mean_error = float(np.mean(coordinate_error[len(points) // 2 :]))
    rows = []
    for label, spec, total, active in zip(labels, specs, totals, bank.active):
        rows.append({
            "task": "next_step", "motion": motion, "condition": "constant_velocity",
            "seed": seed, "method": label, "mse": float(total / count),
            "stable": bool(active), "dropout": 0.0,
            "mean_coordinate_error": mean_error, "out_of_order_events": 0,
            "delivered_packets": len(points),
        })
    for method, total in (("current_value", last_total), ("value_linear", linear_total)):
        rows.append({
            "task": "next_step", "motion": motion, "condition": "constant_velocity",
            "seed": seed, "method": method, "mse": float(total / count),
            "stable": True, "dropout": 0.0, "mean_coordinate_error": mean_error,
            "out_of_order_events": 0, "delivered_packets": len(points),
        })
    return rows


def run_seed(seed, length, labels, specs):
    rows = []
    for motion in MOTIONS:
        points = make_route(length, seed, motion)
        clean = make_world(points, seed)
        keys = make_encoder(points, seed)
        for network_name in NETWORKS:
            rows.extend(async_case(points, keys, clean, motion, network_name, seed, labels, specs))
        rows.extend(prediction_case(points, keys, clean, motion, seed, labels, specs))
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["task"], row["motion"], row["condition"], row["method"]), []).append(row)
    output = []
    for (task, motion, condition, method), items in sorted(groups.items()):
        values = np.asarray([x["mse"] for x in items])
        output.append({
            "task": task, "motion": motion, "condition": condition, "method": method,
            "mse_mean": float(values.mean()), "mse_std": float(values.std(ddof=1)),
            "stable_seeds": int(sum(x["stable"] for x in items)), "seed_count": len(items),
        })
    return output


def make_report(summary):
    lines = ["# Realistic raw-TP test", "", "No gate, reorder buffer, learned motion model, or complex baseline is used.", ""]
    for task in ("async_current", "next_step"):
        lines.extend([f"## {task}", "", "| Motion | Condition | Best | MSE | TP MSE | Best Delta | TP vs best Delta |", "|---|---|---|---:|---:|---:|---:|"])
        cases = sorted({(x["motion"], x["condition"]) for x in summary if x["task"] == task})
        for motion, condition in cases:
            items = [x for x in summary if x["task"] == task and x["motion"] == motion and x["condition"] == condition]
            best = min(items, key=lambda x: x["mse_mean"])
            tp = next(x for x in items if x["method"] == "wk_ek1_qk1")
            deltas = [x for x in items if x["method"] in ("wk_ek_qk", "delta_robust")]
            delta = min(deltas, key=lambda x: x["mse_mean"])
            gain = 100.0 * (delta["mse_mean"] - tp["mse_mean"]) / delta["mse_mean"]
            lines.append(f"| {motion} | {condition} | {best['method']} | {best['mse_mean']:.6f} | {tp['mse_mean']:.6f} | {delta['mse_mean']:.6f} | {gain:+.2f}% |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    labels, specs = frozen_specs()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(run_seed, seed, args.length, labels, specs) for seed in TEST_SEEDS[: args.seeds]]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    summary = summarize(rows)
    write_csv(OUT / "per_seed.csv", rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(make_report(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
