from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmark import (
    ENVIRONMENTS as STREAM_ENVS,
    TEST_SEEDS,
    build_stream,
)
from fuzzy_recall_benchmark import construct_historical_case
from operators import S3Bank, S3Spec
from s3_interference_test import load_s3_benchmark
from spectral_prefix_combo_search import ENVS as HISTORICAL_ENVS


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "multi_point_block"
HORIZON = 16384
POINTS = (1, 2, 3, 4)
SUITES = {
    "historical_fuzzy": HISTORICAL_ENVS,
    "s3_original": ("static", "slow_dynamic"),
    "stream_current": STREAM_ENVS,
}


class MultiPointBlock:
    """Parameter-free m-address extension of Delta in a local Gram subspace."""

    def __init__(self, points, key_dim, value_dim, eta, half_life):
        self.points = points
        self.state = np.zeros((key_dim, value_dim), dtype=np.float64)
        self.history = []
        self.eta = float(eta)
        self.unit_decay = 2.0 ** (-1.0 / float(half_life))
        self.active = True

    def advance(self, delta_time):
        self.state *= self.unit_decay ** max(0.0, float(delta_time))

    def read(self, key):
        return self.state.T @ key

    def observe(self, key, value):
        addresses = [np.asarray(key, dtype=np.float64)]
        addresses.extend(self.history[: self.points - 1])
        block = np.stack(addresses, axis=1)  # [d_k, m]
        predictions = block.T @ self.state
        current = block[:, 0]
        current_energy = max(float(current @ current), 1e-12)
        address_energy = np.maximum(np.sum(block * block, axis=0), 1e-12)
        overlap = current @ block
        coherence_energy = np.clip(
            overlap * overlap / (current_energy * address_energy), 0.0, 1.0
        )
        coherence_energy[0] = 1.0
        residuals = coherence_energy[:, None] * (value[None, :] - predictions)
        gram = block.T @ block
        correction = block @ np.linalg.pinv(gram, hermitian=True) @ residuals
        self.state += self.eta * correction
        self.history.insert(0, np.asarray(key, dtype=np.float64).copy())
        del self.history[self.points - 1 :]
        norm = float(np.max(np.abs(self.state)))
        if not np.isfinite(norm) or norm > 1e12:
            self.active = False
            self.state[:] = 0.0


def suite_settings(suite):
    if suite == "historical_fuzzy":
        return 0.025, 1e30, S3Spec(0.10, 65536.0, 0.25)
    if suite == "s3_original":
        return 0.05, 1e30, S3Spec(0.10, 65536.0, 0.25)
    return 0.20, 16384.0, S3Spec(0.40, 16384.0, 0.25)


def make_case(suite, environment, seed, horizon):
    if suite == "stream_current":
        keys, clean, observations, intervals, scale, _ = build_stream(
            environment, seed, horizon
        )
        return {
            "keys": keys,
            "observations": observations,
            "intervals": intervals,
            "scale": scale,
            "path": np.arange(horizon, dtype=np.int64),
            "targets": clean,
            "eval_mask": np.ones(horizon, dtype=bool),
            "kinds": np.ones(horizon, dtype=np.uint8),
        }

    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    if suite == "historical_fuzzy":
        case, interval_seed = construct_historical_case(
            cfg, environment, seed, horizon
        )
    else:
        case = external.build_case(cfg, environment, seed, horizon)
        interval_seed = seed
    return {
        "keys": case.keys,
        "observations": case.observations,
        "intervals": external.variable_intervals(horizon, interval_seed),
        "scale": external.frequency_scale(case, cfg),
        "path": case.path,
        "targets": case.targets,
        "eval_mask": case.eval_mask,
        "kinds": case.kinds,
    }


def run_case(suite, environment, seed, horizon):
    data = make_case(suite, environment, seed, horizon)
    eta, half_life, s3_spec = suite_settings(suite)
    key_dim = int(data["keys"].shape[1])
    value_dim = int(data["observations"].shape[1])
    models = {
        points: MultiPointBlock(points, key_dim, value_dim, eta, half_life)
        for points in POINTS
    }
    s3 = S3Bank((s3_spec,), key_dim, value_dim, data["scale"])
    totals = {f"block_m{points}": 0.0 for points in POINTS}
    totals["s3"] = 0.0
    count = 0

    for step, index_value in enumerate(data["path"]):
        key = data["keys"][int(index_value)]
        dt = float(data["intervals"][step])
        for model in models.values():
            model.advance(dt)
        s3.advance(dt)
        kind = int(data["kinds"][step])
        should_eval = (
            step >= horizon // 2
            and bool(data["eval_mask"][step])
            and kind in (1, 2)
        )
        if should_eval:
            target = data["targets"][step]
            for points, model in models.items():
                error = model.read(key) - target
                totals[f"block_m{points}"] += float(error @ error)
            s3_error = s3.read_current(key)[0] - target
            totals["s3"] += float(s3_error @ s3_error)
            count += 1
        value = data["observations"][step]
        for model in models.values():
            model.observe(key, value)
        if not should_eval:
            s3.read_current(key)
        s3.observe(key, value)

    active = {f"block_m{points}": model.active for points, model in models.items()}
    active["s3"] = bool(s3.active[0])
    return [{
        "suite": suite,
        "environment": environment,
        "seed": seed,
        "horizon": horizon,
        "method": method,
        "mse": total / count,
        "stable": active[method],
        "eval_count": count,
        "eta": eta if method != "s3" else s3_spec.eta,
    } for method, total in totals.items()]


def parallel(tasks):
    rows = []
    with ProcessPoolExecutor(max_workers=6) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    lookup = {
        (x["suite"], x["environment"], x["seed"], x["method"]): x["mse"]
        for x in rows
    }
    for row in rows:
        groups.setdefault(
            (row["suite"], row["environment"], row["method"]), []
        ).append(row)
    output = []
    for (suite, environment, method), items in sorted(groups.items()):
        values = np.asarray([x["mse"] for x in items])
        output.append({
            "suite": suite,
            "environment": environment,
            "method": method,
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)),
            "stable_seeds": int(sum(x["stable"] for x in items)),
            "wins_vs_delta": "" if method == "block_m1" else sum(
                lookup[(suite, environment, seed, method)]
                < lookup[(suite, environment, seed, "block_m1")]
                for seed in TEST_SEEDS[:3]
            ),
        })
    return output


def report(summary):
    table = {
        (x["suite"], x["environment"], x["method"]): x for x in summary
    }
    lines = [
        "# Multi-point Block-Delta benchmark", "",
        f"Structural screen at horizon {HORIZON:,}; three frozen test seeds.",
        "No point-count-specific learning rate or extra similarity parameter is used.", "",
    ]
    for suite, environments in SUITES.items():
        eta, half_life, _ = suite_settings(suite)
        lines.extend([
            f"## {suite}", "",
            f"Block learning rate `{eta:g}`, half-life `{half_life:g}`.", "",
            "| Environment | Delta m=1 | m=2 | Gain | m=3 | Gain | m=4 | Gain | S3 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for environment in environments:
            delta = table[(suite, environment, "block_m1")]["mse_mean"]
            cells = []
            for points in (2, 3, 4):
                value = table[(suite, environment, f"block_m{points}")]["mse_mean"]
                cells.extend([f"{value:.6f}", f"{100.0 * (delta - value) / delta:+.2f}%"])
            s3 = table[(suite, environment, "s3")]["mse_mean"]
            lines.append(
                f"| {environment} | {delta:.6f} | " + " | ".join(cells)
                + f" | {s3:.6f} |"
            )
        lines.extend([
            "", "| Method | Mean MSE | Gain vs Delta | Environments | Seeds |",
            "|---|---:|---:|---:|---:|",
        ])
        delta_mean = np.mean([
            table[(suite, env, "block_m1")]["mse_mean"] for env in environments
        ])
        for method in ("block_m1", "block_m2", "block_m3", "block_m4", "s3"):
            mean = np.mean([
                table[(suite, env, method)]["mse_mean"] for env in environments
            ])
            won = sum(
                table[(suite, env, method)]["mse_mean"]
                < table[(suite, env, "block_m1")]["mse_mean"]
                for env in environments
            )
            seeds = "-" if method == "block_m1" else sum(
                table[(suite, env, method)]["wins_vs_delta"] for env in environments
            )
            lines.append(
                f"| {method} | {mean:.6f} | {100.0 * (delta_mean - mean) / delta_mean:+.2f}% | "
                f"{won}/{len(environments)} | {seeds}/{3 * len(environments)} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


def main():
    tasks = [
        (suite, environment, seed, HORIZON)
        for suite, environments in SUITES.items()
        for environment in environments
        for seed in TEST_SEEDS[:3]
    ]
    rows = parallel(tasks)
    write_csv(OUT / "per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(report(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
