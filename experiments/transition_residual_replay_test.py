from __future__ import annotations

import csv
import json
import math
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from benchmark import TEST_SEEDS
from fuzzy_recall_benchmark import construct_historical_case
from s3_interference_test import load_s3_benchmark


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "transition_residual_replay"
VAL_SEEDS = (1709, 3413)
VAL_ENVS = ("dense_static", "mixed_static", "complex_static")
TEST_ENVS = (
    "dense_static", "dense_dynamic", "mixed_static",
    "mixed_dynamic", "complex_static", "complex_dynamic",
)


@dataclass(frozen=True)
class Spec:
    family: str
    mu: float
    trace: float
    half_life: float

    @property
    def name(self):
        return f"{self.family}__eta-0.05__mu-{self.mu:g}__trace-{self.trace:g}__hl-{self.half_life:g}"


def candidates():
    specs = []
    for half_life in (65536.0, 1e30):
        specs.append(Spec("delta", 0.0, 0.0, half_life))
        for mu in (0.025, 0.05, 0.1, 0.2):
            specs.append(Spec("delta_x2", mu, 0.0, half_life))
            specs.append(Spec("prev_replay", mu, 1.0, half_life))
            for trace in (0.8, 0.9, 0.95, 0.98):
                specs.append(Spec("trr_delta", mu, trace, half_life))
    return tuple(specs)


class ReplayBank:
    def __init__(self, specs, key_dim, value_dim):
        self.specs = tuple(specs)
        count = len(specs)
        self.state = np.zeros((count, key_dim, value_dim), dtype=np.float64)
        self.previous_key = np.zeros((count, key_dim), dtype=np.float64)
        self.previous_value = np.zeros((count, value_dim), dtype=np.float64)
        self.has_previous = False
        self.mu = np.asarray([s.mu for s in specs])
        self.trace = np.asarray([s.trace for s in specs])
        self.decay = np.asarray([2.0 ** (-1.0 / s.half_life) for s in specs])
        self.is_x2 = np.asarray([s.family == "delta_x2" for s in specs])
        self.is_prev = np.asarray([s.family == "prev_replay" for s in specs])
        self.is_trr = np.asarray([s.family == "trr_delta" for s in specs])
        self.active = np.ones(count, dtype=bool)

    def advance(self, dt):
        gamma = self.decay ** max(0.0, float(dt))
        self.state *= gamma[:, None, None]
        if self.has_previous:
            self.previous_key *= gamma[:, None]

    def read(self, key):
        return np.einsum("mkd,k->md", self.state, key, optimize=True)

    def observe(self, key, value):
        current = np.broadcast_to(key, self.previous_key.shape)
        q = np.einsum("mkd,mk->md", self.state, current, optimize=True)
        self.state += 0.05 * current[:, :, None] * (value[None, :] - q)[:, None, :]
        if self.has_previous:
            replay_key = current.copy()
            replay_value = np.broadcast_to(value, self.previous_value.shape).copy()
            replay_key[self.is_prev] = self.previous_key[self.is_prev]
            replay_value[self.is_prev] = self.previous_value[self.is_prev]
            if np.any(self.is_trr):
                tau = self.trace[self.is_trr, None]
                replay_key[self.is_trr] = tau * self.previous_key[self.is_trr] + (1.0 - tau) * current[self.is_trr]
                replay_value[self.is_trr] = tau * self.previous_value[self.is_trr] + (1.0 - tau) * value[None, :]
            enabled = self.is_x2 | self.is_prev | self.is_trr
            q_replay = np.einsum("mkd,mk->md", self.state, replay_key, optimize=True)
            self.state[enabled] += self.mu[enabled, None, None] * replay_key[enabled, :, None] * (
                replay_value[enabled] - q_replay[enabled]
            )[:, None, :]
        self.previous_key[:] = key
        self.previous_value[:] = value
        self.has_previous = True
        norms = np.max(np.abs(self.state), axis=(1, 2))
        self.active &= np.isfinite(norms) & (norms < 1e12)


def run_case(environment, seed, length, specs):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(cfg, environment, seed, length)
    intervals = external.variable_intervals(length, interval_seed)
    bank = ReplayBank(specs, case.keys.shape[1], case.observations.shape[1])
    total = np.zeros(len(specs), dtype=np.float64)
    count = 0
    for step, index_value in enumerate(case.path):
        key = case.keys[int(index_value)]
        bank.advance(float(intervals[step]))
        kind = int(case.kinds[step])
        if step >= length // 2 and case.eval_mask[step] and kind in (1, 2):
            total += np.sum((bank.read(key) - case.targets[step][None, :]) ** 2, axis=1)
            count += 1
        bank.observe(key, case.observations[step])
    return [{
        "environment": environment, "seed": seed, "horizon": length,
        "family": spec.family, "config": spec.name,
        "mse": float(score / count), "stable": bool(active),
        "eval_count": count,
    } for spec, score, active in zip(specs, total, bank.active)]


def parallel(tasks, workers=6):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    return rows


def select(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["family"], row["config"]), []).append(row)
    selected = {}
    for (family, config), items in grouped.items():
        stable = all(x["stable"] for x in items)
        mse = float(np.mean([x["mse"] for x in items])) if stable else math.inf
        if family not in selected or mse < selected[family]["validation_mse"]:
            selected[family] = {"config": config, "validation_mse": mse}
    return selected


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["environment"], row["family"]), []).append(row)
    output = []
    for (environment, family), items in sorted(groups.items()):
        values = np.asarray([x["mse"] for x in items])
        output.append({
            "environment": environment, "family": family,
            "mse_mean": float(values.mean()), "mse_std": float(values.std(ddof=1)),
            "wins_vs_delta": "", "stable_seeds": int(sum(x["stable"] for x in items)),
        })
    lookup = {(x["environment"], x["seed"], x["family"]): x["mse"] for x in rows}
    for item in output:
        if item["family"] != "delta":
            item["wins_vs_delta"] = sum(
                lookup[(item["environment"], seed, item["family"])] < lookup[(item["environment"], seed, "delta")]
                for seed in TEST_SEEDS[:3]
            )
    return output


def make_report(selected, summary):
    lines = ["# Transition residual replay quick test", "", "## Selected", ""]
    for family, info in sorted(selected.items()):
        lines.append(f"- {family}: `{info['config']}` ({info['validation_mse']:.6f})")
    lines.extend(["", "## Frozen test at 65,536", "", "| Environment | Delta | Delta x2 | Previous replay | TRR-Delta | TRR gain | Wins |", "|---|---:|---:|---:|---:|---:|---:|"])
    table = {(x["environment"], x["family"]): x for x in summary}
    for env in TEST_ENVS:
        d = table[(env, "delta")]["mse_mean"]
        x2 = table[(env, "delta_x2")]["mse_mean"]
        pr = table[(env, "prev_replay")]["mse_mean"]
        trr = table[(env, "trr_delta")]
        gain = 100.0 * (d - trr["mse_mean"]) / d
        lines.append(f"| {env} | {d:.6f} | {x2:.6f} | {pr:.6f} | {trr['mse_mean']:.6f} | {gain:+.2f}% | {trr['wins_vs_delta']}/3 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = candidates()
    val_tasks = [(env, seed, 16384, specs) for env in VAL_ENVS for seed in VAL_SEEDS]
    val_rows = parallel(val_tasks)
    write_csv(OUT / "validation.csv", val_rows)
    selected = select(val_rows)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    spec_map = {x.name: x for x in specs}
    frozen = tuple(spec_map[selected[family]["config"]] for family in ("delta", "delta_x2", "prev_replay", "trr_delta"))
    test_tasks = [(env, seed, 65536, frozen) for env in TEST_ENVS for seed in TEST_SEEDS[:3]]
    test_rows = parallel(test_tasks)
    write_csv(OUT / "per_seed.csv", test_rows)
    summary = summarize(test_rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(make_report(selected, summary), encoding="utf-8")


if __name__ == "__main__":
    main()
