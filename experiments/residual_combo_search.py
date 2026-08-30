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
OUT = HERE.parent / "outputs" / "residual_combo_search"
VAL_SEEDS = (1709, 3413)
ENVS = (
    "dense_static", "dense_dynamic", "mixed_static",
    "mixed_dynamic", "complex_static", "complex_dynamic",
)


@dataclass(frozen=True)
class Spec:
    family: str
    eta: float
    aux: float
    trace: float
    half_life: float

    @property
    def name(self):
        return f"{self.family}__eta-{self.eta:g}__aux-{self.aux:g}__trace-{self.trace:g}__hl-{self.half_life:g}"


def candidates():
    specs = []
    for hl in (65536.0, 1e30):
        for eta in (0.025, 0.05, 0.1, 0.2):
            specs.append(Spec("delta", eta, eta, 0.0, hl))
        for eta in (0.025, 0.05, 0.1, 0.2):
            for ratio in (0.5, 0.75, 1.0, 1.25, 1.5):
                specs.append(Spec("dual_rate", eta, eta * ratio, 0.0, hl))
        for family in ("dual_address", "shared_residual"):
            for eta in (0.05, 0.1):
                for aux in (0.01, 0.025, 0.05):
                    for trace in (0.8, 0.95):
                        specs.append(Spec(family, eta, aux, trace, hl))
        for eta in (0.05, 0.1):
            for beta in (-0.5, -0.25, -0.1, 0.1, 0.25, 0.5):
                for trace in (0.8, 0.95):
                    specs.append(Spec("query_difference", eta, beta, trace, hl))
        for eta in (0.05, 0.1):
            for strength in (0.01, 0.025, 0.05, 0.1):
                for trace in (0.8, 0.95):
                    specs.append(Spec("smooth_residual", eta, strength, trace, hl))
    return tuple(specs)


class ComboBank:
    def __init__(self, specs, key_dim, value_dim):
        self.specs = tuple(specs)
        n = len(specs)
        self.state = np.zeros((n, key_dim, value_dim), dtype=np.float64)
        self.previous = np.zeros((n, key_dim), dtype=np.float64)
        self.has_previous = False
        self.eta = np.asarray([x.eta for x in specs])
        self.aux = np.asarray([x.aux for x in specs])
        self.trace = np.asarray([x.trace for x in specs])
        self.decay = np.asarray([2.0 ** (-1.0 / x.half_life) for x in specs])
        self.masks = {family: np.asarray([x.family == family for x in specs]) for family in {
            "delta", "dual_rate", "dual_address", "shared_residual",
            "query_difference", "smooth_residual",
        }}
        self.active = np.ones(n, dtype=bool)

    def advance(self, dt):
        gamma = self.decay ** max(0.0, float(dt))
        self.state *= gamma[:, None, None]
        if self.has_previous:
            self.previous *= gamma[:, None]

    def read(self, key):
        output = np.einsum("mkd,k->md", self.state, key, optimize=True)
        output[~self.active] = np.inf
        return output

    def observe(self, key, value):
        current = np.broadcast_to(key, self.previous.shape)
        if self.has_previous:
            k1 = self.trace[:, None] * self.previous + (1.0 - self.trace[:, None]) * current
        else:
            k1 = current.copy()
        qk = np.einsum("mkd,mk->md", self.state, current, optimize=True)
        q1 = np.einsum("mkd,mk->md", self.state, k1, optimize=True)
        error = value[None, :] - qk
        update = np.zeros_like(self.state)

        mask = self.masks["delta"]
        update[mask] = self.eta[mask, None, None] * current[mask, :, None] * error[mask, None, :]

        mask = self.masks["dual_rate"]
        update[mask] = (
            self.eta[mask, None, None] * current[mask, :, None] * value[None, None, :]
            - self.aux[mask, None, None] * current[mask, :, None] * qk[mask, None, :]
        )

        mask = self.masks["dual_address"]
        update[mask] = (
            self.eta[mask, None, None] * current[mask, :, None] * error[mask, None, :]
            + self.aux[mask, None, None] * k1[mask, :, None] * (value[None, :] - q1[mask])[:, None, :]
        )

        mask = self.masks["shared_residual"]
        update[mask] = (
            self.eta[mask, None, None] * current[mask, :, None]
            + self.aux[mask, None, None] * k1[mask, :, None]
        ) * error[mask, None, :]

        mask = self.masks["query_difference"]
        corrected = error[mask] + self.aux[mask, None] * (qk[mask] - q1[mask])
        update[mask] = self.eta[mask, None, None] * current[mask, :, None] * corrected[:, None, :]

        mask = self.masks["smooth_residual"]
        update[mask] = (
            self.eta[mask, None, None] * current[mask, :, None] * error[mask, None, :]
            - self.aux[mask, None, None] * (current[mask] - k1[mask])[:, :, None]
            * (qk[mask] - q1[mask])[:, None, :]
        )

        self.state[self.active] += update[self.active]
        self.previous[:] = key
        self.has_previous = True
        norms = np.max(np.abs(self.state), axis=(1, 2))
        bad = (~np.isfinite(norms)) | (norms > 1e12)
        self.active[bad] = False
        self.state[bad] = 0.0


def run_case(environment, seed, length, specs):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(cfg, environment, seed, length)
    intervals = external.variable_intervals(length, interval_seed)
    bank = ComboBank(specs, case.keys.shape[1], case.observations.shape[1])
    total = np.zeros(len(specs), dtype=np.float64)
    count = 0
    for step, index_value in enumerate(case.path):
        key = case.keys[int(index_value)]
        bank.advance(float(intervals[step]))
        if step >= length // 2 and case.eval_mask[step] and int(case.kinds[step]) in (1, 2):
            total += np.sum((bank.read(key) - case.targets[step][None, :]) ** 2, axis=1)
            count += 1
        bank.observe(key, case.observations[step])
    return [{
        "environment": environment, "seed": seed, "horizon": length,
        "family": spec.family, "config": spec.name,
        "mse": float(score / count), "stable": bool(active),
    } for spec, score, active in zip(specs, total, bank.active)]


def parallel(tasks, workers=6):
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(run_case, *task) for task in tasks]
        for index, future in enumerate(as_completed(futures), 1):
            rows.extend(future.result())
            print(f"finished {index}/{len(futures)}", flush=True)
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def select(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault((row["family"], row["config"]), []).append(row)
    selected = {}
    for (family, config), items in grouped.items():
        stable = all(x["stable"] and np.isfinite(x["mse"]) for x in items)
        score = float(np.mean([x["mse"] for x in items])) if stable else math.inf
        if family not in selected or score < selected[family]["validation_mse"]:
            selected[family] = {"config": config, "validation_mse": score}
    return selected


def summarize(rows):
    groups = {}
    for row in rows:
        groups.setdefault((row["environment"], row["family"]), []).append(row)
    output = []
    lookup = {(x["environment"], x["seed"], x["family"]): x["mse"] for x in rows}
    for (env, family), items in sorted(groups.items()):
        values = np.asarray([x["mse"] for x in items])
        wins = "" if family == "delta" else sum(
            lookup[(env, seed, family)] < lookup[(env, seed, "delta")] for seed in TEST_SEEDS[:3]
        )
        output.append({
            "environment": env, "family": family, "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)), "wins_vs_delta": wins,
            "stable_seeds": int(sum(x["stable"] for x in items)),
        })
    return output


def make_report(selected, summary):
    lines = ["# Residual combination search", "", "## Selected configurations", ""]
    for family, info in sorted(selected.items()):
        lines.append(f"- {family}: `{info['config']}` ({info['validation_mse']:.6f})")
    lines.extend(["", "## Frozen 65K test", "", "| Environment | Delta | Best combination | MSE | Gain | Wins |", "|---|---:|---|---:|---:|---:|"])
    for env in ENVS:
        items = [x for x in summary if x["environment"] == env]
        delta = next(x for x in items if x["family"] == "delta")
        best = min((x for x in items if x["family"] != "delta"), key=lambda x: x["mse_mean"])
        gain = 100.0 * (delta["mse_mean"] - best["mse_mean"]) / delta["mse_mean"]
        lines.append(f"| {env} | {delta['mse_mean']:.6f} | {best['family']} | {best['mse_mean']:.6f} | {gain:+.2f}% | {best['wins_vs_delta']}/3 |")
    lines.extend(["", "## Family means", "", "| Family | Mean MSE | Mean gain vs Delta | Condition wins |", "|---|---:|---:|---:|"])
    delta_mean = float(np.mean([x["mse_mean"] for x in summary if x["family"] == "delta"]))
    for family in sorted({x["family"] for x in summary}):
        items = [x for x in summary if x["family"] == family]
        mean = float(np.mean([x["mse_mean"] for x in items]))
        gain = 100.0 * (delta_mean - mean) / delta_mean
        wins = sum(x["mse_mean"] < next(y["mse_mean"] for y in summary if y["environment"] == x["environment"] and y["family"] == "delta") for x in items)
        lines.append(f"| {family} | {mean:.6f} | {gain:+.2f}% | {wins}/6 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = candidates()
    val_tasks = [(env, seed, 16384, specs) for env in ENVS for seed in VAL_SEEDS]
    val_rows = parallel(val_tasks)
    write_csv(OUT / "validation.csv", val_rows)
    selected = select(val_rows)
    (OUT / "selected.json").write_text(json.dumps(selected, indent=2), encoding="utf-8")
    by_name = {x.name: x for x in specs}
    frozen = tuple(by_name[selected[family]["config"]] for family in sorted(selected))
    test_tasks = [(env, seed, 65536, frozen) for env in ENVS for seed in TEST_SEEDS[:3]]
    test_rows = parallel(test_tasks)
    write_csv(OUT / "per_seed.csv", test_rows)
    summary = summarize(test_rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(make_report(selected, summary), encoding="utf-8")


if __name__ == "__main__":
    main()
