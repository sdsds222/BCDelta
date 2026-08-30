from __future__ import annotations

import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from benchmark import TEST_SEEDS
from fuzzy_recall_benchmark import construct_historical_case
from s3_interference_test import load_s3_benchmark
from spectral_prefix_combo_search import ENVS, Spec, SpectralBank


HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "outputs" / "counterfactual_residual_tp"
ETA = 0.025
EPS = 1e-12
METHODS = ("delta", "residual_tp_raw", "residual_tp_cf", "kernel_block_delta")


class ResidualTP:
    """Delta main memory plus a TP memory trained only on Delta residuals."""

    def __init__(self, key_dim, value_dim, counterfactual):
        self.main = np.zeros((key_dim, value_dim), dtype=np.float64)
        self.aux = np.zeros_like(self.main)
        self.previous = np.zeros(key_dim, dtype=np.float64)
        self.has_previous = False
        self.counterfactual = counterfactual
        self.signal = 0.0
        self.noise = 0.0
        self._main_read = None
        self._aux_read = None

    @property
    def gate(self):
        evidence = self.signal + self.noise
        return self.signal / evidence if evidence > EPS else 0.0

    def read(self, key):
        main_read = self.main.T @ key
        aux_read = self.aux.T @ key
        self._main_read = main_read
        self._aux_read = aux_read
        weight = self.gate if self.counterfactual else 1.0
        return main_read + weight * aux_read

    def observe(self, key, value):
        main_read = self.main.T @ key if self._main_read is None else self._main_read
        aux_read = self.aux.T @ key if self._aux_read is None else self._aux_read
        main_error = value - main_read

        if self.counterfactual:
            base_energy = float(main_error @ main_error)
            full_error = main_error - aux_read
            utility = base_energy - float(full_error @ full_error)
            utility /= max(base_energy + float(aux_read @ aux_read), EPS)
            self.signal += max(utility, 0.0)
            self.noise += max(-utility, 0.0)

        self.main += ETA * np.outer(key, main_error)
        if self.has_previous:
            lagged_read = self.aux.T @ self.previous
            self.aux += ETA * (
                np.outer(key, main_error) - np.outer(self.previous, lagged_read)
            )
        else:
            self.aux += ETA * np.outer(key, main_error - aux_read)

        self.previous[:] = key
        self.has_previous = True
        self._main_read = None
        self._aux_read = None


def run_case(environment, seed, length):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(cfg, environment, seed, length)
    intervals = external.variable_intervals(length, interval_seed)
    scale = external.frequency_scale(case, cfg)
    key_dim = case.keys.shape[1]
    value_dim = case.observations.shape[1]
    raw = ResidualTP(key_dim, value_dim, counterfactual=False)
    cf = ResidualTP(key_dim, value_dim, counterfactual=True)
    block_spec = (Spec("kernel_block_delta", ETA, 1.0, 1e30, 1.0),)
    block = SpectralBank(block_spec, key_dim, value_dim, scale)
    totals = {method: 0.0 for method in METHODS}
    count = 0

    for step, index_value in enumerate(case.path):
        key = case.keys[int(index_value)]
        block.advance(float(intervals[step]))
        if step >= length // 2 and case.eval_mask[step] and int(case.kinds[step]) in (1, 2):
            target = case.targets[step]
            predictions = {
                "delta": raw.main.T @ key,
                "residual_tp_raw": raw.read(key),
                "residual_tp_cf": cf.read(key),
                "kernel_block_delta": block.read(key)[0],
            }
            for method, prediction in predictions.items():
                error = prediction - target
                totals[method] += float(error @ error)
            count += 1
        value = case.observations[step]
        raw.observe(key, value)
        cf.observe(key, value)
        block.observe(key, value)

    return [{
        "environment": environment,
        "seed": seed,
        "horizon": length,
        "method": method,
        "mse": total / count,
        "final_gate": cf.gate if method == "residual_tp_cf" else "",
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
    lookup = {(x["environment"], x["seed"], x["method"]): x["mse"] for x in rows}
    for row in rows:
        groups.setdefault((row["environment"], row["method"]), []).append(row)
    output = []
    for (environment, method), items in sorted(groups.items()):
        values = np.asarray([x["mse"] for x in items])
        output.append({
            "environment": environment,
            "method": method,
            "mse_mean": float(values.mean()),
            "mse_std": float(values.std(ddof=1)),
            "wins_vs_delta": "" if method == "delta" else sum(
                lookup[(environment, seed, method)] < lookup[(environment, seed, "delta")]
                for seed in TEST_SEEDS[:3]
            ),
            "final_gate_mean": (
                float(np.mean([x["final_gate"] for x in items]))
                if method == "residual_tp_cf" else ""
            ),
        })
    return output


def report(summary):
    table = {(x["environment"], x["method"]): x for x in summary}
    lines = [
        "# Counterfactual residual-TP test", "",
        "One shared learning rate; no learned gate or additional scalar is fitted.", "",
        "| Environment | Delta | Residual TP raw | Residual TP + CF | CF gain | Final gate | Kernel block |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for env in ENVS:
        delta = table[(env, "delta")]["mse_mean"]
        candidate = table[(env, "residual_tp_cf")]["mse_mean"]
        lines.append(
            f"| {env} | {delta:.6f} | {table[(env, 'residual_tp_raw')]['mse_mean']:.6f} | "
            f"{candidate:.6f} | {100.0 * (delta - candidate) / delta:+.2f}% | "
            f"{table[(env, 'residual_tp_cf')]['final_gate_mean']:.3f} | "
            f"{table[(env, 'kernel_block_delta')]['mse_mean']:.6f} |"
        )
    lines.extend(["", "| Method | Mean MSE | Gain | Conditions | Seeds |", "|---|---:|---:|---:|---:|"])
    delta_mean = sum(table[(env, "delta")]["mse_mean"] for env in ENVS) / len(ENVS)
    for method in METHODS:
        mean = sum(table[(env, method)]["mse_mean"] for env in ENVS) / len(ENVS)
        conditions = sum(
            table[(env, method)]["mse_mean"] < table[(env, "delta")]["mse_mean"]
            for env in ENVS
        )
        seeds = "-" if method == "delta" else sum(
            table[(env, method)]["wins_vs_delta"] for env in ENVS
        )
        lines.append(
            f"| {method} | {mean:.6f} | {100.0 * (delta_mean - mean) / delta_mean:+.2f}% | "
            f"{conditions}/6 | {seeds}/18 |"
        )
    return "\n".join(lines) + "\n"


def main():
    rows = parallel([
        (env, seed, 65536) for env in ENVS for seed in TEST_SEEDS[:3]
    ])
    write_csv(OUT / "per_seed.csv", rows)
    summary = summarize(rows)
    write_csv(OUT / "summary.csv", summary)
    (OUT / "REPORT.md").write_text(report(summary), encoding="utf-8")


if __name__ == "__main__":
    main()
