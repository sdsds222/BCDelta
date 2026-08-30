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
OUT = HERE.parent / "outputs" / "advanced_combo_search"
VAL_SEEDS = (1709, 3413)
ENVS = (
    "dense_static", "dense_dynamic", "mixed_static",
    "mixed_dynamic", "complex_static", "complex_dynamic",
)


@dataclass(frozen=True)
class Spec:
    family: str
    main_eta: float
    aux_eta: float
    trace: float
    main_hl: float
    aux_hl: float
    protect: float = 0.0

    @property
    def name(self):
        return (
            f"{self.family}__main-{self.main_eta:g}__aux-{self.aux_eta:g}__"
            f"trace-{self.trace:g}__mainhl-{self.main_hl:g}__auxhl-{self.aux_hl:g}__"
            f"protect-{self.protect:g}"
        )


def candidates():
    specs = []
    for main_hl in (65536.0, 1e30):
        for main_eta in (0.025, 0.05, 0.1):
            specs.append(Spec("delta", main_eta, 0.0, 0.0, main_hl, main_hl))
        for main_eta in (0.025, 0.05):
            for protect in (0.25, 0.5, 0.75, 1.0):
                for trace in (0.8, 0.95):
                    specs.append(Spec("query_protect", main_eta, 0.0, trace, main_hl, main_hl, protect))
        for family in ("current_boost", "transition_boost"):
            traces = (0.0,) if family == "current_boost" else (0.8, 0.95)
            for main_eta in (0.025, 0.05):
                for aux_eta in (0.025, 0.05, 0.1):
                    for aux_hl in (4096.0, 16384.0):
                        for trace in traces:
                            specs.append(Spec(family, main_eta, aux_eta, trace, main_hl, aux_hl))
    return tuple(specs)


class AdvancedBank:
    def __init__(self, specs, key_dim, value_dim):
        self.specs = tuple(specs)
        n = len(specs)
        self.main = np.zeros((n, key_dim, value_dim), dtype=np.float64)
        self.aux = np.zeros_like(self.main)
        self.previous = np.zeros((n, key_dim), dtype=np.float64)
        self.has_previous = False
        self.main_eta = np.asarray([x.main_eta for x in specs])
        self.aux_eta = np.asarray([x.aux_eta for x in specs])
        self.trace = np.asarray([x.trace for x in specs])
        self.protect = np.asarray([x.protect for x in specs])
        self.main_decay = np.asarray([2.0 ** (-1.0 / x.main_hl) for x in specs])
        self.aux_decay = np.asarray([2.0 ** (-1.0 / x.aux_hl) for x in specs])
        self.is_protect = np.asarray([x.family == "query_protect" for x in specs])
        self.is_current = np.asarray([x.family == "current_boost" for x in specs])
        self.is_transition = np.asarray([x.family == "transition_boost" for x in specs])
        self.active = np.ones(n, dtype=bool)

    def advance(self, dt):
        amount = max(0.0, float(dt))
        main_gamma = self.main_decay ** amount
        aux_gamma = self.aux_decay ** amount
        self.main *= main_gamma[:, None, None]
        self.aux *= aux_gamma[:, None, None]
        if self.has_previous:
            self.previous *= main_gamma[:, None]

    def k1(self, key):
        current = np.broadcast_to(key, self.previous.shape)
        if not self.has_previous:
            return current.copy()
        return self.trace[:, None] * self.previous + (1.0 - self.trace[:, None]) * current

    def read(self, key):
        current = np.broadcast_to(key, self.previous.shape)
        lag = self.k1(key)
        output = np.einsum("mkd,mk->md", self.main, current, optimize=True)
        if np.any(self.is_current):
            output[self.is_current] += np.einsum(
                "mkd,mk->md", self.aux[self.is_current], current[self.is_current], optimize=True
            )
        if np.any(self.is_transition):
            output[self.is_transition] += np.einsum(
                "mkd,mk->md", self.aux[self.is_transition], lag[self.is_transition], optimize=True
            )
        output[~self.active] = np.inf
        return output

    def observe(self, key, value):
        current = np.broadcast_to(key, self.previous.shape)
        lag = self.k1(key)
        q_main = np.einsum("mkd,mk->md", self.main, current, optimize=True)
        main_error = value[None, :] - q_main
        address = current.copy()
        if self.has_previous and np.any(self.is_protect):
            mask = self.is_protect
            overlap = np.sum(lag[mask] * current[mask], axis=1)
            energy = np.maximum(np.sum(lag[mask] * lag[mask], axis=1), 1e-12)
            address[mask] -= (
                self.protect[mask] * overlap / energy
            )[:, None] * lag[mask]
        self.main[self.active] += (
            self.main_eta[self.active, None, None]
            * address[self.active, :, None]
            * main_error[self.active, None, :]
        )

        if np.any(self.is_current):
            mask = self.is_current & self.active
            q_aux = np.einsum("mkd,mk->md", self.aux[mask], current[mask], optimize=True)
            residual_target = main_error[mask]
            self.aux[mask] += self.aux_eta[mask, None, None] * current[mask, :, None] * (
                residual_target - q_aux
            )[:, None, :]
        if np.any(self.is_transition):
            mask = self.is_transition & self.active
            q_aux = np.einsum("mkd,mk->md", self.aux[mask], lag[mask], optimize=True)
            residual_target = main_error[mask]
            self.aux[mask] += self.aux_eta[mask, None, None] * lag[mask, :, None] * (
                residual_target - q_aux
            )[:, None, :]

        self.previous[:] = key
        self.has_previous = True
        norms = np.maximum(np.max(np.abs(self.main), axis=(1, 2)), np.max(np.abs(self.aux), axis=(1, 2)))
        bad = (~np.isfinite(norms)) | (norms > 1e12)
        self.active[bad] = False
        self.main[bad] = 0.0
        self.aux[bad] = 0.0


def run_case(environment, seed, length, specs):
    external = load_s3_benchmark()
    cfg = external.BenchConfig()
    case, interval_seed = construct_historical_case(cfg, environment, seed, length)
    intervals = external.variable_intervals(length, interval_seed)
    bank = AdvancedBank(specs, case.keys.shape[1], case.observations.shape[1])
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
    lookup = {(x["environment"], x["seed"], x["family"]): x["mse"] for x in rows}
    for row in rows:
        groups.setdefault((row["environment"], row["family"]), []).append(row)
    output = []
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
    lines = ["# Advanced combination search", "", "## Selected", ""]
    for family, info in sorted(selected.items()):
        lines.append(f"- {family}: `{info['config']}` ({info['validation_mse']:.6f})")
    lines.extend(["", "## Frozen 65K test", "", "| Environment | Delta | Query protect | Current boost | Transition boost | Best gain |", "|---|---:|---:|---:|---:|---:|"])
    table = {(x["environment"], x["family"]): x for x in summary}
    for env in ENVS:
        d = table[(env, "delta")]["mse_mean"]
        values = {f: table[(env, f)]["mse_mean"] for f in ("query_protect", "current_boost", "transition_boost")}
        best = min(values, key=values.get)
        gain = 100.0 * (d - values[best]) / d
        lines.append(f"| {env} | {d:.6f} | {values['query_protect']:.6f} | {values['current_boost']:.6f} | {values['transition_boost']:.6f} | {best} {gain:+.2f}% |")
    lines.extend(["", "## Family means", "", "| Family | Mean MSE | Mean gain | Conditions won |", "|---|---:|---:|---:|"])
    delta_mean = float(np.mean([x["mse_mean"] for x in summary if x["family"] == "delta"]))
    for family in sorted({x["family"] for x in summary}):
        items = [x for x in summary if x["family"] == family]
        mean = float(np.mean([x["mse_mean"] for x in items]))
        gain = 100.0 * (delta_mean - mean) / delta_mean
        won = sum(x["mse_mean"] < table[(x["environment"], "delta")]["mse_mean"] for x in items)
        lines.append(f"| {family} | {mean:.6f} | {gain:+.2f}% | {won}/6 |")
    return "\n".join(lines) + "\n"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = candidates()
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
    (OUT / "REPORT.md").write_text(make_report(selected, summary), encoding="utf-8")


if __name__ == "__main__":
    main()
