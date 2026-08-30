#!/usr/bin/env python3
"""Build restrained bilingual BC-Delta experiment figures in the S3 style."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE.parent / "experiments"
sys.path.insert(0, str(SOURCE))
from s3_interference_test import load_s3_benchmark  # noqa: E402

DATA = HERE / "results" / "blind"
FONT_FILE = ROOT / "S3-Delta-final" / "paper" / "fonts" / "NotoSansCJKsc-Regular.otf"
fm.fontManager.addfont(str(FONT_FILE))
FONT_NAME = fm.FontProperties(fname=str(FONT_FILE)).get_name()

mpl.rcParams.update({
    "font.family": FONT_NAME, "font.size": 8.0,
    "axes.titlesize": 9.0, "axes.labelsize": 7.5,
    "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
    "legend.fontsize": 6.5, "mathtext.fontset": "stix",
    "pdf.fonttype": 42, "ps.fonttype": 42, "axes.unicode_minus": False,
})

INK = "#202830"; MUTED = "#66717D"; GRID = "#D7DCE2"
RED = "#C74440"; GRAY = "#7B8794"; WHITE = "#FFFFFF"

TEXT = {
    "zh": {
        "gauss_map": "高斯邻域", "radial": "Fourier 键的径向响应",
        "fuzzy": "邻域观测的模糊汇总", "dx": "相对横向距离",
        "dy": "相对纵向距离", "distance": "空间距离",
        "response": "归一化响应", "ideal": "目标高斯核",
        "fourier": "32 对特征均值", "value": "历史观测值",
        "target": "高斯加权召回目标", "query": "当前查询",
        "perf_long": "复杂扫描中的长程改善", "perf_all": "65K 六环境盲测",
        "stream": "事件流长度", "gain": "相对强 Delta 的均方误差下降（%）",
        "static": "静态", "dynamic": "动态",
        "mech": "必要机制消融", "boundary": "收益随轨迹相干度增强",
        "coherence": "相邻键平方余弦区间",
        "low": "低\n<0.25", "mid": "中\n0.25–0.75", "high": "高\n≥0.75",
        "simple_static": "简单·静态", "simple_dynamic": "简单·动态",
        "mixed_static": "混合·静态", "mixed_dynamic": "混合·动态",
        "complex_static": "复杂·静态", "complex_dynamic": "复杂·动态",
        "delta": "较强 Delta", "apa": "APA-2 历史目标",
        "repeat": "无权当前值传播", "nogram": "相干运输但无 Gram",
        "one": "局部 Gram 单残差",
    },
    "en": {
        "gauss_map": "Gaussian neighborhood", "radial": "Radial Fourier-key response",
        "fuzzy": "Fuzzy neighborhood target", "dx": "relative x distance",
        "dy": "relative y distance", "distance": "spatial distance",
        "response": "normalized response", "ideal": "target Gaussian",
        "fourier": "32-pair feature mean", "value": "historical observation",
        "target": "weighted target", "query": "current query",
        "perf_long": "Long-horizon gain in complex scans", "perf_all": "Blind test across six environments at 65K",
        "stream": "stream length (events)", "gain": "MSE reduction vs. strong Delta (%)",
        "static": "static", "dynamic": "dynamic",
        "mech": "Necessary mechanism ablations", "boundary": "Gain by trajectory coherence",
        "coherence": "squared cosine between adjacent keys",
        "low": "low\n<0.25", "mid": "mid\n0.25–0.75", "high": "high\n≥0.75",
        "simple_static": "simple · static", "simple_dynamic": "simple · dynamic",
        "mixed_static": "mixed · static", "mixed_dynamic": "mixed · dynamic",
        "complex_static": "complex · static", "complex_dynamic": "complex · dynamic",
        "delta": "stronger Delta", "apa": "APA-2 historical targets",
        "repeat": "unweighted transport", "nogram": "transport without Gram",
        "one": "local Gram, one residual",
    },
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def style_axis(ax):
    ax.set_facecolor(WHITE); ax.grid(True, color=GRID, linewidth=0.55, zorder=0)
    ax.tick_params(colors=MUTED, width=0.6, length=2.5)
    for spine in ax.spines.values():
        spine.set_color(INK); spine.set_linewidth(0.7)


def panel(ax, letter, title):
    ax.text(0.0, 1.08, letter, transform=ax.transAxes, color=INK,
            fontweight="bold", fontsize=9, va="bottom")
    ax.text(0.075, 1.08, title, transform=ax.transAxes, color=INK,
            fontweight="bold", fontsize=8, va="bottom")


def save(fig, lang, name):
    out = HERE / "figures" / lang
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf", facecolor="white")
    fig.savefig(out / f"{name}.png", dpi=220, facecolor="white")
    plt.close(fig)


def bootstrap(values, seed=260831):
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(20000, len(values)))
    means = values[index].mean(axis=1)
    return float(values.mean()), *map(float, np.quantile(means, (0.025, 0.975)))


def kernel_data():
    external = load_s3_benchmark()
    sigma = 0.045
    radii = np.linspace(0.0, 0.18, 81)
    angles = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    offsets = np.stack([
        np.repeat(radii, len(angles)) * np.tile(np.cos(angles), len(radii)),
        np.repeat(radii, len(angles)) * np.tile(np.sin(angles), len(radii)),
    ], axis=1)
    axis = np.linspace(-0.16, 0.16, 121)
    grid = np.asarray([(x, y) for y in axis for x in axis])
    profiles, maps = [], []
    for seed in tuple(1009 + 7919 * i for i in range(12)):
        encoder = external.QMCFourierBands(seed + 70001, 32, 4, sigma)
        frequencies = np.concatenate(encoder.bands, axis=0)
        profiles.append(np.cos(2 * np.pi * offsets @ frequencies.T).reshape(
            len(radii), len(angles), -1).mean(axis=(1, 2)))
        maps.append(np.cos(2 * np.pi * grid @ frequencies.T).mean(axis=1).reshape(
            len(axis), len(axis)))
    return axis, radii, np.mean(maps, axis=0), np.mean(profiles, axis=0), sigma


def gaussian_figure(lang):
    t = TEXT[lang]
    axis, radii, heatmap, profile, sigma = kernel_data()
    fig, axes = plt.subplots(1, 3, figsize=(6.5, 2.75),
                             gridspec_kw={"width_ratios": [1.04, 1.0, 1.0]})
    fig.subplots_adjust(left=0.07, right=0.985, bottom=0.22, top=0.88, wspace=0.48)
    cmap = LinearSegmentedColormap.from_list(
        "ct_kernel", [GRAY, "#D7DCE2", WHITE, "#F0B4B0", RED], N=256)
    ax = axes[0]; panel(ax, "A", t["gauss_map"])
    ax.imshow(heatmap, extent=(-.16, .16, -.16, .16), origin="lower",
              cmap=cmap, norm=TwoSlopeNorm(vmin=-.06, vcenter=0, vmax=1),
              interpolation="bilinear")
    for multiple in (1, 2, 3):
        ax.add_patch(plt.Circle((0, 0), multiple * sigma, fill=False,
                                color=INK, linewidth=.65, linestyle=(0, (2, 2))))
    ax.scatter([0], [0], marker="*", s=34, color=INK, zorder=4)
    ax.set(xlim=(-.16, .16), ylim=(-.16, .16), xlabel=t["dx"], ylabel=t["dy"])
    ax.set_xticks([-.15, 0, .15]); ax.set_yticks([-.15, 0, .15])
    for spine in ax.spines.values(): spine.set_color(INK); spine.set_linewidth(.7)

    ax = axes[1]; panel(ax, "B", t["radial"]); style_axis(ax)
    ideal = np.exp(-(radii ** 2) / (2 * sigma ** 2))
    fourier_line, = ax.plot(
        radii, profile, color=GRAY, linewidth=1.7, label=t["fourier"], zorder=2
    )
    ideal_line, = ax.plot(
        radii, ideal, color=RED, linewidth=1.45, linestyle=(0, (4, 2)),
        label=t["ideal"], zorder=5
    )
    ax.set(xlim=(0, .18), ylim=(-.08, 1.04), xlabel=t["distance"], ylabel=t["response"])
    ax.set_xticks([0, .06, .12, .18])
    ax.legend([ideal_line, fourier_line], [t["ideal"], t["fourier"]],
              frameon=False, loc="upper right")

    ax = axes[2]; panel(ax, "C", t["fuzzy"]); style_axis(ax)
    distance = np.asarray([.010, .025, .041, .060, .082, .112, .146])
    values = np.asarray([.76, .69, .63, .53, .08, .31, -.12])
    weights = np.exp(-(distance ** 2) / (2 * sigma ** 2))
    target = float(weights @ values / weights.sum())
    sizes = 18 + 75 * weights
    ax.scatter(distance, values, s=sizes, c=weights, cmap="Reds", vmin=0, vmax=1,
               edgecolor=RED, linewidth=.55, zorder=3, label=t["value"])
    ax.axhline(target, color=RED, linewidth=1.5, linestyle="--", label=t["target"])
    ax.annotate(r"$\hat v=\sum_i w_i v_i/\sum_i w_i$", (.088, target),
                xytext=(0, 7), textcoords="offset points", ha="center",
                fontsize=6.4, color=RED)
    ax.set(xlim=(0, .16), ylim=(-.25, .92), xlabel=t["distance"], ylabel=t["value"])
    ax.set_xticks([0, .04, .08, .12, .16]); ax.legend(frameon=False, loc="lower left")
    save(fig, lang, "fig01_gaussian_fuzzy_recall")


def performance_figure(lang):
    t = TEXT[lang]; rows = read_csv(DATA / "summary.csv")
    lookup = {(int(r["horizon"]), r["environment"], r["method"]): r for r in rows}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95),
                             gridspec_kw={"width_ratios": [1.08, 1.22]})
    fig.subplots_adjust(left=.09, right=.985, bottom=.23, top=.87, wspace=.48)
    ax = axes[0]; panel(ax, "A", t["perf_long"]); style_axis(ax)
    horizons = (16384, 65536, 262144); x = np.arange(3)
    for env, label, color, marker, line, offset in (
        ("complex_static", t["static"], RED, "o", "-", -.035),
        ("complex_dynamic", t["dynamic"], GRAY, "s", "--", .035),
    ):
        means, lows, highs = [], [], []
        for horizon in horizons:
            row = lookup[(horizon, env, "ct_delta")]
            means.append(float(row["gain_vs_strong_delta_pct"]))
            lows.append(float(row["gain_ci_low"])); highs.append(float(row["gain_ci_high"]))
        means = np.asarray(means); lows = np.asarray(lows); highs = np.asarray(highs)
        ax.errorbar(x + offset, means, yerr=(means - lows, highs - means),
                    color=color, marker=marker, linestyle=line, linewidth=1.5,
                    markersize=4.2, capsize=2.5, label=label, zorder=3)
        for xx, value in zip(x + offset, means):
            ax.annotate(f"{value:.1f}%", (xx, value), xytext=(0, 11),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=6.2, color=color,
                        bbox=dict(facecolor=WHITE, edgecolor="none", alpha=.86, pad=.2))
    ax.axhline(0, color=MUTED, linewidth=.7)
    ax.set_xticks(x, ("16K", "65K", "262K")); ax.set_ylim(-1, 11)
    ax.set_xlabel(t["stream"]); ax.set_ylabel(t["gain"])
    ax.legend(frameon=False, loc="upper left")

    ax = axes[1]; panel(ax, "B", t["perf_all"]); style_axis(ax)
    envs = ("simple_static", "simple_dynamic", "mixed_static", "mixed_dynamic",
            "complex_static", "complex_dynamic")
    y = np.arange(len(envs))[::-1]
    for index, env in enumerate(envs):
        row = lookup[(65536, env, "ct_delta")]
        mean = float(row["gain_vs_strong_delta_pct"])
        low = float(row["gain_ci_low"]); high = float(row["gain_ci_high"])
        dynamic = env.endswith("dynamic")
        ax.errorbar(mean, y[index], xerr=[[mean-low], [high-mean]],
                    color=GRAY if dynamic else RED, marker="s" if dynamic else "o",
                    markersize=4, linewidth=1.1, capsize=2, zorder=3)
        ax.annotate(f"{mean:.1f}%", (mean, y[index]), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom", fontsize=6.1,
                    color=GRAY if dynamic else RED)
    ax.axvline(0, color=MUTED, linewidth=.8)
    ax.set_yticks(y, [t[env] for env in envs]); ax.set_xlim(-1, 11)
    ax.set_xlabel(t["gain"])
    save(fig, lang, "fig02_blind_long_horizon")


def mechanism_figure(lang):
    t = TEXT[lang]; effects = read_csv(DATA / "ablation.csv")
    per_seed = read_csv(DATA / "per_seed.csv")
    effect_map = {r["comparison"].replace("ct_delta_vs_", ""): r for r in effects}
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95),
                             gridspec_kw={"width_ratios": [1.22, 1.0]})
    fig.subplots_adjust(left=.18, right=.985, bottom=.23, top=.87, wspace=.56)
    ax = axes[0]; panel(ax, "A", t["mech"]); style_axis(ax)
    items = (("delta_official", t["delta"]), ("apa2_history", t["apa"]),
             ("repeat_current", t["repeat"]), ("transport_no_gram", t["nogram"]),
             ("local_preconditioned", t["one"]))
    y = np.arange(len(items))[::-1]
    for index, (key, _) in enumerate(items):
        row = effect_map[key]; mean = float(row["paired_gain_pct"])
        low = float(row["ci_low"]); high = float(row["ci_high"])
        ax.errorbar(mean, y[index], xerr=[[mean-low], [high-mean]], color=RED,
                    marker="o", markersize=4.2, linewidth=1.2, capsize=2.2, zorder=3)
        ax.annotate(f"{mean:.1f}%", (mean, y[index]), xytext=(0, 8),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.2, color=RED)
    ax.axvline(0, color=MUTED, linewidth=.8)
    ax.set_yticks(y, [label for _, label in items]); ax.set_xlim(0, 25)
    ax.set_xlabel(t["gain"])

    ax = axes[1]; panel(ax, "B", t["boundary"]); style_axis(ax)
    metrics = ("coh_low", "coh_mid", "coh_high")
    seeds = sorted({int(r["seed"]) for r in per_seed})
    means, lows, highs = [], [], []
    for metric_index, metric in enumerate(metrics):
        gains = []
        for seed in seeds:
            delta = np.mean([float(r[metric]) for r in per_seed
                             if int(r["seed"]) == seed and r["method"] == "delta_matched"])
            ct = np.mean([float(r[metric]) for r in per_seed
                          if int(r["seed"]) == seed and r["method"] == "ct_delta"])
            gains.append(100 * (delta - ct) / delta)
        mean, low, high = bootstrap(gains, 270001 + metric_index)
        means.append(mean); lows.append(low); highs.append(high)
    x = np.arange(3); means = np.asarray(means); lows = np.asarray(lows); highs = np.asarray(highs)
    ax.errorbar(x, means, yerr=(means-lows, highs-means), color=RED,
                marker="o", linewidth=1.6, markersize=4.4, capsize=2.5, zorder=3)
    for xx, value in zip(x, means):
        ax.annotate(f"{value:.1f}%", (xx, value), xytext=(0, 10),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=6.3, color=RED,
                    bbox=dict(facecolor=WHITE, edgecolor="none", alpha=.86, pad=.2))
    ax.set_xticks(x, (t["low"], t["mid"], t["high"])); ax.set_ylim(0, 7)
    ax.set_xlabel(t["coherence"]); ax.set_ylabel(t["gain"])
    save(fig, lang, "fig03_mechanism_and_coherence")


def run():
    for lang in ("zh", "en"):
        gaussian_figure(lang); performance_figure(lang); mechanism_figure(lang)
    print("Built bilingual BC-Delta figures in figures/zh and figures/en")


if __name__ == "__main__":
    run()
