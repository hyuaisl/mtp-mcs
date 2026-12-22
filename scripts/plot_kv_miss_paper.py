#!/usr/bin/env python3
"""Paper-style figures for the step-wise KV-miss results (JSON files written by plot_kv_miss_32.py).

    python scripts/plot_kv_miss_paper.py --miss 030 --eta-show 20 [--band acceptance3|total3|total1plus|total1|none]

The per-model figures drawn over eta = 1..ETA_SHOW (the paper's Fig. 4) go to --out-dir (graph_cache_miss_paper); all other
figures go to --extra-dir (graph_cache_miss_extra).

fig_kvmiss<miss>_<band>.{pdf,png}   J(eta)/J(1) for the five workloads, Llama2-7B | Llama2-70B side by side (the layout of
                                    llama2_7b_70b_combined_tasks), eta = 1..32, white markers at eta* = argmin of the mean.
    band acceptance3: mean -> mean + 3 sd of the ACCEPTANCE part only, sqrt(Var_A(C)) -- the variability the original figure
                      showed; the cache-miss part is drawn in the companion figure instead.
    band total3 / total1plus / total1: mean -> mean + 3 sd / mean -> mean + 1 sd / mean +- 1 sd of the full mixture
                      (acceptance + per-step misses).
fig_kvmiss<miss>_<band>_<model>.{pdf,png}  the same, one model per file (shape of the paper's llama2_{7b,70b}_combined_tasks.png)
fig_kvmiss<miss>_spread.{pdf,png}   sd / J(1) vs eta per workload: full mixture (solid) and acceptance only (dashed).
Nothing is recomputed: every number comes from the JSON fields (normalized_mean, std_flops, acceptance_variance_flops2).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage{amsmath}\usepackage{newtxtext}\usepackage{newtxmath}",
    "font.family": "serif", "font.size": 17, "axes.labelsize": 17, "xtick.labelsize": 16, "ytick.labelsize": 16,
    "legend.fontsize": 15, "axes.linewidth": 0.8,
})
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as ticker  # noqa: E402

# the paper figure's per-workload styles (scripts/plot_kv_miss_32.py STYLES)
STYLES = {
    "book":  {"color": "#84592b", "ls": "-",             "marker": "D", "alpha": 0.25, "label": "Book"},
    "code":  {"color": "#743014", "ls": "--",            "marker": "s", "alpha": 0.40, "label": "Code"},
    "robot": {"color": "#442d1c", "ls": "-.",            "marker": "^", "alpha": 0.25, "label": "Robot"},
    "byte":  {"color": "#8b6220", "ls": ":",             "marker": "o", "alpha": 0.25, "label": "Byte"},
    "chat":  {"color": "#96966e", "ls": (0, (3, 1, 1, 1)), "marker": ">", "alpha": 0.25, "label": "Chat"},
}
ORDER = ("book", "code", "robot", "byte", "chat")
MODELS = {"llama2_7b": "Llama2-7B", "llama2_70b": "Llama2-70B"}


def load(json_dir: Path, model: str, task: str, miss: str) -> dict:
    rows = json.load(open(json_dir / f"{model}_{task}_miss{miss}.json"))["rows"]
    j1 = rows[0]["mean_flops"]
    assert rows[0]["eta"] == 1
    return {"eta": np.array([r["eta"] for r in rows]),
            "mean": np.array([r["normalized_mean"] for r in rows]),
            "sd": np.array([r["std_flops"] for r in rows]) / j1,
            "sd_acc": np.sqrt(np.array([r["acceptance_variance_flops2"] for r in rows])) / j1}


def style_eta_axis(ax, eta_max: int) -> None:
    ax.set_xlim(0.2, eta_max + 0.8)
    if eta_max <= 20:                                                                # the paper's 1..20 axis: every head count
        ax.xaxis.set_major_locator(ticker.MultipleLocator(1))
    else:
        ax.xaxis.set_major_locator(ticker.FixedLocator([1] + list(range(4, eta_max + 1, 4))))
        ax.xaxis.set_minor_locator(ticker.MultipleLocator(1))
    ax.grid(True, which="major", linestyle="--", color="#b0b0b0", alpha=0.6, linewidth=0.8)
    ax.set_xlabel(r"Number of Heads ($\eta$)")


def model_tag(ax, model: str) -> None:
    ax.text(0.97, 0.94, MODELS[model], transform=ax.transAxes, ha="right", va="top", fontsize=15, zorder=10,
            bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "black", "linewidth": 1.0})


def cost_panel(ax, data: dict, model: str, band: str, best: dict, eta_show: int | None = None) -> None:
    """One model's J(eta)/J(1) panel: five workloads, band, white markers at eta*, legend, model tag.
    eta_show: draw eta = 1..eta_show only (the paper's layout); an eta* beyond it is marked at eta_show and named in a box
    with an arrow. eta* is always the argmin over all simulated head counts."""
    clipped = []
    for task in ORDER:
        d, st = data[model, task], STYLES[task]
        b = int(np.argmin(d["mean"]))
        best[model, task] = (int(d["eta"][b]), float(d["mean"][b]))
        keep = d["eta"] <= (eta_show or d["eta"].max())
        eta, mean, sd, sd_acc = d["eta"][keep], d["mean"][keep], d["sd"][keep], d["sd_acc"][keep]
        if band != "none":
            lo, hi = {"acceptance3": (mean, mean + 3 * sd_acc), "total3": (mean, mean + 3 * sd),
                      "total1plus": (mean, mean + sd), "total1": (mean - sd, mean + sd)}[band]
            ax.fill_between(eta, lo, hi, color=st["color"], alpha=st["alpha"], edgecolor="gray", linewidth=0.5, zorder=1)
        ax.plot(eta, mean, color=st["color"], linestyle=st["ls"], marker=st["marker"], markersize=5,
                markevery=None if eta_show else list(range(0, len(eta), 2)), linewidth=1.8, label=st["label"], zorder=3)
        if b >= len(eta):                                                            # eta* outside the drawn range
            b = len(eta) - 1
            clipped.append((task, best[model, task][0], float(eta[b]), float(mean[b])))
        ax.vlines(eta[b], 0, mean[b], color="black", linewidth=1, zorder=4)
        ax.plot(eta[b], mean[b], linestyle="None", marker=st["marker"], markerfacecolor="white", markeredgecolor="black",
                markeredgewidth=1.4, markersize=8, zorder=6)
    for i, (task, e_best, x, y) in enumerate(clipped):
        # box up and to the left, arrow tip just left of the marker: the arrow comes in diagonally and misses the other
        # workloads' markers stacked at eta_show
        ax.annotate(rf"$\eta^*(\mathit{{{STYLES[task]['label']}}}) = {e_best}$", xy=(x - 0.3, y), xytext=(-45, 90 + 40 * i),
                    textcoords="offset points", ha="right", va="bottom", fontsize=16, zorder=30, annotation_clip=False,
                    bbox={"boxstyle": "round,pad=0.2", "facecolor": "white", "edgecolor": "black", "linewidth": 1.0},
                    arrowprops={"arrowstyle": "-|>", "color": "black", "lw": 1.05, "shrinkA": 0, "shrinkB": 1,
                                "mutation_scale": 12, "relpos": (0.85, 0.0)})
    style_eta_axis(ax, int(eta.max()))
    ax.set_ylim(0.0, 1.2)
    ax.yaxis.set_major_locator(ticker.MultipleLocator(0.2))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    model_tag(ax, model)
    h, l = ax.get_legend_handles_labels()
    ax.legend(h[::-1], l[::-1], loc="upper center", bbox_to_anchor=(0.5, 0.985), frameon=True, fancybox=True, framealpha=1.0,
              edgecolor="#d0d0d0", handlelength=2.0, borderpad=0.35, labelspacing=0.25)


def fig_cost(data: dict, miss: str, band: str, out: Path) -> dict:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), sharey=True)
    best = {}
    for ax, model in zip(axes, MODELS):
        cost_panel(ax, data, model, band, best)
    axes[0].set_ylabel(r"$J(\eta)\,/\,J(1)$")
    fig.subplots_adjust(left=0.055, right=0.995, bottom=0.14, top=0.98, wspace=0.04)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_kvmiss{miss}_{band}.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return best


def fig_cost_single(data: dict, miss: str, band: str, out: Path, eta_show: int | None = None) -> None:
    """One file per model, the shape of the paper's llama2_7b_combined_tasks.png / llama2_70b_combined_tasks.png (~2:1, 600 dpi)."""
    tag = f"_eta{eta_show}" if eta_show else ""
    for model in MODELS:
        fig, ax = plt.subplots(figsize=(7.4, 3.75))
        cost_panel(ax, data, model, band, {}, eta_show)
        ax.set_ylabel(r"$J(\eta)\,/\,J(1)$")
        fig.subplots_adjust(left=0.11, right=0.99, bottom=0.17, top=0.98)
        for ext in ("pdf", "png"):
            fig.savefig(out / f"fig_kvmiss{miss}_{band}{tag}_{model}.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)


def fig_spread(data: dict, miss: str, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.2), sharey=True)
    for ax, model in zip(axes, MODELS):
        for task in ORDER:
            d, st = data[model, task], STYLES[task]
            ax.plot(d["eta"], d["sd"], color=st["color"], linestyle="-", marker=st["marker"], markersize=4,
                    markevery=list(range(0, len(d["eta"]), 2)), linewidth=1.6, label=st["label"], zorder=3)
            ax.plot(d["eta"], d["sd_acc"], color=st["color"], linestyle="--", linewidth=1.2, zorder=2)
        style_eta_axis(ax, int(d["eta"].max()))
        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
        model_tag(ax, model)
    top = max(float(np.max(data[m, t]["sd"])) for m in MODELS for t in ORDER)
    axes[0].set_ylim(0.0, top * 1.25)                                                # headroom for the model tag
    axes[0].set_ylabel(r"$\sigma(\eta)\,/\,J(1)$")
    h, l = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="black", ls="-", lw=1.6), Line2D([], [], color="black", ls="--", lw=1.2)]
    l += ["total (acceptance + cache miss)", "acceptance only"]
    fig.legend(h, l, loc="lower center", bbox_to_anchor=(0.5, -0.02), ncol=7, frameon=False, fontsize=13,
               handlelength=1.8, columnspacing=1.2)                                   # below both panels: covers no curve
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.27, top=0.98, wspace=0.04)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_kvmiss{miss}_spread.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json-dir", type=Path, default=Path("results3/graph_cache_miss_step_sd/json"))
    ap.add_argument("--out-dir", type=Path, default=Path("results3/graph_cache_miss_paper"))
    ap.add_argument("--extra-dir", type=Path, default=Path("results3/graph_cache_miss_extra"))
    ap.add_argument("--miss", default="030", help="miss probability tag of the JSON files, e.g. 030 or 050")
    ap.add_argument("--band", default="acceptance3", choices=("acceptance3", "total3", "total1plus", "total1", "none"))
    ap.add_argument("--eta-show", type=int, default=None,
                    help="also write per-model figures drawn over eta = 1..ETA_SHOW only, eta* beyond it marked with an arrow")
    a = ap.parse_args()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    a.extra_dir.mkdir(parents=True, exist_ok=True)
    data = {(m, t): load(a.json_dir, m, t, a.miss) for m in MODELS for t in ORDER}
    best = fig_cost(data, a.miss, a.band, a.extra_dir)
    fig_cost_single(data, a.miss, a.band, a.extra_dir)
    if a.eta_show:
        fig_cost_single(data, a.miss, a.band, a.out_dir, a.eta_show)
    fig_spread(data, a.miss, a.extra_dir)
    for (m, t), (e, j) in best.items():
        print(f"{MODELS[m]:10s} {t:5s} eta*={e:2d} J/J1={j:.3f}")


if __name__ == "__main__":
    main()
