#!/usr/bin/env python3
"""
Recreate the publication-style PGF graph:
  - left panel  : Llama2-7B
  - right panel : Llama2-70B
  - lines       : Book / Code / Byte / Robot / Chat
  - y-axis      : J(eta) / J(1)

Expected input layout:
  {data_root}/{task}_configs/{model}.json_in285_out100/head*_aggregates.json

Example:
  python individual_graph_pgf.py \
      --data-root /home/son/Desktop/gits/mtp-mcs/results2 \
      --out-dir results2/graph_combined

This writes:
  results2/graph_combined/llama2_7b_70b_combined_tasks.pgf
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

# IMPORTANT: backend must be selected before importing pyplot.
matplotlib.use("pgf")

matplotlib.rcParams.update({
    # PGF / LaTeX settings used by the reference PGF file.
    "pgf.texsystem": "pdflatex",
    "text.usetex": True,
    "font.family": "serif",
    "font.size": 17,
    "axes.labelsize": 17,
    "xtick.labelsize": 17,
    "ytick.labelsize": 17,
    "legend.fontsize": 15,
    "pgf.rcfonts": False,
    "pgf.preamble": r"""
        \usepackage{amsmath}
        \usepackage{newtxtext}
        \usepackage{newtxmath}
    """,
    # Reference-style line and axis widths.
    "lines.linewidth": 1.8,
    "axes.linewidth": 0.8,
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
})

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


@dataclass(frozen=True)
class SeriesStyle:
    label: str
    color: tuple[float, float, float]
    linestyle: object
    marker: str
    fill_alpha: float = 0.25


# Plot order is bottom-to-top for the legend.  The legend itself is reversed,
# so it appears as Chat / Robot / Byte / Code / Book like the reference PGF.
TASK_STYLES: dict[str, SeriesStyle] = {
    "book": SeriesStyle(
        label="Book",
        color=(0.517647, 0.349020, 0.168627),  # #84592b
        linestyle="-",
        marker="D",
        fill_alpha=0.25,
    ),
    "code": SeriesStyle(
        label="Code",
        color=(0.454902, 0.188235, 0.078431),  # #743014
        linestyle="--",
        marker="s",
        fill_alpha=0.40,
    ),
    "byte": SeriesStyle(
        label="Byte",
        color=(0.545098, 0.384314, 0.125490),  # #8b6220
        linestyle=":",
        marker="o",
        fill_alpha=0.25,
    ),
    "robot": SeriesStyle(
        label="Robot",
        color=(0.588235, 0.588235, 0.431373),  # #96966e
        linestyle="-.",
        marker="^",
        fill_alpha=0.25,
    ),
    "chat": SeriesStyle(
        label="Chat",
        color=(0.266667, 0.176471, 0.109804),  # #442d1c
        linestyle=(0, (3, 1, 1, 1)),
        marker=">",
        fill_alpha=0.25,
    ),
}

TASK_ORDER: tuple[str, ...] = ("book", "code", "byte", "robot", "chat")

# If your old experiments stored Chat data under easy_configs, leave this on.
# The output label remains "Chat" to match the reference PGF.
TASK_FALLBACKS: dict[str, tuple[str, ...]] = {
    "chat": ("easy",),
}

MODEL_LABELS: dict[str, str] = {
    "small_1b": "Llama3.2-1B",
    "llama3_2_1b": "Llama3.2-1B",
    "llama3-2_1b": "Llama3.2-1B",
    "llama2_7b": "Llama2-7B",
    "llama2_13b": "Llama2-13B",
    "llama2_70b": "Llama2-70B",
}


def _candidate_task_names(task: str, use_fallback: bool = True) -> list[str]:
    names = [task]
    if use_fallback:
        names.extend(TASK_FALLBACKS.get(task, ()))
    return names

def _aggregate_paths(
    data_root: Path,
    task: str,
    model: str,
    run_suffix: str,
    kv_mode: str = "no_kv",
    use_fallback: bool = True,
) -> tuple[str, list[str]]:
    """Return the task folder actually used and sorted aggregate paths."""
    for task_name in _candidate_task_names(task, use_fallback=use_fallback):
        data_dir = (
            data_root
            / f"{task_name}_configs"
            / f"{task_name}_configs__{model}{run_suffix}"
            / kv_mode
        )

        patterns = [
            data_dir / "head*_aggregates.json",
            data_dir / "*aggregates.json",
            data_dir / "head*" / "aggregates.json",
        ]

        paths = []
        for pat in patterns:
            paths.extend(glob.glob(str(pat)))

        paths = sorted(set(paths))
        if paths:
            return task_name, paths

    return task, []

def load_normalized_points(
    data_root: Path,
    task: str,
    model: str,
    run_suffix: str = "_json_in285_out100",
    kv_mode: str = "no_kv",
    use_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load eta, mean/J(1), std/J(1) for one task/model pair."""
    used_task, paths = _aggregate_paths(
        data_root=data_root,
        task=task,
        model=model,
        run_suffix=run_suffix,
        kv_mode = kv_mode,
        use_fallback=use_fallback,
    )
    if not paths:
        tried = ", ".join(
            str(
                data_root
                / f"{t}_configs"
                / f"{t}_configs__{model}{run_suffix}"
                / kv_mode
            )
            for t in _candidate_task_names(task, use_fallback=use_fallback)
        )
        raise FileNotFoundError(f"No aggregates for task={task}, model={model}. Tried: {tried}")

    points: list[tuple[int, float, float]] = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        eta = int(data["setup"]["eta"])
        mean = float(data["total_flops"]["mean"])
        std = float(data["total_flops"].get("std", 0.0))
        points.append((eta, mean, std))

    # Sort and remove duplicate eta values by keeping the last loaded value.
    by_eta: dict[int, tuple[float, float]] = {}
    for eta, mean, std in sorted(points, key=lambda x: x[0]):
        by_eta[eta] = (mean, std)

    etas = np.array(sorted(by_eta), dtype=int)
    means = np.array([by_eta[e][0] for e in etas], dtype=float)
    stds = np.array([by_eta[e][1] for e in etas], dtype=float)

    if 1 in by_eta:
        baseline = by_eta[1][0]
    else:
        baseline = means[0]
        print(f"[warn] eta=1 baseline missing for {model}/{used_task}; using eta={etas[0]} as J(1).")

    if baseline == 0:
        raise ZeroDivisionError(f"Baseline FLOPs is zero for task={used_task}, model={model}")

    return etas, means / baseline, stds / baseline


def plot_model_tasks(
    ax: plt.Axes,
    data_root: Path,
    model: str,
    run_suffix: str = "_json_in285_out100",
    kv_mode: str = "no_kv",
    tasks: Sequence[str] = TASK_ORDER,
    use_fallback: bool = True,
) -> None:
    """Draw all task curves for one model on a given axis.

    no_kv mode intentionally keeps the original fixed y-axis, because that
    layout matches the publication-style graph.  kv mode can exceed 1.2,
    so only kv mode uses an adaptive y-axis to avoid clipped curves.
    """
    local_ymax = 1.2

    for task in tasks:
        style = TASK_STYLES[task]
        try:
            etas, ratio_mean, ratio_std = load_normalized_points(
                data_root=data_root,
                task=task,
                model=model,
                run_suffix=run_suffix,
                kv_mode=kv_mode,
                use_fallback=use_fallback,
            )
        except FileNotFoundError as e:
            print(f"[warn] {e}")
            continue

        upper = ratio_mean + 3.0 * ratio_std
        if kv_mode == "kv":
            # In KV-cache FLOPs, J(eta)/J(1) can exceed the no_kv plot range.
            # Track both the mean and the +3std upper band so nothing is clipped.
            local_ymax = max(
                local_ymax,
                float(np.max(ratio_mean)),
                float(np.max(upper)),
            )

        opt_idx = int(np.argmin(upper))
        opt_eta = int(etas[opt_idx])
        opt_val = float(ratio_mean[opt_idx])

        ax.fill_between(
            etas,
            ratio_mean,
            upper,
            color=style.color,
            alpha=style.fill_alpha,
            edgecolor="gray",
            linewidth=0.5,
            zorder=1,
        )
        ax.plot(
            etas,
            ratio_mean,
            color=style.color,
            linestyle=style.linestyle,
            marker=style.marker,
            markersize=6,
            linewidth=1.8,
            label=style.label,
            zorder=3,
        )

        # Reference PGF uses vertical guide lines and hollow black optimum markers.
        ax.vlines(opt_eta, 0.0, opt_val, color="black", linewidth=1.0, zorder=4)
        ax.plot(
            opt_eta,
            opt_val,
            linestyle="None",
            marker=style.marker,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.4,
            markersize=8,
            zorder=5,
        )

    ax.set_xlim(0.1, 20.9)

    if kv_mode == "kv":
        # Only KV-cache plots use dynamic y-limits.  no_kv keeps the original
        # fixed 0--1.2 range for visual consistency with the previous figure.
        y_top = float(np.ceil((local_ymax * 1.08) / 0.2) * 0.2)
        y_top = max(1.2, y_top)
        ax.set_ylim(0.0, y_top)
        tick_step = 0.2 if y_top <= 2.0 else 0.5
        ax.set_yticks(np.arange(0.0, y_top + 1e-9, tick_step))
    else:
        ax.set_ylim(0.0, 1.2)
        ax.set_yticks(np.arange(0.0, 1.01, 0.2))

    ax.set_xticks(np.arange(1, 21, 1))
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.1f"))
    ax.grid(True, linestyle="--", color="#b0b0b0", alpha=0.6, linewidth=0.8)
    ax.set_xlabel(r"Number of Heads ($\boldsymbol{\eta}$)")

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        legend = ax.legend(
            handles[::-1],
            labels[::-1],
            loc="upper center",
            bbox_to_anchor=(0.50, 0.985),
            frameon=True,
            fancybox=True,
            framealpha=0.90,
            edgecolor="#d0d0d0",
            handlelength=2.0,
            borderpad=0.35,
            labelspacing=0.25,
        )
        legend.get_frame().set_linewidth(1.0)


def add_model_box(ax: plt.Axes, model: str) -> None:
    label = MODEL_LABELS.get(model, model.replace("_", "-"))
    ax.text(
        0.97,
        0.94,
        label,
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=15,
        fontweight="bold",
        bbox={
            "boxstyle": "round,pad=0.2",
            "facecolor": "white",
            "edgecolor": "black",
            "linewidth": 1.0,
            "alpha": 0.92,
        },
        zorder=10,
    )


def save_combined_model_graph(
    data_root: str | Path,
    models: Sequence[str],
    save_dir: str | Path,
    filename: str | None = None,
    run_suffix: str = "_json_in285_out100",
    kv_mode: str = "no_kv",
    tasks: Sequence[str] = TASK_ORDER,
    use_fallback: bool = True,
) -> Path:
    """Save one PGF containing one panel per model."""
    data_root = Path(data_root)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not models:
        raise ValueError("At least one model is required.")

    if filename is None:
        filename = f"{'_'.join(models)}_combined_tasks.pgf"
    if not filename.endswith(".pgf"):
        filename += ".pgf"

    ncols = len(models)
    # Reference for two panels: figsize=(14, 4), shared y-axis, narrow inter-panel gap.
    fig_width = 7.0 * ncols
    fig, axes = plt.subplots(1, ncols, figsize=(fig_width, 4.0), sharey=True)
    if ncols == 1:
        axes = np.array([axes])

    for ax, model in zip(axes, models):
        plot_model_tasks(
            ax=ax,
            data_root=data_root,
            model=model,
            run_suffix=run_suffix,
            kv_mode=kv_mode,
            tasks=tasks,
            use_fallback=use_fallback,
        )
        add_model_box(ax, model)

    axes[0].set_ylabel(r"$\boldsymbol{J(\eta)\,/\,J(1)}$")

    # Tuned to match the uploaded two-panel PGF layout.
    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.155,
        top=0.960,
        wspace=0.040 if ncols > 1 else 0.0,
    )

    save_path = save_dir / filename
    fig.savefig(save_path, format="pgf", bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {save_path}")
    return save_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate combined task PGF graphs.")
    parser.add_argument(
        "--data-root",
        default="/home/son/Desktop/gits/mtp-mcs/results2",
        help="Root directory that contains {task}_configs folders.",
    )
    parser.add_argument(
        "--out-dir",
        default="results2/graph_combined",
        help="Directory where PGF files will be written.",
    )
    parser.add_argument(
        "--run-suffix",
        default="_json_in285_out100",
        help="Suffix appended after model name in each experiment directory.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["llama2_7b", "llama2_70b"],
        help="Model keys to plot. Default exactly recreates llama2_7b_70b_combined_tasks.pgf.",
    )
    parser.add_argument(
        "--filename",
        default="llama2_7b_70b_combined_tasks.pgf",
        help="Output PGF filename.",
    )
    parser.add_argument(
        "--no-easy-fallback",
        action="store_true",
        help="Disable fallback from chat_configs to easy_configs.",
    )
    parser.add_argument(
        "--all-single",
        action="store_true",
        help="Also save one single-panel PGF per model.",
    )
    parser.add_argument(
        "--kv-mode",
        default="no_kv",
        choices=["no_kv", "kv"],
        help="Subdirectory containing aggregate files, e.g., no_kv or kv.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_combined_model_graph(
        data_root=args.data_root,
        models=args.models,
        save_dir=args.out_dir,
        filename=args.filename,
        run_suffix=args.run_suffix,
        kv_mode=args.kv_mode,
        use_fallback=not args.no_easy_fallback,
    )

    if args.all_single:
        for model in args.models:
            save_combined_model_graph(
                data_root=args.data_root,
                models=[model],
                save_dir=args.out_dir,
                filename=f"{model}_combined_tasks.pgf",
                run_suffix=args.run_suffix,
                kv_mode=args.kv_mode,
                use_fallback=not args.no_easy_fallback,
            )


if __name__ == "__main__":
    main()
