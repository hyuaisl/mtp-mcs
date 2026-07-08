#!/usr/bin/env python3
"""
Generate publication-style PGF graphs for Monte-Carlo aggregate results.

Expected input layout used by this script:
  {data_root}/{task}/configs__{model}{run_suffix}/{kv_mode}/head*_aggregates.json

Example:
  python individual_graph_fixed.py \
      --data-root /home/son/Desktop/gits/mtp-mcs/results \
      --out-dir results/graph_combined \
      --kv-mode kv

This writes three PGF files by default:
  1) *_mean_only.pgf
     - line: mean
     - no shaded band
     - optimum: argmin(mean)

  2) *_mean_pm_std.pgf
     - line: mean
     - shaded band: mean - std to mean + std
     - optimum: argmin(mean)

  3) *_risk_3std.pgf
     - line: mean
     - shaded band: mean to mean + 3 std
     - optimum: argmin(mean + 3 std)

Notes:
  - The plotted line is mean total FLOPs normalized by the eta=1 mean.
  - std is also normalized by the eta=1 mean.
"""

from __future__ import annotations

import argparse
import glob
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import matplotlib

# IMPORTANT: backend must be selected before importing pyplot.
matplotlib.use("pgf")

matplotlib.rcParams.update({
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


@dataclass(frozen=True)
class PlotVariant:
    """Controls shaded uncertainty band and optimum-head selection."""

    key: str
    filename_suffix: str
    shade_mode: str  # none, mean_pm_std, mean_to_3std
    opt_metric: str  # mean, risk


@dataclass(frozen=True)
class ClippedTopBoxAnnotation:
    """Annotation metadata for eta* outside the visible x-axis range."""

    task: str
    opt_eta: int
    eta_max: int
    display_eta: int
    display_val: float


PLOT_VARIANTS: dict[str, PlotVariant] = {
    # 1) Requested clean mean-only version.
    "mean_only": PlotVariant(
        key="mean_only",
        filename_suffix="mean_only",
        shade_mode="none",
        opt_metric="mean",
    ),
    # 2) Requested mean +- std band version.
    "mean_pm_std": PlotVariant(
        key="mean_pm_std",
        filename_suffix="mean_p3std",
        shade_mode="mean_to_3std",
        opt_metric="mean",
    ),
    # 3) Existing/original behavior: mean to mean + 3std, optimum by risk.
    "risk_3std": PlotVariant(
        key="risk_3std",
        filename_suffix="risk_3std",
        shade_mode="mean_to_3std",
        opt_metric="risk",
    ),
}

DEFAULT_PLOT_VARIANTS: tuple[str, ...] = ("mean_only", "mean_pm_std", "risk_3std")


# Plot order is bottom-to-top for the legend. The legend itself is reversed,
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
        color=(0.266667, 0.176471, 0.109804),  # #96966e
        linestyle="-.",
        marker="^",
        fill_alpha=0.25,
    ),
    "chat": SeriesStyle(
        label="Chat",
        color=(0.588235, 0.588235, 0.431373),  # #442d1c
        linestyle=(0, (3, 1, 1, 1)),
        marker=">",
        fill_alpha=0.25,
    ),
}

TASK_ORDER: tuple[str, ...] = ("book", "code", "robot", "byte", "chat")

# Draw only this eta range on the x-axis. If eta* is larger than this,
# keep the marker at eta=VISIBLE_ETA_MAX and explain the true optimum in
# a top annotation box instead of extending the x-axis.
VISIBLE_ETA_MAX = 20

# Clipped-optimum annotation layout.
# Do NOT use a fixed center-top axes coordinate such as x=0.5.  Each box is
# anchored directly above the clipped eta=VISIBLE_ETA_MAX marker.  Because the
# label text is long, the box is right-aligned at the marker x-position, so the
# box extends leftward while the arrow remains almost vertical.
# Make the clipped-optimum boxes clearly visible and separated.
# Offsets are in points from the clipped eta=20 marker.
# For the common Chat/Byte clipped case, use task-specific positions:
#   - Chat: higher and more left
#   - Byte: lower and slightly right
# This avoids overlap while keeping both boxes visually above eta=20.
TOP_BOX_BASE_OFFSET_PT = 78
TOP_BOX_STEP_PT = 42
TOP_BOX_X_OFFSET_PATTERN_PT = (-20, -115, -55, -155, -90, -195)
TOP_BOX_TASK_OFFSETS_PT = {
    # Chat: keep y as-is, move only a little to the right.
    "chat": (-4, 106),
    # Byte: keep current upper/right position.
    "byte": (12, 124),
    "robot": (-34, 138),
    "code": (-12, 138),
    "book": (-54, 168),
}

# Slightly adjust the arrow target position.  For Chat, the arrow head points
# a little to the left of the clipped eta=20 marker so it is easier to
# distinguish from the Byte arrow.
TOP_BOX_ARROW_TARGET_X_SHIFT = {
    # Chat arrow head: move it a little back to the left so it does not sit
    # too close to the hollow marker edge.
    "chat": -0.20,
    # Byte arrow head: keep it slightly right of center.
    "byte": 0.12,
}

# For Chat only, start the arrow from a more leftward point on the box so the
# arrow path is cleaner and separates better from the Byte arrow.
TOP_BOX_ARROW_RELPOS = {
    "chat": (0.78, 0.12),
    "byte": (1.00, 0.12),
}
TOP_BOX_TEXT_HA = "right"
TOP_BOX_FONT_SIZE = matplotlib.rcParams["xtick.labelsize"]
TOP_BOX_ARROW_LW = 1.05
TOP_BOX_ARROW_MUTATION_SCALE = 9.5

# If older experiments stored Chat data under easy, leave this on.
# The output label remains "Chat" to match the reference graph.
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


def _experiment_dir(
    data_root: Path,
    task_name: str,
    model: str,
    run_suffix: str,
    kv_mode: str,
) -> Path:
    return data_root / task_name / f"configs__{model}{run_suffix}" / kv_mode


def _aggregate_paths(
    data_root: Path,
    task: str,
    model: str,
    run_suffix: str,
    kv_mode: str = "kv",
    use_fallback: bool = True,
) -> tuple[str, list[str]]:
    """Return the task folder actually used and sorted aggregate paths."""
    for task_name in _candidate_task_names(task, use_fallback=use_fallback):
        data_dir = _experiment_dir(
            data_root=data_root,
            task_name=task_name,
            model=model,
            run_suffix=run_suffix,
            kv_mode=kv_mode,
        )

        patterns = [
            data_dir / "head*_aggregates.json",
            data_dir / "*aggregates.json",
            data_dir / "head*" / "aggregates.json",
        ]

        paths: list[str] = []
        for pat in patterns:
            paths.extend(glob.glob(str(pat)))

        paths = sorted(set(paths))
        if paths:
            return task_name, paths

    return task, []


def _normalization_baseline(
    by_eta: dict[int, tuple[float, float]],
    etas: np.ndarray,
    means: np.ndarray,
    model: str,
    used_task: str,
) -> float:
    if 1 in by_eta:
        baseline = by_eta[1][0]
    else:
        baseline = float(means[0])
        print(
            f"[warn] eta=1 baseline missing for {model}/{used_task}; "
            f"using eta={int(etas[0])} as J(1)."
        )

    if baseline == 0:
        raise ZeroDivisionError(
            f"Baseline FLOPs is zero for task={used_task}, model={model}"
        )
    return baseline


def load_normalized_points(
    data_root: Path,
    task: str,
    model: str,
    run_suffix: str = "_json_in285_out100",
    kv_mode: str = "kv",
    use_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load eta, mean/J(1), std/J(1) for one task/model pair."""
    used_task, paths = _aggregate_paths(
        data_root=data_root,
        task=task,
        model=model,
        run_suffix=run_suffix,
        kv_mode=kv_mode,
        use_fallback=use_fallback,
    )
    if not paths:
        tried = ", ".join(
            str(
                _experiment_dir(
                    data_root=data_root,
                    task_name=t,
                    model=model,
                    run_suffix=run_suffix,
                    kv_mode=kv_mode,
                )
            )
            for t in _candidate_task_names(task, use_fallback=use_fallback)
        )
        raise FileNotFoundError(
            f"No aggregates for task={task}, model={model}, kv_mode={kv_mode}. Tried: {tried}"
        )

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

    baseline = _normalization_baseline(
        by_eta=by_eta,
        etas=etas,
        means=means,
        model=model,
        used_task=used_task,
    )

    return etas, means / baseline, stds / baseline


def _choose_optimum_index(
    ratio_mean: np.ndarray,
    ratio_std: np.ndarray,
    opt_metric: str,
) -> int:
    if opt_metric == "mean":
        return int(np.argmin(ratio_mean))
    if opt_metric == "risk":
        return int(np.argmin(ratio_mean + 3.0 * ratio_std))
    raise ValueError(f"Unknown opt_metric={opt_metric!r}; expected 'mean' or 'risk'.")


def _band_bounds(
    ratio_mean: np.ndarray,
    ratio_std: np.ndarray,
    variant: PlotVariant,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return lower/upper shaded-band bounds for a graph variant."""
    if variant.shade_mode == "none":
        return None, None
    if variant.shade_mode == "mean_pm_std":
        return ratio_mean - ratio_std, ratio_mean + ratio_std
    if variant.shade_mode == "mean_to_3std":
        return ratio_mean, ratio_mean + 3.0 * ratio_std
    raise ValueError(f"Unknown shade_mode={variant.shade_mode!r}")


def _required_ymax(
    ratio_mean: np.ndarray,
    band_upper: np.ndarray | None,
) -> float:
    ymax = float(np.max(ratio_mean))
    if band_upper is not None:
        ymax = max(ymax, float(np.max(band_upper)))
    return ymax


def _selection_ratio(
    ratio_mean: np.ndarray,
    ratio_std: np.ndarray,
    opt_metric: str,
) -> np.ndarray:
    """Return the curve used only for selecting the optimum head count."""
    if opt_metric == "mean":
        return ratio_mean
    if opt_metric == "risk":
        return ratio_mean + 3.0 * ratio_std
    raise ValueError(f"Unknown opt_metric={opt_metric!r}; expected 'mean' or 'risk'.")


def _print_optimum_summary(
    variant: PlotVariant,
    model: str,
    task: str,
    opt_eta: int,
    mean_ratio: float,
    selection_ratio: float,
) -> None:
    """Print FLOPs reduction and ideal speedup at the selected optimum point.

    All ratios are normalized by the eta=1 baseline J(1).

    IMPORTANT:
    The reported FLOPs reduction and ideal speedup are computed using the
    SAME criterion used to select the optimum head count:
      - mean_only / mean_pm_std: criterion = mean
      - risk_3std:              criterion = mean + 3 std

    Therefore:
      FLOPs reduction (%) = (1 - criterion_ratio) * 100
      ideal speedup (x)   = 1 / criterion_ratio
    """
    criterion_name = "mean+3std" if variant.opt_metric == "risk" else "mean"
    criterion_ratio = selection_ratio
    flops_reduction_pct = (1.0 - criterion_ratio) * 100.0
    speedup = 1.0 / criterion_ratio if criterion_ratio != 0.0 else float("inf")

    if variant.opt_metric == "risk":
        print(
            f"[opt] variant={variant.key:<11} model={model:<12} task={task:<5} "
            f"eta*={opt_eta:>2d}  "
            f"criterion={criterion_name:<9} "
            f"criterion/J(1)={criterion_ratio:.6f}  "
            f"reduction={flops_reduction_pct:>7.2f}%  "
            f"speedup={speedup:.4f}x  "
            f"mean/J(1)={mean_ratio:.6f}"
        )
    else:
        print(
            f"[opt] variant={variant.key:<11} model={model:<12} task={task:<5} "
            f"eta*={opt_eta:>2d}  "
            f"criterion={criterion_name:<9} "
            f"criterion/J(1)={criterion_ratio:.6f}  "
            f"reduction={flops_reduction_pct:>7.2f}%  "
            f"speedup={speedup:.4f}x"
        )



def _visible_eta_mask(etas: np.ndarray) -> np.ndarray:
    """Return the eta points actually drawn on the x-axis."""
    return etas <= VISIBLE_ETA_MAX


ANNOTATION_ETA_MAX_TEXT_VALUE = 32


def _top_box_line(ann: ClippedTopBoxAnnotation) -> str:
    """Format the clipped-optimum box exactly as requested by the user."""
    task_name = ann.task.lower()
    return rf"$\eta^*({task_name})=\eta_{{max}} = {ANNOTATION_ETA_MAX_TEXT_VALUE}$"


def _add_clipped_top_box(
    ax: plt.Axes,
    annotations: Sequence[ClippedTopBoxAnnotation],
) -> None:
    """Add clipped-optimum boxes directly above their eta=20 markers.

    The box is offset from the clipped marker itself, not from the center of the
    graph. Byte is placed as the upper/right box, and Chat is placed as the
    lower/left box so their arrows do not overlap. The box text is rendered in
    the exact form requested by the user.
    """
    if not annotations:
        return

    # Use task-specific offsets when available because Chat/Byte are the common
    # clipped cases and need stable non-overlapping positions.
    anns = sorted(annotations, key=lambda item: item.task)

    for i, ann in enumerate(anns):
        box_text = _top_box_line(ann)

        if ann.task in TOP_BOX_TASK_OFFSETS_PT:
            x_offset_pt, y_offset_pt = TOP_BOX_TASK_OFFSETS_PT[ann.task]
        else:
            y_offset_pt = TOP_BOX_BASE_OFFSET_PT + i * TOP_BOX_STEP_PT
            if i < len(TOP_BOX_X_OFFSET_PATTERN_PT):
                x_offset_pt = TOP_BOX_X_OFFSET_PATTERN_PT[i]
            else:
                x_offset_pt = -195 - 28 * (i - len(TOP_BOX_X_OFFSET_PATTERN_PT) + 1)

        target_x = ann.display_eta + TOP_BOX_ARROW_TARGET_X_SHIFT.get(ann.task, 0.0)
        arrow_relpos = TOP_BOX_ARROW_RELPOS.get(ann.task, (1.0, 0.12))

        ax.annotate(
            box_text,
            xy=(target_x, ann.display_val),
            xycoords="data",
            xytext=(x_offset_pt, y_offset_pt),
            textcoords="offset points",
            ha=TOP_BOX_TEXT_HA,
            va="bottom",
            fontsize=TOP_BOX_FONT_SIZE,
            bbox={
                "boxstyle": "round,pad=0.16",
                "facecolor": "white",
                "edgecolor": "black",
                "linewidth": 0.9,
                "alpha": 0.99,
            },
            arrowprops={
                "arrowstyle": "-|>",
                "linewidth": TOP_BOX_ARROW_LW,
                "color": "black",
                # Attach the arrow to the box boundary, but keep the arrow
                # head from covering the hollow marker.
                "shrinkA": 0.0,
                "shrinkB": 5.2,
                "mutation_scale": TOP_BOX_ARROW_MUTATION_SCALE,
                "connectionstyle": "arc3,rad=0.0",
                # For Chat, shift the box-attachment point slightly left.
                "relpos": arrow_relpos,
            },
            zorder=30,
            annotation_clip=False,
        )


def _format_axis_y_limits(kv_mode: str, ymax: float) -> tuple[float, float, float]:
    """Return y_min, y_max, tick_step."""
    if kv_mode == "kv":
        # KV-cache normalized curves can exceed the no_kv 0--1.2 range.
        y_top = float(np.ceil((ymax * 1.08) / 0.2) * 0.2)
        y_top = max(1.2, y_top)
        tick_step = 0.2 if y_top <= 2.0 else 0.5
        return 0.0, y_top, tick_step

    # Keep the original publication-style no_kv range.
    return 0.0, 1.2, 0.2


def plot_model_tasks(
    ax: plt.Axes,
    data_root: Path,
    model: str,
    run_suffix: str = "_json_in285_out100",
    kv_mode: str = "kv",
    tasks: Sequence[str] = TASK_ORDER,
    use_fallback: bool = True,
    variant: PlotVariant = PLOT_VARIANTS["risk_3std"],
) -> float:
    """Draw all task curves for one model and return the local required y max.

    Only eta <= VISIBLE_ETA_MAX is drawn.  If the selected optimum eta is
    outside that visible range, the visible marker is clamped to eta=max visible
    and the true optimum is summarized in a top annotation box.
    """
    local_ymax = 1.2
    clipped_annotations: list[ClippedTopBoxAnnotation] = []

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

        visible_mask = _visible_eta_mask(etas)
        if not np.any(visible_mask):
            print(
                f"[warn] No eta <= {VISIBLE_ETA_MAX} points for "
                f"model={model}, task={task}."
            )
            continue

        visible_etas = etas[visible_mask]
        visible_mean = ratio_mean[visible_mask]
        visible_std = ratio_std[visible_mask]

        band_lower, band_upper = _band_bounds(
            ratio_mean=visible_mean,
            ratio_std=visible_std,
            variant=variant,
        )
        local_ymax = max(local_ymax, _required_ymax(visible_mean, band_upper))

        # Select eta* from the full curve, not only from the visible range.
        opt_idx = _choose_optimum_index(
            ratio_mean=ratio_mean,
            ratio_std=ratio_std,
            opt_metric=variant.opt_metric,
        )
        opt_eta = int(etas[opt_idx])
        opt_val = float(ratio_mean[opt_idx])
        opt_selection_val = float(
            _selection_ratio(
                ratio_mean=ratio_mean,
                ratio_std=ratio_std,
                opt_metric=variant.opt_metric,
            )[opt_idx]
        )
        _print_optimum_summary(
            variant=variant,
            model=model,
            task=style.label,
            opt_eta=opt_eta,
            mean_ratio=opt_val,
            selection_ratio=opt_selection_val,
        )

        if band_lower is not None and band_upper is not None:
            ax.fill_between(
                visible_etas,
                band_lower,
                band_upper,
                color=style.color,
                alpha=style.fill_alpha,
                edgecolor="gray",
                linewidth=0.5,
                zorder=1,
            )
        ax.plot(
            visible_etas,
            visible_mean,
            color=style.color,
            linestyle=style.linestyle,
            marker=style.marker,
            markersize=6,
            linewidth=1.8,
            label=style.label,
            zorder=3,
        )

        if opt_eta <= VISIBLE_ETA_MAX:
            display_eta = opt_eta
            display_val = opt_val
        else:
            # Clamp the drawn optimum marker to the last visible eta point.
            display_eta = int(visible_etas[-1])
            display_val = float(visible_mean[-1])
            clipped_annotations.append(
                ClippedTopBoxAnnotation(
                    task=task,
                    opt_eta=opt_eta,
                    eta_max=int(np.max(etas)),
                    display_eta=display_eta,
                    display_val=display_val,
                )
            )

        # Vertical guide line and hollow black optimum marker.
        ax.vlines(display_eta, 0.0, display_val, color="black", linewidth=1.0, zorder=4)
        ax.plot(
            display_eta,
            display_val,
            linestyle="None",
            marker=style.marker,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.4,
            markersize=8,
            zorder=6,
        )

    _add_clipped_top_box(ax, clipped_annotations)

    ax.set_xlim(0.1, VISIBLE_ETA_MAX + 0.9)
    ax.set_xticks(np.arange(1, VISIBLE_ETA_MAX + 1, 1))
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

    return local_ymax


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


def apply_global_y_axis(axes: Sequence[plt.Axes], kv_mode: str, local_ymaxes: Sequence[float]) -> None:
    """Apply one shared y-axis range to every panel."""
    global_ymax = max(local_ymaxes) if local_ymaxes else 1.2
    y_min, y_top, tick_step = _format_axis_y_limits(kv_mode=kv_mode, ymax=global_ymax)

    for ax in axes:
        ax.set_ylim(y_min, y_top)
        ax.set_yticks(np.arange(y_min, y_top + 1e-9, tick_step))


def save_combined_model_graph(
    data_root: str | Path,
    models: Sequence[str],
    save_dir: str | Path,
    filename: str | None = None,
    run_suffix: str = "_json_in285_out100",
    kv_mode: str = "kv",
    tasks: Sequence[str] = TASK_ORDER,
    use_fallback: bool = True,
    variant: PlotVariant = PLOT_VARIANTS["risk_3std"],
) -> Path:
    """Save one PGF containing one panel per model."""
    data_root = Path(data_root)
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    if not models:
        raise ValueError("At least one model is required.")

    if filename is None:
        filename = f"{'_'.join(models)}_combined_tasks_{kv_mode}_{variant.filename_suffix}.pgf"
    if not filename.endswith(".pgf"):
        filename += ".pgf"

    ncols = len(models)
    fig_width = 7.0 * ncols
    fig, axes_obj = plt.subplots(1, ncols, figsize=(fig_width, 4.95), sharey=True)
    axes = np.array([axes_obj]) if ncols == 1 else np.asarray(axes_obj)

    local_ymaxes: list[float] = []
    for ax, model in zip(axes, models):
        local_ymax = plot_model_tasks(
            ax=ax,
            data_root=data_root,
            model=model,
            run_suffix=run_suffix,
            kv_mode=kv_mode,
            tasks=tasks,
            use_fallback=use_fallback,
            variant=variant,
        )
        local_ymaxes.append(local_ymax)
        add_model_box(ax, model)

    apply_global_y_axis(axes=axes, kv_mode=kv_mode, local_ymaxes=local_ymaxes)
    axes[0].set_ylabel(r"$\boldsymbol{J(\eta)\,/\,J(1)}$")

    # With sharey=True, non-leftmost panels still keep left-side y tick marks.
    # Hide them so ticks from the right panel do not protrude into the gap.
    for ax in axes[1:]:
        ax.tick_params(axis="y", which="both", left=False, right=False, labelleft=False)
        ax.yaxis.offsetText.set_visible(False)

    fig.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.135,
        top=0.720,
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
        default="/home/son/Desktop/gits/mtp-mcs/results",
        help="Root directory that contains task experiment folders.",
    )
    parser.add_argument(
        "--out-dir",
        default="results/graph_combined",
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
        help="Model keys to plot.",
    )
    parser.add_argument(
        "--filename",
        default=None,
        help=(
            "Output PGF filename. Use this only when generating exactly one "
            "plot variant. If omitted, filenames include kv_mode and variant suffix."
        ),
    )
    parser.add_argument(
        "--no-easy-fallback",
        action="store_true",
        help="Disable fallback from chat to easy.",
    )
    parser.add_argument(
        "--all-single",
        action="store_true",
        help="Also save one single-panel PGF per model.",
    )
    parser.add_argument(
        "--kv-mode",
        default="kv",
        choices=["no_kv", "kv"],
        help="Subdirectory containing aggregate files, e.g., no_kv or kv.",
    )
    parser.add_argument(
        "--plot-variants",
        nargs="+",
        default=list(DEFAULT_PLOT_VARIANTS),
        choices=["all", *PLOT_VARIANTS.keys()],
        help=(
            "Which graph variants to save. Default saves all three: "
            "mean_only, mean_pm_std, risk_3std. "
            "mean_only: no band, optimum by mean. "
            "mean_pm_std: mean+-std band, optimum by mean. "
            "risk_3std: original mean to mean+3std band, optimum by mean+3std."
        ),
    )
    return parser.parse_args()


def _resolve_variants(names: Sequence[str]) -> list[PlotVariant]:
    if "all" in names:
        names = DEFAULT_PLOT_VARIANTS

    # Preserve order while removing duplicates.
    seen: set[str] = set()
    variants: list[PlotVariant] = []
    for name in names:
        if name in seen:
            continue
        seen.add(name)
        variants.append(PLOT_VARIANTS[name])
    return variants


def main() -> None:
    args = parse_args()
    variants = _resolve_variants(args.plot_variants)

    if args.filename is not None and len(variants) != 1:
        raise ValueError("--filename can be used only when exactly one --plot-variants value is selected.")

    for variant in variants:
        save_combined_model_graph(
            data_root=args.data_root,
            models=args.models,
            save_dir=args.out_dir,
            filename=args.filename,
            run_suffix=args.run_suffix,
            kv_mode=args.kv_mode,
            use_fallback=not args.no_easy_fallback,
            variant=variant,
        )

        if args.all_single:
            for model in args.models:
                save_combined_model_graph(
                    data_root=args.data_root,
                    models=[model],
                    save_dir=args.out_dir,
                    filename=f"{model}_combined_tasks_{args.kv_mode}_{variant.filename_suffix}.pgf",
                    run_suffix=args.run_suffix,
                    kv_mode=args.kv_mode,
                    use_fallback=not args.no_easy_fallback,
                    variant=variant,
                )


if __name__ == "__main__":
    main()
