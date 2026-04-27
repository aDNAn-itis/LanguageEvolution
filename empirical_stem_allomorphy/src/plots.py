"""Shared plotting helpers for signature distributions and summary reports."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, List, Optional, Sequence

import numpy as np
import pandas as pd

_CACHE_ROOT = Path(tempfile.gettempdir()) / "empirical_stem_allomorphy_plot_cache"
_MATPLOTLIB_CACHE = _CACHE_ROOT / "matplotlib"
_MATPLOTLIB_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(_MATPLOTLIB_CACHE))
os.environ.setdefault("XDG_CACHE_HOME", str(_CACHE_ROOT))

import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import Rectangle
from matplotlib.ticker import FormatStrFormatter

from utils import ensure_directory


def signature_color(idx: int) -> str:
    palette = {
        0: "#ffffff",
        1: "#f4cccc",
        2: "#cfe2f3",
        3: "#d9ead3",
        4: "#fff2cc",
        5: "#ead1dc",
        6: "#d0e0e3",
        7: "#fce5cd",
        8: "#d9d2e9",
        9: "#cfe7e3",
    }
    return palette.get(int(idx), "#e0e0e0")


def _signature_boxes(signature: List[int], box_size: int, spacing: int) -> DrawingArea:
    count = len(signature)
    height = count * box_size + max(0, count - 1) * spacing
    drawing_area = DrawingArea(box_size, height, clip=False)
    y = height - box_size
    for value in signature:
        patch = Rectangle(
            (0, y),
            box_size,
            box_size,
            facecolor=signature_color(value),
            edgecolor="black",
            linewidth=0.8,
        )
        drawing_area.add_artist(patch)
        y -= (box_size + spacing)
    return drawing_area


def plot_signature_histogram(
    dist_df: pd.DataFrame,
    output_path: Path,
    *,
    top_n: int = 10,
    dpi: int = 150,
    label_style: str = "text",
    label_box_size: int = 6,
    title: str = "Top Signature Frequency",
) -> bool:
    """Plot the top-N signature histogram."""
    subset = dist_df.head(min(top_n, len(dist_df))).copy()
    if subset.empty:
        return False

    subset["signature_display"] = subset.get("signature_list", subset["signature"]).apply(list)
    if "probability" in subset.columns:
        frequencies = subset["probability"].to_numpy(dtype=float)
    else:
        masses = subset["mass"].to_numpy(dtype=float)
        total_mass = float(np.sum(masses))
        frequencies = masses / total_mass if total_mass > 0 else masses
    ensure_directory(output_path.parent)

    if label_style == "boxes":
        x_values = np.arange(len(subset))
        fig, axis = plt.subplots(figsize=(max(8, 0.6 * len(subset)), 4.6))
        axis.bar(x_values, frequencies, color="#2c7fb8")
        max_frequency = float(np.max(frequencies)) if frequencies.size else 1.0
        axis.set_ylim(0.0, max_frequency * 1.08 if max_frequency > 0 else 1.0)
        axis.set_xticks(x_values)
        axis.set_xticklabels(["" for _ in x_values])
        axis.tick_params(axis="x", which="both", length=0, pad=10)
        for position, (_, row) in enumerate(subset.iterrows()):
            drawing_area = _signature_boxes(list(row["signature_display"]), label_box_size, 0)
            annotation = AnnotationBbox(
                drawing_area,
                (x_values[position], -0.08),
                xycoords=("data", "axes fraction"),
                box_alignment=(0.5, 1.0),
                frameon=False,
                pad=0.0,
                annotation_clip=False,
            )
            axis.add_artist(annotation)
        fig.subplots_adjust(bottom=0.22)
    else:
        labels = [
            "-".join(str(part) for part in signature)
            for signature in subset["signature_display"].tolist()
        ]
        fig, axis = plt.subplots(figsize=(max(8, 0.6 * len(subset)), 4))
        axis.bar(labels, frequencies, color="#2c7fb8")
        plt.setp(axis.get_xticklabels(), rotation=45, ha="right")
        axis.set_xlabel("Signature")

    axis.set_ylabel("Frequency")
    axis.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    axis.set_title(title)
    if label_style != "boxes":
        fig.tight_layout()
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_cumulative_mass(
    dist_df: pd.DataFrame,
    output_path: Path,
    *,
    dpi: int = 150,
    title: str = "Cumulative Signature Mass",
) -> bool:
    """Plot cumulative probability mass over sorted signatures."""
    probabilities = dist_df.get("probability", pd.Series(dtype=float)).to_numpy(dtype=float)
    sorted_probs = np.sort(probabilities)[::-1]
    if sorted_probs.size == 0:
        return False

    x_values = np.arange(1, sorted_probs.size + 1)
    cumulative = np.cumsum(sorted_probs)

    fig, axis = plt.subplots(figsize=(6, 4))
    axis.plot(x_values, cumulative, marker="o", color="#f03b20")
    axis.set_xlabel("Top-K")
    axis.set_ylabel("Cumulative Mass")
    axis.set_title(title)
    axis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
    fig.tight_layout()

    ensure_directory(output_path.parent)
    fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return True


def plot_signature_distribution(
    *,
    distribution: Any,
    plot_dir: Path,
    plot_format: str,
    plot_dpi: int,
    plot_top_n: int,
    plot_label_style: str,
    plot_label_box_size: int,
    title_prefix: str,
) -> tuple[Path, Path, bool, bool]:
    """Render histogram and cumulative plots for a distribution dataframe."""
    resolved_plot_dir = ensure_directory(plot_dir)
    histogram_path = resolved_plot_dir / f"signature_histogram.{plot_format}"
    cumulative_path = resolved_plot_dir / f"signature_cumulative.{plot_format}"
    title_token = str(title_prefix or "Signatures").strip()
    plotted_hist = plot_signature_histogram(
        distribution,
        histogram_path,
        dpi=plot_dpi,
        top_n=plot_top_n,
        label_style=plot_label_style,
        label_box_size=plot_label_box_size,
        title=f"{title_token}: Signature frequency",
    )
    plotted_cum = plot_cumulative_mass(
        distribution,
        cumulative_path,
        dpi=plot_dpi,
        title=f"{title_token}: Cumulative signature mass",
    )
    return histogram_path, cumulative_path, plotted_hist, plotted_cum


def plot_grouped_metric_bars(
    table: pd.DataFrame,
    output_path: Path,
    *,
    label_column: str,
    metric_columns: Sequence[str],
    legend_labels: Optional[Sequence[str]] = None,
    colors: Optional[Sequence[str]] = None,
    ylabel: str,
    title: str,
    dpi: int = 180,
    value_fmt: str = "{:.3f}",
    y_limits: Optional[tuple[float, float]] = (0.0, 1.0),
) -> bool:
    """Plot grouped bars for one or more comparable metrics."""
    if table.empty or not metric_columns:
        return False

    labels = table[label_column].astype(str).tolist()
    x = np.arange(len(labels), dtype=float)
    width = 0.8 / max(len(metric_columns), 1)
    palette = list(colors or ("#274c77", "#6096ba", "#a3cef1", "#8b8c89"))
    legends = list(legend_labels or metric_columns)

    ensure_directory(output_path.parent)
    with plt.rc_context(
        {
            "font.family": "serif",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    ):
        fig, axis = plt.subplots(figsize=(max(7.5, 1.1 * len(labels)), 4.6))
        for idx, metric in enumerate(metric_columns):
            offsets = x + (idx - (len(metric_columns) - 1) / 2.0) * width
            heights = table[metric].to_numpy(dtype=float)
            bars = axis.bar(
                offsets,
                heights,
                width=width,
                color=palette[idx % len(palette)],
                label=legends[idx] if idx < len(legends) else metric,
            )
            for bar, height in zip(bars, heights):
                axis.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.012,
                    value_fmt.format(height),
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7,
                    color="#1b1b1b",
                )

        axis.set_xticks(x)
        axis.set_xticklabels(labels)
        axis.set_ylabel(ylabel)
        axis.set_title(title)
        axis.grid(True, axis="y", linestyle="--", linewidth=0.5, alpha=0.5)
        if y_limits is not None:
            axis.set_ylim(*y_limits)
        axis.legend(frameon=False, loc="upper right")
        fig.tight_layout()
        fig.savefig(output_path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
    return True
