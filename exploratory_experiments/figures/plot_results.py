"""Plot collected simulator results: per-family metric figures, cross-family
summaries, and the effect-size heatmap.

Example:
  python -m exploratory_experiments.figures.plot_results \
    --results-tsv exploratory_experiments/results/tables/simulator_results.tsv \
    --output-dir exploratory_experiments/results/figures/heatmaps
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exploratory_experiments.figures.plot_aihl_scores import CONDITION_LABELS, FAMILY_LABELS


DEFAULT_METRICS: Tuple[Tuple[str, str], ...] = (
    ("final_normalized_disagreement", "Final Normalized Disagreement"),
    ("final_complexity_population", "Final Complexity"),
    ("final_mean_pairwise_distance", "Final Mean Pairwise Distance"),
    ("final_signature_conditional_entropy", "Final Signature Conditional Entropy"),
    ("tick_half_initial_disagreement", "Tick to Half Disagreement"),
    ("final_entropy_population", "Final Entropy"),
    ("peak_transfers_per_tick", "Peak Transfers Per Tick"),
)

_EXCLUDED_METRICS: frozenset[str] = frozenset({"tick_half_initial_disagreement"})
_HEATMAP_EXCLUDED_METRICS: frozenset[str] = frozenset({
    "final_entropy_population",
    "final_normalized_disagreement",
})
_HEATMAP_EXCLUDED_FAMILIES: frozenset[str] = frozenset({"scheduler"})
_POWER_LAW_ALPHA_METRIC = "power_law_alpha"
_POWER_LAW_ALPHA_LABEL = "Power-law alpha"


def _plain_label(label: str) -> str:
    replacements = {
        "$": "",
        "\\ ": " ",
        "\\approx": "approx.",
        "\\theta": "theta",
        "\\mu": "mu",
        "\\sigma": "sigma",
        "\\H{o}": "o",
        "\\'": "'",
        "\\": "",
    }
    for source, target in replacements.items():
        label = label.replace(source, target)
    return label


def _family_label(family: str) -> str:
    return FAMILY_LABELS.get(family, family.replace("_", " ").title())


def _condition_label(condition: str) -> str:
    return _plain_label(CONDITION_LABELS.get(condition, condition.replace("_", " ")))


def _safe_float(value: str | None) -> float:
    if value is None or value == "":
        return float("nan")
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def load_results(path: Path) -> List[Dict[str, str]]:
    with path.open("r") as stm:
        return list(csv.DictReader(stm, delimiter="\t"))


def load_many_results(paths: Sequence[Path]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for path in paths:
        rows.extend(load_results(path))
    return rows


def load_power_law_alpha(
    path: Path,
    *,
    alpha_column: str = "mean_agent_mean_power_law_alpha",
) -> Dict[Tuple[str, str], float]:
    alpha_by_condition: Dict[Tuple[str, str], float] = {}
    with path.open("r") as stm:
        for row in csv.DictReader(stm, delimiter="\t"):
            family = row.get("family", "")
            condition = row.get("condition", "")
            alpha = _safe_float(row.get(alpha_column))
            if family and condition and not math.isnan(alpha):
                alpha_by_condition[(family, condition)] = alpha
    return alpha_by_condition


def _rows_with_power_law_alpha(
    rows: Sequence[Dict[str, str]],
    alpha_by_condition: Dict[Tuple[str, str], float],
) -> List[Dict[str, str]]:
    if not alpha_by_condition:
        return [dict(row) for row in rows]
    enriched: List[Dict[str, str]] = []
    for row in rows:
        copied = dict(row)
        key = (row.get("family", ""), row.get("condition", ""))
        alpha = alpha_by_condition.get(key)
        if alpha is not None:
            copied[_POWER_LAW_ALPHA_METRIC] = f"{alpha:.6f}"
        enriched.append(copied)
    return enriched


def _available_metrics(
    rows: Sequence[Dict[str, str]],
    requested: Sequence[Tuple[str, str]],
) -> List[Tuple[str, str]]:
    if not rows:
        return []
    columns = set(rows[0].keys())
    available: List[Tuple[str, str]] = []
    for key, label in requested:
        if key not in columns:
            continue
        any_valid = any(not math.isnan(_safe_float(row.get(key))) for row in rows)
        if any_valid:
            available.append((key, label))
    return available


def _family_condition_values(
    rows: Sequence[Dict[str, str]],
    metric: str,
) -> DefaultDict[str, DefaultDict[str, List[float]]]:
    grouped: DefaultDict[str, DefaultDict[str, List[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        family = row.get("family", "")
        condition = row.get("condition", "")
        value = _safe_float(row.get(metric))
        if family and condition and not math.isnan(value):
            grouped[family][condition].append(value)
    return grouped


def _plot_metric_family(
    *,
    family: str,
    metric: str,
    metric_label: str,
    condition_values: Dict[str, List[float]],
    out_path: Path,
) -> None:
    conditions = sorted(condition_values.keys())
    if not conditions:
        return
    fig, ax = plt.subplots(figsize=(max(7.5, 1.4 * len(conditions)), 5.5))
    try:
        x_positions = list(range(len(conditions)))
        for idx, condition in enumerate(conditions):
            values = condition_values[condition]
            if not values:
                continue
            xs = [idx] * len(values)
            ax.scatter(xs, values, alpha=0.75, color="#4c78a8", edgecolors="black", linewidths=0.4)
            mean_val = sum(values) / float(len(values))
            ax.scatter(
                [idx],
                [mean_val],
                marker="_",
                s=600,
                linewidths=2.0,
                color="#d62728",
                zorder=5,
            )
        ax.set_xticks(x_positions)
        ax.set_xticklabels(
            [_condition_label(condition) for condition in conditions],
            rotation=30,
            ha="right",
        )
        ax.set_ylabel(metric_label)
        ax.set_title(f"{_family_label(family)}: {metric_label}")
        ax.grid(True, axis="y", alpha=0.25)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
    finally:
        plt.close(fig)


def _plot_completion_counts(
    rows: Sequence[Dict[str, str]],
    out_path: Path,
) -> None:
    counts: DefaultDict[str, DefaultDict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        family = row.get("family", "")
        condition = row.get("condition", "")
        if family and condition:
            counts[family][condition] += 1

    families = sorted(counts.keys())
    if not families:
        return

    fig, ax = plt.subplots(figsize=(9, max(4.5, 0.8 * sum(len(counts[f]) for f in families))))
    try:
        labels: List[str] = []
        values: List[int] = []
        for family in families:
            for condition in sorted(counts[family].keys()):
                labels.append(f"{_family_label(family)}: {_condition_label(condition)}")
                values.append(counts[family][condition])
        y_positions = list(range(len(labels)))
        ax.barh(y_positions, values, color="#59a14f")
        ax.set_yticks(y_positions)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Completed runs")
        ax.set_title("Completed Runs Per Condition")
        ax.grid(True, axis="x", alpha=0.25)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
    finally:
        plt.close(fig)


def _family_metric_range_rows(
    rows: Sequence[Dict[str, str]],
    metric: str,
) -> List[Dict[str, object]]:
    grouped = _family_condition_values(rows, metric)
    range_rows: List[Dict[str, object]] = []
    for family, condition_values in sorted(grouped.items()):
        condition_means: Dict[str, float] = {}
        for condition, values in condition_values.items():
            if values:
                condition_means[condition] = sum(values) / float(len(values))
        if len(condition_means) < 2:
            continue
        min_condition = min(condition_means, key=condition_means.get)
        max_condition = max(condition_means, key=condition_means.get)
        min_value = condition_means[min_condition]
        max_value = condition_means[max_condition]
        range_rows.append(
            {
                "family": family,
                "metric": metric,
                "num_conditions_with_data": len(condition_means),
                "min_condition": min_condition,
                "max_condition": max_condition,
                "min_condition_mean": min_value,
                "max_condition_mean": max_value,
                "range_of_condition_means": max_value - min_value,
            }
        )
    return range_rows


def _write_range_summary(path: Path, rows: Sequence[Dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = [
        "metric",
        "family",
        "num_conditions_with_data",
        "min_condition",
        "min_condition_mean",
        "max_condition",
        "max_condition_mean",
        "range_of_condition_means",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as stm:
        writer = csv.DictWriter(stm, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _plot_family_metric_ranges(
    *,
    metric: str,
    metric_label: str,
    range_rows: Sequence[Dict[str, object]],
    out_path: Path,
) -> None:
    if not range_rows:
        return
    families = [_family_label(str(row["family"])) for row in range_rows]
    ranges = [float(row["range_of_condition_means"]) for row in range_rows]
    labels = [
        f"{_condition_label(str(row['min_condition']))} to {_condition_label(str(row['max_condition']))}\n"
        f"(n={row['num_conditions_with_data']})"
        for row in range_rows
    ]

    fig, ax = plt.subplots(figsize=(max(7.5, 1.4 * len(families)), 5.8))
    try:
        x_positions = list(range(len(families)))
        bars = ax.bar(x_positions, ranges, color="#f28e2b", edgecolor="black", linewidth=0.6)
        ax.set_xticks(x_positions)
        ax.set_xticklabels(families, rotation=25, ha="right")
        ax.set_ylabel(f"Range of condition means\n({metric_label})")
        ax.set_title(f"Cross-family impact range: {metric_label}")
        ax.grid(True, axis="y", alpha=0.25)
        ymax = max(ranges) if ranges else 1.0
        for bar, label in zip(bars, labels):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max(0.01 * ymax, 0.001),
                label,
                ha="center",
                va="bottom",
                fontsize=8,
            )
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
    finally:
        plt.close(fig)


def _shorten_metric_label(label: str) -> str:
    """Produce a compact label for heatmap axes."""
    label = label.replace("Final ", "").replace("Population", "Pop.")
    replacements = {
        "Normalized Disagreement": "Disagreement",
        "Signature Conditional Entropy": "Sig. Cond. Entropy",
        "Mean Pairwise Distance": "Pairwise Dist.",
        "Tick to Half Disagreement": "Tick ½ Disagree",
        "Peak Transfers Per Tick": "Peak Transfers",
    }
    for long, short in replacements.items():
        label = label.replace(long, short)
    return label


def _plot_effect_heatmap(
    *,
    rows: Sequence[Dict[str, str]],
    metrics: Sequence[Tuple[str, str]],
    out_path: Path,
    exclude_families: Sequence[str] = _HEATMAP_EXCLUDED_FAMILIES,
    exclude_metrics: Sequence[str] = _HEATMAP_EXCLUDED_METRICS,
) -> None:
    """Heatmap of normalised effect sizes: families (rows) × metrics (cols).

    Each cell shows (range of condition means for that family) divided by
    (global metric range across all runs), so values are directly comparable
    across metrics.  Families are sorted by mean normalised effect descending.
    """
    excluded_families = set(exclude_families)
    excluded_metrics = set(exclude_metrics)
    heatmap_rows = [
        row for row in rows if row.get("family", "") not in excluded_families
    ]
    families = sorted(
        {row.get("family", "") for row in heatmap_rows if row.get("family")}
    )

    metric_data: Dict[str, Tuple[str, Dict[str, float]]] = {}
    for metric, label in metrics:
        if metric in excluded_metrics:
            continue
        all_values = [_safe_float(row.get(metric)) for row in heatmap_rows]
        all_values = [value for value in all_values if not math.isnan(value)]
        if not all_values:
            continue
        global_range = max(all_values) - min(all_values)
        if global_range == 0.0:
            continue
        grouped = _family_condition_values(heatmap_rows, metric)
        family_effect: Dict[str, float] = {}
        for family in families:
            cond_means = [
                sum(v) / float(len(v)) for v in grouped[family].values() if v
            ]
            if len(cond_means) >= 2:
                family_effect[family] = (max(cond_means) - min(cond_means)) / global_range
            else:
                family_effect[family] = float("nan")
        metric_data[metric] = (_shorten_metric_label(label), family_effect)

    if not metric_data:
        return

    metric_keys = list(metric_data.keys())
    metric_labels = [metric_data[m][0] for m in metric_keys]

    matrix = np.full((len(families), len(metric_keys)), np.nan)
    for j, metric in enumerate(metric_keys):
        _, family_effect = metric_data[metric]
        for i, family in enumerate(families):
            matrix[i, j] = family_effect.get(family, 0.0)

    row_means = np.array(
        [
            float(np.nanmean(row)) if not np.all(np.isnan(row)) else -1.0
            for row in matrix
        ]
    )
    sort_order = np.argsort(-row_means)
    families_sorted = [_family_label(families[idx]) for idx in sort_order]
    matrix_sorted = matrix[sort_order]

    n_families = len(families_sorted)
    n_metrics = len(metric_keys)
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * n_metrics), max(4, 0.55 * n_families)))
    try:
        cmap = plt.get_cmap("YlOrRd").copy()
        cmap.set_bad("#f0f0f0")
        im = ax.imshow(
            np.ma.masked_invalid(matrix_sorted),
            aspect="auto",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
        )
        ax.set_xticks(range(n_metrics))
        ax.set_xticklabels(metric_labels, rotation=35, ha="right", fontsize=9)
        ax.set_yticks(range(n_families))
        ax.set_yticklabels(families_sorted, fontsize=9)
        for i in range(n_families):
            for j in range(n_metrics):
                val = matrix_sorted[i, j]
                if math.isnan(val):
                    continue
                color = "white" if val > 0.55 else "black"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=7, color=color)
        plt.colorbar(
            im, ax=ax,
            label="Normalised effect size",
        )
        ax.set_title("Parameter family effects on outcome metrics")
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
        fig.savefig(out_path.with_suffix(".pdf"))
    finally:
        plt.close(fig)


def _plot_family_range_grid(
    *,
    metric_rows: Sequence[Tuple[str, str, Sequence[Dict[str, object]]]],
    out_path: Path,
) -> None:
    metric_rows = [item for item in metric_rows if item[2]]
    if not metric_rows:
        return

    n_metrics = len(metric_rows)
    ncols = 2 if n_metrics > 1 else 1
    nrows = math.ceil(n_metrics / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.5 * ncols, 4.8 * nrows))
    if isinstance(axes, np.ndarray):
        flat_axes = list(axes.flat)
    else:
        flat_axes = [axes]

    try:
        for ax, (metric, metric_label, rows_for_metric) in zip(flat_axes, metric_rows):
            families = [_family_label(str(row["family"])) for row in rows_for_metric]
            ranges = [float(row["range_of_condition_means"]) for row in rows_for_metric]
            x_positions = list(range(len(families)))
            ax.bar(x_positions, ranges, color="#e15759", edgecolor="black", linewidth=0.5)
            ax.set_xticks(x_positions)
            ax.set_xticklabels(families, rotation=25, ha="right")
            ax.set_title(metric_label)
            ax.grid(True, axis="y", alpha=0.2)
            ax.set_ylabel("Range")
        for ax in flat_axes[len(metric_rows):]:
            ax.axis("off")
        fig.suptitle("Cross-family impact ranges by metric", fontsize=14)
        fig.tight_layout()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=180)
    finally:
        plt.close(fig)


def plot_results(
    *,
    results_tsv: Path | Sequence[Path],
    output_dir: Path,
    metrics: Sequence[Tuple[str, str]] = DEFAULT_METRICS,
    exclude_families: Sequence[str] = (),
    power_law_aggregated_tsv: Path | None = None,
) -> List[Path]:
    if isinstance(results_tsv, (str, Path)):
        rows = load_results(Path(results_tsv))
    else:
        rows = load_many_results([Path(path) for path in results_tsv])
    excluded = set(exclude_families)
    if excluded:
        rows = [row for row in rows if row.get("family", "") not in excluded]
    output_dir.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []

    completion_path = output_dir / "completion_counts.png"
    _plot_completion_counts(rows, completion_path)
    if completion_path.exists():
        written.append(completion_path)

    available_metrics = [
        (key, label)
        for key, label in _available_metrics(rows, metrics)
        if key not in _EXCLUDED_METRICS
    ]
    range_summary_rows: List[Dict[str, object]] = []
    grid_payload: List[Tuple[str, str, Sequence[Dict[str, object]]]] = []
    for metric, metric_label in available_metrics:
        grouped = _family_condition_values(rows, metric)
        for family, condition_values in grouped.items():
            out_path = output_dir / f"{family}_{metric}.png"
            _plot_metric_family(
                family=family,
                metric=metric,
                metric_label=metric_label,
                condition_values=condition_values,
                out_path=out_path,
            )
            if out_path.exists():
                written.append(out_path)
        rows_for_metric = _family_metric_range_rows(rows, metric)
        range_summary_rows.extend(rows_for_metric)
        grid_payload.append((metric, metric_label, rows_for_metric))
        range_plot_path = output_dir / f"cross_family_range_{metric}.png"
        _plot_family_metric_ranges(
            metric=metric,
            metric_label=metric_label,
            range_rows=rows_for_metric,
            out_path=range_plot_path,
        )
        if range_plot_path.exists():
            written.append(range_plot_path)

    range_summary_path = output_dir / "cross_family_range_summary.tsv"
    _write_range_summary(range_summary_path, range_summary_rows)
    if range_summary_path.exists():
        written.append(range_summary_path)

    range_grid_path = output_dir / "cross_family_range_grid.png"
    _plot_family_range_grid(
        metric_rows=grid_payload,
        out_path=range_grid_path,
    )
    if range_grid_path.exists():
        written.append(range_grid_path)

    heatmap_rows = rows
    heatmap_metrics = [
        (key, label)
        for key, label in available_metrics
        if key not in _HEATMAP_EXCLUDED_METRICS
    ]
    if power_law_aggregated_tsv is not None and power_law_aggregated_tsv.exists():
        alpha_by_condition = load_power_law_alpha(power_law_aggregated_tsv)
        heatmap_rows = _rows_with_power_law_alpha(rows, alpha_by_condition)
        if any(
            not math.isnan(_safe_float(row.get(_POWER_LAW_ALPHA_METRIC)))
            for row in heatmap_rows
        ):
            heatmap_metrics.append((_POWER_LAW_ALPHA_METRIC, _POWER_LAW_ALPHA_LABEL))

    heatmap_path = output_dir / "effect_size_heatmap.png"
    _plot_effect_heatmap(
        rows=heatmap_rows,
        metrics=heatmap_metrics,
        out_path=heatmap_path,
    )
    if heatmap_path.exists():
        written.append(heatmap_path)

    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot collected simulator results.")
    parser.add_argument(
        "--results-tsv",
        action="append",
        required=True,
        help=(
            "Collected simulator results TSV. May be passed more than once "
            "to combine experiment batches."
        ),
    )
    parser.add_argument("--output-dir", required=True, help="Directory for PNG plots.")
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Family id to exclude before plotting. May be passed multiple times.",
    )
    parser.add_argument(
        "--power-law-aggregated-tsv",
        help=(
            "Optional power_law_aggregated.tsv file. When present, the heatmap "
            "includes the mean_agent_mean_power_law_alpha metric."
        ),
    )
    args = parser.parse_args()

    written = plot_results(
        results_tsv=[Path(path) for path in args.results_tsv],
        output_dir=Path(args.output_dir),
        exclude_families=args.exclude_family,
        power_law_aggregated_tsv=(
            Path(args.power_law_aggregated_tsv)
            if args.power_law_aggregated_tsv
            else None
        ),
    )
    for path in written:
        print(str(path.resolve()))


if __name__ == "__main__":
    main()
