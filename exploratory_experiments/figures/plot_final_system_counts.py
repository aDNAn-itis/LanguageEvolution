"""Plot compact final-system count summaries.

Example:
  python -m exploratory_experiments.figures.plot_final_system_counts \
    --input exploratory_experiments/generated/tables/final_system_counts/final_system_counts_compact_by_condition.tsv \
    --output-prefix exploratory_experiments/generated/tables/final_system_counts/reviewer_counts_selected
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt

from exploratory_experiments.figures.plot_aihl_scores import (
    CONDITION_LABELS,
    FAMILY_LABELS,
    PLOT_CONDITION_LABELS,
)


SELECTED_ORDER: List[Tuple[str, str, str, str]] = [
    ("default", "bernoulli_probability", "p_0_001", "adoption p=0.001"),
    ("default", "bernoulli_probability", "p_0_01", "adoption p=0.01"),
    ("default", "bernoulli_probability", "p_0_05", "adoption p=0.05"),
    ("default", "bernoulli_probability", "p_0_2", "adoption p=0.2"),
    ("default", "bernoulli_probability", "p_0_5", "adoption p=0.5"),
    ("default", "cascade_targeting", "all", "cascade: all agents"),
    ("default", "cascade_targeting", "random_frac_0_25", "cascade: random 25%"),
    ("default", "cascade_targeting", "degree_high_frac_0_25", "cascade: high-degree 25%"),
    ("default", "cascade_targeting", "degree_low_frac_0_25", "cascade: low-degree 25%"),
    ("default", "cascade_targeting", "component_0", "cascade: component 0"),
    ("default", "population_split", "components_1", "1 component"),
    ("default", "population_split", "components_2", "2 components"),
    ("default", "population_split", "components_3", "3 components"),
    ("language_variants", "dialect_variation", "different_stems_5", "5 differing stems"),
    ("language_variants", "dialect_variation", "different_stems_10", "10 differing stems"),
    ("language_variants", "dialect_variation", "different_stems_25", "25 differing stems"),
    ("language_variants", "affix_inventory", "random_6", "random affix inventory"),
]

# Family display order of grouped count figure (aligned to the
# effect-size heatmap families, with the language variants appended).
FAMILY_ORDER: List[str] = [
    "bernoulli_probability",
    "birth_death",
    "form_targeting",
    "compression",
    "utterance_length",
    "topology",
    "population_size",
    "adoption_method",
    "bernoulli_novelty",
    "compression_threshold",
    "dialect_variation",
    "affix_inventory",
    "cascade_targeting",
    "population_split",
    "scheduler",
]

# Within-family condition order (matched by exact id or prefix).
CONDITION_ORDER: Dict[str, List[str]] = {
    "bernoulli_probability": ["p_0_001", "p_0_01", "p_0_05", "p_0_2", "p_0_5"],
    "birth_death": ["none", "persistent_gen_25", "persistent_gen_100", "nonpersistent_gen_100"],
    "form_targeting": ["cell_only", "stem_target", "affix_target"],
    "compression": ["none", "drastic_thresh", "snap_to_shape"],
    "utterance_length": ["u_10", "u_50", "u_100", "u_200"],
    "topology": ["complete", "erdos_renyi", "log_normal", "scale_free"],
    "population_size": ["n_10", "n_20", "n_40", "n_80"],
    "adoption_method": ["bernoulli", "degree", "cumulative"],
    "bernoulli_novelty": ["novelty_0", "novelty_0_25", "novelty_0_5", "novelty_0_75"],
    "compression_threshold": [
        "drastic_thresh_0_4",
        "drastic_thresh_0_5",
        "drastic_thresh_0_6",
        "drastic_thresh_0_7",
    ],
    "dialect_variation": ["different_stems_25", "different_stems_10", "different_stems_5"],
    "cascade_targeting": [
        "all",
        "random_frac_0_25",
        "degree_high_frac_0_25",
        "degree_low_frac_0_25",
        "component_0",
    ],
    "population_split": ["components_1", "components_2", "components_3"],
}


def _order_key(family: str, condition: str) -> Tuple[int, int]:
    family_idx = (
        FAMILY_ORDER.index(family) if family in FAMILY_ORDER else len(FAMILY_ORDER)
    )
    condition_idx = len(CONDITION_ORDER.get(family, []))
    for idx, prefix in enumerate(CONDITION_ORDER.get(family, [])):
        if condition == prefix or condition.startswith(prefix + "_"):
            condition_idx = idx
            break
    return family_idx, condition_idx


PANELS = [
    (
        "mean_suppletive_lexemes_per_agent",
        "sd_suppletive_lexemes_per_agent",
        "Suppletive lexemes",
    ),
    (
        "mean_signature_types_per_agent",
        "sd_signature_types_per_agent",
        "Signatures",
    ),
    (
        "mean_paradigm_types_per_agent",
        "sd_paradigm_types_per_agent",
        "Paradigms",
    ),
]

FAMILY_COLORS = {
    "adoption_method": "#4C78A8",
    "bernoulli_novelty": "#72B7B2",
    "bernoulli_probability": "#4C78A8",
    "birth_death": "#8CD17D",
    "cascade_targeting": "#F58518",
    "compression": "#B279A2",
    "compression_threshold": "#9D755D",
    "form_targeting": "#FF9DA6",
    "population_split": "#54A24B",
    "population_size": "#59A14F",
    "scheduler": "#BAB0AC",
    "topology": "#E15759",
    "utterance_length": "#EDC948",
    "dialect_variation": "#B279A2",
    "affix_inventory": "#E45756",
}


def _plain_label(label: str) -> str:
    replacements = {
        "$": "",
        "\\ ": " ",
        "\\approx": "approx.",
        "\\theta": "theta",
        "\\mu": "mu",
        "\\sigma": "sigma",
        "\\nu": "nu",
        "\\H{o}": "o",
        "\\'": "'",
        "\\": "",
        "{": "",
        "}": "",
    }
    for source, target in replacements.items():
        label = label.replace(source, target)
    return label


def _family_label(family: str) -> str:
    overrides = {
        "compression_threshold": "Class consensus",
    }
    return overrides.get(family, FAMILY_LABELS.get(family, family.replace("_", " ").title()))


def _condition_label(family: str, condition: str) -> str:
    if (family, condition) in PLOT_CONDITION_LABELS:
        return _plain_label(PLOT_CONDITION_LABELS[(family, condition)])
    return _plain_label(CONDITION_LABELS.get(condition, condition.replace("_", " ")))


def _clean_axis_label(dataset: str, family: str, condition: str) -> str:
    family_label = _family_label(family)
    condition_label = _condition_label(family, condition)
    if dataset == "language_variants":
        return f"{family_label}: {condition_label}"
    return f"{family_label}: {condition_label}"


def _load_rows(path: Path) -> Dict[Tuple[str, str, str], Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return {
            (row["dataset"], row["family"], row["condition"]): row
            for row in csv.DictReader(handle, delimiter="\t")
        }


def _load_row_list(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def _filter_rows(
    rows: Sequence[Tuple[str, str, str, str, Dict[str, str]]],
    *,
    include_families: Sequence[str],
    exclude_families: Sequence[str],
    exclude_conditions: Sequence[str] = (),
) -> List[Tuple[str, str, str, str, Dict[str, str]]]:
    include = set(include_families)
    exclude = set(exclude_families)
    excluded_conditions = set(exclude_conditions)
    filtered = [
        row
        for row in rows
        if (not include or row[1] in include)
        and row[1] not in exclude
        and f"{row[1]}/{row[2]}" not in excluded_conditions
    ]
    if not filtered:
        raise ValueError("No rows remain after applying family filters.")
    return filtered


def _float(row: Dict[str, str], key: str) -> float:
    value = row.get(key, "")
    return float(value) if value and value != "nan" else 0.0


def _plot_rows(
    selected: Sequence[Tuple[str, str, str, str, Dict[str, str]]],
    output_prefix: Path,
    *,
    title: str | None,
    label_style: str,
    group_by_family: bool = False,
) -> None:
    if not selected:
        raise ValueError("No rows to plot.")

    families = [family for _dataset, family, *_rest in selected]
    annotate_families = group_by_family and len(set(families)) > 1
    if group_by_family and not annotate_families:
        width = 10.8
    else:
        width = 13.5
    height = max(4.0, 1.6 + 0.32 * len(selected)) if group_by_family else max(
        7.0, 1.6 + 0.33 * len(selected)
    )
    fig, axes = plt.subplots(1, 3, figsize=(width, height), sharey=True)
    y_positions = list(range(len(selected)))[::-1]
    if group_by_family:
        labels = [
            _condition_label(family, condition)
            for _dataset, family, condition, _label, _row in selected
        ]
    elif label_style == "clean":
        labels = [
            _clean_axis_label(dataset, family, condition)
            for dataset, family, condition, _label, _row in selected
        ]
    else:
        labels = [label for *_prefix, label, _row in selected]
    threshold = selected[0][-1].get("suppletion_distance_threshold", "")
    label_size = 7 if len(selected) > 35 else 9

    for ax, (mean_col, sd_col, panel_title) in zip(axes, PANELS):
        means = [_float(row, mean_col) for *_prefix, row in selected]
        sds = [_float(row, sd_col) for *_prefix, row in selected]
        colors = [
            FAMILY_COLORS.get(family, "#666666")
            for _dataset, family, _condition, _label, _row in selected
        ]
        ax.errorbar(
            means,
            y_positions,
            xerr=sds,
            fmt="none",
            ecolor="#555555",
            elinewidth=0.9,
            capsize=2.2,
            alpha=0.72,
            zorder=1,
        )
        ax.scatter(
            means,
            y_positions,
            s=28,
            color=colors,
            edgecolor="white",
            linewidth=0.6,
            zorder=2,
        )
        if (
            label_style != "clean"
            and mean_col == "mean_suppletive_lexemes_per_agent"
            and threshold
        ):
            ax.set_title(f"{panel_title}\n(edit >= {threshold})")
        else:
            ax.set_title(panel_title)
        ax.grid(axis="x", color="#dddddd", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(axis="y", length=0)

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(labels, fontsize=label_size)
    for ax in axes[1:]:
        ax.tick_params(labelleft=False)

    if annotate_families:
        # Light separators between family blocks plus an italic family label
        # to the right of the last panel, vertically centred on each block.
        blocks: List[Tuple[str, int, int]] = []
        start = 0
        for idx in range(1, len(selected) + 1):
            if idx == len(selected) or families[idx] != families[start]:
                blocks.append((families[start], start, idx - 1))
                start = idx
        for _family, _first, last in blocks[:-1]:
            boundary = y_positions[last] - 0.5
            for ax in axes:
                ax.axhline(boundary, color="#cccccc", linewidth=0.7, zorder=0)
        for family, first, last in blocks:
            centre = (y_positions[first] + y_positions[last]) / 2.0
            axes[-1].annotate(
                _family_label(family),
                xy=(1.03, centre),
                xycoords=("axes fraction", "data"),
                fontsize=9,
                fontstyle="italic",
                va="center",
                ha="left",
                annotation_clip=False,
            )

    if title:
        fig.suptitle(title, y=0.995, fontsize=13)
        fig.tight_layout(rect=(0, 0, 0.92 if annotate_families else 1, 0.985))
    elif annotate_families:
        fig.tight_layout(rect=(0, 0, 0.92, 1))
    else:
        fig.tight_layout()
    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_prefix.with_suffix(".png"), dpi=300)
    fig.savefig(output_prefix.with_suffix(".pdf"))
    plt.close(fig)


def plot_selected(
    input_path: Path,
    output_prefix: Path,
    *,
    label_style: str = "raw",
    title: str | None = "Selected final systems at tick 2000",
    include_families: Sequence[str] = (),
    exclude_families: Sequence[str] = (),
) -> None:
    rows_by_key = _load_rows(input_path)
    selected = [
        (dataset, family, condition, label, rows_by_key[(dataset, family, condition)])
        for dataset, family, condition, label in SELECTED_ORDER
        if (dataset, family, condition) in rows_by_key
    ]
    selected = _filter_rows(
        selected,
        include_families=include_families,
        exclude_families=exclude_families,
    )
    if not selected:
        raise ValueError(f"No selected rows found in {input_path}")
    _plot_rows(
        selected,
        output_prefix,
        title=title,
        label_style=label_style,
    )


def plot_all(
    input_path: Path,
    output_prefix: Path,
    *,
    label_style: str = "raw",
    title: str | None = "All final systems at tick 2000",
    include_families: Sequence[str] = (),
    exclude_families: Sequence[str] = (),
    exclude_conditions: Sequence[str] = (),
) -> None:
    rows = _load_row_list(input_path)
    selected = [
        (
            row["dataset"],
            row["family"],
            row["condition"],
            f"{row['dataset']} / {row['family']} / {row['condition']}",
            row,
        )
        for row in rows
    ]
    selected = _filter_rows(
        selected,
        include_families=include_families,
        exclude_families=exclude_families,
        exclude_conditions=exclude_conditions,
    )
    group_by_family = label_style == "clean"
    if group_by_family:
        selected = sorted(selected, key=lambda row: _order_key(row[1], row[2]))
    _plot_rows(
        selected,
        output_prefix,
        title=title,
        label_style=label_style,
        group_by_family=group_by_family,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot final-system count summaries.")
    parser.add_argument(
        "--input",
        default=(
            "exploratory_experiments/generated/tables/final_system_counts/"
            "final_system_counts_compact_by_condition.tsv"
        ),
        help="Compact final-system counts TSV.",
    )
    parser.add_argument(
        "--output-prefix",
        default="exploratory_experiments/generated/tables/final_system_counts/reviewer_counts_selected",
        help="Output path prefix. .png and .pdf are written.",
    )
    parser.add_argument(
        "--selection",
        choices=["selected", "all"],
        default="selected",
        help="Plot the focused selected panel or all conditions.",
    )
    parser.add_argument(
        "--label-style",
        choices=["raw", "clean"],
        default="raw",
        help="Use raw dataset/family/condition labels or clean labels.",
    )
    parser.add_argument(
        "--no-main-title",
        action="store_true",
        help="Suppress the figure-level title.",
    )
    parser.add_argument(
        "--include-family",
        action="append",
        default=[],
        help="Only include this family id. May be repeated.",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Exclude this family id. May be repeated.",
    )
    parser.add_argument(
        "--exclude-condition",
        action="append",
        default=[],
        help="Exclude one condition, as family/condition. May be repeated.",
    )
    args = parser.parse_args()
    title = None if args.no_main_title else (
        "All final systems at tick 2000"
        if args.selection == "all"
        else "Selected final systems at tick 2000"
    )
    if args.selection == "all":
        plot_all(
            Path(args.input),
            Path(args.output_prefix),
            label_style=args.label_style,
            title=title,
            include_families=args.include_family,
            exclude_families=args.exclude_family,
            exclude_conditions=args.exclude_condition,
        )
    else:
        plot_selected(
            Path(args.input),
            Path(args.output_prefix),
            label_style=args.label_style,
            title=title,
            include_families=args.include_family,
            exclude_families=args.exclude_family,
        )
    print(str(Path(args.output_prefix).with_suffix(".png").resolve()))
    print(str(Path(args.output_prefix).with_suffix(".pdf").resolve()))


if __name__ == "__main__":
    main()
