"""Plot AIHL score summaries from the aggregated score TSV.

The score TSV is produced from raw AIHL result files via
the AIHL scoring/aggregation pipeline. This script
writes the three AIHL score image artifacts:

  - scores_plot.png: mean score bars by condition
  - scores_aggregated.png: mean +/- SD bars with per-run score dots
  - scores_stability.png: mean-vs-SD scatter by condition

Example:
  python -m exploratory_experiments.figures.plot_aihl_scores \
    --input exploratory_experiments/results/tables/aihl_aggregated.tsv \
    --output-dir exploratory_experiments/results/figures/aihl
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


FAMILY_LABELS: Dict[str, str] = {
    "adoption_method": "Adoption method",
    "bernoulli_novelty": "Bernoulli novelty",
    "bernoulli_probability": "Bernoulli probability",
    "birth_death": "Birth/death",
    "cascade_targeting": "Cascade targeting",
    "compression": "Compression",
    "compression_threshold": "Compression threshold",
    "dialect_variation": "Dialect variation",
    "affix_inventory": "Affix inventory",
    "form_targeting": "Form targeting",
    "population_size": "Population size",
    "population_split": "Population split",
    "scheduler": "Scheduler",
    "topology": "Topology",
    "utterance_length": "Utterance length",
}

CONDITION_LABELS: Dict[str, str] = {
    "bernoulli": "Bernoulli",
    "cumulative": "Cumulative",
    "degree": "Degree",
    "novelty_0": "Novelty 0",
    "novelty_0_25": "Novelty 0.25",
    "novelty_0_5": "Novelty 0.5",
    "novelty_0_75": "Novelty 0.75",
    "p_0_001": "$p = 0.001$",
    "p_0_01": "$p = 0.01$",
    "p_0_05": "$p = 0.05$",
    "p_0_2": "$p = 0.2$",
    "p_0_5": "$p = 0.5$",
    "none": "None",
    "nonpersistent_gen_100": "Nonpersistent (gen.\\ 100)",
    "persistent_gen_100": "Persistent (gen.\\ 100)",
    "persistent_gen_25": "Persistent (gen.\\ 25)",
    "all": "All",
    "component_0": "Targeted subset",
    "degree_high_frac_0_25": "Degree-high (frac.\\ 0.25)",
    "degree_low_frac_0_25": "Degree-low (frac.\\ 0.25)",
    "random_frac_0_25": "Random (frac.\\ 0.25)",
    "drastic_thresh_0_6": "Class consensus ($\\theta = 0.6$)",
    "snap_to_shape_r_0_2_thresh_0_7": "Global drift ($r = 0.2$, $\\theta = 0.7$)",
    "drastic_thresh_0_4": "Class consensus ($\\theta = 0.4$)",
    "drastic_thresh_0_5": "Class consensus ($\\theta = 0.5$)",
    "drastic_thresh_0_7": "Class consensus ($\\theta = 0.7$)",
    "different_stems_50": "50 differing stems",
    "different_stems_25": "25 differing stems",
    "different_stems_10": "10 differing stems",
    "different_stems_5": "5 differing stems",
    "latin_6": "Latin-based 6 affixes",
    "random_6": "Random 6 affixes",
    "affix_target": "Affix target",
    "cell_only": "Cell only",
    "stem_target": "Stem target",
    "n_10": "$n = 10$",
    "n_20": "$n = 20$",
    "n_40": "$n = 40$",
    "n_80": "$n = 80$",
    "components_1": "1 component",
    "components_2": "2 components",
    "components_3": "3 components",
    "async": "Asynchronous",
    "randomized_async": "Randomized async",
    "randomized_sync": "Randomized sync",
    "sync": "Synchronous",
    "complete": "Complete",
    "erdos_renyi_p_0_210526": "Erd\\H{o}s--R\\'enyi ($p \\approx 0.21$)",
    "log_normal_mu_1_2_sigma_0_35": "Log-normal ($\\mu = 1.2$, $\\sigma = 0.35$)",
    "scale_free_m_2": "Scale-free ($m = 2$)",
    "u_10": "$u = 10$",
    "u_50": "$u = 50$",
    "u_100": "$u = 100$",
    "u_200": "$u = 200$",
}


FAMILY_ORDER = [
    "baseline",
    "adoption_method",
    "affix_inventory",
    "bernoulli_novelty",
    "bernoulli_probability",
    "birth_death",
    "cascade_targeting",
    "compression",
    "compression_threshold",
    "dialect_variation",
    "form_targeting",
    "population_size",
    "population_split",
    "scheduler",
    "topology",
    "utterance_length",
]

CONDITION_ORDER = {
    "baseline": ["default_simulator"],
    "adoption_method": ["bernoulli", "degree", "cumulative"],
    "cascade_targeting": [
        "all",
        "random_frac_0_25",
        "degree_high_frac_0_25",
        "degree_low_frac_0_25",
        "component_0",
    ],
    "affix_inventory": ["latin_6", "random_6"],
    "bernoulli_novelty": ["novelty_0", "novelty_0_25", "novelty_0_5", "novelty_0_75"],
    "bernoulli_probability": ["p_0_001", "p_0_01", "p_0_05", "p_0_2", "p_0_5"],
    "birth_death": ["none", "persistent_gen_25", "persistent_gen_100", "nonpersistent_gen_100"],
    "compression": ["none", "drastic_thresh_0_6", "snap_to_shape_r_0_2_thresh_0_7"],
    "compression_threshold": [
        "drastic_thresh_0_4",
        "drastic_thresh_0_5",
        "drastic_thresh_0_6",
        "drastic_thresh_0_7",
    ],
    "dialect_variation": [
        "different_stems_50",
        "different_stems_25",
        "different_stems_10",
        "different_stems_5",
    ],
    "form_targeting": ["cell_only", "stem_target", "affix_target"],
    "population_size": ["n_10", "n_20", "n_40", "n_80"],
    "population_split": ["components_1", "components_2", "components_3"],
    "scheduler": ["sync", "randomized_sync", "async", "randomized_async"],
    "topology": [
        "complete",
        "erdos_renyi_p_0_210526",
        "scale_free_m_2",
        "log_normal_mu_1_2_sigma_0_35",
    ],
    "utterance_length": ["u_10", "u_50", "u_100", "u_200"],
}

PLOT_FAMILY_LABELS = {
    "baseline": "",
    "compression_threshold": "Class consensus",
}

PLOT_CONDITION_LABELS = {
    ("baseline", "default_simulator"): "Default",
    ("affix_inventory", "latin_6"): "Latin-based affixes",
    ("affix_inventory", "random_6"): "Alternate affixes",
    ("bernoulli_novelty", "novelty_0"): r"$\nu = 0$",
    ("bernoulli_novelty", "novelty_0_25"): r"$\nu = 0.25$",
    ("bernoulli_novelty", "novelty_0_5"): r"$\nu = 0.5$",
    ("bernoulli_novelty", "novelty_0_75"): r"$\nu = 0.75$",
    ("birth_death", "nonpersistent_gen_100"): r"Nonpersistent, $g = 100$",
    ("birth_death", "persistent_gen_25"): r"Persistent, $g = 25$",
    ("birth_death", "persistent_gen_100"): r"Persistent, $g = 100$",
    ("compression", "none"): "No compression",
    ("compression", "snap_to_shape_r_0_2_thresh_0_7"): "Global drift",
    ("compression_threshold", "drastic_thresh_0_4"): r"$\theta = 0.4$",
    ("compression_threshold", "drastic_thresh_0_5"): r"$\theta = 0.5$",
    ("compression_threshold", "drastic_thresh_0_6"): r"$\theta = 0.6$",
    ("compression_threshold", "drastic_thresh_0_7"): r"$\theta = 0.7$",
    ("dialect_variation", "different_stems_50"): "50 differing stems",
    ("dialect_variation", "different_stems_25"): "25 differing stems",
    ("dialect_variation", "different_stems_10"): "10 differing stems",
    ("dialect_variation", "different_stems_5"): "5 differing stems",
    ("topology", "erdos_renyi_p_0_210526"): "Erdos-Renyi",
    ("topology", "log_normal_mu_1_2_sigma_0_35"): "Log-normal",
    ("topology", "scale_free_m_2"): "Scale-free",
}

PALETTE = {
    family: color
    for family, color in zip(
        FAMILY_ORDER,
        [
            "#4d4d4d",
            "#1f77b4",
            "#8dd3c7",
            "#aec7e8",
            "#ffbb78",
            "#2ca02c",
            "#d62728",
            "#ff9896",
            "#c5b0d5",
            "#9467bd",
            "#8c564b",
            "#e377c2",
            "#f7b6d2",
            "#c7c7c7",
            "#bcbd22",
            "#17becf",
        ],
    )
}


def _matplotlib_label(label: str) -> str:
    replacements = {
        "\\ ": " ",
        "\\H{o}": "o",
        "\\'": "",
        "--": "-",
        "{": "",
        "}": "",
    }
    for source, target in replacements.items():
        label = label.replace(source, target)
    return label


def _family_label(family: str) -> str:
    if family in PLOT_FAMILY_LABELS:
        return PLOT_FAMILY_LABELS[family]
    return _matplotlib_label(FAMILY_LABELS.get(family, family.replace("_", " ")))


def _condition_label(row: dict) -> str:
    family = row.get("family", "")
    condition = row.get("condition", "")
    if (family, condition) in PLOT_CONDITION_LABELS:
        return PLOT_CONDITION_LABELS[(family, condition)]
    if row.get("display_condition"):
        return _matplotlib_label(row["display_condition"])
    return _matplotlib_label(CONDITION_LABELS.get(condition, condition.replace("_", " ")))


def _sort_key(row: dict) -> tuple:
    family = row.get("family", "")
    condition = row.get("condition", "")
    if (family, condition) == ("affix_inventory", "random_6"):
        return (0, 1, _condition_label(row))
    family_rank = {name: i for i, name in enumerate(FAMILY_ORDER)}.get(family, 999)
    condition_rank = {
        name: i for i, name in enumerate(CONDITION_ORDER.get(family, []))
    }.get(condition, 999)
    return (family_rank, condition_rank, _condition_label(row))


def _condition_axis_label(row: dict, *, include_family: bool = False) -> str:
    condition = _condition_label(row)
    if not include_family:
        return condition
    family = _family_label(row.get("family", ""))
    if not family:
        return condition
    return f"{family}: {condition}"


def _score_sort_key(row: dict) -> tuple:
    return (
        -float(row.get("mean_score", 0.0)),
        float(row.get("std_score", 0.0)),
        _family_label(row.get("family", "")),
        _condition_label(row),
    )


def _load(path: Path, *, sort_by: str = "family") -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            row["mean_score"] = float(row["mean_score"])
            row["std_score"] = float(row["std_score"])
            row["scores_list"] = [
                float(x) for x in row.get("scores", "").split(",") if x.strip()
            ]
            rows.append(row)
    if sort_by == "score":
        rows.sort(key=_score_sort_key)
    else:
        rows.sort(key=_sort_key)
    return rows


def _family_midpoints(rows: List[dict]) -> Dict[str, float]:
    positions: Dict[str, List[int]] = {}
    for pos, row in enumerate(rows):
        positions.setdefault(row["family"], []).append(pos)
    return {
        family: float(np.mean(pos_list))
        for family, pos_list in positions.items()
        if pos_list
    }


def _setup_long_axis(
    ax: plt.Axes,
    rows: List[dict],
    *,
    include_family_in_labels: bool = False,
) -> np.ndarray:
    y = np.arange(len(rows))
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            _condition_axis_label(row, include_family=include_family_in_labels)
            for row in rows
        ],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlim(0.0, 4.5)
    ax.axvline(2.5, color="#9a9a9a", linestyle="--", linewidth=0.8, alpha=0.8)
    ax.grid(True, axis="x", alpha=0.18)
    for spine in ("top",):
        ax.spines[spine].set_visible(False)
    return y


def _annotate_families(ax: plt.Axes, rows: List[dict]) -> None:
    mids = _family_midpoints(rows)
    for family, midpoint in mids.items():
        label = _family_label(family)
        if not label:
            continue
        ax.text(
            4.54,
            midpoint,
            label,
            va="center",
            ha="left",
            fontsize=8.5,
            style="italic",
            clip_on=False,
        )
    boundaries = []
    last_family = rows[0]["family"] if rows else None
    for i, row in enumerate(rows):
        if row["family"] != last_family:
            boundaries.append(i - 0.5)
            last_family = row["family"]
    for y in boundaries:
        ax.axhline(y, color="#efefef", linewidth=0.8, zorder=0)


def _plot_mean_bars(
    rows: List[dict],
    out_path: Path,
    *,
    include_family_in_labels: bool = False,
    annotate_families: bool = True,
) -> None:
    fig_height = max(8.0, 0.25 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(9.5, fig_height))
    y = _setup_long_axis(
        ax,
        rows,
        include_family_in_labels=include_family_in_labels,
    )
    colors = [PALETTE.get(row["family"], "#777777") for row in rows]
    means = [row["mean_score"] for row in rows]
    ax.barh(y, means, color=colors, edgecolor="none", alpha=0.92)
    if annotate_families:
        _annotate_families(ax, rows)
    ax.set_xlabel("Mean final score (1-4)")
    ax.set_title("AIHL plausibility scores")
    right = 0.96 if include_family_in_labels else 0.84
    fig.subplots_adjust(left=0.34, right=right, top=0.95, bottom=0.05)
    fig.savefig(out_path, dpi=180)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_aggregated(
    rows: List[dict],
    out_path: Path,
    *,
    include_family_in_labels: bool = False,
    annotate_families: bool = True,
) -> None:
    fig_height = max(8.5, 0.27 * len(rows) + 1.5)
    fig, ax = plt.subplots(figsize=(10.5, fig_height))
    y = _setup_long_axis(
        ax,
        rows,
        include_family_in_labels=include_family_in_labels,
    )
    colors = [PALETTE.get(row["family"], "#777777") for row in rows]
    means = np.array([row["mean_score"] for row in rows], dtype=float)
    stds = np.array([row["std_score"] for row in rows], dtype=float)
    ax.barh(y, means, color=colors, edgecolor="none", alpha=0.78)
    ax.errorbar(
        means,
        y,
        xerr=stds,
        fmt="none",
        ecolor="#333333",
        elinewidth=1.0,
        capsize=3,
        zorder=3,
    )
    for ypos, row in zip(y, rows):
        scores = row["scores_list"]
        if scores:
            offsets = np.linspace(-0.14, 0.14, len(scores)) if len(scores) > 1 else [0.0]
            ax.scatter(
                scores,
                [ypos + off for off in offsets],
                s=10,
                color="#222222",
                alpha=0.82,
                zorder=4,
            )
    if annotate_families:
        _annotate_families(ax, rows)
    ax.set_xlabel("Mean final score (1-4)")
    ax.set_title("AIHL plausibility scores")
    right = 0.96 if include_family_in_labels else 0.84
    fig.subplots_adjust(left=0.34, right=right, top=0.95, bottom=0.05)
    fig.savefig(out_path, dpi=180)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def _plot_stability(rows: List[dict], out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.2))
    for family in FAMILY_ORDER:
        fam_rows = [row for row in rows if row["family"] == family]
        if not fam_rows:
            continue
        ax.scatter(
            [row["mean_score"] for row in fam_rows],
            [row["std_score"] for row in fam_rows],
            s=46,
            color=PALETTE.get(family, "#777777"),
            label=_family_label(family),
            edgecolor="white",
            linewidth=0.5,
            alpha=0.95,
        )
    ax.axvline(2.5, color="#b8b8b8", linestyle="--", linewidth=0.8)
    ax.axhline(0.5, color="#b8b8b8", linestyle=":", linewidth=0.8, label="SD=0.5 reference")
    ax.set_xlim(0.5, 4.5)
    ax.set_ylim(-0.05, max(1.55, max(row["std_score"] for row in rows) + 0.15))
    ax.set_xlabel("Mean final score (1-4)")
    ax.set_ylabel("Std dev across scored runs")
    ax.set_title("Score stability: mean vs variability per condition")
    ax.grid(True, alpha=0.18)
    ax.legend(loc="upper left", ncol=2, fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)


def _population_split_component_label(condition: str) -> str:
    parts = condition.split("_")
    n_components = parts[1]
    component = parts[-1]
    noun = "component" if n_components == "1" else "components"
    return f"{n_components} {noun}, component {component}"


def _load_population_split_component_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    for row in rows:
        row["mean_score"] = str(float(row["mean_score"]))
        row["std_score"] = str(float(row["std_score"]))
    return sorted(
        rows,
        key=lambda row: (
            int(row["condition"].split("_")[1]),
            int(row["condition"].split("_")[-1]),
        ),
    )


def _plot_population_split_component_aihl(
    rows: List[Dict[str, str]], out_prefix: Path
) -> None:
    fig_height = max(4.0, 1.0 + 0.38 * len(rows))
    fig, ax = plt.subplots(figsize=(7.5, fig_height))
    y = np.arange(len(rows))
    means = [float(row["mean_score"]) for row in rows]
    stds = [float(row["std_score"]) for row in rows]

    ax.barh(y, means, color="#54A24B", alpha=0.78)
    ax.errorbar(
        means,
        y,
        xerr=stds,
        fmt="none",
        ecolor="#333333",
        capsize=3,
        linewidth=1.0,
    )
    for y_pos, row in zip(y, rows):
        scores = [float(x) for x in row.get("scores", "").split(",") if x]
        offsets = np.linspace(-0.12, 0.12, len(scores)) if len(scores) > 1 else [0]
        ax.scatter(
            scores,
            [y_pos + offset for offset in offsets],
            s=12,
            color="#222222",
            zorder=3,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(
        [_population_split_component_label(row["condition"]) for row in rows],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlim(0, 4.5)
    ax.axvline(2.5, color="#999999", linestyle="--", linewidth=0.8)
    ax.grid(axis="x", alpha=0.18)
    ax.set_xlabel("Mean final score (1-4)")
    fig.tight_layout()

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_prefix.with_suffix(".png"), dpi=180)
    fig.savefig(out_prefix.with_suffix(".pdf"))
    plt.close(fig)


def _write_population_split_component_aihl_table(
    rows: List[Dict[str, str]], table_path: Path
) -> None:
    lines = [
        r"\begin{table}[t]",
        r"\small",
        r"\centering",
        r"\begin{tabular}{lccc}",
        r"\hline",
        r"Component & Runs & Mean & SD \\",
        r"\hline",
    ]
    for row in rows:
        lines.append(
            f"{_population_split_component_label(row['condition'])} & "
            f"{row['n_runs']} & {float(row['mean_score']):.2f} & "
            f"{float(row['std_score']):.2f} \\\\"
        )
    lines.extend(
        [
            r"\hline",
            r"\end{tabular}",
            (
                r"\caption{AIHL plausibility scores for individual components "
                r"in the population-split simulations.}"
            ),
            r"\end{table}",
        ]
    )
    table_path.parent.mkdir(parents=True, exist_ok=True)
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AIHL score summaries.")
    parser.add_argument(
        "--input",
        default="exploratory_experiments/results/tables/aihl_aggregated.tsv",
        help="Aggregated AIHL score TSV.",
    )
    parser.add_argument(
        "--output-dir",
        default="exploratory_experiments/generated/aihl",
        help="Directory for score summary PNGs.",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Family id to exclude from the plots. May be passed multiple times.",
    )
    parser.add_argument(
        "--sort-by",
        choices=["family", "score"],
        default="family",
        help=(
            "Order rows by family/condition or by descending mean score. "
            "Score order prefixes y-axis labels with family names."
        ),
    )
    parser.add_argument(
        "--plot",
        action="append",
        choices=["mean", "aggregated", "stability"],
        default=None,
        help=(
            "Plot artifact to write. May be repeated. "
            "Default: write all three artifacts."
        ),
    )
    parser.add_argument(
        "--aggregated-name",
        default="scores_aggregated",
        help="Basename for the aggregated mean +/- SD plot.",
    )
    parser.add_argument(
        "--population-split-components",
        action="store_true",
        help="Plot component-level population_split AIHL scores instead of generic AIHL bars.",
    )
    parser.add_argument(
        "--output-prefix",
        default=None,
        help=(
            "Output path prefix for --population-split-components. "
            "Defaults to OUTPUT_DIR/population_split_component_aihl_scores."
        ),
    )
    parser.add_argument(
        "--table-output",
        default="exploratory_experiments/generated/aihl/population_split_component_aihl_table.tex",
        help="LaTeX table path for --population-split-components.",
    )
    parser.add_argument(
        "--exclude-condition",
        action="append",
        default=[],
        help="Exclude one row, as family/condition. May be passed multiple times.",
    )
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    input_path = (repo / args.input).resolve() if not Path(args.input).is_absolute() else Path(args.input)
    output_dir = (repo / args.output_dir).resolve() if not Path(args.output_dir).is_absolute() else Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.population_split_components:
        rows = _load_population_split_component_rows(input_path)
        if not rows:
            raise SystemExit(f"No completed component AIHL scores found in {input_path}")
        output_prefix = (
            Path(args.output_prefix)
            if args.output_prefix
            else output_dir / "population_split_component_aihl_scores"
        )
        if not output_prefix.is_absolute():
            output_prefix = repo / output_prefix
        table_output = Path(args.table_output)
        if not table_output.is_absolute():
            table_output = repo / table_output
        _plot_population_split_component_aihl(rows, output_prefix)
        _write_population_split_component_aihl_table(rows, table_output)
        print(output_prefix.with_suffix(".png"))
        print(output_prefix.with_suffix(".pdf"))
        print(table_output)
        return

    excluded_families = set(args.exclude_family)
    excluded_conditions = set(args.exclude_condition)
    rows = [
        row for row in _load(input_path, sort_by=args.sort_by)
        if row.get("family") not in excluded_families
        and f"{row.get('family')}/{row.get('condition')}" not in excluded_conditions
    ]
    if not rows:
        raise SystemExit("No rows remain after applying family/condition filters.")
    include_family_in_labels = args.sort_by == "score"
    annotate_families = args.sort_by != "score"
    requested_plots = set(args.plot or ["mean", "aggregated", "stability"])
    plot_outputs = {
        "mean": (
            "scores_plot",
            lambda path: _plot_mean_bars(
                rows,
                path,
                include_family_in_labels=include_family_in_labels,
                annotate_families=annotate_families,
            ),
        ),
        "aggregated": (
            args.aggregated_name,
            lambda path: _plot_aggregated(
                rows,
                path,
                include_family_in_labels=include_family_in_labels,
                annotate_families=annotate_families,
            ),
        ),
        "stability": ("scores_stability", lambda path: _plot_stability(rows, path)),
    }
    for plot_id in ("mean", "aggregated", "stability"):
        if plot_id not in requested_plots:
            continue
        name, plotter = plot_outputs[plot_id]
        out_path = output_dir / f"{name}.png"
        plotter(out_path)
        print(out_path)


if __name__ == "__main__":
    main()
