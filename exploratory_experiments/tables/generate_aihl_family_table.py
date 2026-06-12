"""Generate the family-grouped AIHL score table.

Same content as the ranked clean score table, but grouped into one
block per condition family, each row keeping its global rank from the ranked
table. The pooled default-simulator baseline is repeated inside every block in
boldface, labelled with that family's own baseline setting. Compression and
compression threshold share one block (both vary the compression policy).

Example:
  python -m exploratory_experiments.tables.generate_aihl_family_table \\
    --input exploratory_experiments/results/tables/aihl_results_per_run.tsv \\
    --exclude-family cascade_targeting \\
    --exclude-family population_split \\
    --output exploratory_experiments/generated/tables/aihl_family_scores_table.tex
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

from exploratory_experiments.tables.generate_aihl_clean_table import (
    GLOBAL_BASELINE_FAMILY,
    _exclude_families,
    _load_score_rows,
    _summarize,
)
from exploratory_experiments.tables.generate_aihl_table import FAMILY_LABELS


# Block order, with the families shown in each block. The baseline row is
# repeated per block with the family-specific label below.
BLOCKS: List[Tuple[str, List[str]]] = [
    ("Utterance length", ["utterance_length"]),
    ("Bernoulli probability", ["bernoulli_probability"]),
    ("Bernoulli novelty", ["bernoulli_novelty"]),
    ("Compression", ["compression", "compression_threshold"]),
    ("Form targeting", ["form_targeting"]),
    ("Population size", ["population_size"]),
    ("Birth/death", ["birth_death"]),
    ("Adoption method", ["adoption_method"]),
    ("Topology", ["topology"]),
    ("Affix inventory", ["affix_inventory"]),
    ("Dialect variation", ["dialect_variation"]),
]

# How the pooled default-simulator baseline reads within each block.
BASELINE_IN_BLOCK: Dict[str, Tuple[str, str]] = {
    "Utterance length": ("Utterance length", "$u = 100$"),
    "Bernoulli probability": ("Bernoulli probability", "$p = 0.05$"),
    "Bernoulli novelty": ("Bernoulli novelty", "$\\nu = 0.0$"),
    "Compression": ("Compression threshold", "Class consensus ($\\theta = 0.6$)"),
    "Form targeting": ("Form targeting", "Cell only"),
    "Population size": ("Population size", "$n = 20$"),
    "Birth/death": ("Birth/death", "None"),
    "Adoption method": ("Adoption method", "Bernoulli"),
    "Topology": ("Topology", "Scale-free"),
    "Affix inventory": ("Affix inventory", "Latin-based affixes"),
    "Dialect variation": ("Dialect variation", "50 differing stems"),
}


def _bold_row(rank: int, family: str, condition: str, mean: float, std: float) -> str:
    return (
        f"  \\textbf{{{rank:>2}}} & \\textbf{{{family}}} & \\textbf{{{condition}}} "
        f"& \\textbf{{{mean:.2f}}} & \\textbf{{{std:.2f}}} \\\\"
    )


def _plain_row(rank: int, family: str, condition: str, mean: float, std: float) -> str:
    return f"  {rank:>2} & {family} & {condition} & {mean:.2f} & {std:.2f} \\\\"


def _render(rows: List[dict], label: str, caption: str) -> str:
    ranks = {(row["family"], row["condition"]): rank for rank, row in enumerate(rows, 1)}
    baseline = next(row for row in rows if row["family"] == GLOBAL_BASELINE_FAMILY)
    baseline_rank = ranks[(baseline["family"], baseline["condition"])]

    blocks: List[str] = []
    for block_title, families in BLOCKS:
        entries = []
        for row in rows:
            if row["family"] in families:
                rank = ranks[(row["family"], row["condition"])]
                entries.append((row["mean_score"], rank, row))
        bl_family, bl_condition = BASELINE_IN_BLOCK[block_title]
        entries.append((baseline["mean_score"], baseline_rank, None))

        lines = []
        for mean, rank, row in sorted(entries, key=lambda e: (-e[0], e[1])):
            if row is None:
                lines.append(
                    _bold_row(rank, bl_family, bl_condition, baseline["mean_score"], baseline["std_score"])
                )
            else:
                lines.append(
                    _plain_row(
                        rank,
                        FAMILY_LABELS.get(row["family"], row["display_family"]),
                        row["display_condition"],
                        row["mean_score"],
                        row["std_score"],
                    )
                )
        blocks.append("\n".join(lines))

    body = "\n\\hline\n".join(blocks)
    return (
        "\\begin{table}[h]\n"
        "\\centering\n"
        f"\\caption{{\\label{{{label}}} {caption}}}\n"
        "\\small\n"
        "\\begin{tabular}{rllcc}\n"
        "\\hline\n"
        "Rank & Family & Condition & Mean & SD \\\\\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        "\\end{table}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate the family-grouped AIHL score table."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Per-run AIHL scores TSV (or aggregate with a scores column).",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Family id to exclude. May be passed multiple times.",
    )
    parser.add_argument("--output", required=True, help="Output .tex file.")
    parser.add_argument(
        "--label",
        default="tab:aihl_scores_2",
        help="LaTeX label (default: tab:aihl_scores_2).",
    )
    parser.add_argument(
        "--caption",
        default=(
            "All experimental conditions, sorted by family, and within each "
            "family by mean AIHL plausibility score (1--4 scale), averaged "
            "over three independently drawn simulation seeds. Other details "
            "as in the ranked table, except that here the bolded baseline is "
            "repeated for each family with the settings for that family."
        ),
        help="Table caption.",
    )
    args = parser.parse_args()

    rows = _summarize(
        _exclude_families(_load_score_rows(Path(args.input)), set(args.exclude_family))
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render(rows, args.label, args.caption))
    print(f"Wrote family-grouped table to {output}")


if __name__ == "__main__":
    main()
