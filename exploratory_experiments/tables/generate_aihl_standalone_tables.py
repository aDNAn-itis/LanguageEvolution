"""Generate the standalone AIHL score tables for the separately reported
interventions.

Example:
  python -m exploratory_experiments.tables.generate_aihl_standalone_tables \\
    --cascade-aggregate exploratory_experiments/results/tables/aihl_cascade_targeting_aggregated.tsv \\
    --components-aggregate exploratory_experiments/results/tables/aihl_population_split_components_aggregated.tsv \\
    --output-dir exploratory_experiments/generated/tables
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import List

from exploratory_experiments.tables.generate_aihl_table import CONDITION_LABELS


_COMPONENT_RE = re.compile(r"^components_(\d+)_component_(\d+)$")


def _load(path: Path) -> List[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def _cascade_table(rows: List[dict], label: str, caption: str) -> str:
    ordered = sorted(rows, key=lambda r: (-float(r["mean_score"]), r["condition"]))
    lines = []
    for rank, row in enumerate(ordered, 1):
        condition = CONDITION_LABELS.get(row["condition"], row["condition"])
        lines.append(
            f"  {rank:>2} & {condition} & "
            f"{float(row['mean_score']):.2f} & {float(row['std_score']):.2f} \\\\"
        )
    body = "\n".join(lines)
    return (
        "\\begin{table}[h]\n"
        "\\small\n"
        "\\centering\n"
        "\\begin{tabular}{rlcc}\n"
        "\\hline\n"
        "Rank & Condition & Mean & SD \\\\\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        f"\\caption{{\\label{{{label}}}{caption}}}\n"
        "\\end{table}\n"
    )


def _components_table(rows: List[dict], label: str, caption: str) -> str:
    parsed = []
    for row in rows:
        match = _COMPONENT_RE.match(row["condition"])
        if not match:
            raise ValueError(f"Unexpected component condition: {row['condition']}")
        parsed.append((int(match.group(1)), int(match.group(2)), row))
    lines = [
        f"{count} & {component} & "
        f"{float(row['mean_score']):.2f} & {float(row['std_score']):.2f} \\\\"
        for count, component, row in sorted(parsed, key=lambda p: (p[0], p[1]))
    ]
    body = "\n".join(lines)
    return (
        "\\begin{table}[h]\n"
        "\\small\n"
        "\\centering\n"
        "\\begin{tabular}{lccc}\n"
        "\\hline\n"
        "Count & Sub-population & Mean & SD \\\\\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        f"\\caption{{\\label{{{label}}}{caption}}}\n"
        "\\end{table}\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate standalone cascade-targeting and population-split tables."
    )
    parser.add_argument(
        "--cascade-aggregate",
        required=True,
        help="Cascade-targeting aggregated AIHL scores TSV.",
    )
    parser.add_argument(
        "--components-aggregate",
        required=True,
        help="Population-split per-component aggregated AIHL scores TSV.",
    )
    parser.add_argument("--output-dir", required=True, help="Directory for the .tex files.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cascade_path = output_dir / "aihl_cascade_targeting_table.tex"
    cascade_path.write_text(
        _cascade_table(
            _load(Path(args.cascade_aggregate)),
            "tab:aihl_cascade_targeting_standalone",
            "Ranked AIHL plausibility scores for cascade targeting conditions. "
            "Scores are on a 1--4 scale and are averaged over the AIHL-scored "
            "simulation seeds. SD is the population standard deviation across "
            "scored runs. The Baseline is represented by the `All' Condition.",
        )
    )
    print(cascade_path)

    components_path = output_dir / "aihl_population_split_component_table.tex"
    components_path.write_text(
        _components_table(
            _load(Path(args.components_aggregate)),
            "tab:aihl_population_split_component",
            "AIHL plausibility scores for individual sub-populations in the "
            "population-split simulations. The first column indicates how many "
            "sub-populations the initial population is split into, the second "
            "column provides an index for the sub-population for which the "
            "scores are calculated. Scores are on a 1--4 scale and are averaged "
            "over the AIHL-scored simulation seeds. SD is the population "
            "standard deviation across scored runs. The Baseline is represented "
            "by Count 1, i.e. no population split.",
        )
    )
    print(components_path)


if __name__ == "__main__":
    main()
