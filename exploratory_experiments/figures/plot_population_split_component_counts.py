"""Plot component-level final-system counts for the population-split runs.

Renders Figures/population_split_component_counts.{png,pdf} (and the matching
LaTeX table) from the aggregated per-component counts TSV written by
exploratory_experiments.tables.final_system_counts, so the figure can be
rebuilt without the raw simulation data.

Example:
  python -m exploratory_experiments.figures.plot_population_split_component_counts \\
    --input exploratory_experiments/results/tables/population_split_component_counts_by_component.tsv \\
    --output-prefix exploratory_experiments/generated/figures/population_split_component_counts
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

from exploratory_experiments.tables.final_system_counts import (
    _plot_population_split_component_counts,
    _population_split_component_table,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot population-split component counts from the aggregated TSV."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="population_split_component_counts_by_component.tsv",
    )
    parser.add_argument(
        "--output-prefix",
        required=True,
        help="Output path prefix for the .png/.pdf figure.",
    )
    parser.add_argument(
        "--table-output",
        default=None,
        help="Optional output path for the LaTeX table.",
    )
    args = parser.parse_args()

    with open(args.input, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t"))
    if not rows:
        raise SystemExit(f"No rows in {args.input}")

    output_prefix = Path(args.output_prefix)
    _plot_population_split_component_counts(rows, output_prefix)
    print(str(output_prefix.with_suffix(".png")))
    print(str(output_prefix.with_suffix(".pdf")))

    if args.table_output:
        table_path = Path(args.table_output)
        table_path.parent.mkdir(parents=True, exist_ok=True)
        table_path.write_text(
            _population_split_component_table(rows), encoding="utf-8"
        )
        print(str(table_path))


if __name__ == "__main__":
    main()
