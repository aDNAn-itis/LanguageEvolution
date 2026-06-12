"""Generate a ranked AIHL table with one pooled default-simulator baseline.

The family-level AIHL tables intentionally mark each family-specific baseline,
which is useful for within-family comparisons but noisy for a presentation table.
This script collapses all conditions that are exactly the default simulator
configuration into one pooled "Default simulator" row and leaves every other
condition as its own row. The default input is the same filled aggregate used
for the manuscript table, but per-run regression exports are also accepted.

Example:
  python -m exploratory_experiments.tables.generate_aihl_clean_table
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import DefaultDict, Dict, Iterable, List, Set, Tuple

from exploratory_experiments.tables.baseline_metadata import (
    is_global_default_baseline_condition,
)
from exploratory_experiments.tables.generate_aihl_table import (
    BAND_THRESHOLDS,
    CONDITION_LABELS,
    FAMILY_LABELS,
)


GLOBAL_BASELINE_FAMILY = "baseline"
GLOBAL_BASELINE_CONDITION = "default_simulator"

CLEAN_FAMILY_LABELS: Dict[str, str] = {
    **FAMILY_LABELS,
    GLOBAL_BASELINE_FAMILY: "Baseline",
}

CLEAN_CONDITION_LABELS: Dict[str, str] = {
    **CONDITION_LABELS,
    GLOBAL_BASELINE_CONDITION: "Default simulator",
}


def _mean(values: List[float]) -> float:
    return sum(values) / len(values)


def _population_std(values: List[float], mean: float) -> float:
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _format_score(value: float) -> str:
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _parse_scores(value: str) -> List[float]:
    scores = [float(item) for item in value.split(",") if item.strip()]
    if not scores:
        raise ValueError("aggregate row has no scores")
    return scores


def _load_score_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        fieldnames = set(reader.fieldnames or [])
        if "final_score" in fieldnames:
            for row in reader:
                rows.append(
                    {
                        "family": row["family"],
                        "condition": row["condition"],
                        "score": float(row["final_score"]),
                    }
                )
        elif "scores" in fieldnames:
            for row in reader:
                scores = _parse_scores(row["scores"])
                n_runs = int(row.get("n_runs") or len(scores))
                if n_runs != len(scores):
                    raise ValueError(
                        f"n_runs does not match score count for "
                        f"{row['family']}/{row['condition']}: {n_runs} vs {len(scores)}"
                    )
                for score in scores:
                    rows.append(
                        {
                            "family": row["family"],
                            "condition": row["condition"],
                            "score": score,
                        }
                    )
        else:
            raise ValueError(
                f"{path} must contain either final_score or aggregate scores columns"
            )
    return rows


def _exclude_families(rows: Iterable[dict], excluded: Set[str]) -> List[dict]:
    if not excluded:
        return list(rows)
    return [row for row in rows if row["family"] not in excluded]


def _summarize(rows: Iterable[dict]) -> List[dict]:
    scores_by_key: DefaultDict[Tuple[str, str], List[float]] = defaultdict(list)
    sources_by_key: DefaultDict[Tuple[str, str], Set[str]] = defaultdict(set)

    for row in rows:
        family = row["family"]
        condition = row["condition"]
        if is_global_default_baseline_condition(family, condition):
            key = (GLOBAL_BASELINE_FAMILY, GLOBAL_BASELINE_CONDITION)
            sources_by_key[key].add(f"{family}/{condition}")
        else:
            key = (family, condition)
            sources_by_key[key].add(f"{family}/{condition}")
        scores_by_key[key].append(float(row["score"]))

    summarized: List[dict] = []
    for (family, condition), scores in scores_by_key.items():
        mean_score = _mean(scores)
        std_score = _population_std(scores, mean_score)
        summarized.append(
            {
                "family": family,
                "condition": condition,
                "display_family": CLEAN_FAMILY_LABELS.get(family, family),
                "display_condition": CLEAN_CONDITION_LABELS.get(condition, condition),
                "n_runs": len(scores),
                "mean_score": mean_score,
                "std_score": std_score,
                "min_score": min(scores),
                "max_score": max(scores),
                "scores": ",".join(_format_score(score) for score in scores),
                "collapsed_from": ";".join(sorted(sources_by_key[(family, condition)])),
            }
        )

    summarized.sort(key=lambda r: (-r["mean_score"], r["family"], r["condition"]))
    return summarized


def _table_body(rows: List[dict], *, omit_n_column: bool = False) -> str:
    lines: List[str] = []
    prev_band = None
    for rank, row in enumerate(rows, 1):
        mean = row["mean_score"]
        band = sum(1 for threshold in BAND_THRESHOLDS if mean < threshold)
        if prev_band is not None and band != prev_band:
            lines.append("\\hline")
        prev_band = band

        is_baseline = row["family"] == GLOBAL_BASELINE_FAMILY

        def _cell(text: str) -> str:
            return f"\\textbf{{{text}}}" if is_baseline else text

        cells = [
            _cell(f"{rank:>2}"),
            _cell(row["display_family"]),
            _cell(row["display_condition"]),
        ]
        if not omit_n_column:
            cells.append(_cell(str(row["n_runs"])))
        cells.append(_cell(f"{mean:.2f}"))
        cells.append(_cell(f"{row['std_score']:.2f}"))
        lines.append("  " + " & ".join(cells) + " \\\\")
    return "\n".join(lines)


def _render(rows: List[dict], label: str, caption: str, *, omit_n_column: bool = False) -> str:
    body = _table_body(rows, omit_n_column=omit_n_column)
    column_spec = "rllcc" if omit_n_column else "rlllcc"
    header = "Rank & Family & Condition & Mean & SD \\\\" if omit_n_column else "Rank & Family & Condition & N & Mean & SD \\\\"
    return (
        "\\begin{table}[t]\n"
        "\\small\n"
        "\\centering\n"
        f"\\begin{{tabular}}{{{column_spec}}}\n"
        "\\hline\n"
        f"{header}\n"
        "\\hline\n"
        f"{body}\n"
        "\\hline\n"
        "\\end{tabular}\n"
        f"\\caption{{\\label{{{label}}} {caption}}}\n"
        "\\end{table}\n"
    )


def _write_ranked_tsv(path: Path, rows: List[dict]) -> None:
    fieldnames = [
        "rank",
        "family",
        "condition",
        "display_family",
        "display_condition",
        "n_runs",
        "mean_score",
        "std_score",
        "min_score",
        "max_score",
        "scores",
        "collapsed_from",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            writer.writerow(
                {
                    "rank": rank,
                    "family": row["family"],
                    "condition": row["condition"],
                    "display_family": row["display_family"],
                    "display_condition": row["display_condition"],
                    "n_runs": row["n_runs"],
                    "mean_score": f"{row['mean_score']:.6f}",
                    "std_score": f"{row['std_score']:.6f}",
                    "min_score": f"{row['min_score']:.6f}",
                    "max_score": f"{row['max_score']:.6f}",
                    "scores": row["scores"],
                    "collapsed_from": row["collapsed_from"],
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate a ranked AIHL table with one pooled default baseline."
    )
    parser.add_argument(
        "--input",
        default="exploratory_experiments/generated/tables/aihl_aggregated.tsv",
        help=(
            "AIHL aggregate or per-run scores TSV "
            "(default: exploratory_experiments/generated/tables/aihl_aggregated.tsv)."
        ),
    )
    parser.add_argument(
        "--output",
        default="exploratory_experiments/generated/tables/aihl_clean_scores_table.tex",
        help="Output .tex file (default: exploratory_experiments/generated/tables/aihl_clean_scores_table.tex).",
    )
    parser.add_argument(
        "--ranked-output",
        default="exploratory_experiments/generated/tables/aihl_clean_scores_ranked.tsv",
        help="Output ranked TSV (default: exploratory_experiments/generated/tables/aihl_clean_scores_ranked.tsv).",
    )
    parser.add_argument(
        "--label",
        default="tab:aihl_clean_scores",
        help="LaTeX label for the table (default: tab:aihl_clean_scores).",
    )
    parser.add_argument(
        "--caption",
        default=(
            "AIHL plausibility scores ranked after collapsing all default-equivalent "
            "simulator conditions into one pooled baseline row. Non-default "
            "family reference conditions remain separate. N is the number of "
            "AIHL-scored runs contributing to each row; SD is the population "
            "standard deviation across those runs."
        ),
        help="Table caption.",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Family id to exclude before baseline collapsing. May be passed multiple times.",
    )
    parser.add_argument(
        "--omit-n-column",
        action="store_true",
        help="Do not include the N column in the LaTeX table output.",
    )
    args = parser.parse_args()

    input_rows = _exclude_families(_load_score_rows(Path(args.input)), set(args.exclude_family))
    rows = _summarize(input_rows)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(_render(rows, args.label, args.caption, omit_n_column=args.omit_n_column))
    print(f"Wrote {len(rows)}-row clean table to {output}")

    ranked_output = Path(args.ranked_output)
    _write_ranked_tsv(ranked_output, rows)
    print(f"Wrote {len(rows)}-row clean ranked TSV to {ranked_output}")


if __name__ == "__main__":
    main()
