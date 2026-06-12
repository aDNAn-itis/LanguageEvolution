"""Aggregate AIHL results across runs.

Reads one or more results TSVs produced by collect_aihl_results.py, groups by
(family, condition), and computes mean ± std of final_score across runs.

Example:
  python -m exploratory_experiments.tables.aggregate_aihl_results \\
    exploratory_experiments/results/tables/aihl_results_per_run.tsv \\
    --output exploratory_experiments/results/tables/aihl_aggregated.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

from exploratory_experiments.tables.baseline_metadata import (
    baseline_condition,
    is_baseline_condition,
)


def _load_tsv(path: Path) -> List[Dict]:
    rows = []
    with path.open() as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            rows.append(row)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate AIHL results across runs.")
    parser.add_argument("tsvs", nargs="+", help="results.tsv files to aggregate.")
    parser.add_argument("--output", required=True, help="Output TSV path.")
    parser.add_argument(
        "--include-family",
        action="append",
        default=[],
        help="Only aggregate these families. May be passed multiple times.",
    )
    parser.add_argument(
        "--exclude-family",
        action="append",
        default=[],
        help="Drop these families before aggregating. May be passed multiple times.",
    )
    args = parser.parse_args()

    include = set(args.include_family)
    exclude = set(args.exclude_family)

    # Collect scores per (family, condition)
    scores: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    meta: Dict[Tuple[str, str], Dict] = {}  # store one row for non-score fields

    for tsv_path in args.tsvs:
        rows = _load_tsv(Path(tsv_path))
        for row in rows:
            if row["status"] != "complete":
                continue
            if include and row["family"] not in include:
                continue
            if row["family"] in exclude:
                continue
            key = (row["family"], row["condition"])
            scores[key].append(float(row["final_score"]))
            if key not in meta:
                meta[key] = row

    # Compute stats and write output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "family", "condition", "baseline_condition", "is_baseline", "num_dialects",
        "n_runs", "mean_score", "std_score", "min_score", "max_score",
        "scores",
    ]

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for key in sorted(scores.keys()):
            family, condition = key
            vals = scores[key]
            n = len(vals)
            mean = sum(vals) / n
            std = math.sqrt(sum((v - mean) ** 2 for v in vals) / n) if n > 1 else 0.0
            writer.writerow({
                "family": family,
                "condition": condition,
                "baseline_condition": baseline_condition(family),
                "is_baseline": "true" if is_baseline_condition(family, condition) else "false",
                "num_dialects": meta[key].get("num_dialects", ""),
                "n_runs": n,
                "mean_score": f"{mean:.4f}",
                "std_score": f"{std:.4f}",
                "min_score": f"{min(vals):.1f}",
                "max_score": f"{max(vals):.1f}",
                "scores": ",".join(str(v) for v in vals),
            })

    n_conditions = len(scores)
    print(f"Wrote {n_conditions} conditions to {out_path}")
    if scores:
        run_counts = [len(v) for v in scores.values()]
        print(
            f"  per-condition completed runs: "
            f"min={min(run_counts)}, max={max(run_counts)}"
        )


if __name__ == "__main__":
    main()
