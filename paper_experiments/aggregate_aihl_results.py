"""Aggregate AIHL results across multiple batch runs.

Reads two or more results TSVs produced by collect_aihl_results.py, groups by
(family, condition), and computes mean ± std of final_score across runs.

Example:
  python -m paper_experiments.aggregate_aihl_results \\
    paper_experiments/generated/aihl/results.tsv \\
    paper_experiments/generated/aihl_s1/results.tsv \\
    paper_experiments/generated/aihl_s2/results.tsv \\
    --output paper_experiments/generated/aihl_aggregated.tsv
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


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
    args = parser.parse_args()

    # Collect scores per (family, condition)
    scores: Dict[Tuple[str, str], List[float]] = defaultdict(list)
    meta: Dict[Tuple[str, str], Dict] = {}  # store one row for non-score fields

    for tsv_path in args.tsvs:
        rows = _load_tsv(Path(tsv_path))
        for row in rows:
            if row["status"] != "complete":
                continue
            key = (row["family"], row["condition"])
            scores[key].append(float(row["final_score"]))
            if key not in meta:
                meta[key] = row

    # Compute stats and write output
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "family", "condition", "num_dialects",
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
                "num_dialects": meta[key].get("num_dialects", ""),
                "n_runs": n,
                "mean_score": f"{mean:.4f}",
                "std_score": f"{std:.4f}",
                "min_score": f"{min(vals):.1f}",
                "max_score": f"{max(vals):.1f}",
                "scores": ",".join(str(v) for v in vals),
            })

    n_conditions = len(scores)
    n_complete = sum(1 for v in scores.values() if len(v) == len(args.tsvs))
    print(f"Wrote {n_conditions} conditions to {out_path}")
    print(f"  {n_complete}/{n_conditions} have results from all {len(args.tsvs)} runs")


if __name__ == "__main__":
    main()
