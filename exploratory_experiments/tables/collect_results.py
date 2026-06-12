"""Collect run summaries for a generated experiment batch.

Example:
  python -m exploratory_experiments.tables.collect_results \
    --manifest exploratory_experiments/generated/jobs/simulations/manifest.jsonl \
    --output exploratory_experiments/results/tables/simulator_results.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

from analysis.basic_behaviour_summary import summarize_run
from analysis.posthoc_signature_conditional_entropy import (
    compute_signature_conditional_entropy_from_lexicons,
)


def _load_manifest(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r") as stm:
        for line in stm:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _write_tsv(path: Path, rows: List[Dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row.keys()})
    if "run_dir" in fieldnames:
        fieldnames.remove("run_dir")
        fieldnames = ["run_dir"] + fieldnames
    with path.open("w", newline="") as stm:
        writer = csv.DictWriter(stm, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect batch results from an experiment manifest.")
    parser.add_argument("--manifest", required=True, help="Path to manifest.jsonl produced by generate_simulations.py.")
    parser.add_argument("--output", required=True, help="Output TSV path.")
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Skip runs whose output directory does not exist yet.",
    )
    parser.add_argument(
        "--compute-signature-conditional-entropy",
        action="store_true",
        help="Compute pop_stats/signature_conditional_entropy_from_lexicons.tsv for each run before summarizing.",
    )
    parser.add_argument(
        "--signature-conditional-entropy-out-name",
        default="signature_conditional_entropy_from_lexicons.tsv",
        help="Output TSV name to write under pop_stats/ when --compute-signature-conditional-entropy is enabled.",
    )
    args = parser.parse_args()

    manifest_rows = _load_manifest(Path(args.manifest))
    output_rows: List[Dict[str, object]] = []
    for manifest_row in manifest_rows:
        run_dir = Path(str(manifest_row["run_dir"]))
        if not run_dir.exists():
            if args.skip_missing:
                continue
            raise FileNotFoundError(f"Missing run directory: {run_dir}")
        if args.compute_signature_conditional_entropy:
            compute_signature_conditional_entropy_from_lexicons(
                agent_lex_dir=run_dir / "agent_stats" / "lexicons",
                pop_stats_dir=run_dir / "pop_stats",
                out_name=args.signature_conditional_entropy_out_name,
            )
        summary = summarize_run(run_dir)
        summary["family"] = manifest_row["family"]
        summary["condition"] = manifest_row["condition"]
        summary["seed"] = manifest_row["seed"]
        summary["description"] = manifest_row.get("description", "")
        summary["data_dir"] = manifest_row["data_dir"]
        output_rows.append(summary)

    _write_tsv(Path(args.output), output_rows)
    print(str(Path(args.output).resolve()))


if __name__ == "__main__":
    main()
