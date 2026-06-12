"""Collect AIHL evaluation results into a TSV summary.

Reads the AIHL manifest produced by generate_aihl.py and, for each run,
extracts the final assessor/critic scores and token usage from the result
JSONL. Cost is estimated using exploratory_experiments/tables/model_pricing.json. Runs
that have not completed yet are marked with status=missing.

Example:
  python -m exploratory_experiments.tables.collect_aihl_results \\
    --manifest exploratory_experiments/generated/jobs/aihl_main/manifest.jsonl \\
    --output exploratory_experiments/generated/jobs/aihl_main/results.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional


PRICING_PATH = Path(__file__).parent / "model_pricing.json"

# Must stay in sync with AIHistoricalLinguist/llm_interface.py MODEL_ALIASES.
MODEL_ALIASES = {
    'claude-sonnet-4': 'claude-sonnet-4-20250514',
    'claude-opus-4': 'claude-opus-4-6',
    'claude-haiku-4': 'claude-haiku-4-5-20251001',
    'gemini-2.5-flash': 'gemini-2.5-flash',
    'gemini-2.5-pro': 'gemini-2.5-pro',
    'gpt-5': 'gpt-5',
    'gpt-5-mini': 'gpt-5-mini',
}

# Columns in output order.
FIELDNAMES = [
    "family",
    "condition",
    "seed",
    "simulation_seed",
    "aihl_sampling_seed",
    "repeat_index",
    "num_dialects",
    "assessor",
    "critic",
    "samples_per_paradigm",
    "max_paradigms",
    "status",
    "num_rounds",
    "assessor_final",
    "critic_final",
    "final_score",
    "consensus",
    "assessor_input_tokens",
    "assessor_output_tokens",
    "critic_input_tokens",
    "critic_output_tokens",
    "total_input_tokens",
    "total_output_tokens",
    "estimated_cost_usd",
    "run_dir",
    "aihl_result",
]

EMPTY_FIELDS = {
    "num_rounds": "",
    "assessor_final": "",
    "critic_final": "",
    "final_score": "",
    "consensus": "",
    "assessor_input_tokens": "",
    "assessor_output_tokens": "",
    "critic_input_tokens": "",
    "critic_output_tokens": "",
    "total_input_tokens": "",
    "total_output_tokens": "",
    "estimated_cost_usd": "",
}


def _load_manifest(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _load_pricing() -> Dict:
    """Load model pricing table. Returns empty dict if file not found."""
    if not PRICING_PATH.exists():
        return {}
    with PRICING_PATH.open() as f:
        data = json.load(f)
    return data.get("models", {})


def _resolve_model(model_name: str) -> str:
    """Resolve alias to canonical model ID."""
    return MODEL_ALIASES.get(model_name, model_name)


def _estimate_cost(
    pricing: Dict,
    model_name: str,
    input_tokens: int,
    output_tokens: int,
) -> Optional[float]:
    """Return estimated cost in USD, or None if model not in pricing table."""
    model_name = _resolve_model(model_name)
    if model_name not in pricing:
        return None
    rates = pricing[model_name]
    return (
        input_tokens / 1_000_000 * rates["input_per_mtok"]
        + output_tokens / 1_000_000 * rates["output_per_mtok"]
    )


def _summarise_result(result_path: Path, pricing: Dict, assessor: str, critic: str) -> Optional[Dict]:
    """Load a result.jsonl and return a summary dict, or None if absent/empty.

    The result file is written incrementally (one JSON object per dialogue
    round). Sums token usage across all rounds for cost estimation.
    """
    if not result_path.exists():
        return None

    rounds: List[Dict] = []
    with result_path.open() as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rounds.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    if not rounds:
        return None

    last = rounds[-1]
    assessor_final = last.get("assessor_rating")
    critic_final = last.get("critic_rating")
    final_score: Optional[float] = None
    if assessor_final is not None and critic_final is not None:
        final_score = (assessor_final + critic_final) / 2.0

    # Sum tokens across all rounds
    assessor_in = sum(r.get("assessor_input_tokens", 0) for r in rounds)
    assessor_out = sum(r.get("assessor_output_tokens", 0) for r in rounds)
    critic_in = sum(r.get("critic_input_tokens", 0) for r in rounds)
    critic_out = sum(r.get("critic_output_tokens", 0) for r in rounds)
    total_in = assessor_in + critic_in
    total_out = assessor_out + critic_out

    # Cost: sum assessor cost + critic cost (models may differ)
    assessor_cost = _estimate_cost(pricing, assessor, assessor_in, assessor_out)
    critic_cost = _estimate_cost(pricing, critic, critic_in, critic_out)
    if assessor_cost is not None and critic_cost is not None:
        estimated_cost: Optional[float] = assessor_cost + critic_cost
    else:
        estimated_cost = None

    return {
        "num_rounds": len(rounds),
        "assessor_final": assessor_final,
        "critic_final": critic_final,
        "final_score": final_score,
        "consensus": last.get("consensus"),
        "assessor_input_tokens": assessor_in,
        "assessor_output_tokens": assessor_out,
        "critic_input_tokens": critic_in,
        "critic_output_tokens": critic_out,
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "estimated_cost_usd": estimated_cost,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect AIHL results from a manifest into a TSV."
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest.jsonl produced by generate_aihl.py.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output TSV path.",
    )
    parser.add_argument(
        "--skip-missing",
        action="store_true",
        help="Omit runs whose result file does not exist yet.",
    )
    args = parser.parse_args()

    pricing = _load_pricing()
    if not pricing:
        print(f"Warning: could not load pricing from {PRICING_PATH}; cost column will be empty.")

    entries = _load_manifest(Path(args.manifest))
    rows: List[Dict] = []
    total_cost = 0.0
    cost_available = True

    for entry in entries:
        result_path = Path(entry["aihl_result"])
        assessor = entry.get("assessor", "")
        critic = entry.get("critic", "")
        summary = _summarise_result(result_path, pricing, assessor, critic)

        row: Dict = {
            "family": entry["family"],
            "condition": entry["condition"],
            "seed": entry["seed"],
            "simulation_seed": entry.get("simulation_seed", entry["seed"]),
            "aihl_sampling_seed": entry.get("aihl_sampling_seed", ""),
            "repeat_index": entry.get("repeat_index", ""),
            "num_dialects": entry["num_dialects"],
            "assessor": assessor,
            "critic": critic,
            "samples_per_paradigm": entry.get("samples_per_paradigm", ""),
            "max_paradigms": entry.get("max_paradigms", ""),
            "run_dir": entry["run_dir"],
            "aihl_result": entry["aihl_result"],
        }

        if summary is not None:
            row.update(summary)
            row["status"] = "complete"
            if summary["estimated_cost_usd"] is not None:
                total_cost += summary["estimated_cost_usd"]
            else:
                cost_available = False
        else:
            row.update(EMPTY_FIELDS)
            row["status"] = "missing"
            if args.skip_missing:
                continue

        rows.append(row)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES, delimiter="\t")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    n_complete = sum(1 for r in rows if r["status"] == "complete")
    n_missing = len(rows) - n_complete
    print(f"Wrote {len(rows)} rows to {out_path}  ({n_complete} complete, {n_missing} missing)")
    if n_complete > 0:
        if cost_available:
            print(f"Estimated total cost (complete runs): ${total_cost:.4f}")
        else:
            print("Estimated cost: unavailable for one or more models (check model_pricing.json).")


if __name__ == "__main__":
    main()
