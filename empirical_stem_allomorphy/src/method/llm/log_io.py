"""Request logging and usage-summary helpers for LLM segmentation."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from utils import ensure_directory


def _to_int(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 0


def _to_float(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def usage_with_cost(
    usage: Optional[Dict[str, Any]],
    *,
    input_cost_per_million_tokens: Optional[float] = None,
    output_cost_per_million_tokens: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """Attach provider or estimated USD cost to a normalized usage payload."""
    if usage is None:
        return None

    updated = dict(usage)
    provider_cost = _to_float(updated.get("cost"))
    if provider_cost > 0:
        updated["cost"] = provider_cost
        updated["cost_source"] = updated.get("cost_source") or "provider"
        return updated

    if (
        input_cost_per_million_tokens is not None
        and output_cost_per_million_tokens is not None
    ):
        prompt_tokens = _to_int(updated.get("prompt_tokens"))
        completion_tokens = _to_int(updated.get("completion_tokens"))
        estimated_cost = (
            (prompt_tokens / 1_000_000) * float(input_cost_per_million_tokens)
            + (completion_tokens / 1_000_000) * float(output_cost_per_million_tokens)
        )
        updated["cost"] = round(estimated_cost, 9)
        updated["cost_source"] = "estimated"
        updated["input_cost_per_million_tokens_usd"] = float(
            input_cost_per_million_tokens
        )
        updated["output_cost_per_million_tokens_usd"] = float(
            output_cost_per_million_tokens
        )
        return updated

    updated["cost"] = 0.0
    updated["cost_source"] = "unavailable"
    return updated


def summarize_usage(trace_records: Sequence[Dict[str, Any]], total_lexemes: int) -> Dict[str, Any]:
    """Aggregate token/cost metrics from request traces."""
    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    total_cost = 0.0
    success_attempts = 0
    success_lexemes = set()
    failed_lexemes = set()
    lexeme_attempts: Dict[str, int] = {}
    cost_by_lexeme: Dict[str, float] = {}
    cost_source_counts: Dict[str, int] = {}

    for record in trace_records:
        lexeme = str(record.get("lexeme") or "")
        if lexeme:
            lexeme_attempts[lexeme] = lexeme_attempts.get(lexeme, 0) + 1

        usage = record.get("usage")
        if isinstance(usage, dict):
            prompt_tokens += _to_int(usage.get("prompt_tokens"))
            completion_tokens += _to_int(usage.get("completion_tokens"))
            total_tokens += _to_int(usage.get("total_tokens"))
            call_cost = _to_float(usage.get("cost"))
            total_cost += call_cost
            cost_source = str(usage.get("cost_source") or "unavailable")
            cost_source_counts[cost_source] = cost_source_counts.get(cost_source, 0) + 1
            if lexeme:
                cost_by_lexeme[lexeme] = cost_by_lexeme.get(lexeme, 0.0) + call_cost

        status = record.get("status")
        if status == "success":
            success_attempts += 1
            if lexeme:
                success_lexemes.add(lexeme)
        elif status in {"error", "parse_failure"} and lexeme:
            failed_lexemes.add(lexeme)

    failed_lexemes = failed_lexemes.difference(success_lexemes)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_lexemes_requested": total_lexemes,
        "total_attempts": len(trace_records),
        "successful_attempts": success_attempts,
        "successful_lexemes": len(success_lexemes),
        "failed_lexemes": len(failed_lexemes),
        "total_prompt_tokens": prompt_tokens,
        "total_completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "total_cost_usd": round(total_cost, 6),
        "cost_source_counts": dict(sorted(cost_source_counts.items())),
        "avg_cost_per_successful_lexeme_usd": round(
            total_cost / max(1, len(success_lexemes)),
            6,
        ),
        "avg_attempts_per_lexeme": round(
            (sum(lexeme_attempts.values()) / max(1, len(lexeme_attempts))),
            3,
        ),
        "cost_by_lexeme_usd": {key: round(val, 6) for key, val in sorted(cost_by_lexeme.items())},
    }


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def write_request_log(path: Path, trace_records: Sequence[Dict[str, Any]]) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        for row in trace_records:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def read_request_log(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    records: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(payload, dict):
                records.append(payload)
    return records
