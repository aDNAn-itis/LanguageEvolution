"""Batch orchestration for LLM-based morphological segmentation."""

from __future__ import annotations

import sys
import time
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from dataset_io.forms import FormRecord, group_records_by_lexeme
from dataset_io.segmented import (
    completed_lexemes_from_rows,
    read_csv_rows,
    row_key,
    write_segmented_forms,
)
from paradigms import DEFAULT_PROFILE_ID, resolve_cells

from .log_io import (
    read_request_log,
    summarize_usage,
    write_json,
    write_request_log,
)
from .model_client import LLMClient
from .segmentation import segment_lexeme_forms


SegmentationResult = Tuple[
    int,
    str,
    Sequence[FormRecord],
    Optional[Dict[str, Dict[str, str]]],
    List[Dict[str, Any]],
]


def _dedupe_rows_by_lexeme_cell(
    rows: Sequence[Mapping[str, Any]],
    cell_order: Optional[Sequence[str]] = None,
) -> List[Dict[str, Any]]:
    deduped: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in rows:
        lexeme, cell = row_key(r)
        if not lexeme or not cell:
            continue
        deduped[(lexeme, cell)] = dict(r)

    if cell_order is None:
        ordered_keys = sorted(deduped)
    else:
        order = {cell: idx for idx, cell in enumerate(cell_order)}
        ordered_keys = sorted(
            deduped,
            key=lambda key: (key[0], order.get(key[1], len(order)), key[1]),
        )
    return [deduped[k] for k in ordered_keys]


# LLM prompts work with space-separated phonological tokens, but the shared
# segmented schema collapses whitespace so every method emits comparable
# `stem`/`suffix` strings (see `method.rule_based.stem_models.normalize_phon`).
def _collapse_whitespace(value: Any) -> str:
    return "".join(str(value or "").split())


def _rows_for_lexeme(
    lexeme: str,
    lexeme_forms: Sequence[FormRecord],
    segmentations: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for form in lexeme_forms:
        segmentation = segmentations.get(form.cell, {})
        if not isinstance(segmentation, Mapping):
            segmentation = {}
        rows.append(
            {
                "lexeme": lexeme,
                "cell": form.cell,
                "surface_form": _collapse_whitespace(form.phon_form),
                "stem": _collapse_whitespace(segmentation.get("stem", "")),
                "suffix": _collapse_whitespace(segmentation.get("suffix", "")),
            }
        )
    return rows


def _print_usage_progress(
    usage_summary: Mapping[str, Any],
    *,
    processed_lexemes: int,
    total_lexemes: int,
    provider: str,
    final: bool = False,
) -> None:
    cost = float(usage_summary.get("total_cost_usd", 0.0))
    prompt_tokens = int(usage_summary.get("total_prompt_tokens", 0))
    completion_tokens = int(usage_summary.get("total_completion_tokens", 0))
    total_tokens = int(usage_summary.get("total_tokens", 0))
    avg_cost = float(usage_summary.get("avg_cost_per_successful_lexeme_usd", 0.0))
    source_counts = usage_summary.get("cost_source_counts")
    if isinstance(source_counts, Mapping) and source_counts:
        sources = ",".join(f"{key}:{value}" for key, value in sorted(source_counts.items()))
    else:
        sources = "none"
    label = "final" if final else "progress"
    print(
        "[llm-cost "
        f"{label}] provider={provider} "
        f"processed={processed_lexemes}/{total_lexemes} "
        f"prompt_tokens={prompt_tokens} "
        f"completion_tokens={completion_tokens} "
        f"total_tokens={total_tokens} "
        f"cost_usd=${cost:.6f} "
        f"avg_success_cost_usd=${avg_cost:.6f} "
        f"cost_sources={sources}",
        file=sys.stderr,
        flush=True,
    )


def segment_all_lexemes(
    client: LLMClient,
    forms: Sequence[FormRecord],
    output_forms_path: Path,
    prompt_template: str,
    *,
    language: str,
    profile_id: str = DEFAULT_PROFILE_ID,
    cell_order: Optional[Sequence[str]] = None,
    model_name: str = "google/gemini-3-flash-preview",
    temperature: float = 0.0,
    max_output_tokens: Optional[int] = None,
    input_cost_per_million_tokens: Optional[float] = None,
    output_cost_per_million_tokens: Optional[float] = None,
    max_cost_usd: Optional[float] = None,
    max_total_tokens: Optional[int] = None,
    batch_delay: float = 1.0,
    checkpoint_every: int = 25,
    resume: bool = False,
    request_log_path: Optional[Path] = None,
    usage_summary_path: Optional[Path] = None,
    progress_path: Optional[Path] = None,
    include_raw_responses_in_log: bool = False,
    concurrency: int = 1,
    max_retries: int = 2,
) -> None:
    """Segment all lexemes and write normalized per-form outputs."""
    ordered_cells = tuple(cell_order or resolve_cells(profile_id, None))
    grouped = group_records_by_lexeme(forms)
    lexeme_items = list(grouped.items())

    if checkpoint_every < 1:
        checkpoint_every = 1
    concurrency = max(1, int(concurrency or 1))

    rows: List[Dict[str, Any]] = []
    trace_records: List[Dict[str, Any]] = []
    completed: set[str] = set()
    processed_indices: set[int] = set()
    processed_lexemes = 0
    last_checkpoint_lexemes = 0
    last_lexeme: Optional[str] = None
    stop_reason: Optional[str] = None
    total_lexemes = len(lexeme_items)

    if resume:
        rows = _dedupe_rows_by_lexeme_cell(read_csv_rows(output_forms_path), ordered_cells)
        completed = completed_lexemes_from_rows(rows, ordered_cells)
        if request_log_path is not None:
            trace_records = read_request_log(request_log_path)
        if completed:
            processed_indices = {
                idx
                for idx, (lexeme, _) in enumerate(lexeme_items, 1)
                if lexeme in completed
            }
            processed_lexemes = len(processed_indices)
            print(
                f"Resume mode: loaded {len(completed)} completed lexemes, "
                f"{len(rows)} form rows, {len(trace_records)} request-log entries."
            )

    def mark_processed(idx: int) -> None:
        nonlocal processed_lexemes
        processed_indices.add(idx)
        processed_lexemes = len(processed_indices)

    def write_checkpoint(is_final: bool = False) -> None:
        nonlocal last_checkpoint_lexemes, rows
        rows = _dedupe_rows_by_lexeme_cell(rows, ordered_cells)
        write_segmented_forms(output_forms_path, rows)
        usage_summary = summarize_usage(trace_records, total_lexemes)
        usage_summary["processed_lexemes"] = processed_lexemes
        usage_summary["last_lexeme"] = last_lexeme
        usage_summary["is_final"] = is_final
        usage_summary["stop_reason"] = stop_reason
        usage_summary["completion_ratio"] = round(processed_lexemes / max(1, total_lexemes), 6)

        if request_log_path is not None:
            write_request_log(request_log_path, trace_records)
        if usage_summary_path is not None:
            write_json(usage_summary_path, usage_summary)
        if progress_path is not None:
            write_json(
                progress_path,
                {
                    "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "processed_lexemes": processed_lexemes,
                    "total_lexemes": total_lexemes,
                    "last_lexeme": last_lexeme,
                    "is_final": is_final,
                    "stop_reason": stop_reason,
                    "provider": client.provider,
                    "concurrency": concurrency,
                    "forms_path": str(output_forms_path),
                    "request_log_path": str(request_log_path) if request_log_path else None,
                    "usage_summary_path": str(usage_summary_path) if usage_summary_path else None,
                },
            )
        _print_usage_progress(
            usage_summary,
            processed_lexemes=processed_lexemes,
            total_lexemes=total_lexemes,
            provider=client.provider,
            final=is_final,
        )
        last_checkpoint_lexemes = processed_lexemes
        print(
            f" [checkpoint {processed_lexemes}/{total_lexemes}"
            f"{' final' if is_final else ''}]"
        )

    def budget_stop_reason(estimated_requests: int = 1) -> Optional[str]:
        estimated_requests = max(1, int(estimated_requests or 1))
        usage_summary = summarize_usage(trace_records, total_lexemes)
        total_cost = float(usage_summary["total_cost_usd"])
        total_tokens = int(usage_summary["total_tokens"])
        successful = int(usage_summary["successful_lexemes"])

        if max_cost_usd is not None:
            max_cost = float(max_cost_usd)
            if total_cost >= max_cost:
                return f"cost budget reached (${total_cost:.6f} >= ${max_cost:.6f})"
            if successful:
                next_estimate = total_cost / successful
                projected = total_cost + (next_estimate * estimated_requests)
                if projected > max_cost:
                    return (
                        f"estimated next {estimated_requests} request(s) would exceed "
                        f"cost budget (${projected:.6f} > ${max_cost:.6f})"
                    )

        if max_total_tokens is not None:
            max_tokens = int(max_total_tokens)
            if total_tokens >= max_tokens:
                return f"token budget reached ({total_tokens} >= {max_tokens})"
            if successful:
                next_estimate = total_tokens / successful
                projected = total_tokens + (next_estimate * estimated_requests)
                if projected > max_tokens:
                    return (
                        f"estimated next {estimated_requests} request(s) would exceed "
                        f"token budget ({int(projected)} > {max_tokens})"
                    )
        return None

    def has_budget_estimate() -> bool:
        if max_cost_usd is None and max_total_tokens is None:
            return True
        usage_summary = summarize_usage(trace_records, total_lexemes)
        return int(usage_summary["successful_lexemes"]) > 0

    def segment_one_lexeme(
        idx: int,
        lexeme: str,
        lexeme_forms: Sequence[FormRecord],
    ) -> SegmentationResult:
        local_client = replace(
            client,
            last_usage=None,
            last_response_payload=None,
            last_response_text=None,
        )
        local_trace: List[Dict[str, Any]] = []
        lemma = lexeme_forms[0].lemma
        forms_by_cell = {form.cell: form.phon_form for form in lexeme_forms}
        segmentations = segment_lexeme_forms(
            client=local_client,
            lexeme=lexeme,
            lemma=lemma,
            forms_by_cell=forms_by_cell,
            language=language,
            cell_order=ordered_cells,
            prompt_template=prompt_template,
            model_name=model_name,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            input_cost_per_million_tokens=input_cost_per_million_tokens,
            output_cost_per_million_tokens=output_cost_per_million_tokens,
            max_retries=max_retries,
            trace_records=local_trace,
            include_raw_response=include_raw_responses_in_log,
        )
        return idx, lexeme, lexeme_forms, segmentations, local_trace

    def apply_segmentation_result(result: SegmentationResult) -> str:
        nonlocal rows, last_lexeme
        idx, lexeme, lexeme_forms, segmentations, local_trace = result
        trace_records.extend(local_trace)
        last_lexeme = lexeme
        mark_processed(idx)

        if segmentations is None:
            return "FAILED"

        rows = [r for r in rows if row_key(r)[0] != lexeme]
        rows.extend(_rows_for_lexeme(lexeme, lexeme_forms, segmentations))
        completed.add(lexeme)
        return "OK"

    def checkpoint_due() -> bool:
        if processed_lexemes == last_checkpoint_lexemes:
            return False
        return (
            processed_lexemes - last_checkpoint_lexemes >= checkpoint_every
            or processed_lexemes == total_lexemes
        )

    def maybe_write_checkpoint() -> None:
        if checkpoint_due():
            write_checkpoint(
                is_final=(processed_lexemes == total_lexemes and stop_reason is None)
            )

    try:
        if concurrency == 1:
            for idx, (lexeme, lexeme_forms) in enumerate(lexeme_items, 1):
                if lexeme in completed:
                    mark_processed(idx)
                    continue

                reason = budget_stop_reason()
                if reason is not None:
                    stop_reason = reason
                    print(f"Stopping before {idx}/{total_lexemes}: {reason}")
                    write_checkpoint(is_final=False)
                    break

                print(f"Processing {idx}/{total_lexemes}: {lexeme}...", end=" ")
                result = segment_one_lexeme(idx, lexeme, lexeme_forms)
                print(apply_segmentation_result(result))
                maybe_write_checkpoint()

                if idx < total_lexemes:
                    time.sleep(batch_delay)
        else:
            print(f"Using up to {concurrency} concurrent LLM requests.")
            budget_limits_active = max_cost_usd is not None or max_total_tokens is not None
            next_index = 0
            in_flight: Dict[Future[Any], Tuple[int, str]] = {}

            with ThreadPoolExecutor(max_workers=concurrency) as executor:
                while next_index < total_lexemes or in_flight:
                    while len(in_flight) < concurrency and next_index < total_lexemes:
                        if stop_reason is not None:
                            break
                        idx = next_index + 1
                        lexeme, lexeme_forms = lexeme_items[next_index]

                        if lexeme in completed:
                            mark_processed(idx)
                            next_index += 1
                            continue

                        if budget_limits_active and in_flight and not has_budget_estimate():
                            break

                        reason = budget_stop_reason(len(in_flight) + 1)
                        if reason is not None:
                            stop_reason = reason
                            print(f"Stopping before {idx}/{total_lexemes}: {reason}")
                            break

                        print(f"Submitting {idx}/{total_lexemes}: {lexeme}")
                        future = executor.submit(segment_one_lexeme, idx, lexeme, lexeme_forms)
                        in_flight[future] = (idx, lexeme)
                        next_index += 1

                        if (
                            batch_delay > 0
                            and len(in_flight) < concurrency
                            and next_index < total_lexemes
                            and not (
                                budget_limits_active
                                and in_flight
                                and not has_budget_estimate()
                            )
                        ):
                            time.sleep(batch_delay)

                    if not in_flight:
                        if stop_reason is not None:
                            write_checkpoint(is_final=False)
                        break

                    completed_future = next(as_completed(tuple(in_flight)))
                    fallback_idx, fallback_lexeme = in_flight.pop(completed_future)
                    try:
                        status = apply_segmentation_result(completed_future.result())
                    except Exception as exc:  # pragma: no cover - defensive worker boundary
                        mark_processed(fallback_idx)
                        last_lexeme = fallback_lexeme
                        trace_records.append(
                            {
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                                "lexeme": fallback_lexeme,
                                "lemma": "",
                                "provider": client.provider,
                                "model": model_name,
                                "attempt": 1,
                                "status": "error",
                                "duration_seconds": None,
                                "usage": None,
                                "response_text": None,
                                "error": str(exc),
                            }
                        )
                        status = "FAILED"
                    print(
                        f"Finished {fallback_idx}/{total_lexemes}: "
                        f"{fallback_lexeme}... {status}"
                    )
                    maybe_write_checkpoint()

                    if stop_reason is not None and not in_flight:
                        if processed_lexemes != last_checkpoint_lexemes:
                            write_checkpoint(is_final=False)
                        break
    except KeyboardInterrupt:
        print("\nInterrupted. Writing checkpoint before exit...")
        if processed_lexemes != last_checkpoint_lexemes:
            write_checkpoint(is_final=False)
        raise
    except Exception:
        print("\nError encountered. Writing checkpoint before exit...")
        if processed_lexemes != last_checkpoint_lexemes:
            write_checkpoint(is_final=False)
        raise

    if processed_lexemes != last_checkpoint_lexemes:
        write_checkpoint(is_final=(processed_lexemes == total_lexemes))

    print(f"\nWrote segmented forms to {output_forms_path}")
    usage_summary = summarize_usage(trace_records, total_lexemes)
    if processed_lexemes != last_checkpoint_lexemes:
        _print_usage_progress(
            usage_summary,
            processed_lexemes=processed_lexemes,
            total_lexemes=total_lexemes,
            provider=client.provider,
            final=True,
        )
    print(
        f"{client.provider} usage summary: "
        f"prompt_tokens={usage_summary['total_prompt_tokens']}, "
        f"completion_tokens={usage_summary['total_completion_tokens']}, "
        f"cost=${usage_summary['total_cost_usd']:.6f}"
    )
