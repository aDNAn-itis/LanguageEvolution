#!/usr/bin/env python3
"""CLI for LLM-based morphological segmentation via hosted LLM APIs."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional dependency
    def load_dotenv() -> bool:
        return False

from dataset_io.output import (
    SEGMENTED_FORMS_FILENAME,
    resolve_run_output_file,
    write_run_metadata,
)
from dataset_io.staging import build_staging_dataset
from paradigms import add_profile_cell_arguments, get_profile, resolve_cells
from paths import RAW_DATA_ROOT, STAGING_ROOT
from utils import add_timestamp_argument, auto_stage_name, positive_int

from dataset_io.forms import load_form_records

from .model_client import (
    MODEL_PRICE_FILE,
    SUPPORTED_PROVIDERS,
    configure_llm_client,
    default_model_for_provider,
    resolve_model_price,
)
from .batch import segment_all_lexemes
from .segmentation import DEFAULT_PROMPT_PATH, load_prompt_template


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Segment paradigm forms using an LLM API provider",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=RAW_DATA_ROOT / "italian",
        help="Path to dataset directory (default: data/raw/italian)",
    )
    add_profile_cell_arguments(parser)
    parser.add_argument(
        "--output-forms",
        type=Path,
        default=None,
        help="Output path for normalized per-form segmented dataset.",
    )
    add_timestamp_argument(parser)
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default="openrouter",
        help="LLM API provider to call (default: openrouter).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Provider model slug (default depends on --provider).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=None,
        help="Prompt template file (defaults to bundled segmentation_prompt.txt).",
    )
    parser.add_argument(
        "--api-key",
        type=str,
        default=None,
        help="Provider API key (otherwise read from the provider-specific env var).",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=None,
        help="Provider base URL override.",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Generation temperature.",
    )
    parser.add_argument(
        "--max-output-tokens",
        type=positive_int,
        default=None,
        help="Optional provider-specific output-token cap.",
    )
    parser.add_argument(
        "--input-cost-per-million-tokens",
        type=float,
        default=None,
        help="Override input-token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--output-cost-per-million-tokens",
        type=float,
        default=None,
        help="Override output-token price in USD per 1M tokens.",
    )
    parser.add_argument(
        "--model-prices-file",
        type=Path,
        default=None,
        help="JSON model pricing table (default: bundled model_prices.json).",
    )
    parser.add_argument(
        "--max-cost-usd",
        type=float,
        default=None,
        help=(
            "Stop before the next request when the estimated/provider cost "
            "would exceed this budget."
        ),
    )
    parser.add_argument(
        "--max-total-tokens",
        type=positive_int,
        default=None,
        help="Stop before the next request when total logged tokens would exceed this budget.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=120.0,
        help="HTTP request timeout in seconds.",
    )
    parser.add_argument(
        "--anthropic-version",
        type=str,
        default=None,
        help="Anthropic API version header (default: ANTHROPIC_VERSION or 2023-06-01).",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=0,
        help=(
            "Gemini-only: thinking/reasoning token budget per request. "
            "0 disables thinking (default; avoids thought-token output-rate billing), "
            "-1 lets the model decide dynamically, or pass a positive integer to cap. "
            "No-op for non-Gemini providers."
        ),
    )
    parser.add_argument(
        "--batch-delay",
        type=float,
        default=1.0,
        help="Delay between API calls in seconds",
    )
    parser.add_argument(
        "--concurrency",
        type=positive_int,
        default=1,
        help="Maximum number of lexeme requests to run in parallel (default: 1).",
    )
    parser.add_argument(
        "--checkpoint-every",
        type=positive_int,
        default=25,
        help="Write checkpoint outputs every N processed lexemes",
    )
    parser.add_argument(
        "--max-retries",
        type=positive_int,
        default=2,
        help=(
            "Maximum number of attempts per lexeme (default: 2 = one initial request "
            "plus one feedback-driven retry). Third+ retries rarely rescue failures "
            "on clean-prompt languages."
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing output and log files when available",
    )
    parser.add_argument(
        "--request-log",
        type=Path,
        default=None,
        help=(
            "Per-attempt provider request log (JSONL). "
            "Defaults to <run-dir>/request_log.jsonl."
        ),
    )
    parser.add_argument(
        "--usage-summary",
        type=Path,
        default=None,
        help=(
            "Aggregated provider token/cost summary (JSON). "
            "Defaults to <run-dir>/usage_summary.json."
        ),
    )
    parser.add_argument(
        "--log-raw-responses",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include raw model responses in request log entries",
    )
    parser.add_argument(
        "--no-request-log",
        action="store_true",
        help="Disable writing per-attempt request logs",
    )
    parser.add_argument(
        "--no-usage-summary",
        action="store_true",
        help="Disable writing aggregated usage summary",
    )
    parser.add_argument(
        "--progress-file",
        type=Path,
        default=None,
        help=(
            "Checkpoint progress metadata (JSON). "
            "Defaults to <run-dir>/progress.json."
        ),
    )
    parser.add_argument(
        "--no-progress-file",
        action="store_true",
        help="Disable writing checkpoint progress metadata",
    )
    parser.add_argument(
        "--limit",
        type=positive_int,
        default=None,
        help="Limit processing to first N lexemes (for testing)",
    )
    parser.add_argument(
        "--pos",
        type=str,
        default=None,
        help="POS filter (defaults to the profile's part_of_speech).",
    )
    parser.add_argument(
        "--auto-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Automatically build/reuse a staging dataset filtered by "
            "profile cells and POS, mirroring the rule-based pipeline."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    load_dotenv()
    parser = build_parser()
    args = parser.parse_args(argv)

    profile = get_profile(args.profile)
    cell_order = resolve_cells(args.profile, args.cells)
    resolved = resolve_run_output_file(
        language=profile.language,
        method="llm",
        filename=SEGMENTED_FORMS_FILENAME,
        timestamp=args.timestamp,
        override=args.output_forms,
    )
    output_forms_path = resolved.path
    timestamp_token = resolved.timestamp

    provider = args.provider
    model_name = args.model or default_model_for_provider(provider)
    model_price_path = args.model_prices_file or MODEL_PRICE_FILE
    model_price = resolve_model_price(
        provider,
        model_name,
        path=model_price_path,
    )
    input_cost_per_million_tokens = args.input_cost_per_million_tokens
    output_cost_per_million_tokens = args.output_cost_per_million_tokens
    price_source = "cli"
    price_source_url = None
    if input_cost_per_million_tokens is None or output_cost_per_million_tokens is None:
        if model_price is not None:
            input_cost_per_million_tokens = (
                args.input_cost_per_million_tokens
                if args.input_cost_per_million_tokens is not None
                else model_price.get("input_cost_per_million_tokens_usd")
            )
            output_cost_per_million_tokens = (
                args.output_cost_per_million_tokens
                if args.output_cost_per_million_tokens is not None
                else model_price.get("output_cost_per_million_tokens_usd")
            )
            price_source = str(model_price.get("source_label") or "model_prices.json")
            price_source_url = str(model_price.get("source_url") or "")
        else:
            price_source = "unavailable"

    if args.max_cost_usd is not None:
        missing_rates = input_cost_per_million_tokens is None or (
            output_cost_per_million_tokens is None
        )
        if missing_rates:
            raise SystemExit(
                "No pricing entry is available for "
                f"{provider}/{model_name} in {model_price_path}. Add it there, "
                "or pass --input-cost-per-million-tokens and "
                "--output-cost-per-million-tokens."
            )
    # Default LLM bookkeeping files live next to the per-run segmented_forms.csv
    # so parallel or sequential runs (across languages, providers, resumes)
    # cannot contaminate each other's cost/progress accounting.
    run_dir = output_forms_path.parent
    request_log_path = args.request_log or (run_dir / "request_log.jsonl")
    usage_summary_path = args.usage_summary or (run_dir / "usage_summary.json")
    progress_path = args.progress_file or (run_dir / "progress.json")

    print("=== LLM Morphological Segmentation ===")
    print(f"Data directory: {args.data_dir}")
    print(f"Profile: {profile.profile_id} ({profile.language}/{profile.part_of_speech})")
    print(f"Cells ({len(cell_order)}): {', '.join(cell_order)}")
    print(f"Provider: {provider}")
    print(f"Model: {model_name}")
    if args.max_cost_usd is not None:
        print(f"Max cost: ${args.max_cost_usd:.6f}")
    if input_cost_per_million_tokens is not None and output_cost_per_million_tokens is not None:
        print(
            "Cost estimate: "
            f"${float(input_cost_per_million_tokens):.6g}/1M input, "
            f"${float(output_cost_per_million_tokens):.6g}/1M output "
            f"({price_source})"
        )
    if args.max_total_tokens is not None:
        print(f"Max total tokens: {args.max_total_tokens}")
    print(f"Concurrency: {max(1, int(args.concurrency or 1))}")
    effective_prompt_file = (
        args.prompt_file.expanduser().resolve()
        if args.prompt_file is not None
        else DEFAULT_PROMPT_PATH
    )
    print(f"Prompt file: {effective_prompt_file}")
    print()

    print(f"Configuring {provider} client...")
    client = configure_llm_client(
        provider=provider,
        api_key=args.api_key,
        base_url=args.base_url,
        anthropic_version=args.anthropic_version,
        timeout_seconds=args.timeout_seconds,
        thinking_budget=args.thinking_budget,
    )
    if provider == "gemini":
        if args.thinking_budget == 0:
            print("Gemini thinking: disabled (thinking_budget=0).")
        elif args.thinking_budget == -1:
            print("Gemini thinking: dynamic (model-selected budget).")
        else:
            print(f"Gemini thinking: capped at {args.thinking_budget} tokens.")

    effective_pos = args.pos or profile.part_of_speech
    if args.auto_stage:
        stage_name = auto_stage_name("llm", pos=effective_pos, cells=cell_order)
        stage_result = build_staging_dataset(
            input_dir=args.data_dir,
            name=stage_name,
            language=profile.language,
            output_dir=STAGING_ROOT / profile.language / stage_name,
            profile_id=profile.profile_id,
            cells=cell_order,
            pos=effective_pos,
            allow_incomplete=False,
            overwrite=False,
            reuse_existing=True,
        )
        source_data_dir = stage_result.output_dir
        print(
            f"Auto staging {'reused' if stage_result.reused else 'created'}: "
            f"{source_data_dir}"
        )
    else:
        source_data_dir = args.data_dir.expanduser().resolve()

    print(f"Loading forms from {source_data_dir}...")
    forms = load_form_records(
        source_data_dir,
        allowed_cells=cell_order,
        require_complete_paradigm=True,
    )
    unique_lexemes = sorted({form.lexeme for form in forms})
    print(f"Loaded {len(forms)} forms across {len(unique_lexemes)} lexemes")
    print()

    if args.limit is not None:
        keep = set(unique_lexemes[: args.limit])
        forms = [form for form in forms if form.lexeme in keep]
        print(f"Limited to {len(keep)} lexemes for testing")
        print()

    prompt_template = load_prompt_template(args.prompt_file)
    print(f"Segmenting forms with {provider}...")
    segment_all_lexemes(
        client=client,
        forms=forms,
        output_forms_path=output_forms_path,
        prompt_template=prompt_template,
        language=profile.language,
        profile_id=args.profile,
        cell_order=cell_order,
        model_name=model_name,
        temperature=args.temperature,
        max_output_tokens=args.max_output_tokens,
        input_cost_per_million_tokens=input_cost_per_million_tokens,
        output_cost_per_million_tokens=output_cost_per_million_tokens,
        max_cost_usd=args.max_cost_usd,
        max_total_tokens=args.max_total_tokens,
        batch_delay=args.batch_delay,
        checkpoint_every=args.checkpoint_every,
        concurrency=args.concurrency,
        max_retries=args.max_retries,
        resume=args.resume,
        request_log_path=None if args.no_request_log else request_log_path.expanduser().resolve(),
        usage_summary_path=(
            None if args.no_usage_summary else usage_summary_path.expanduser().resolve()
        ),
        progress_path=None if args.no_progress_file else progress_path.expanduser().resolve(),
        include_raw_responses_in_log=args.log_raw_responses,
    )

    print()
    print("=== Segmentation Complete ===")
    print(f"Per-form segmented dataset: {output_forms_path}")
    if not args.no_request_log:
        print(f"Request log: {request_log_path}")
    if not args.no_usage_summary:
        print(f"Usage summary: {usage_summary_path}")
    if not args.no_progress_file:
        print(f"Progress file: {progress_path}")
    metadata_path = write_run_metadata(
        output_forms_path.parent,
        language=profile.language,
        method="llm",
        timestamp=timestamp_token,
        source_data_dir=source_data_dir,
        source_file=output_forms_path,
        extra={
            "profile": profile.profile_id,
            "part_of_speech": profile.part_of_speech,
            "pos_filter": effective_pos,
            "auto_stage": bool(args.auto_stage),
            "raw_data_dir": str(args.data_dir),
            "provider": provider,
            "model": model_name,
            "model_prices_file": str(model_price_path),
            "input_cost_per_million_tokens_usd": input_cost_per_million_tokens,
            "output_cost_per_million_tokens_usd": output_cost_per_million_tokens,
            "price_source": price_source,
            "price_source_url": price_source_url,
            "max_cost_usd": args.max_cost_usd,
            "max_total_tokens": args.max_total_tokens,
            "concurrency": max(1, int(args.concurrency or 1)),
            "max_retries": int(args.max_retries),
            "thinking_budget": int(args.thinking_budget),
            "cells": list(cell_order),
        },
    )
    print(f"Metadata written to {metadata_path}")


if __name__ == "__main__":  # pragma: no cover
    main()
