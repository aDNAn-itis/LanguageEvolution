#!/usr/bin/env python3
"""CLI for generic signature construction from segmented form datasets."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional, Sequence

from dataset_io.output import (
    STEM_LEXEMES_FILENAME,
    resolve_run_output_from_input,
    write_run_metadata,
)
from paradigms import add_profile_cell_arguments, resolve_profile_cells
from signatures import build_signatures_from_csv
from utils import add_run_context_arguments


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build stem signatures from normalized segmented-form CSV datasets",
    )
    parser.add_argument(
        "--input-forms",
        type=Path,
        required=True,
        help="Segmented forms CSV (common schema).",
    )
    parser.add_argument(
        "--output-lexemes",
        type=Path,
        required=False,
        default=None,
        help="Output CSV with per-lexeme signatures (default: canonical run directory path).",
    )
    add_run_context_arguments(
        parser,
        language_help="Language token used for canonical output path when it cannot be inferred.",
        method_help="Method token used for canonical output path when it cannot be inferred.",
        timestamp_help=(
            "Run timestamp token for canonical output layout "
            "(default: inferred or current UTC time)."
        ),
    )
    add_profile_cell_arguments(
        parser,
        profile_default=None,
        profile_help="Optional paradigm profile ID used for default/validated cell order.",
        cells_help="Optional subset of profile cells to include (kept in profile order).",
    )
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="Include lexemes with missing cells instead of requiring complete paradigms.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    profile, cells = resolve_profile_cells(args.profile, args.cells)
    input_forms_path = args.input_forms.expanduser().resolve()
    resolved_output = resolve_run_output_from_input(
        input_path=input_forms_path,
        filename=STEM_LEXEMES_FILENAME,
        method_suffix="_segmented_forms",
        explicit_language=(args.language or "").strip().lower()
        or (profile.language if profile is not None else ""),
        explicit_method=(args.method or "").strip().lower(),
        explicit_timestamp=args.timestamp,
        override=args.output_lexemes,
        fallback_language=input_forms_path.parent.name.lower(),
        require_language_method=True,
    )
    output_lexemes_path = resolved_output.path
    language_token = resolved_output.language
    method_token = resolved_output.method
    timestamp_token = resolved_output.timestamp

    try:
        result = build_signatures_from_csv(
            input_forms_path=input_forms_path,
            output_lexemes_path=output_lexemes_path,
            cell_order=cells,
            require_complete_paradigm=not args.allow_incomplete,
        )
    except FileNotFoundError as exc:
        raise SystemExit(str(exc)) from exc

    if profile is not None:
        print(f"Profile: {profile.profile_id} ({profile.language}/{profile.part_of_speech})")
    if cells is not None:
        print(f"Cell order ({len(cells)}): {', '.join(cells)}")
    else:
        print("Cell order: inferred from dataset")
    print(f"Lexemes seen: {result.lexemes_seen}")
    print(f"Lexemes written: {result.lexemes_written}")
    print(f"Form rows processed: {result.forms_processed}")
    print(f"Per-lexeme signatures: {output_lexemes_path}")
    metadata_path = write_run_metadata(
        output_lexemes_path.parent,
        language=language_token,
        method=method_token,
        timestamp=timestamp_token,
        source_file=output_lexemes_path,
        extra={
            "input_forms_path": str(input_forms_path),
            "profile": profile.profile_id if profile is not None else None,
            "cells": list(cells) if cells is not None else None,
            "allow_incomplete": bool(args.allow_incomplete),
            "lexemes_seen": result.lexemes_seen,
            "lexemes_written": result.lexemes_written,
            "forms_processed": result.forms_processed,
        },
    )
    print(f"Metadata written to {metadata_path}")


if __name__ == "__main__":  # pragma: no cover
    main()
