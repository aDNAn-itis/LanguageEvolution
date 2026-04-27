#!/usr/bin/env python3
"""Compare normalized segmented-form outputs across two methods."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import pandas as pd

from analysis import (
    compare_segmented_form_tables,
    sample_segmentation_differences_by_signature,
)
from dataset_io.output import SEGMENTED_FORMS_FILENAME
from paradigms import default_profile_for_language, resolve_cells
from signatures import build_signature_tables
from utils import ensure_directory, positive_int


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare segmented_forms.csv outputs across two methods",
    )
    parser.add_argument("--left", type=Path, required=True, help="Left run dir or CSV path")
    parser.add_argument("--right", type=Path, required=True, help="Right run dir or CSV path")
    parser.add_argument("--left-label", default="left", help="Column prefix for left output")
    parser.add_argument("--right-label", default="right", help="Column prefix for right output")
    parser.add_argument(
        "--output-csv",
        type=Path,
        required=True,
        help="CSV path for rows with different stem/suffix segmentations",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=None,
        help="Optional JSON summary output path",
    )
    parser.add_argument(
        "--include-unshared",
        action="store_true",
        help="Also include lexeme/cell rows present in only one method",
    )
    parser.add_argument(
        "--sample-by-signature",
        choices=("left", "right"),
        default=None,
        help="Sample differing lexemes within each source signature from this side",
    )
    parser.add_argument(
        "--examples-per-signature",
        type=positive_int,
        default=3,
        help="When sampling by signature, maximum lexemes to choose per source signature",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for signature-stratified sampling",
    )
    parser.add_argument(
        "--language",
        default=None,
        help="Language token used to choose the default profile when --profile is omitted",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Profile id used to build source signatures for stratified sampling",
    )
    return parser


def _resolve_segmented_forms_path(path: Path) -> Path:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        candidate = resolved / SEGMENTED_FORMS_FILENAME
        if not candidate.exists():
            raise FileNotFoundError(f"No {SEGMENTED_FORMS_FILENAME} found under {resolved}")
        return candidate
    if not resolved.exists():
        raise FileNotFoundError(f"Segmented forms CSV not found: {resolved}")
    return resolved


def _profile_cells(language: Optional[str], profile: Optional[str]) -> tuple[str, Optional[list[str]]]:
    profile_id = (profile or "").strip()
    if not profile_id and language:
        profile_id = default_profile_for_language(language.strip().lower())
    if not profile_id:
        return "", None
    return profile_id, resolve_cells(profile_id)


def _build_signature_table(
    table: pd.DataFrame,
    *,
    cell_order: Optional[Sequence[str]],
) -> pd.DataFrame:
    rows = table.fillna("").to_dict(orient="records")
    lexeme_rows, _ = build_signature_tables(
        rows,
        cell_order=cell_order,
        require_complete_paradigm=cell_order is not None,
    )
    return pd.DataFrame(lexeme_rows)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    left_path = _resolve_segmented_forms_path(args.left)
    right_path = _resolve_segmented_forms_path(args.right)
    left_table = pd.read_csv(left_path)
    right_table = pd.read_csv(right_path)
    profile_id, cell_order = _profile_cells(args.language, args.profile)

    summary, differences = compare_segmented_form_tables(
        left_table,
        right_table,
        left_label=args.left_label,
        right_label=args.right_label,
        include_unshared=args.include_unshared,
    )
    output_rows = differences
    if args.sample_by_signature is not None:
        source_table = left_table if args.sample_by_signature == "left" else right_table
        signature_table = _build_signature_table(source_table, cell_order=cell_order)
        output_rows = sample_segmentation_differences_by_signature(
            differences,
            signature_table,
            examples_per_signature=args.examples_per_signature,
            seed=args.seed,
        )
        summary["sample_by_signature"] = args.sample_by_signature
        summary["examples_per_signature"] = args.examples_per_signature
        summary["sampled_difference_rows"] = int(len(output_rows))
        summary["sampled_lexemes"] = (
            int(output_rows["lexeme"].nunique()) if "lexeme" in output_rows.columns else 0
        )
        summary["sampled_source_signatures"] = (
            int(output_rows["selected_signature"].nunique())
            if "selected_signature" in output_rows.columns
            else 0
        )

    output_csv = args.output_csv.expanduser().resolve()
    ensure_directory(output_csv.parent)
    output_rows.to_csv(output_csv, index=False)

    print(f"Left: {left_path}")
    print(f"Right: {right_path}")
    if profile_id:
        print(f"Profile: {profile_id}")
    print(f"Shared rows: {summary['shared_rows']}")
    print(
        "Segmentation agreement: "
        f"{summary['segmentation_agreement_rate']:.4f} | "
        f"differences {summary['segmentation_difference_rows']}"
    )
    if args.sample_by_signature is not None:
        print(
            "Signature-stratified sample: "
            f"{summary['sampled_lexemes']} lexemes across "
            f"{summary['sampled_source_signatures']} source signatures"
        )
    print(f"Segmentation differences written: {output_csv}")

    if args.summary_json is not None:
        summary_json = args.summary_json.expanduser().resolve()
        ensure_directory(summary_json.parent)
        payload = {
            "left_path": str(left_path),
            "right_path": str(right_path),
            **summary,
        }
        summary_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Summary written: {summary_json}")


if __name__ == "__main__":  # pragma: no cover
    main()
