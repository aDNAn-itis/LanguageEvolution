#!/usr/bin/env python3
"""Compare signature tables across two or more run pairs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pandas as pd

from analysis import (
    compute_signature_statistics,
    compare_signature_tables,
    lexeme_signature_mismatches,
    resolve_signature_table_path,
)
from dataset_io.output import SEGMENTED_FORMS_FILENAME
from dataset_io.segmented import read_csv_rows
from paradigms import default_profile_for_language, resolve_cells
from signatures import build_signature_tables
from utils import ensure_directory, positive_int


PairSpec = Tuple[str, Path, Path]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare stem-signature tables across two segmented runs",
    )
    parser.add_argument(
        "--pair",
        nargs=3,
        action="append",
        metavar=("LABEL", "LEFT", "RIGHT"),
        required=True,
        help="Comparison triple: label left_path_or_dir right_path_or_dir",
    )
    parser.add_argument(
        "--left-label",
        default="left",
        help="Column prefix for the left-hand signature table",
    )
    parser.add_argument(
        "--right-label",
        default="right",
        help="Column prefix for the right-hand signature table",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional JSON output path for aggregate results",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=None,
        help="Optional CSV output path for aggregate results",
    )
    parser.add_argument(
        "--details-dir",
        type=Path,
        default=None,
        help="Optional directory for per-pair merged/confusion/distribution tables",
    )
    parser.add_argument(
        "--mismatches-output",
        type=Path,
        default=None,
        help="Optional CSV output path for shared lexemes whose signatures differ",
    )
    parser.add_argument(
        "--topk",
        type=positive_int,
        default=10,
        help="Number of top mismatch pairs to retain in summaries",
    )
    parser.add_argument(
        "--align-by-profile",
        action="store_true",
        help=(
            "Rebuild signatures from segmented_forms.csv using a shared profile cell order. "
            "When enabled, each pair label is treated as a language token unless overridden "
            "via --profile-map."
        ),
    )
    parser.add_argument(
        "--profile-map",
        action="append",
        default=None,
        metavar="LABEL=PROFILE",
        help="Optional explicit profile mapping for --align-by-profile pairs",
    )
    return parser


def _resolve_pairs(raw_pairs: Sequence[Sequence[str]]) -> List[PairSpec]:
    pairs: List[PairSpec] = []
    for label, left_raw, right_raw in raw_pairs:
        pairs.append(
            (
                str(label).strip(),
                Path(left_raw).expanduser().resolve(),
                Path(right_raw).expanduser().resolve(),
            )
        )
    return pairs


def _write_summary_csv(path: Path, rows: Sequence[dict]) -> None:
    ensure_directory(path.parent)
    fieldnames = [
        "label",
        "profile",
        "left_path",
        "right_path",
        "left_lexemes",
        "right_lexemes",
        "shared_lexemes",
        "left_only_lexemes",
        "right_only_lexemes",
        "signature_agreement_count",
        "signature_agreement_rate",
        "num_stems_agreement_rate",
        "left_signature_types",
        "right_signature_types",
        "shared_signature_types",
        "distribution_overlap_mass",
        "total_variation_distance",
        "jensen_shannon_divergence",
        "left_top1_signature",
        "left_top1_mass",
        "right_top1_signature",
        "right_top1_mass",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def _sanitize_label(value: str) -> str:
    token = "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in value.strip().lower())
    return token or "comparison"


def _parse_profile_map(values: Optional[Sequence[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for value in values or ():
        if "=" not in value:
            raise ValueError(f"Invalid --profile-map entry: {value!r}")
        label, profile = value.split("=", 1)
        label = label.strip()
        profile = profile.strip()
        if not label or not profile:
            raise ValueError(f"Invalid --profile-map entry: {value!r}")
        mapping[label] = profile
    return mapping


def _load_signature_input(
    path: Path,
    *,
    cell_order: Optional[Sequence[str]],
) -> tuple[pd.DataFrame, Path]:
    resolved = path.expanduser().resolve()
    if resolved.is_dir():
        forms_candidate = resolved / SEGMENTED_FORMS_FILENAME
        if cell_order is not None and forms_candidate.exists():
            rows = read_csv_rows(forms_candidate)
            lexeme_rows, _ = build_signature_tables(
                rows,
                cell_order=cell_order,
                require_complete_paradigm=True,
            )
            return pd.DataFrame(lexeme_rows), forms_candidate
        signature_path = resolve_signature_table_path(resolved)
        return pd.read_csv(signature_path), signature_path

    if cell_order is not None and resolved.name == SEGMENTED_FORMS_FILENAME:
        rows = read_csv_rows(resolved)
        lexeme_rows, _ = build_signature_tables(
            rows,
            cell_order=cell_order,
            require_complete_paradigm=True,
        )
        return pd.DataFrame(lexeme_rows), resolved

    signature_path = resolve_signature_table_path(resolved)
    return pd.read_csv(signature_path), signature_path


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    pairs = _resolve_pairs(args.pair)
    profile_map = _parse_profile_map(args.profile_map)

    aggregate_rows: List[dict] = []
    json_rows: List[dict] = []
    mismatch_tables: List[pd.DataFrame] = []

    details_dir = None
    if args.details_dir is not None:
        details_dir = ensure_directory(args.details_dir.expanduser().resolve())

    for label, left_path, right_path in pairs:
        cell_order = None
        profile_id = ""
        if args.align_by_profile:
            profile_id = profile_map.get(label, default_profile_for_language(label))
            cell_order = resolve_cells(profile_id)

        left_table, left_source = _load_signature_input(left_path, cell_order=cell_order)
        right_table, right_source = _load_signature_input(right_path, cell_order=cell_order)
        summary, merged, pair_counts, distribution = compare_signature_tables(
            left_table,
            right_table,
            left_label=args.left_label,
            right_label=args.right_label,
            topk=args.topk,
        )
        mismatches = lexeme_signature_mismatches(
            merged,
            left_label=args.left_label,
            right_label=args.right_label,
        )
        if not mismatches.empty:
            labeled_mismatches = mismatches.copy()
            labeled_mismatches.insert(0, "label", label)
            if profile_id:
                labeled_mismatches.insert(1, "profile", profile_id)
            mismatch_tables.append(labeled_mismatches)
        aggregate_row = {
            "label": label,
            "profile": profile_id,
            "left_path": str(left_source),
            "right_path": str(right_source),
            **{key: value for key, value in summary.items() if key != "top_mismatch_pairs"},
        }
        aggregate_rows.append(aggregate_row)
        json_rows.append(
            {
                **aggregate_row,
                "top_mismatch_pairs": summary["top_mismatch_pairs"],
            }
        )

        print(f"{label}:")
        print(f"  left: {left_source}")
        print(f"  right: {right_source}")
        if profile_id:
            print(f"  profile: {profile_id}")
        print(
            "  shared lexemes: "
            f"{summary['shared_lexemes']} | agreement {summary['signature_agreement_rate']:.4f}"
        )
        print(f"  signature mismatches: {len(mismatches)}")
        print(
            "  distribution overlap: "
            f"{summary['distribution_overlap_mass']:.4f} | "
            f"TVD {summary['total_variation_distance']:.4f}"
        )
        if details_dir is not None:
            stem = _sanitize_label(label)
            left_table.to_csv(
                details_dir / f"{stem}_{args.left_label}_stem_lexemes.csv",
                index=False,
            )
            right_table.to_csv(
                details_dir / f"{stem}_{args.right_label}_stem_lexemes.csv",
                index=False,
            )
            _, left_dist = compute_signature_statistics(
                left_table,
                signature_column="signature",
                topk=args.topk,
            )
            _, right_dist = compute_signature_statistics(
                right_table,
                signature_column="signature",
                topk=args.topk,
            )
            left_dist.to_csv(
                details_dir / f"{stem}_{args.left_label}_signature_distribution.csv",
                index=False,
            )
            right_dist.to_csv(
                details_dir / f"{stem}_{args.right_label}_signature_distribution.csv",
                index=False,
            )
            merged.to_csv(details_dir / f"{stem}_lexeme_signatures.csv", index=False)
            mismatches.to_csv(details_dir / f"{stem}_signature_mismatches.csv", index=False)
            pair_counts.to_csv(details_dir / f"{stem}_signature_pair_counts.csv", index=False)
            distribution.to_csv(details_dir / f"{stem}_distribution_comparison.csv", index=False)

    aggregate_rows.sort(key=lambda row: row["label"])
    json_rows.sort(key=lambda row: row["label"])

    if args.output_csv is not None:
        output_csv = args.output_csv.expanduser().resolve()
        _write_summary_csv(output_csv, aggregate_rows)
        print(f"Aggregate CSV written: {output_csv}")

    if args.mismatches_output is not None:
        mismatches_output = args.mismatches_output.expanduser().resolve()
        ensure_directory(mismatches_output.parent)
        if mismatch_tables:
            pd.concat(mismatch_tables, ignore_index=True).to_csv(mismatches_output, index=False)
        else:
            pd.DataFrame(
                columns=[
                    "label",
                    "lexeme",
                    f"{args.left_label}_signature",
                    f"{args.right_label}_signature",
                    "signature_match",
                    "_merge",
                ]
            ).to_csv(mismatches_output, index=False)
        print(f"Signature mismatches written: {mismatches_output}")

    if args.output_json is not None:
        output_json = args.output_json.expanduser().resolve()
        ensure_directory(output_json.parent)
        output_json.write_text(json.dumps({"comparisons": json_rows}, indent=2), encoding="utf-8")
        print(f"Aggregate JSON written: {output_json}")


if __name__ == "__main__":  # pragma: no cover
    main()
